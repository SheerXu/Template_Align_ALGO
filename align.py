import json
import os
import copy
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 让 Matplotlib 图表支持中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "PingFang SC", "Heiti SC", "Songti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# ========== 格式转换 ==========

def template_points_to_coco(points):
    """template.json points [[x,y], ...] -> COCO flat [x1,y1,x2,y2,...]"""
    flat = []
    for pt in points:
        flat.extend([float(pt[0]), float(pt[1])])
    return flat


def input_contours_to_coco(contours):
    """input.json contours [[[x,y]], [[x,y]], ...] -> COCO flat [x1,y1,x2,y2,...]"""
    flat = []
    for pt_wrapper in contours:
        pt = pt_wrapper[0]  # [[x, y]] -> [x, y]
        flat.extend([float(pt[0]), float(pt[1])])
    return flat


def coco_to_input_contours(coco_flat):
    """COCO flat [x1,y1,x2,y2,...] -> input.json contours [[[x,y]], ...]"""
    pts = np.array(coco_flat, dtype=np.float64).reshape(-1, 2)
    contours = []
    for pt in pts:
        contours.append([[int(round(pt[0])), int(round(pt[1]))]])
    return contours


def coco_to_template_points(coco_flat):
    """COCO flat -> template points [[x,y], ...]"""
    pts = np.array(coco_flat, dtype=np.float64).reshape(-1, 2)
    return [[float(pt[0]), float(pt[1])] for pt in pts]


# ========== 核心配准函数 ==========

def coco_polygon_to_points(poly):
    """COCO [x1,y1,x2,y2...] -> (N,2)"""
    return np.array(poly, dtype=np.float32).reshape(-1, 2)


def resample_polygon_by_perimeter(poly, n_samples=60):
    """按轮廓周长弧长参数化，重采样为 n_samples 个等间距点。"""
    pts = coco_polygon_to_points(poly)
    if len(pts) < 3:
        raise ValueError(f"poly 顶点数过少: {len(pts)}")

    m = len(pts)
    next_pts = np.roll(pts, -1, axis=0)
    seg = next_pts - pts
    seg_len = np.linalg.norm(seg, axis=1)
    total = float(np.sum(seg_len))
    if total <= 1e-8:
        raise ValueError("轮廓周长接近 0，无法重采样")

    cum = np.concatenate([[0.0], np.cumsum(seg_len).astype(np.float64)])
    sample_dists = np.linspace(0.0, total, n_samples, endpoint=False, dtype=np.float64)

    out = np.empty((n_samples, 2), dtype=np.float32)
    for i, dist in enumerate(sample_dists):
        seg_idx = int(np.searchsorted(cum, dist, side="right") - 1)
        seg_idx = max(0, min(seg_idx, m - 1))
        seg_start = cum[seg_idx]
        seg_end = cum[seg_idx + 1]
        denom = seg_end - seg_start
        t = 0.0 if denom <= 1e-12 else float((dist - seg_start) / denom)
        out[i] = pts[seg_idx] + t * (next_pts[seg_idx] - pts[seg_idx])
    return out


def _nearest_neighbors(query, reference):
    """暴力最近邻搜索。query: (M,2), reference: (N,2) -> (dists(M,), indices(M,))"""
    diff = query[:, np.newaxis, :] - reference[np.newaxis, :, :]  # (M, N, 2)
    dists_sq = np.sum(diff ** 2, axis=2)  # (M, N)
    indices = np.argmin(dists_sq, axis=1)  # (M,)
    dists = np.sqrt(dists_sq[np.arange(len(query)), indices])  # (M,)
    return dists, indices


def _chamfer_distance(pts_a, pts_b):
    """A→B 的单向平均最近邻距离"""
    dists, _ = _nearest_neighbors(pts_a, pts_b)
    return float(np.mean(dists))


def _build_similarity_H(cx_from, cy_from, cx_to, cy_to, scale, angle):
    """构建 3x3 相似变换矩阵: p' = s*R*(p - c_from) + c_to"""
    cos_a = scale * np.cos(angle)
    sin_a = scale * np.sin(angle)
    H = np.eye(3, dtype=np.float64)
    H[0, 0] = cos_a
    H[0, 1] = -sin_a
    H[0, 2] = cx_to - cos_a * cx_from + sin_a * cy_from
    H[1, 0] = sin_a
    H[1, 1] = cos_a
    H[1, 2] = cy_to - sin_a * cx_from - cos_a * cy_from
    return H


def _compute_eccentricity(moments):
    """从中心矩计算形状离心率 (0=圆形, →1=极度拉长)"""
    mu20 = moments['mu20']
    mu02 = moments['mu02']
    mu11 = moments['mu11']
    disc = np.sqrt((mu20 - mu02) ** 2 + 4 * mu11 ** 2)
    lambda1 = 0.5 * (mu20 + mu02 + disc)
    lambda2 = 0.5 * (mu20 + mu02 - disc)
    if lambda1 <= 1e-12:
        return 0.0
    ratio = max(0.0, min(1.0, lambda2 / lambda1))
    return np.sqrt(1.0 - ratio)


def _smooth_polygon_pts(pts, kernel_size=21):
    """
    对多边形顶点做圆周移动平均平滑，去除"海岸线"噪声。
    pts: (N, 2) float32/64
    kernel_size: 平滑窗口大小 (奇数)
    """
    n = len(pts)
    if n < kernel_size or kernel_size < 3:
        return pts.copy()
    half_k = kernel_size // 2
    # 圆周填充
    padded = np.concatenate([pts[-half_k:], pts, pts[:half_k]], axis=0)
    # 累积和加速移动平均
    cumsum = np.cumsum(padded, axis=0)
    cumsum = np.vstack([np.zeros((1, 2), dtype=padded.dtype), cumsum])
    smoothed = (cumsum[kernel_size:] - cumsum[:-kernel_size]) / kernel_size
    return smoothed[:n].astype(pts.dtype)


def _extract_rotation_angle(H):
    """从仿射/相似变换矩阵提取旋转角 (弧度)"""
    return float(np.arctan2(H[1, 0], H[0, 0]))


def _angular_distance(a1, a2):
    """两个角度间的最小角距离 (弧度, 0~pi)"""
    d = abs(a1 - a2) % (2 * np.pi)
    return min(d, 2 * np.pi - d)


def _extract_uniform_scale(H):
    """从 2x2 线性部分提取等效均匀缩放"""
    A = H[:2, :2]
    det = float(np.linalg.det(A))
    return np.sqrt(max(abs(det), 1e-12))


def _estimate_circle_stats(pts, radius_percentile=70.0):
    """
    为近圆形轮廓估计稳定的圆心和半径。
    使用平滑后的点集，圆心取均值，半径取较高分位数，
    以减弱局部 inward notch / coastline 噪声的影响。
    """
    center = np.mean(pts, axis=0).astype(np.float64)
    radii = np.linalg.norm(pts.astype(np.float64) - center[None, :], axis=1)
    radius = float(np.percentile(radii, radius_percentile))
    return center, radius


def _estimate_reference_center(poly):
    """
    从参考轮廓估计稳定圆心。
    优先用最小外接圆中心，失败时回退到几何矩中心。
    """
    pts = coco_polygon_to_points(poly).astype(np.float32)
    if len(pts) < 3:
        return np.mean(pts, axis=0).astype(np.float64)

    try:
        (cx, cy), radius = cv2.minEnclosingCircle(pts.reshape(-1, 1, 2))
        if np.isfinite(cx) and np.isfinite(cy) and radius > 1e-6:
            return np.array([cx, cy], dtype=np.float64)
    except Exception:
        pass

    cnt = pts.reshape(-1, 1, 2)
    m = cv2.moments(cnt)
    denom = abs(m["m00"]) + 1e-12
    return np.array([m["m10"] / denom, m["m01"] / denom], dtype=np.float64)


def _apply_H_to_points(points, H):
    """对 (N,2) 点集应用 3x3 变换"""
    warped = cv2.perspectiveTransform(
        np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), H
    ).reshape(-1, 2)
    return warped


def _build_radial_profile(pts, center, n_bins=360, radius_percentile=80.0):
    """构建 r(theta) 轮廓谱，用于圆环形状的相位对齐。"""
    vec = pts.astype(np.float64) - np.asarray(center, dtype=np.float64)[None, :]
    angles = np.mod(np.arctan2(vec[:, 1], vec[:, 0]), 2.0 * np.pi)
    radii = np.linalg.norm(vec, axis=1)

    bins = np.floor(angles / (2.0 * np.pi) * n_bins).astype(np.int32)
    bins = np.clip(bins, 0, n_bins - 1)

    profile = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        vals = radii[bins == b]
        if len(vals) > 0:
            profile[b] = float(np.percentile(vals, radius_percentile))

    # 环形线性插值填补缺失
    valid = ~np.isnan(profile)
    if not np.any(valid):
        return np.ones(n_bins, dtype=np.float64)
    idx = np.arange(n_bins)
    profile = np.interp(idx, idx[valid], profile[valid])
    return profile


def _estimate_rotation_scale_by_profile(pts_from, pts_to, center_from, center_to, n_bins=360):
    """
    通过径向谱循环相关估计旋转，并通过谱均值比估计尺度。
    该方法不依赖局部锯齿边界点对应，适合不稳定圆环轮廓。
    """
    prof_from = _build_radial_profile(pts_from, center_from, n_bins=n_bins)
    prof_to = _build_radial_profile(pts_to, center_to, n_bins=n_bins)

    # 去直流分量避免半径绝对值主导
    a = prof_from - np.mean(prof_from)
    b = prof_to - np.mean(prof_to)

    best_shift = 0
    best_score = -1e18
    for shift in range(n_bins):
        s = float(np.dot(a, np.roll(b, -shift)))
        if s > best_score:
            best_score = s
            best_shift = shift

    angle = 2.0 * np.pi * best_shift / n_bins
    scale = float(np.mean(prof_to) / max(np.mean(prof_from), 1e-12))
    return angle, scale


def _run_icp(H_init, pts_from, pts_to, n_iterations=20, use_similarity=False):
    """
    从初始变换 H_init 出发运行 ICP，返回 (best_H, best_chamfer, n_iters)。

    use_similarity: True 时用 estimateAffinePartial2D (4DOF，更适合圆形),
                    False 时用 estimateAffine2D (6DOF).
    """
    best_H = H_init.copy()
    warped = cv2.perspectiveTransform(
        pts_from.reshape(-1, 1, 2).astype(np.float64), best_H
    ).reshape(-1, 2)
    best_chamfer = _chamfer_distance(warped, pts_to)

    actual_iters = 0
    for it in range(n_iterations):
        actual_iters = it + 1
        warped = cv2.perspectiveTransform(
            pts_from.reshape(-1, 1, 2).astype(np.float64), best_H
        ).reshape(-1, 2)

        # 双向最近邻
        dists_ab, idx_ab = _nearest_neighbors(warped, pts_to)
        dists_ba, idx_ba = _nearest_neighbors(pts_to, warped)

        # 合并配对
        src_list = []
        dst_list = []
        for i in range(len(warped)):
            src_list.append(pts_from[i])
            dst_list.append(pts_to[idx_ab[i]])
        for j in range(len(pts_to)):
            src_list.append(pts_from[idx_ba[j]])
            dst_list.append(pts_to[j])

        src_arr = np.array(src_list, dtype=np.float32)
        dst_arr = np.array(dst_list, dtype=np.float32)

        # 剔除离群点
        src_warped = cv2.perspectiveTransform(
            src_arr.reshape(-1, 1, 2).astype(np.float64), best_H
        ).reshape(-1, 2)
        pair_dists = np.linalg.norm(src_warped - dst_arr, axis=1)
        median_dist = np.median(pair_dists)
        threshold = max(3.0 * median_dist, 5.0)
        mask = pair_dists < threshold
        if np.sum(mask) < 6:
            break

        # 估计变换
        if use_similarity:
            M, inliers = cv2.estimateAffinePartial2D(
                src_arr[mask].reshape(-1, 1, 2),
                dst_arr[mask].reshape(-1, 1, 2),
                method=cv2.RANSAC,
                ransacReprojThreshold=5.0,
            )
        else:
            M, inliers = cv2.estimateAffine2D(
                src_arr[mask].reshape(-1, 1, 2),
                dst_arr[mask].reshape(-1, 1, 2),
                method=cv2.RANSAC,
                ransacReprojThreshold=5.0,
            )
        if M is None:
            break

        H_new = np.eye(3, dtype=np.float64)
        H_new[:2, :] = M

        warped_new = cv2.perspectiveTransform(
            pts_from.reshape(-1, 1, 2).astype(np.float64), H_new
        ).reshape(-1, 2)
        new_chamfer = _chamfer_distance(warped_new, pts_to)

        if new_chamfer >= best_chamfer - 0.05:
            break

        best_H = H_new
        best_chamfer = new_chamfer

    return best_H, best_chamfer, actual_iters


def _containment_ratio(region_pts, container_contour):
    """计算 region 点集在 container 轮廓内部的比例 (0~1)"""
    inside = 0
    for pt in region_pts:
        dist = cv2.pointPolygonTest(container_contour, (float(pt[0]), float(pt[1])), False)
        if dist >= 0:  # 内部或边界上
            inside += 1
    return inside / max(len(region_pts), 1)


def register_polygons(
    poly_from,
    poly_to,
    n_samples=200,
    icp_iterations=20,
    prior_transforms=None,
    center_hint_from=None,
    center_hint_to=None,
):
    """
    基于图像矩 + ICP 精化的多边形配准。

    改进:
    - 检测形状离心率，对近圆形状启用密集角度搜索 (36个候选)
    - 支持 prior_transforms 作为额外初始候选
    - 近圆形状使用 estimateAffinePartial2D (4DOF) 避免虚假剪切
    - 预筛选 + top-K ICP 策略
    """
    pts_from_raw = coco_polygon_to_points(poly_from)
    pts_to_raw = coco_polygon_to_points(poly_to)

    # --- 步骤1: 基于矩的参数提取 ---
    cnt_from = pts_from_raw.reshape(-1, 1, 2).astype(np.float32)
    cnt_to = pts_to_raw.reshape(-1, 1, 2).astype(np.float32)

    m_from = cv2.moments(cnt_from)
    m_to = cv2.moments(cnt_to)

    cx_from = m_from['m10'] / (abs(m_from['m00']) + 1e-12)
    cy_from = m_from['m01'] / (abs(m_from['m00']) + 1e-12)
    cx_to = m_to['m10'] / (abs(m_to['m00']) + 1e-12)
    cy_to = m_to['m01'] / (abs(m_to['m00']) + 1e-12)

    area_from = abs(m_from['m00'])
    area_to = abs(m_to['m00'])
    scale = np.sqrt(area_to / (area_from + 1e-12))

    theta_from = 0.5 * np.arctan2(2 * m_from['mu11'],
                                   m_from['mu20'] - m_from['mu02'])
    theta_to = 0.5 * np.arctan2(2 * m_to['mu11'],
                                  m_to['mu20'] - m_to['mu02'])

    # --- 检测离心率 ---
    eccentricity = _compute_eccentricity(m_from)
    is_circular = eccentricity < 0.5
    print(f"  eccentricity={eccentricity:.4f}  "
          f"{'(近圆形→密集角度搜索+4DOF)' if is_circular else '(非圆形→矩方向+6DOF)'}")

    # 重采样
    pts_from = resample_polygon_by_perimeter(poly_from, n_samples=n_samples)
    pts_to = resample_polygon_by_perimeter(poly_to, n_samples=n_samples)

    # 近圆形: 平滑轮廓用于 ICP 匹配（去除海岸线噪声）
    if is_circular:
        smooth_k = max(5, n_samples // 10)
        if smooth_k % 2 == 0:
            smooth_k += 1
        pts_from_icp = _smooth_polygon_pts(pts_from, kernel_size=smooth_k)
        pts_to_icp = _smooth_polygon_pts(pts_to, kernel_size=smooth_k)
        print(f"  [平滑] kernel_size={smooth_k}  (ICP用平滑轮廓, 评分用原始轮廓)")
    else:
        pts_from_icp = pts_from
        pts_to_icp = pts_to

    circle_from_center = None
    circle_to_center = None
    circle_from_radius = None
    circle_to_radius = None
    if is_circular:
        circle_from_center, circle_from_radius = _estimate_circle_stats(pts_from_icp)
        circle_to_center, circle_to_radius = _estimate_circle_stats(pts_to_icp)
        if center_hint_from is not None:
            circle_from_center = np.asarray(center_hint_from, dtype=np.float64)
        if center_hint_to is not None:
            circle_to_center = np.asarray(center_hint_to, dtype=np.float64)
        print(
            f"  [圆统计] r_from={circle_from_radius:.2f}  r_to={circle_to_radius:.2f}  "
            f"scale_circle={circle_to_radius / max(circle_from_radius, 1e-12):.4f}"
        )

    # --- 步骤2: 构建候选初始变换 ---
    candidates = []

    # 矩方向候选 (0° 和 180° 歧义)
    d_theta = theta_to - theta_from
    for angle_offset in [0.0, np.pi]:
        H = _build_similarity_H(cx_from, cy_from, cx_to, cy_to,
                                 scale, d_theta + angle_offset)
        candidates.append(H)

    # 近圆形：密集角度候选 (每 10°)
    if is_circular:
        for i in range(36):
            angle = 2.0 * np.pi * i / 36
            H = _build_similarity_H(cx_from, cy_from, cx_to, cy_to,
                                     scale, angle)
            candidates.append(H)

    # 近圆形 + 参考圆心: 用径向谱相位对齐生成更稳的旋转候选
    if is_circular and circle_from_center is not None and circle_to_center is not None:
        prof_angle, prof_scale = _estimate_rotation_scale_by_profile(
            pts_from_icp,
            pts_to_icp,
            circle_from_center,
            circle_to_center,
            n_bins=360,
        )
        for delta_deg in [-4.0, -2.0, 0.0, 2.0, 4.0]:
            angle = prof_angle + np.deg2rad(delta_deg)
            H_prof = _build_similarity_H(
                circle_from_center[0],
                circle_from_center[1],
                circle_to_center[0],
                circle_to_center[1],
                prof_scale,
                angle,
            )
            candidates.append(H_prof)
        print(
            f"  [径向谱候选] angle={np.degrees(prof_angle):.1f}°  scale={prof_scale:.4f}"
        )

    # 先验变换候选
    if prior_transforms:
        for H_prior in prior_transforms:
            candidates.append(H_prior.copy())

    # 近圆形 + 稳定先验: 使用 qy1 提供旋转，qy2 只提供圆心/半径修正
    if is_circular and prior_transforms and circle_from_center is not None:
        H_prior = prior_transforms[0]
        prior_angle = _extract_rotation_angle(H_prior)
        prior_scale = _extract_uniform_scale(H_prior)
        circle_scale = circle_to_radius / max(circle_from_radius, 1e-12)
        blended_scale = 0.75 * prior_scale + 0.25 * circle_scale
        H_circle_guided = _build_similarity_H(
            circle_from_center[0], circle_from_center[1],
            circle_to_center[0], circle_to_center[1],
            blended_scale, prior_angle,
        )
        candidates.append(H_circle_guided)
        print(
            f"  [圆约束先验] prior_scale={prior_scale:.4f}  "
            f"circle_scale={circle_scale:.4f}  blended={blended_scale:.4f}"
        )

    # --- 步骤3: 预筛选 → top-K → ICP → 选最优 ---
    # 用平滑轮廓做预筛选
    scored = []
    for H_cand in candidates:
        warped = cv2.perspectiveTransform(
            pts_from_icp.reshape(-1, 1, 2).astype(np.float64), H_cand
        ).reshape(-1, 2)
        chamfer = _chamfer_distance(warped, pts_to_icp)
        scored.append((chamfer, H_cand))

    scored.sort(key=lambda x: x[0])
    top_k = min(8 if is_circular else 3, len(scored))

    print(f"  [候选] 总数={len(candidates)}  top-K={top_k}  "
          f"最优初始chamfer={scored[0][0]:.2f}")

    # 对 top-K 候选运行 ICP（用平滑轮廓）
    use_similarity = is_circular
    icp_results = []  # [(chamfer_smooth, chamfer_raw, H), ...]
    for rank, (init_chamfer, H_cand) in enumerate(scored[:top_k]):
        H_result, final_chamfer_smooth, n_iters = _run_icp(
            H_cand, pts_from_icp, pts_to_icp,
            n_iterations=icp_iterations,
            use_similarity=use_similarity,
        )
        # 用原始（未平滑）轮廓评估真实 chamfer
        warped_raw = cv2.perspectiveTransform(
            pts_from.reshape(-1, 1, 2).astype(np.float64), H_result
        ).reshape(-1, 2)
        chamfer_raw = _chamfer_distance(warped_raw, pts_to)
        icp_results.append((final_chamfer_smooth, chamfer_raw, H_result))

    # --- 步骤4: 选择最优变换（先验加权） ---
    best_H = None
    best_chamfer = float('inf')

    if is_circular and prior_transforms:
        # 先验加权选择: 对于近圆形，chamfer 差异小时优先选与先验一致的变换
        prior_angle = _extract_rotation_angle(prior_transforms[0])
        min_raw = min(r[1] for r in icp_results)
        # 在 chamfer 10% 容差内的候选里，选角度最接近先验的
        tolerance = max(min_raw * 0.10, 2.0)
        compatible = [(cs, cr, H) for cs, cr, H in icp_results if cr <= min_raw + tolerance]
        template_center = np.array([[cx_from, cy_from]], dtype=np.float64)
        _, best_chamfer, best_H = min(
            compatible,
            key=lambda x: (
                _angular_distance(_extract_rotation_angle(x[2]), prior_angle),
                np.linalg.norm(
                    _apply_H_to_points(template_center, x[2])[0] - circle_to_center
                ) if circle_to_center is not None else 0.0,
                abs(_extract_uniform_scale(x[2]) - _extract_uniform_scale(prior_transforms[0])),
            )
        )
        chosen_angle = _extract_rotation_angle(best_H)
        print(f"  [先验加权] prior_angle={np.degrees(prior_angle):.1f}°  "
              f"chosen_angle={np.degrees(chosen_angle):.1f}°  "
              f"delta={np.degrees(_angular_distance(chosen_angle, prior_angle)):.1f}°  "
              f"compatible={len(compatible)}/{len(icp_results)}")
    else:
        # 非圆形: 直接选最优 chamfer
        for _, chamfer_raw, H_result in icp_results:
            if chamfer_raw < best_chamfer:
                best_chamfer = chamfer_raw
                best_H = H_result.copy()

    print(f"  [ICP精化] 最终 chamfer={best_chamfer:.2f}  (similarity={use_similarity})")

    info = {
        "chamfer_distance": best_chamfer,
        "scale": float(scale),
        "eccentricity": float(eccentricity),
        "is_circular": is_circular,
        "n_samples": int(n_samples),
    }

    return best_H, info


def apply_H_to_coco_polygon(poly, H):
    """对 COCO 多边形应用单应变换 H，返回新 COCO 多边形"""
    pts = coco_polygon_to_points(poly)
    ones = np.ones((len(pts), 1), dtype=np.float32)
    pts_homo = np.hstack([pts, ones])
    pts_warped_homo = (H @ pts_homo.T).T
    pts_warped = pts_warped_homo[:, :2] / pts_warped_homo[:, [2]]
    return pts_warped.flatten().tolist()


def compute_contours_rect(contours):
    """根据 contours 计算最小外接旋转矩形 (4个角点)"""
    pts = np.array([c[0] for c in contours], dtype=np.float32)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)
    return [[int(round(p[0])), int(round(p[1]))] for p in box]


def compute_contours_area(contours):
    """计算 contours 面积"""
    pts = np.array([c[0] for c in contours], dtype=np.int32)
    return float(cv2.contourArea(pts))


def compute_coco_polygon_area(coco_poly):
    """计算 COCO flat 多边形面积"""
    pts = coco_polygon_to_points(coco_poly).astype(np.float32)
    if len(pts) < 3:
        return 0.0
    return float(cv2.contourArea(pts.reshape(-1, 1, 2)))


# ========== 主方法：基于模板区域关系的仿射配准 ==========

def align_regions_by_template(
    template_path,
    input_path,
    output_path,
    region_mapping,
    n_samples=60,
    render=True,
    render_path=None,
):
    """
    基于模板中的区域关系，对 input 中匹配的源区域执行仿射配准，
    将模板中的关联区域变换后追加到 input 的 defect 中。

    参数:
        template_path: template.json 路径
        input_path:    input.json 路径
        output_path:   输出 json 路径
        region_mapping: dict, 源区域 -> 关联区域列表
                        例: {"suliao_qy1": ["region1"], "suliao_qy2": ["region2", "region3"]}
        n_samples:     重采样点数（配准精度）
        render:        是否渲染效果图
        render_path:   效果图保存路径（None 则自动生成）
    """
    # 1. 加载数据
    with open(template_path, "r", encoding="utf-8") as f:
        template = json.load(f)
    with open(input_path, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    # 2. 构建模板 shape 字典 {label: points(COCO flat)}（同 label 取面积最大的）
    template_shapes = {}
    for shape in template["shapes"]:
        label = shape["label"]
        coco = template_points_to_coco(shape["points"])
        if label not in template_shapes:
            template_shapes[label] = coco
        else:
            existing_area = compute_coco_polygon_area(template_shapes[label])
            current_area = compute_coco_polygon_area(coco)
            if current_area > existing_area:
                template_shapes[label] = coco

    # 3. 构建 input defect 字典 {label: defect}（同 label 取面积最大的）
    input_defects = {}
    for defect in input_data["defect"]:
        label = defect["label"]
        if label not in input_defects:
            input_defects[label] = defect
        else:
            # 同 label 出现多次，保留 contours_area 最大的
            existing_area = input_defects[label].get("contours_area", 0)
            current_area = defect.get("contours_area", 0)
            if current_area > existing_area:
                input_defects[label] = defect

    input_wuliao_center = None
    if "wuliao" in input_defects:
        input_wuliao_coco = input_contours_to_coco(input_defects["wuliao"]["contours"])
        input_wuliao_center = _estimate_reference_center(input_wuliao_coco)
        print(
            "[参考圆心] 使用 input.wuliao: "
            f"center=({input_wuliao_center[0]:.2f},{input_wuliao_center[1]:.2f})"
        )

    template_wuliao_center = None
    if "wuliao" in template_shapes:
        template_wuliao_center = _estimate_reference_center(template_shapes["wuliao"])

    # 4. 对每个映射关系执行配准和变换
    appended = []
    transform_details = {}  # 用于可视化
    computed_transforms = []  # 已成功计算的变换，作为后续配准的先验

    for src_label, target_labels in region_mapping.items():
        if src_label not in input_defects:
            print(f"[SKIP] input 中未找到 '{src_label}'，跳过")
            continue
        if src_label not in template_shapes:
            print(f"[SKIP] template 中未找到 '{src_label}'，跳过")
            continue

        # 获取模板和 input 的源区域多边形 (COCO flat)
        tmpl_src_coco = template_shapes[src_label]
        input_src_coco = input_contours_to_coco(input_defects[src_label]["contours"])

        # 计算单应性: template_src -> input_src
        print(f"\n[配准] {src_label}: template -> input")
        center_hint_from = None
        center_hint_to = None
        if src_label == "suliao_qy2" and template_wuliao_center is not None and input_wuliao_center is not None:
            center_hint_from = template_wuliao_center
            center_hint_to = input_wuliao_center

        H, info = register_polygons(
            tmpl_src_coco, input_src_coco, n_samples=n_samples,
            prior_transforms=computed_transforms if computed_transforms else None,
            center_hint_from=center_hint_from,
            center_hint_to=center_hint_to,
        )

        if H is None:
            print(f"[FAIL] '{src_label}' 配准失败，无法计算单应性矩阵")
            continue

        print(f"  chamfer={info['chamfer_distance']:.2f}  scale={info['scale']:.4f}")

        # 保存变换供后续使用
        computed_transforms.append(H)

        # 构建 input 源轮廓用于 containment 检查
        input_src_pts = coco_polygon_to_points(input_src_coco).astype(np.float32)
        input_src_cnt = input_src_pts.reshape(-1, 1, 2)

        transform_details[src_label] = {
            "H": H,
            "tmpl_src_coco": tmpl_src_coco,
            "input_src_coco": input_src_coco,
            "targets": {},
        }

        # 对每个关联的目标区域做变换
        for tgt_label in target_labels:
            if tgt_label not in template_shapes:
                print(f"  [SKIP] template 中未找到目标区域 '{tgt_label}'")
                continue

            tmpl_tgt_coco = template_shapes[tgt_label]
            # 统一使用改进后的配准矩阵 H 映射关联区域
            warped_coco = apply_H_to_coco_polygon(tmpl_tgt_coco, H)

            warped_pts = coco_polygon_to_points(warped_coco)

            # Containment 验证: 检查变换后的目标区域是否在源轮廓内
            containment = _containment_ratio(warped_pts, input_src_cnt)
            if containment < 0.8:
                print(f"  [WARN] '{tgt_label}' containment={containment:.1%} "
                      f"(部分点超出 {src_label} 轮廓)")

            warped_contours = coco_to_input_contours(warped_coco)

            # 构建新的 defect 条目（仿照 input 格式）
            new_defect = {
                "label": tgt_label,
                "contours": warped_contours,
                "contours_rect": compute_contours_rect(warped_contours),
                "contours_area": compute_contours_area(warped_contours),
                "hue_percentage": 0.0,
                "_area": round(compute_contours_area(warped_contours) / 10000.0, 4),
                "_length": 0.0,
            }
            appended.append(new_defect)
            transform_details[src_label]["targets"][tgt_label] = {
                "tmpl_coco": tmpl_tgt_coco,
                "warped_coco": warped_coco,
            }
            print(f"  [OK] '{tgt_label}' 已变换并追加 (area={new_defect['contours_area']:.1f})")

    # 5. 追加到 input 的 defect
    output_data = copy.deepcopy(input_data)
    output_data["defect"].extend(appended)

    # 6. 保存结果
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)
    print(f"\n[SAVE] 结果已保存到: {output_path}")
    print(f"  原始 defect 数: {len(input_data['defect'])}  追加: {len(appended)}  "
          f"总计: {len(output_data['defect'])}")

    # 7. 渲染效果图
    if render:
        if render_path is None:
            render_path = os.path.join(os.path.dirname(output_path), "alignment_result.png")
        render_alignment(input_data, output_data, template_shapes, region_mapping,
                         transform_details, render_path)

    return output_data, transform_details


# ========== 可视化 ==========

def render_alignment(input_data, output_data, template_shapes, region_mapping,
                     transform_details, save_path):
    """渲染配准效果图：展示模板、input 原始、配准后的区域"""

    # 颜色方案
    colors_src = {"suliao_qy1": "#1f77b4", "suliao_qy2": "#ff7f0e"}
    colors_tgt = {
        "region1": "#2ca02c", "region2": "#d62728", "region3": "#9467bd",
    }
    default_colors = ["#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    # --- 子图1: 模板 (template) ---
    ax = axes[0]
    ax.set_title("模板 (Template)", fontsize=14)
    for src_label, tgt_labels in region_mapping.items():
        if src_label in template_shapes:
            pts = coco_polygon_to_points(template_shapes[src_label])
            pts_closed = np.vstack([pts, pts[0]])
            c = colors_src.get(src_label, "#333333")
            ax.plot(pts_closed[:, 0], pts_closed[:, 1], color=c, linewidth=2, label=src_label)
            ax.fill(pts_closed[:, 0], pts_closed[:, 1], color=c, alpha=0.15)
        for tgt_label in tgt_labels:
            if tgt_label in template_shapes:
                pts = coco_polygon_to_points(template_shapes[tgt_label])
                pts_closed = np.vstack([pts, pts[0]])
                c = colors_tgt.get(tgt_label, default_colors[0])
                ax.plot(pts_closed[:, 0], pts_closed[:, 1], color=c, linewidth=2,
                        linestyle="--", label=tgt_label)
                ax.fill(pts_closed[:, 0], pts_closed[:, 1], color=c, alpha=0.15)
    ax.legend(fontsize=9)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # --- 子图2: Input 原始 ---
    ax = axes[1]
    ax.set_title("输入 (Input 原始)", fontsize=14)
    for defect in input_data["defect"]:
        label = defect["label"]
        coco = input_contours_to_coco(defect["contours"])
        pts = coco_polygon_to_points(coco)
        if len(pts) < 3:
            continue
        pts_closed = np.vstack([pts, pts[0]])
        c = colors_src.get(label, "#666666")
        ax.plot(pts_closed[:, 0], pts_closed[:, 1], color=c, linewidth=1.5, label=label)
        ax.fill(pts_closed[:, 0], pts_closed[:, 1], color=c, alpha=0.1)
    ax.legend(fontsize=9)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # --- 子图3: 配准结果（input 原始 + 追加区域）---
    ax = axes[2]
    ax.set_title("配准结果 (Input + 追加区域)", fontsize=14)
    # 先画 input 原始
    for defect in input_data["defect"]:
        label = defect["label"]
        coco = input_contours_to_coco(defect["contours"])
        pts = coco_polygon_to_points(coco)
        if len(pts) < 3:
            continue
        pts_closed = np.vstack([pts, pts[0]])
        c = colors_src.get(label, "#aaaaaa")
        ax.plot(pts_closed[:, 0], pts_closed[:, 1], color=c, linewidth=1, alpha=0.5, label=label)
        ax.fill(pts_closed[:, 0], pts_closed[:, 1], color=c, alpha=0.05)

    # 再画追加的区域
    for src_label, detail in transform_details.items():
        for tgt_label, tgt_info in detail["targets"].items():
            warped_coco = tgt_info["warped_coco"]
            pts = coco_polygon_to_points(warped_coco)
            pts_closed = np.vstack([pts, pts[0]])
            c = colors_tgt.get(tgt_label, default_colors[0])
            ax.plot(pts_closed[:, 0], pts_closed[:, 1], color=c, linewidth=2.5,
                    linestyle="--", label=f"{tgt_label} (配准)")
            ax.fill(pts_closed[:, 0], pts_closed[:, 1], color=c, alpha=0.2)

    ax.legend(fontsize=9)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[RENDER] 效果图已保存到: {save_path}")
    plt.close()


if __name__ == "__main__":
    pass