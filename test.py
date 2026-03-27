import os
import glob
import traceback
import matplotlib.pyplot as plt

from align import align_regions_by_template

# 让 Matplotlib 图表支持中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "PingFang SC", "Heiti SC", "Songti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# --- 路径 ---
BASE_DIR = os.path.dirname(__file__)
TEMPLATE_PATH = os.path.join(BASE_DIR, "template", "template.json")
INPUTS_DIR = os.path.join(BASE_DIR, "inputs")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# --- 区域映射关系 ---
REGION_MAPPING = {
    "suliao_qy1": ["region1"],
    "suliao_qy2": ["region2", "region3"],
}

# --- 批量执行配准 ---
input_files = sorted(glob.glob(os.path.join(INPUTS_DIR, "*.json")))
total = len(input_files)

print("=" * 60)
print("基于模板区域关系的仿射配准 (批量模式)")
print(f"输入目录: {INPUTS_DIR}")
print(f"找到 {total} 个 JSON 文件")
print("=" * 60)

if total == 0:
    print("没有找到任何 JSON 文件，退出。")
else:
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    success_count = 0
    fail_count = 0
    results = []

    for idx, input_path in enumerate(input_files, 1):
        name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(OUTPUTS_DIR, f"{name}_result.json")
        render_path = os.path.join(OUTPUTS_DIR, f"{name}_result.png")

        print(f"\n{'─' * 60}")
        print(f"[{idx}/{total}] {os.path.basename(input_path)}")
        print(f"{'─' * 60}")

        try:
            output_data, transform_details = align_regions_by_template(
                template_path=TEMPLATE_PATH,
                input_path=input_path,
                output_path=output_path,
                region_mapping=REGION_MAPPING,
                n_samples=200,
                render=True,
                render_path=render_path,
            )
            success_count += 1
            results.append((name, "OK"))
        except Exception as e:
            fail_count += 1
            results.append((name, f"FAIL: {e}"))
            traceback.print_exc()

    # --- 汇总 ---
    print(f"\n{'=' * 60}")
    print(f"批量配准完成！  成功: {success_count}  失败: {fail_count}  总计: {total}")
    print(f"{'=' * 60}")
    for name, status in results:
        print(f"  {name}: {status}")
