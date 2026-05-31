# -*- coding: utf-8 -*-
"""
多文件对比折线图工具：
- 支持多个 CSV
- 每个 CSV 可以有不同的列名
- 每条曲线图例名字由你指定
- 输出文件名自动根据方法名与列名生成
- 纵坐标只显示两位小数
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 不弹图窗，避免 PyCharm 后端冲突
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter  # ★ 新增：格式化纵坐标


def plot_multi_csv_with_different_columns(csv_paths, method_names, y_columns,
                                          x_column="round", out_path=None):

    assert len(csv_paths) == len(method_names) == len(y_columns), \
        "csv_paths、method_names、y_columns 三个列表长度必须一致！"

    # 自动生成输出文件名
    if out_path is None:
        method_part = "_".join(method_names)
        y_part = y_columns[0]
        out_path = f"compare_{method_part}_{y_part}.png"

    plt.figure(figsize=(10, 5))

    for csv_path, method, y_col in zip(csv_paths, method_names, y_columns):
        df = pd.read_csv(csv_path)

        if y_col not in df.columns:
            print(f"错误：文件 {csv_path} 中找不到列 '{y_col}'")
            print("可用列：", list(df.columns))
            continue

        if x_column in df.columns:
            x = df[x_column].values
        else:
            x = range(len(df))
            print(f"提示：文件 {csv_path} 未找到列 '{x_column}'，使用索引作为横轴")

        y = df[y_col].values

        plt.plot(x, y, marker="o", label=method)

    plt.title("Comparison of multiple methods")
    plt.xlabel(x_column)
    plt.ylabel(y_columns[0])
    plt.grid(True)
    # 手动设置纵坐标范围，让差距缩小
    plt.ylim(0.80, 1.00)

    # ★★★ 纵坐标只显示两位小数 ★★★
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    # 图例右下角
    plt.legend(loc="lower right")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"对比折线图已保存为: {out_path}")


# ================== 使用示例 ==================
if __name__ == "__main__":
    csv_paths = [
        "fedkddc_metrics_fashionMnist2025-11-22_14-09-49.csv",
        "fedkddc_metrics_优化版_在原来基础上加了少数类权重_T1.0_fashionMnist2025-11-22_16-48-32.csv",
        # "pfedme_metrics_2025-11-20_16-31-50.txt",
        # "pfedgraph_cosine_metrics_cifar10_2025-11-21_20-01-41.csv",
    ]

    method_names = [
        "FedKDDC",
        "OUERS",
        # "pFedMe",
        # "pFedGraph",
    ]

    y_columns = [
        "mean_best_personalized",   # 文件1
        "mean_best_personalized",   # 文件2
        # "mean_best_personalized",  # 文件3
        # "mean_best_personalized",  # 文件4
    ]

    plot_multi_csv_with_different_columns(csv_paths, method_names, y_columns)
