import csv
import os

def txt_to_csv(txt_path):
    # 自动生成输出文件名
    csv_path = os.path.splitext(txt_path)[0] + ".csv"

    with open(txt_path, "r", encoding="utf-8") as f_in, \
         open(csv_path, "w", newline="", encoding="utf-8") as f_out:

        reader = f_in.readlines()
        writer = csv.writer(f_out)

        for line in reader:
            # 去除换行，并按逗号分割
            row = line.strip().split(",")
            writer.writerow(row)

    print(f"转换完成：{csv_path}")


# ===== 使用方式 =====
# 把 "your_file.txt" 替换成你的文件名即可
txt_to_csv("fedkddc_metrics_优化版_在原来基础上加了少数类权重_权重0.40_温柔_T1.0_fashionMnist2025-11-22_17-06-56.txt")
