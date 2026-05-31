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
txt_to_csv("OUERS_cifar100_ResNet20_alpha0.5_N10_T100_E3_R1_20251211-183519.txt")
