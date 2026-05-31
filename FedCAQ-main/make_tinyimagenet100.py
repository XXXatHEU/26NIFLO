import os, shutil

SRC = "./Dataset/tiny-imagenet-200"
DST = "./Dataset/tiny-imagenet-100"
K = 100  # 100 classes

def read_wnids(path):
    with open(path, "r", encoding="utf-8") as f:
        return [x.strip() for x in f if x.strip()]

def copy_cls(split, wnid):
    src_dir = os.path.join(SRC, split, wnid)
    dst_dir = os.path.join(DST, split, wnid)
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Missing folder: {src_dir}")
    os.makedirs(os.path.dirname(dst_dir), exist_ok=True)
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)

def main():
    wnids_path = os.path.join(SRC, "wnids.txt")
    wnids = read_wnids(wnids_path)
    chosen = wnids[:K]  # 最可复现：取前 100 个

    for split in ["train", "val"]:
        for wnid in chosen:
            copy_cls(split, wnid)

    with open(os.path.join(DST, "wnids_100.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(chosen) + "\n")

    print(f"[OK] Created tiny-imagenet-100 at: {DST}")
    print(f"[OK] classes = {len(chosen)}")

if __name__ == "__main__":
    main()
