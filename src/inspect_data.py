import os
from collections import Counter

DATA_DIR = "data"
exts = Counter()
folder_counts = {}

for root, dirs, files in os.walk(DATA_DIR):
    if ".git" in root:
        continue
    img_files = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".nii", ".gz"))]
    if img_files:
        folder_counts[root] = len(img_files)
        for f in img_files:
            exts[os.path.splitext(f)[1].lower()] += 1

print("=== File Extensions ===")
print(dict(exts))
print("\n=== Folder Image Counts ===")
for k, v in sorted(folder_counts.items()):
    print(f"{k}: {v} files")