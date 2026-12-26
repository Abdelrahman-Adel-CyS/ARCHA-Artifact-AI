from pathlib import Path
import random
import re
import shutil
import zipfile

import pandas as pd
from classification import config as C

# Paths
NEW_ROOT = Path("D:/archive/FinalDataset")
OUT_ROOT = Path("D:/combined_dataset")
OUT_IMAGES = OUT_ROOT / "images"
OUT_CSV = OUT_ROOT / "csv"
ZIP_PATH = Path("D:/combined_dataset.zip")

# Balanced limits per class (keeps upload fast & prevents class imbalance)
NUM_POTTERY_CLASSES = 3
MAX_PER_CLASS = {"train": 250, "val": 60, "test": 40}
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SEED = 42

CLASS_RENAME_MAP = {
    "Akhenaten": "Akhenaten",
    "AmenhotepIII": "Amenhotep III",
    "Bent pyramid for senefru": "Bent Pyramid",
    "Colossoi of Memnon": "Colossi of Memnon",
    "Goddess Isis": "Goddess Isis",
    "Hatshepsut face": "Hatshepsut",
    "Khafre Pyramid": "Khafre Pyramid",
    "King Thutmose III": "Thutmose III",
    "Mask of Tutankhamun": "Mask of Tutankhamun",
    "menkaure pyramid": "Menkaure Pyramid",
    "Nefertiti": "Nefertiti",
    "Pyramid_of_Djoser": "Pyramid of Djoser",
    "Ramesses II": "Ramesses II",
    "Ramessum": "Ramesseum",
    "sphinx": "Great Sphinx",
    "Statue of King Zoser": "King Djoser Statue",
    "Statue of Tutankhamun with Ankhesenamun": "Tutankhamun & Ankhesenamun",
    "Temple_of_Hatshepsut": "Temple of Hatshepsut",
    "Temple_of_Isis_in_Philae": "Philae Temple",
    "Temple_of_Kom_Ombo": "Kom Ombo Temple",
    "The Great Temple of Ramesses II": "Abu Simbel Temple",
}


def safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")


def main() -> None:
    rng = random.Random(SEED)

    assert NEW_ROOT.exists(), f"New dataset not found at {NEW_ROOT}"
    assert (C.CSV_DIR / "train.csv").exists(), f"Old pottery CSVs not found at {C.CSV_DIR}"
    assert C.IMAGES_ROOT.exists(), f"Old pottery images not found at {C.IMAGES_ROOT}"

    if OUT_ROOT.exists():
        print("Cleaning previous D:/combined_dataset ...")
        shutil.rmtree(OUT_ROOT)
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUT_CSV.mkdir(parents=True, exist_ok=True)

    split_rows = {"train": [], "val": [], "test": []}

    # 1) Copy balanced samples from the 21 Egyptian artifact classes
    print("1/3 Processing 21 Egyptian artifact classes...")
    for split in ("train", "val", "test"):
        split_dir = NEW_ROOT / split
        limit = MAX_PER_CLASS[split]
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            clean_label = CLASS_RENAME_MAP.get(cls_dir.name, cls_dir.name)
            slug = safe_slug(clean_label)
            files = sorted(
                f for f in cls_dir.rglob("*") if f.is_file() and f.suffix.lower() in VALID_EXTS
            )
            rng.shuffle(files)
            chosen = files[:limit]

            dst_dir = OUT_IMAGES / split / slug
            dst_dir.mkdir(parents=True, exist_ok=True)
            for idx, src in enumerate(chosen, 1):
                ext = src.suffix.lower()
                dst_name = f"{slug}_{idx:04d}{ext}"
                shutil.copy2(src, dst_dir / dst_name)
                split_rows[split].append(
                    {
                        "image_path": f"{split}/{slug}/{dst_name}",
                        "label": clean_label,
                        "pot_id": f"{slug}_{idx:04d}",
                    }
                )

    # 2) Pick the top 3 largest Roman Pottery classes (preserving pot-level splits)
    pottery_dfs = {
        "train": pd.read_csv(C.CSV_DIR / "train.csv"),
        "val": pd.read_csv(C.CSV_DIR / "validation.csv"),
        "test": pd.read_csv(C.CSV_DIR / "test.csv"),
    }
    top_pottery = (
        pottery_dfs["train"]["label"].value_counts().head(NUM_POTTERY_CLASSES).index.tolist()
    )
    print(f"2/3 Adding top {NUM_POTTERY_CLASSES} pottery classes: {top_pottery}")

    for split in ("train", "val", "test"):
        df = pottery_dfs[split]
        limit = MAX_PER_CLASS[split]
        for cls_name in top_pottery:
            sub = df[df["label"] == cls_name].copy()
            sub = sub.sample(n=min(len(sub), limit), random_state=SEED)
            clean_label = f"Pottery {cls_name}"
            slug = safe_slug(clean_label)
            dst_dir = OUT_IMAGES / split / slug
            dst_dir.mkdir(parents=True, exist_ok=True)

            for idx, (_, row) in enumerate(sub.iterrows(), 1):
                src = C.IMAGES_ROOT / row[C.PATH_COL]
                if not src.exists():
                    continue
                ext = src.suffix.lower() or ".jpg"
                dst_name = f"{slug}_{idx:04d}{ext}"
                shutil.copy2(src, dst_dir / dst_name)
                pot_id = str(row["pot_id"]) if "pot_id" in row else f"{slug}_{idx:04d}"
                split_rows[split].append(
                    {
                        "image_path": f"{split}/{slug}/{dst_name}",
                        "label": clean_label,
                        "pot_id": pot_id,
                    }
                )

    # Save CSVs matching project naming (train.csv, validation.csv, test.csv)
    csv_name_map = {"train": "train.csv", "val": "validation.csv", "test": "test.csv"}
    for split, rows in split_rows.items():
        df_out = pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        df_out.to_csv(OUT_CSV / csv_name_map[split], index=False)
        print(f"Saved {csv_name_map[split]}: {len(df_out)} images across {df_out['label'].nunique()} classes")

    # 3) Pack into D:/combined_dataset.zip for fast Google Drive upload
    print(f"3/3 Packing {ZIP_PATH} (fast store mode)...")
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED) as zf:
        for file_path in OUT_ROOT.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(OUT_ROOT).as_posix())

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\nDONE! Ready at {ZIP_PATH} ({size_mb:.1f} MB)")
    print("Classes:", sorted(pd.DataFrame(split_rows["train"])["label"].unique().tolist()))


if __name__ == "__main__":
    main()