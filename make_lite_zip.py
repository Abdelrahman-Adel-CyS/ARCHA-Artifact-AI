import io
from pathlib import Path
import zipfile

import pandas as pd
from PIL import Image

SRC_ROOT = Path("D:/combined_dataset")
ZIP_PATH = Path("D:/combined_dataset_lite.zip")
MAX_SIDE = 384      # كافي جداً لـ ResNet18 (224x224) + RandomResizedCrop
JPEG_QUALITY = 85


def main() -> None:
    assert (SRC_ROOT / "csv").exists(), f"Folder not found: {SRC_ROOT}"
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    total = 0
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED) as zf:
        for csv_name in ("train.csv", "validation.csv", "test.csv"):
            df = pd.read_csv(SRC_ROOT / "csv" / csv_name)
            new_rows = []

            for _, row in df.iterrows():
                rel_old = Path(row["image_path"])
                src_img = SRC_ROOT / "images" / rel_old
                if not src_img.exists():
                    continue

                rel_new = rel_old.with_suffix(".jpg").as_posix()
                try:
                    with Image.open(src_img) as im:
                        im = im.convert("RGB")
                        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
                    zf.writestr(f"images/{rel_new}", buf.getvalue())
                except Exception:
                    continue

                r = row.to_dict()
                r["image_path"] = rel_new
                new_rows.append(r)
                total += 1
                if total % 1000 == 0:
                    print(f"Compressed {total} images...")

            csv_bytes = pd.DataFrame(new_rows).to_csv(index=False).encode("utf-8")
            zf.writestr(f"csv/{csv_name}", csv_bytes)
            print(f"Packed csv/{csv_name}: {len(new_rows)} images")

    old_zip = Path("D:/combined_dataset.zip")
    old_mb = old_zip.stat().st_size / (1024 * 1024) if old_zip.exists() else 0.0
    new_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\nDONE! Old zip: {old_mb:.1f} MB  --->  New lite zip: {new_mb:.1f} MB")
    print(f"Upload ONLY this file to Drive: {ZIP_PATH}")


if __name__ == "__main__":
    main()