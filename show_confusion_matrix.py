import io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

# 1) تحميل ملف الـ Confusion Matrix (من Colab أو مباشرة من Drive لو الجلسة فصلت)
local_cm = Path("/content/project/models/confusion_matrix.csv")
local_cls = Path("/content/project/models/classes.json")

if local_cm.exists():
    cm_df = pd.read_csv(local_cm)
    classes = pd.read_json(local_cls)[0].tolist() if local_cls.exists() else None
else:
    from google.colab import drive
    drive.mount("/content/drive")
    zip_path = Path("/content/drive/MyDrive/pottery_project/scratch_update_ready.zip")
    with zipfile.ZipFile(zip_path, "r") as zf:
        cm_df = pd.read_csv(io.BytesIO(zf.read("models/confusion_matrix.csv")))
        classes = pd.read_json(io.BytesIO(zf.read("models/classes.json")))[0].tolist()

# ضبط أسماء الصفوف والأعمدة
if cm_df.shape[1] == cm_df.shape[0] + 1:
    cm_df = cm_df.set_index(cm_df.columns[0])
elif classes is not None and cm_df.shape == (len(classes), len(classes)):
    cm_df.index = classes
    cm_df.columns = classes

cm_df = cm_df.astype(int)
cm_df.index.name = "Actual \\ Predicted"

# 2) عرض الجدول بالكامل في Colab بألوان واضحة (أخضر للصح، أحمر للخطأ)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 2000)

def _style_cm(df):
    styles = pd.DataFrame("", index=df.index, columns=df.columns)
    for i in range(len(df)):
        for j in range(len(df.columns)):
            v = df.iloc[i, j]
            if i == j:
                styles.iloc[i, j] = "background-color: #1b4332; color: #74c69d; font-weight: bold;"
            elif v > 0:
                styles.iloc[i, j] = "background-color: #5c1a1a; color: #ffadad; font-weight: bold;"
            else:
                styles.iloc[i, j] = "color: #666666;"
    return styles

display(cm_df.style.apply(_style_cm, axis=None))

# 3) حفظ صورة عالية الدقة للـ Confusion Matrix عشان البرزنتيشن والتقرير
fig, ax = plt.subplots(figsize=(16, 14))
vals = cm_df.to_numpy()
ax.imshow(vals, cmap="YlGn")
ax.set_xticks(range(len(cm_df.columns)))
ax.set_yticks(range(len(cm_df.index)))
ax.set_xticklabels(cm_df.columns, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(cm_df.index, fontsize=9)
ax.set_xlabel("Predicted Class", fontsize=12, fontweight="bold")
ax.set_ylabel("Actual Class", fontsize=12, fontweight="bold")
ax.set_title("ARCHA — 24-Class Confusion Matrix (Test Set: 960 Images, 93.0% Accuracy)", fontsize=14, fontweight="bold", pad=16)

for i in range(vals.shape[0]):
    for j in range(vals.shape[1]):
        if vals[i, j] > 0:
            ax.text(j, i, str(vals[i, j]), ha="center", va="center",
                    color="white" if vals[i, j] > 20 else "black", fontsize=8, fontweight="bold")

plt.tight_layout()
out_img = Path("/content/drive/MyDrive/pottery_project/confusion_matrix_plot.png")
if out_img.parent.exists():
    plt.savefig(out_img, dpi=220, bbox_inches="tight")
    print("Saved high-res image to Drive:", out_img)
plt.show()