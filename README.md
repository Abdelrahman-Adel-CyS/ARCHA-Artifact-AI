# 🏺 ARCHA — Archaeological Recognition, Classification & Heritage Analysis

**ARCHA** is an end-to-end Deep Learning system and interactive web studio for identifying ancient Egyptian artifacts, monuments, and Roman pottery vessels, retrieving visually similar pieces from a museum archive, and presenting rich archaeological context.

Every neural network in ARCHA — both the **24-class ResNet18 classifier** and the **128-D Siamese similarity network** — is **implemented and trained completely from scratch in PyTorch** with **zero external pretrained weights**.

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Supported 24 Artifact Classes](#supported-24-artifact-classes)
- [Repository Structure](#repository-structure)
- [Detailed Breakdown of Every Component](#detailed-breakdown-of-every-component)
  - [1. Preprocessing Pipeline (`preprocessing/`)](#1-preprocessing-pipeline-preprocessing)
  - [2. Classification Module (`classification/`)](#2-classification-module-classification)
  - [3. Siamese Network & Visual Retrieval (`siamese_network/`)](#3-siamese-network--visual-retrieval-siamese_network)
  - [4. Interactive Web Studio (`app.py` & `.streamlit/`)](#4-interactive-web-studio-apppy--streamlit)
  - [5. Archaeological Knowledge Base (`artifact_info.py`)](#5-archaeological-knowledge-base-artifact_infopy)
  - [6. Pre-Trained Models & Gallery Index (`models/`)](#6-pre-trained-models--gallery-index-models)
  - [7. Dataset Preparation & Management Scripts](#7-dataset-preparation--management-scripts)
  - [8. Evaluation Visualization (`show_confusion_matrix.py`)](#8-evaluation-visualization-show_confusion_matrixpy)
- [Dataset Overview](#dataset-overview)
- [Evaluation Results](#evaluation-results)
- [How to Run](#how-to-run)
  - [Prerequisites](#prerequisites)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Create Virtual Environment & Install Dependencies](#2-create-virtual-environment--install-dependencies)
  - [3. Download the Dataset & Configure Local Paths](#3-download-the-dataset--configure-local-paths)
  - [4. Launch the ARCHA Streamlit Web Studio](#4-launch-the-archa-streamlit-web-studio)
  - [5. Use the Python Inference & Retrieval API](#5-use-the-python-inference--retrieval-api)
  - [6. Train & Evaluate Everything from Scratch](#6-train--evaluate-everything-from-scratch)
  - [7. Running Optional Dataset Utilities](#7-running-optional-dataset-utilities)
- [Troubleshooting](#troubleshooting)
- [Limitations & Future Work](#limitations--future-work)

---

## Key Features

- **From-Scratch Deep Learning (Zero External Weights):** Custom PyTorch `ResNet18` initialized with Kaiming Normal initialization and trained end-to-end on the 24-class balanced archaeological dataset, reaching **92.71% test accuracy** and **0.9271 Macro-F1** across 960 unseen test images.
- **Siamese Visual Similarity Search:** Metric-learning `SiameseNetwork` trained with `ContrastiveLoss` (`margin = 1.2`) producing L2-normalized **128-D embeddings**, indexed across **5,352 reference specimens** for instant nearest-neighbor visual retrieval.
- **Damaged / Partial Fragment Testing:** Built-in sherd simulator in the UI that crops and masks input specimens to evaluate model robustness on incomplete or fragmented artifacts.
- **Interactive Streamlit Studio:** Dark obsidian-bronze and gold Egyptian-themed web interface featuring a 3D animated Tomb Gate landing screen, artifact dossiers, Top-3 probability bars, Top-K visual matches, JSON report export, Graphviz similarity maps, filterable heritage catalog, and interactive 24×24 confusion matrix analytics.
- **Pre-Trained Assets Included:** Ready-to-run model checkpoints (`best_model.pth`, `siamese_best.pth`) and precomputed gallery embeddings (`gallery_embeddings.npz`, `gallery_meta.json`) are already bundled in `models/`.

---

## System Architecture

```mermaid
flowchart LR
    A["Input Artifact Image\n(Upload / Test Sample / Fragment Sim)"] --> B["Preprocessing\nPadToSquare → 224×224 → Normalize"]
    B --> C["ResNet18 Classifier\n(Scratch-Trained, 24 Classes)"]
    B --> D["Siamese Network\n(ResNet18 Backbone + 128-D L2 Head)"]
    C --> E["Top-3 Predictions &\nHistorical Dossier (artifact_info.py)"]
    D --> F["Cosine / Euclidean Matching\nvs. 5,352 Gallery Embeddings"]
    E --> G["ARCHA Streamlit Studio (app.py)\nCards • Similarity Graph • JSON Export • Analytics"]
    F --> G
```

---

## Supported 24 Artifact Classes

ARCHA recognizes **21 Ancient Egyptian monuments, statues, temples, and pyramids** alongside **3 Roman Terra Sigillata pottery forms**:

| # | Class Name | Category | Historical Era |
|---|---|---|---|
| 1 | `Abu Simbel Temple` | Temple | New Kingdom — 19th Dynasty (c. 1264 BCE) |
| 2 | `Akhenaten` | Royal Statue | New Kingdom — 18th Dynasty, Amarna Period |
| 3 | `Amenhotep III` | Royal Statue | New Kingdom — 18th Dynasty (c. 1390–1352 BCE) |
| 4 | `Bent Pyramid` | Pyramid | Old Kingdom — 4th Dynasty (c. 2600 BCE) |
| 5 | `Colossi of Memnon` | Monumental Statues | New Kingdom — 18th Dynasty (c. 1350 BCE) |
| 6 | `Goddess Isis` | Cult Sculpture | New Kingdom to Ptolemaic Period |
| 7 | `Great Sphinx` | Monumental Statue | Old Kingdom — 4th Dynasty (c. 2558–2532 BCE) |
| 8 | `Hatshepsut` | Royal Portrait | New Kingdom — 18th Dynasty (c. 1479–1458 BCE) |
| 9 | `Khafre Pyramid` | Pyramid | Old Kingdom — 4th Dynasty (c. 2570 BCE) |
| 10 | `King Djoser Statue` | Seated Statue | Old Kingdom — 3rd Dynasty (c. 2650 BCE) |
| 11 | `Kom Ombo Temple` | Temple | Ptolemaic & Roman Periods (180 BCE – 217 CE) |
| 12 | `Mask of Tutankhamun` | Funerary Mask | New Kingdom — 18th Dynasty (c. 1323 BCE) |
| 13 | `Menkaure Pyramid` | Pyramid | Old Kingdom — 4th Dynasty (c. 2510 BCE) |
| 14 | `Nefertiti` | Painted Bust | New Kingdom — 18th Dynasty, Amarna Period |
| 15 | `Philae Temple` | Temple Complex | Late Period to Greco-Roman Era |
| 16 | `Pottery Dr18` | Roman Pottery (Dish) | Early to Mid Roman Imperial (c. 40–100 CE) |
| 17 | `Pottery Dr27` | Roman Pottery (Cup) | Early to Mid Roman Imperial (c. 15–160 CE) |
| 18 | `Pottery Dr29` | Roman Pottery (Bowl) | Early Roman Imperial (c. 15–85 CE) |
| 19 | `Pyramid of Djoser` | Step Pyramid | Old Kingdom — 3rd Dynasty (c. 2670 BCE) |
| 20 | `Ramesses II` | Colossal Statue | New Kingdom — 19th Dynasty (c. 1279–1213 BCE) |
| 21 | `Ramesseum` | Mortuary Temple | New Kingdom — 19th Dynasty (c. 1258 BCE) |
| 22 | `Temple of Hatshepsut` | Mortuary Temple | New Kingdom — 18th Dynasty (c. 1470 BCE) |
| 23 | `Thutmose III` | Royal Statue | New Kingdom — 18th Dynasty (c. 1479–1425 BCE) |
| 24 | `Tutankhamun & Ankhesenamun` | Royal Dyad / Relief | New Kingdom — Late 18th Dynasty |

---

## Repository Structure

```text
ARCHA-Artifact-AI/
├── app.py                                # Main Streamlit web application (Tomb Gate + 3-tab AI Studio)
├── artifact_info.py                      # Historical metadata & visual cues database for all 24 classes
├── hero_mask.png                         # Tutankhamun golden mask asset used in the Tomb Gate landing page
├── confusion_matrix_plot.png             # Pre-rendered confusion matrix visualization image
├── requirements.txt                      # Core Python ML/CV dependencies
├── .streamlit/
│   └── config.toml                       # Dark gold/obsidian Streamlit UI theme configuration
│
├── preprocessing/
│   └── preprocessing.py                  # PadToSquare, train/eval transforms, OpenCV loader, denormalize
│
├── classification/
│   ├── __init__.py
│   ├── config.py                         # Hyperparameters, column names, seed, and path imports
│   ├── local_config.example.py           # Template for machine-specific CSV_DIR and IMAGES_ROOT paths
│   ├── dataset.py                        # Label cleaning, CSV split loading, and fault-tolerant SherdDataset
│   ├── model.py                          # Active scratch-built ResNet18 (Kaiming init + Dropout 0.3)
│   ├── resnet.py                         # Minimal/legacy standalone ResNet18 reference implementation
│   ├── train.py                          # From-scratch classifier training loop (AMP, AdamW, Cosine LR)
│   ├── evaluate.py                       # Held-out test set evaluation & confusion_matrix.csv generator
│   └── predict.py                        # Inference API: predict(), predict_topk(), get_embedding()
│
├── siamese_network/
│   ├── __init__.py
│   ├── siamese_network.py                # SiameseNetwork (ResNet18 backbone + 128-D L2 embedding head)
│   ├── train_siamese.py                  # Pair dataset, ContrastiveLoss(margin=1.2), and training pipeline
│   └── retrieval.py                      # Gallery embedding index builder & top-K cosine similarity search
│
├── models/                               # Bundled pre-trained weights, embeddings, and evaluation outputs
│   ├── best_model.pth                    # Trained 24-class ResNet18 classifier weights (~44.8 MB)
│   ├── siamese_best.pth                  # Trained Siamese network checkpoint (~45.4 MB)
│   ├── classes.json                      # Ordered list of the 24 class labels
│   ├── gallery_embeddings.npz            # Precomputed (5352, 128) float32 L2-normalized archive vectors
│   ├── gallery_meta.json                 # Metadata for 5,352 indexed reference specimens
│   └── confusion_matrix.csv              # 24×24 held-out test confusion matrix (960 images)
│
├── dataset_management/
│   └── dataset_manager.py                # Excel-to-image audit & GroupShuffleSplit pipeline (Daxinzhuang-18K)
│
├── make_csv.py                           # Generates vessel-grouped train/val/test CSVs for Roman pottery
├── build_combined_dataset.py             # Merges 21 Egyptian classes + top 3 pottery classes into balanced splits
├── make_lite_zip.py                      # Resizes (≤384px) & JPEG-compresses dataset into combined_dataset_lite.zip
├── show_confusion_matrix.py              # Colab/Jupyter helper to style and plot the confusion matrix
├── .gitattributes                        # LF text normalization rules
└── .gitignore                            # Git ignore rules (excludes local_config.py, processed outputs, caches)
```

---

## Detailed Breakdown of Every Component

### 1. Preprocessing Pipeline (`preprocessing/`)

- **`preprocessing/preprocessing.py`**
  - Defines standard constants: `IMG_SIZE = 224`, channel `MEAN = [0.485, 0.456, 0.406]`, `STD = [0.229, 0.224, 0.225]`, and `cv2.setNumThreads(0)` to prevent OpenCV thread contention inside PyTorch `DataLoader` workers.
  - **`PadToSquare`:** Pads non-square artifact photos onto a white `(255, 255, 255)` square canvas so resizing never distorts vessel or statue geometry.
  - **`train_transform`:** Applies `PadToSquare` → `Resize(224×224)` → `RandomHorizontalFlip(p=0.5)` → `RandomRotation(25°, fill=255)` → `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)` → `RandomResizedCrop(224, scale=(0.6, 1.0))` → `ToTensor` → `Normalize` → `RandomErasing(p=0.3, scale=(0.02, 0.2), value="random")` (the random erasing and cropping help simulate partial or damaged archaeological fragments).
  - **`eval_transform`:** Deterministic pipeline (`PadToSquare` → `Resize(224×224)` → `ToTensor` → `Normalize`).
  - **`load_image(path)` & `denormalize(t)`:** Reads images via OpenCV (`BGR → RGB` → `PIL.Image`) and provides tensor denormalization for visualization.

---

### 2. Classification Module (`classification/`)

- **`classification/config.py` & `classification/local_config.example.py`**
  - Centralizes configuration (`LABEL_COL = "label"`, `PATH_COL = "image_path"`, `BATCH_SIZE = 32`, `SEED = 42`, `LABEL_SMOOTHING = 0.1`, `MODELS_DIR = Path("models")`, OS-aware `NUM_WORKERS`: `0` on Windows, `2` on Linux/macOS).
  - Imports local machine paths (`CSV_DIR`, `IMAGES_ROOT`) from `classification/local_config.py` (which is gitignored and must be created from `local_config.example.py`).

- **`classification/dataset.py`**
  - **`clean_label(x)`:** Strips whitespace, `?`, and underscores, and filters out ambiguous labels containing `_or_` or `/`.
  - **`load_split(name)`:** Loads `train.csv`, `validation.csv`, or `test.csv`, cleans labels, and resolves full image paths against `IMAGES_ROOT`.
  - **`build_classes(train_df, min_images)`:** Extracts sorted classes meeting the minimum sample count (`MIN_IMAGES = 10`).
  - **`SherdDataset`:** PyTorch `Dataset` wrapper that safely skips corrupt/unreadable images by falling back to the next index.

- **`classification/model.py` (Active Model) & `classification/resnet.py` (Legacy Reference)**
  - `classification/model.py` implements **`ResNet18`** manually from scratch:
    - Stem: `7×7 Conv (stride 2) → BatchNorm → ReLU → 3×3 MaxPool (stride 2)`
    - 4 residual stages of 2 `BasicBlock`s each (`64 → 128 → 256 → 512` channels, with `1×1` projection downsampling on stride/channel changes)
    - Head: `AdaptiveAvgPool2d(1) → Dropout(0.3) → Linear(512, num_classes)`
    - Initialization (`_init_weights`): Kaiming Normal (`fan_out`, ReLU) for convolutions, `1/0` for BatchNorm, and `Normal(0, 0.01)` for the linear head.
  - `classification/resnet.py` contains an earlier minimal `ResNet18` (without dropout or custom `_init_weights`) preserved for reference; all active training, evaluation, and inference scripts import `build_model` from `classification/model.py`.

- **`classification/train.py`**
  - Trains `ResNet18` from scratch for up to **45 epochs** (`patience = 9` early stopping monitored on validation **Macro-F1**).
  - Uses inverse-frequency **class-weighted `CrossEntropyLoss`** with `label_smoothing = 0.1`, **`AdamW`** (`lr = 1e-3`, `weight_decay = 1e-4`), **`CosineAnnealingLR`**, and **Automatic Mixed Precision (AMP)** (`torch.autocast` + `GradScaler`) on CUDA GPUs.
  - Saves class names to `models/classes.json` and best weights to `models/best_model.pth`.

- **`classification/evaluate.py`**
  - Evaluates `models/best_model.pth` on the unseen `test.csv` split, prints a full per-class `scikit-learn` `classification_report` (precision, recall, F1-score, support), and exports the 24×24 matrix to `models/confusion_matrix.csv`.

- **`classification/predict.py`**
  - Provides lazy-loaded CPU inference functions:
    - `predict(image_path)` → `(class_name, confidence)`
    - `predict_topk(image_path, k=3)` → `[(class_name, probability), ...]`
    - `get_embedding(image_path)` → 512-D NumPy feature vector extracted right before the `fc` layer.

---

### 3. Siamese Network & Visual Retrieval (`siamese_network/`)

- **`siamese_network/siamese_network.py`**
  - Defines **`SiameseNetwork`**:
    - **Backbone:** Scratch-built `ResNet18` with `fc` replaced by `nn.Identity()`. During training, it can optionally warm-start from ARCHA's *own* scratch-trained `models/best_model.pth` (loading all non-`fc` weights; still zero external pretrained weights).
    - **Embedding Head:** `Linear(512 → 256) → LayerNorm(256) → ReLU → Dropout(0.2) → Linear(256 → 128)`.
    - **Normalization:** L2-normalizes every 128-D output embedding onto the unit hypersphere (`F.normalize(embeddings, p=2, dim=1)`).
    - **Checkpoint Utilities:** `save_checkpoint()` and `load_checkpoint()` persist architecture metadata (`"ResNet18_Siamese"`), `embedding_dim`, and `model_state_dict`.

- **`siamese_network/train_siamese.py`**
  - **`ContrastiveLoss(margin=1.2)`:** Minimizes Euclidean distance squared for positive (same-class) pairs and penalizes negative (different-class) pairs closer than `margin = 1.2`.
  - **`SiamesePairDataset`:** Constructs balanced 50% positive / 50% negative image pairs dynamically per training epoch and deterministically (`fixed_pairs=True`, `seed=42`) for validation.
  - **Optimization:** Differential learning rates via `AdamW` (`embedding_head`: `1e-3`, `backbone`: `1e-4`, `weight_decay = 5e-4`), `CosineAnnealingLR` over **18 epochs**, AMP on CUDA, and early stopping (`patience = 5`) tracking validation loss alongside positive/negative cosine similarity diagnostics. Saves `models/siamese_best.pth`.

- **`siamese_network/retrieval.py`**
  - **`build_gallery()`:** Runs all images across `train`, `validation`, and `test` through `siamese_best.pth`, groups views by `(label, pot_id)`, averages and L2-normalizes the embeddings per unique specimen, picks a representative middle view, and saves:
    - `models/gallery_embeddings.npz` — `(5352, 128)` `float32` array
    - `models/gallery_meta.json` — 5,352 specimen metadata entries (`label`, `pot_id`, `image_path`, `num_views`)
  - **`find_similar(image_path, top_k=5, filter_label=None)`:** Computes the query's 128-D L2-normalized embedding and performs fast vectorized cosine similarity (`gallery_embs @ query_emb`) with optional class filtering, returning ranked matches with `cosine_similarity` and `similarity_pct`.

---

### 4. Interactive Web Studio (`app.py` & `.streamlit/`)

- **`.streamlit/config.toml`:** Configures the dark archaeological color palette (`primaryColor = "#D4AF37"`, `backgroundColor = "#0B0A09"`, `secondaryBackgroundColor = "#161412"`, `textColor = "#F3ECE1"`).
- **`app.py`:** Complete Streamlit application styled with custom obsidian-bronze/gold CSS (`Cinzel`, `Plus Jakarta Sans`, `JetBrains Mono`):
  1. **Secret Tomb Stone Gate (Landing Screen):** Displays a 3D rotating golden mask (`hero_mask.png`) inside a carved tomb niche; clicking the mask sets `?enter=1` to open the main studio.
  2. **Sidebar Specimen Controls & Engine Telemetry:**
     - Upload any artifact photo (`png`, `jpg`, `jpeg`, `webp`, `bmp`).
     - Select 1 representative held-out test sample per class or click **🎲 Try a Random Artifact** (displays a live **Ground-Truth Verification Banner** comparing the AI's prediction against the true label).
     - Toggle **Test as Damaged / Partial Piece** (`_simulate_broken_sherd()` crops to 66% and masks the upper-right corner to simulate a broken sherd).
     - Toggle **Show Only Same Artifact Type** (`filter_by_pred`), adjust **Minimum Visual Match (%)** (`30%–95%`), and choose **Top Matching Artifacts** (`1–5`).
     - Live **Engine Telemetry** panel showing dataset connection status, class count, test accuracy, and gallery archive size.
  3. **Three Interactive Tabs:**
     - **Tab 1 — Classification & Similar Matches:** Displays query preview, full historical **Artifact Dossier**, Top-3 probability bars, Top-K visually similar archive cards (with distance-calibrated match percentages derived from Euclidean distance relative to the `1.2` contrastive margin: `max(0, 1 - d / 1.2) * 100`), and one-click **Export JSON** report download.
     - **Tab 2 — Visual Similarity Map:** Renders an interactive Graphviz directed graph (`st.graphviz_chart`) connecting the query specimen to its closest archive matches with weighted similarity edges.
     - **Tab 3 — Heritage Archive & Analytics:** Includes an era-filterable 24-artifact reference catalog, overall accuracy/F1 KPIs, per-class accuracy cards (across 40 test images per class), Top-6 most common AI mix-ups, and an expandable sticky-header **24×24 Confusion Matrix**.

---

### 5. Archaeological Knowledge Base (`artifact_info.py`)

- Contains `ARTIFACT_DB`, a curated dictionary for all 24 classes providing:
  - Full scholarly title (`name_en`)
  - Historical era & dynasty (`era`)
  - Archaeological provenance/origin (`origin`)
  - Material/medium (`material`)
  - Ancient cultural or practical function (`usage`)
  - Concise historical description (`description`)
  - Diagnostic visual cues (`features`)
- Exposes `get_artifact_info(code)` with a safe fallback entry for unknown labels.

---

### 6. Pre-Trained Models & Gallery Index (`models/`)

All trained inference artifacts are already included in the repository:

| File | Size | Description |
|---|---|---|
| `models/best_model.pth` | ~44.8 MB | Trained 24-class scratch `ResNet18` classifier weights |
| `models/siamese_best.pth` | ~45.4 MB | Trained `ResNet18_Siamese` checkpoint (`embedding_dim = 128`) |
| `models/classes.json` | 508 B | Alphabetical list of the 24 class labels |
| `models/gallery_embeddings.npz` | ~2.5 MB | Compressed `(5352, 128)` `float32` L2-normalized gallery matrix |
| `models/gallery_meta.json` | ~900 KB | Metadata for all 5,352 indexed archive specimens |
| `models/confusion_matrix.csv` | 1.2 KB | 24×24 confusion matrix evaluated on 960 unseen test images |

---

### 7. Dataset Preparation & Management Scripts

- **`make_csv.py`:** Scans a folder-structured Roman pottery dataset (`Images/<class>/<pot_id>/*.jpg`) and performs vessel-level splits (`~70% train / 15% val / 15% test` grouped by `pot_id`) so images of the same vessel never leak across splits.
- **`build_combined_dataset.py`:** Combines 21 Egyptian artifact folders (normalizing messy folder names via `CLASS_RENAME_MAP`) with the top 3 largest Roman pottery classes (`Dr18`, `Dr27`, `Dr29`, prefixed as `Pottery Dr18/27/29`), caps every class to **250 train / 60 val / 40 test** images for perfect class balance, generates shuffled CSVs, and packs `combined_dataset.zip`.
- **`make_lite_zip.py`:** Reads `combined_dataset`, resizes images to max side `384px` (`LANCZOS`), re-encodes as optimized JPEG (`quality = 85`), updates CSV paths to `.jpg`, and creates `combined_dataset_lite.zip` (~152.6 MB) for fast sharing and Google Colab training.
- **`dataset_management/dataset_manager.py`:** Standalone data-engineering and quality-assurance pipeline designed for the **Daxinzhuang-18K Archaeological Sherd Dataset** (Excel sheets `"Shandong"` and `"Specimens"`):
  - Indexes image files recursively across supported formats (`.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp`).
  - Parses compound Exterior/Interior photo references (`;`, `,` expansion) and flags missing or ambiguous image matches.
  - Cleans `Sherd_Part` and `Inferred_Vessel_Type` labels, excludes ambiguous matches, and splits `70% / 15% / 15%` via `GroupShuffleSplit` grouped by `Sherd_ID`.
  - Runs automated **data-leakage verification** (`check_data_leakage`) and **OpenCV image integrity checks** (`check_image_integrity`).
  - Exports `metadata_clean.csv`, `image_dataset.csv`, `train.csv`, `validation.csv`, `test.csv`, `missing_images.csv`, `ambiguous_images.csv`, `unreadable_images.csv`, and `label_distribution.csv` under `dataset_management/processed/<sheet_name>/`.

---

### 8. Evaluation Visualization (`show_confusion_matrix.py`)

- A Google Colab / Jupyter Notebook helper script that loads `models/confusion_matrix.csv` and `models/classes.json` (locally or from a Google Drive archive), displays a color-coded Pandas DataFrame (green diagonal, red off-diagonal errors), and renders a `220 DPI` matplotlib heatmap (`confusion_matrix_plot.png`) for presentations and reports.

---

## Dataset Overview

Due to GitHub's 100 MB file size limit, the balanced, preprocessed dataset (`combined_dataset_lite.zip`, ~152.6 MB) is hosted on Google Drive:

- **Download Link:** [combined_dataset_lite.zip (Google Drive)](https://drive.google.com/file/d/1SLP2ZSJldyFYKX7aLcEDXoWCsTr4fYP9/view?usp=drivesdk)
- **Classes:** 24 balanced classes (21 Egyptian artifacts + 3 Roman Terra Sigillata pottery forms: `Pottery Dr18`, `Pottery Dr27`, `Pottery Dr29`)
- **Total Images:** **8,400** (`384×384` max side, JPEG quality 85)
- **Splits (Strictly Balanced per Class):**
  - **Train:** `6,000` images (`250` per class)
  - **Validation:** `1,440` images (`60` per class)
  - **Test:** `960` images (`40` per class)
- **Archive Structure Inside ZIP:**
  ```text
  combined_dataset_lite/
  ├── csv/
  │   ├── train.csv
  │   ├── validation.csv
  │   └── test.csv
  └── images/
      ├── train/<Class_Slug>/*.jpg
      ├── val/<Class_Slug>/*.jpg
      └── test/<Class_Slug>/*.jpg
  ```

---

## Evaluation Results

Evaluated on the held-out **960-image test set** (`40` unseen images per class across all 24 classes, verified from `models/confusion_matrix.csv`):

| Metric | Score |
|---|---|
| **Overall Test Accuracy** | **92.71%** (`890 / 960` correct) |
| **Macro-Averaged F1-Score** | **92.71%** (`0.9271`) |
| **Indexed Siamese Gallery** | **5,352** unique specimens (`128-D` L2 embeddings) |
| **Training Regime** | **100% From Scratch** (Kaiming Init, zero ImageNet weights) |

<details>
<summary><strong>Click to expand per-class test performance (all 24 classes)</strong></summary>

| Artifact Class | Correct / 40 | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Mask of Tutankhamun | 40 / 40 | 100.0% | 100.0% | **100.0%** |
| Ramesseum | 40 / 40 | 97.6% | 100.0% | **98.8%** |
| Abu Simbel Temple | 39 / 40 | 97.5% | 97.5% | **97.5%** |
| King Djoser Statue | 39 / 40 | 97.5% | 97.5% | **97.5%** |
| Tutankhamun & Ankhesenamun | 39 / 40 | 97.5% | 97.5% | **97.5%** |
| Menkaure Pyramid | 39 / 40 | 95.1% | 97.5% | **96.3%** |
| Pyramid of Djoser | 39 / 40 | 95.1% | 97.5% | **96.3%** |
| Ramesses II | 39 / 40 | 95.1% | 97.5% | **96.3%** |
| Kom Ombo Temple | 37 / 40 | 100.0% | 92.5% | **96.1%** |
| Pottery Dr27 | 39 / 40 | 92.9% | 97.5% | **95.1%** |
| Hatshepsut | 38 / 40 | 95.0% | 95.0% | **95.0%** |
| Temple of Hatshepsut | 39 / 40 | 90.7% | 97.5% | **94.0%** |
| Pottery Dr18 | 38 / 40 | 92.7% | 95.0% | **93.8%** |
| Philae Temple | 37 / 40 | 94.9% | 92.5% | **93.7%** |
| Bent Pyramid | 36 / 40 | 97.3% | 90.0% | **93.5%** |
| Great Sphinx | 36 / 40 | 94.7% | 90.0% | **92.3%** |
| Pottery Dr29 | 36 / 40 | 94.7% | 90.0% | **92.3%** |
| Goddess Isis | 38 / 40 | 88.4% | 95.0% | **91.6%** |
| Nefertiti | 35 / 40 | 94.6% | 87.5% | **90.9%** |
| Khafre Pyramid | 35 / 40 | 92.1% | 87.5% | **89.7%** |
| Thutmose III | 35 / 40 | 77.8% | 87.5% | **82.4%** |
| Colossi of Memnon | 32 / 40 | 84.2% | 80.0% | **82.1%** |
| Amenhotep III | 34 / 40 | 79.1% | 85.0% | **81.9%** |
| Akhenaten | 31 / 40 | 83.8% | 77.5% | **80.5%** |

*Most common mix-ups occur between closely related royal statuary (e.g., `Colossi of Memnon` ↔ `Amenhotep III`, which depict the same pharaoh, and `Akhenaten` → `Thutmose III`).*

</details>

---

## How to Run

### Prerequisites

- **Python 3.9+** (3.10 or 3.11 recommended)
- **Git**
- *(Optional)* NVIDIA GPU with CUDA-enabled PyTorch if you plan to re-train models from scratch (CPU is sufficient for running the Streamlit web app and inference).

---

### 1. Clone the Repository

```bash
git clone https://github.com/Abdelrahman-Adel-CyS/ARCHA-Artifact-AI.git
cd ARCHA-Artifact-AI
```

---

### 2. Create Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install streamlit
```

**Windows (Command Prompt / CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
pip install streamlit
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install streamlit
```

> **Note on additional packages:**
> - `streamlit` is required to run `app.py` (it is not currently listed in `requirements.txt`, so install it explicitly as shown above).
> - If you plan to run `show_confusion_matrix.py`, also install `pip install matplotlib`.
> - If you plan to run `dataset_management/dataset_manager.py` on Excel metadata, also install `pip install openpyxl`.
> - For GPU training, install the CUDA-compatible build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

---

### 3. Download the Dataset & Configure Local Paths

> **Important:** `classification/local_config.py` is gitignored and **required** before running `app.py` or any classification/retrieval script.

1. **Download & extract the dataset** (recommended for viewing reference match thumbnails, built-in test samples, and training):
   - Download [combined_dataset_lite.zip](https://drive.google.com/file/d/1SLP2ZSJldyFYKX7aLcEDXoWCsTr4fYP9/view?usp=drivesdk) (~152.6 MB).
   - Extract it anywhere on your machine (for example, `D:\combined_dataset_lite` or `./data/combined_dataset_lite`).

2. **Create `classification/local_config.py`** from the example template:

   **Windows:**
   ```powershell
   copy classification\local_config.example.py classification\local_config.py
   ```
   **macOS / Linux:**
   ```bash
   cp classification/local_config.example.py classification/local_config.py
   ```

3. **Edit `classification/local_config.py`** to point to your extracted `csv/` and `images/` folders:

   ```python
   from pathlib import Path

   CSV_DIR = Path(r"YOUR_PATH\combined_dataset_lite\csv")
   IMAGES_ROOT = Path(r"YOUR_PATH\combined_dataset_lite\images")
   ```

   *(Quick-start tip: If you only want to test `app.py` immediately by uploading your own photos without downloading the dataset yet, you still need to create `classification/local_config.py` with valid `Path` objects — e.g., `Path("data/csv")` and `Path("data/images")`. Classification, similarity scoring, and analytics will work using the bundled `models/` files, while reference match thumbnails will display a placeholder until the dataset is extracted.)*

---

### 4. Launch the ARCHA Streamlit Web Studio

Because the trained models and gallery embeddings are already included in `models/`, you can launch the web app immediately:

```bash
streamlit run app.py
```

Open the local URL shown in your terminal (typically `http://localhost:8501`):
1. Click the rotating **Pharaonic Golden Mask** on the Tomb Gate to enter ARCHA Studio.
2. Open the **left sidebar** to upload an artifact image, choose a held-out sample from the dropdown, or click **🎲 Try a Random Artifact**.
3. Experiment with **Test as Damaged / Partial Piece**, similarity threshold sliders, the **Visual Similarity Map**, and **Heritage Archive & Analytics**.

---

### 5. Use the Python Inference & Retrieval API

You can call the trained classifier and Siamese retrieval engine directly from any Python script (run from the repository root):

```python
from classification.predict import predict, predict_topk, get_embedding
from siamese_network.retrieval import find_similar

image_path = "path/to/artifact.jpg"

# 1. Single top prediction -> (class_name, confidence)
label, confidence = predict(image_path)
print(f"Predicted: {label} ({confidence * 100:.1f}%)")

# 2. Top-3 predictions -> [(class_name, prob), ...]
for cls_name, prob in predict_topk(image_path, k=3):
    print(f"  {cls_name}: {prob * 100:.1f}%")

# 3. Extract 512-D classifier feature vector
embedding_512 = get_embedding(image_path)

# 4. Find Top-5 visually similar archive pieces (Siamese 128-D cosine search)
matches = find_similar(image_path, top_k=5, filter_label=None)
for m in matches:
    print(m["label"], m["pot_id"], f"{m['similarity_pct']:.1f}%")
```

---

### 6. Train & Evaluate Everything from Scratch

Once `combined_dataset_lite.zip` is extracted and `classification/local_config.py` is configured, run the full training pipeline in order from the repository root:

```bash
# Step 1: Train the 24-class ResNet18 classifier from scratch (up to 45 epochs)
# Outputs: models/best_model.pth, models/classes.json
python -m classification.train

# Step 2: Evaluate the trained classifier on the unseen 960-image test split
# Outputs: Classification report in terminal + models/confusion_matrix.csv
python -m classification.evaluate

# Step 3: Train the Siamese Network with Contrastive Loss (up to 18 epochs)
# Warm-starts backbone from models/best_model.pth if present
# Outputs: models/siamese_best.pth
python -m siamese_network.train_siamese

# Step 4: Build the 128-D gallery embeddings index across all archive specimens
# Outputs: models/gallery_embeddings.npz, models/gallery_meta.json
python -m siamese_network.retrieval
```

---

### 7. Running Optional Dataset Utilities

These scripts are standalone tools used during dataset curation. Update the hardcoded source/destination paths at the top of each script before running:

```bash
# Build vessel-grouped train/validation/test CSVs for raw Roman pottery folders
python make_csv.py

# Combine 21 Egyptian artifact classes + top 3 pottery classes into balanced splits
python build_combined_dataset.py

# Compress combined_dataset into lightweight 384px JPEG archive (combined_dataset_lite.zip)
python make_lite_zip.py

# Audit and split Daxinzhuang-18K Excel metadata + sherd photos (requires openpyxl)
python dataset_management/dataset_manager.py
```

---

## Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| `ImportError: Create classification/local_config.py from local_config.example.py` | `classification/local_config.py` has not been created yet | Copy `classification/local_config.example.py` to `classification/local_config.py` and set `CSV_DIR` and `IMAGES_ROOT`. |
| `ModuleNotFoundError: No module named 'streamlit'` | `streamlit` is not listed in `requirements.txt` | Run `pip install streamlit`. |
| Match cards show `"Connect D: Drive to preview artifact"` & telemetry shows `Offline` | `IMAGES_ROOT` in `classification/local_config.py` does not point to an existing extracted `images/` folder | Download and extract `combined_dataset_lite.zip` and update `IMAGES_ROOT` in `classification/local_config.py`. |
| Slow training on CPU | PyTorch CPU-only build or no CUDA GPU | Use a CUDA-enabled PyTorch installation on an NVIDIA GPU or run training on Google Colab with GPU runtime enabled. |

---

## Limitations & Future Work

- **Fragment Domain Gap:** Most training images depict whole monuments, statues, or complete pottery vessels. While `RandomResizedCrop`, `RandomErasing`, and the UI's broken-sherd simulator improve resilience to occlusion, real excavation sherds with severe erosion or tiny surface areas may show lower accuracy.
- **Visually Similar Statuary:** The primary confusion pairs occur between statues sharing iconography or depicting the same historical figure (e.g., `Amenhotep III` and `Colossi of Memnon`). Expanding multi-angle training samples and adding fine-grained attention blocks can reduce these mix-ups.
- **Scalable Retrieval:** For much larger museum archives (100k+ specimens), the NumPy dot-product search in `siamese_network/retrieval.py` can be upgraded to FAISS or HNSW indexing.
