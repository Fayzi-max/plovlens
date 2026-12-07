# PlovLens: Uzbek Food Recognition with AI

Popular food-recognition datasets and apps cover global cuisine and handle Uzbek dishes poorly.
PlovLens recognises Uzbek dishes from a photo. We trained a CNN **from scratch** on a dataset of
photos **our team took and labelled**.

AI course team project, IUT, Fall 2026.

## Quick start (run the demo)

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

A browser tab opens. Upload a photo of a dish and you get its name, the confidence and the top 3
guesses. The app loads the saved model `models/best.pt` and does no training.

## Full pipeline

```bash
# 1. put photos in data/raw/<dish>/   (see data/README.md for the naming rule)
python src/clean.py                    # remove corrupted, tiny, blurry and duplicate photos, then resize
python src/split.py --version v1       # train/val/test split BY PLATE (fixes the test set)

# 2. experiments (each run adds a row to results/experiments.csv)
python src/baseline.py --data-version v1
python src/train.py --model simple --no-aug --data-version v1 --note "Model A, no augmentation"
python src/train.py --model simple          --data-version v1 --note "Model A + augmentation"
python src/train.py --model deep   --no-aug --data-version v1 --note "Model B, no augmentation"
python src/train.py --model deep            --data-version v1 --note "Model B + augmentation"

# 3. after collecting more photos
python src/clean.py
python src/split.py --version v2       # test set stays the same, new plates go to train/val
python src/train.py --model deep --data-version v2 --note "Model B + more collected data"

# 4. comparison table for the slides, then choose the final model
python src/results_table.py
copy models\<chosen>.pt models\best.pt
```

Outputs in `results/`:
- `cleaning_report.csv` and `cleaning_examples.png`: what cleaning removed, with before/after examples
- `experiments.csv`: every experiment, all scored on the same test set
- `cm_<run>.png`: confusion matrix for each run
- `curve_<run>.png`: training curves for each run

## Project structure

```
data/raw/<dish>/        original photos (labels = folder names)
data/processed/<dish>/  cleaned, resized 160x160 copies
data/splits.csv         image -> plate, split (train/val/test), data version
src/config.py           classes, image size, thresholds, paths
src/clean.py            cleaning: corrupted / too small / blurry / near-duplicate (own dHash) + resize
src/split.py            split by plate, fixed test set across data versions
src/dataset.py          PyTorch dataset, normalization (own mean/std), augmentation
src/models.py           Model A (SimpleCNN) and Model B (DeeperCNN), written from scratch
src/metrics.py          accuracy, macro F1, confusion matrix (own NumPy code) + experiment log
src/baseline.py         majority-class baseline
src/train.py            training loop, early stopping, test evaluation
src/results_table.py    comparison table as Markdown
app/app.py              Streamlit web app (loads the saved model)
```

## Method

- **Data (current v1):** 6 dishes (plov, samsa, lagman, manti, shashlik, non) and 226 openly licensed
  (Creative Commons / public domain) images from Openverse and Wikimedia Commons, collected with
  `tools/fetch_web_images.py`. A text filter (`tools/filter_candidates.py`) and a manual check of
  every image on contact sheets (`tools/contact_sheet.py`) removed wrong results such as ploughs,
  bands named "Samsa", praying mantises and Turkish-style manti. About 75% of the downloads were
  removed; see `data/removed_by_review.csv`. Author, licence and source page of every image are in
  `data/web_sources.csv`. Photos taken by the team are added as data v2.
- **Plates:** for team photos, File names record the plate,
  so all photos of one plate land in the same split. Without this, near-identical photos of
  one plate could appear in both train and test and inflate accuracy.
- **Cleaning:** corrupted files, images under 100 px, blurry images (low variance of the
  Laplacian) and near-duplicates (difference hash, Hamming distance ≤ 5) are removed.
  Every decision is logged.
- **Preparation:** resize to 160×160 (centre crop) and normalize with the training set's
  mean and std. Augmentation (random crop, flip, ±15° rotation, colour jitter) is applied
  to training images only.
- **Models:** Model A is 3 conv layers and global average pooling. Model B is 4 double-conv
  blocks with batch norm and dropout. Both start from random weights (no pretrained model).
- **Training:** Adam, cosine learning-rate schedule, cross-entropy. The epoch with the best
  validation macro F1 is kept, with early stopping.
- **Evaluation:** accuracy, macro F1 and the confusion matrix on one fixed test set made of
  our own photos only.

## Results

_Paste the output of `python src/results_table.py` here._

## Built by us vs. reused

| Built by the team | Reused (disclosed) |
|---|---|
| Dataset (photos + labels) | PyTorch / torchvision (layers, optimizer, image transforms) |
| Cleaning pipeline (blur check, dHash duplicate detection, resizing) | Pillow, NumPy, Matplotlib |
| Plate-level split with a fixed test set | Streamlit (web UI framework) |
| CNN architectures and training loop | 226 CC-licensed web images (Openverse, Wikimedia Commons): see `data/web_sources.csv` |
| Metrics (accuracy, F1, confusion matrix) | _List AI assistants or other tools used_ |
| Web app | |

## Team

| Member | ID | Role |
|---|---|---|
| Member 1 | U2310134 | Coordination, GitHub repo, timeline, data collection |
| Member 2 | U2310133 | Data collection and labelling |
| Member 3 | U2310156 | Cleaning/preprocessing pipeline and augmentation |
| Member 4 | U2310128 | Model A (simple CNN) and baseline |
| Member 5 | U2310160 | Model B (deeper CNN), hyperparameter experiments |
| Member 6 | U2310141 | Web UI, README, report |
