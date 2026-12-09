# PlovLens: Uzbek Food Recognition with AI

Popular food-recognition datasets and apps cover global cuisine and handle Uzbek dishes poorly.
PlovLens recognises 10 Uzbek dishes from a photo. We trained a CNN **from scratch** (no pretrained
weights) on a dataset we assembled, checked and cleaned ourselves: hand-reviewed openly licensed web
images plus a sample of the published Central Asian Food Dataset (CAFD).

AI course team project, IUT, Fall 2026.

## Quick start (run the demo)

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

A browser tab opens. Upload a photo of a dish and you get its name, the confidence and the top 3
guesses. The app loads the saved model `models/best.pt` and does no training.

Demo photos with their expected results are in `demo/`, and the step-by-step demo script is in
[DEMO.md](DEMO.md).

## Full pipeline

```bash
# 1. get images into data/raw/<dish>/   (see data/README.md for the naming rule)
python tools/fetch_cafd.py --part 1     # CAFD sample, first half (data v1)
python src/clean.py                    # remove corrupted, tiny, blurry and duplicate photos, then resize
python src/split.py --version v1 --web-test   # split BY PLATE (fixes the test set)

# 2. experiments (each run adds a row to results/experiments.csv)
python src/baseline.py --data-version v1
python src/train.py --model simple --no-aug --data-version v1 --note "Model A, no augmentation"
python src/train.py --model simple          --data-version v1 --note "Model A + augmentation"
python src/train.py --model deep   --no-aug --data-version v1 --note "Model B, no augmentation"
python src/train.py --model deep            --data-version v1 --note "Model B + augmentation"

# 3. more data
python tools/fetch_cafd.py --part 2     # second half (data v2)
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

- **Dishes:** plov, samsa, lagman, manti, shashlik, non, norin, shurpa, chuchvara, achichuk.
- **Data sources:**
  1. 290 openly licensed (Creative Commons / public domain) web images from Openverse and
     Wikimedia Commons, collected with `tools/fetch_web_images.py`. A text filter
     (`tools/filter_candidates.py`) and a manual check of every image on contact sheets
     (`tools/contact_sheet.py`) removed wrong results such as ploughs, a band named "Samsas Traum",
     praying mantises and Turkish-style manti. About 75% of the downloads were removed
     (`data/removed_by_review.csv`). Author, licence and source page: `data/web_sources.csv`.
  2. 250 images per dish sampled from the **Central Asian Food Dataset** (Karabay et al., 2023,
     CC BY-NC 4.0) with `tools/fetch_cafd.py`. CAFD sub-classes are merged into our dishes
     (e.g. three lagman types -> lagman; tushpara -> chuchvara; naryn -> norin; shorpa -> shurpa;
     taba-nan + kattama-nan -> non). CAFD's own split is ignored; we split with our own code.
     The file list is in `data/cafd_sources.csv`.
- **Data versions:** v1 = web images + the first 125 CAFD images per dish (this run fixed the test
  set). v2 adds the other 125 CAFD images per dish to train/val only, so "more data" is measured on
  the same test set.
- **Plates:** file names record the "plate" (for web images: the photographer),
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
- **Evaluation:** accuracy, macro F1 and the confusion matrix on one fixed test set
  (15% of v1, never used for training or model selection).

## Results

All experiments are scored on the same fixed test set (224 images, 10 dishes, never used for
training or model selection). Chance level is 10%.

| # | Approach | What changed | Data | Aug | Test accuracy | Test macro F1 | Selected |
|---|---|---|---|---|---|---|---|
| 1 | Baseline (most frequent class) | always predicts 'plov' | v1 (n=1063) | - | 0.143 | 0.025 |  |
| 2 | Model A: simple CNN (own) | Model A, no augmentation | v1 (n=1063) | no | 0.433 | 0.432 |  |
| 3 | Model A: simple CNN (own) | Model A + augmentation | v1 (n=1063) | yes | 0.473 | 0.479 |  |
| 4 | Model B: deeper CNN (own) | Model B, no augmentation | v1 (n=1063) | no | 0.705 | 0.706 |  |
| 5 | Model B: deeper CNN (own) | Model B + augmentation | v1 (n=1063) | yes | 0.643 | 0.654 |  |
| 6 | Model B: deeper CNN (own) | Model B, no aug, more data (v2) | v2 (n=2084) | no | 0.754 | 0.757 |  |
| 7 | Model B: deeper CNN (own) | Model B + aug, more data (v2), 40 epochs | v2 (n=2084) | yes | 0.768 | 0.768 | ✔ |
| 8 | Model B: deeper CNN (own) | Model B + aug, v2, retrained after data audit (repeat of #7) | v2 (n=2078) | yes | 0.746 | 0.748 |  |

The final model (`models/best.pt`) is experiment #7. We chose it by **validation** macro F1
(0.86, the highest of all runs), not by test score.

**Data audit (2026-12-08).** While preparing the slides we found 9 non-food web images (band
photos, network hardware, a shop front) in the dataset: a later download batch had reused file
names and overwritten photos that had already been reviewed. We removed them (logged in
`data/removed_by_review.csv`), re-ran cleaning and the split (3 of them were in the test set:
227 -> 224 images) and re-scored every saved model on the cleaned test set with
`tools/rescore_test.py` (old scores: `results/experiments_before_audit.csv`). Run #8 retrains
the final recipe on the cleaned training set: it scored 0.84 validation F1 and 74.6% test
accuracy, so by our selection rule #7 stays the final model. The 2-point gap between #7 and #8
also shows how much a single training run varies by chance.

What the experiments show:
- **Model B beats Model A** by about 23 points (0.71 vs 0.48 F1 on v1): depth and batch norm help.
- **More data helps most:** doubling the training set (v1 -> v2) raised Model B from 0.71 to 0.76 F1.
- **Augmentation needs time:** with 25 epochs it hurt (0.65 vs 0.71); trained 40 epochs on v2 it gave
  the best model (0.77).
- **Hardest pairs** (see `results/cm_deep_aug_v2_lr0.001.png`): manti vs chuchvara (both dumplings),
  non vs samsa (both baked dough). Easiest: achichuk (0.97 F1) and lagman (0.93).

Per-class test F1 of the final model: plov 0.81, samsa 0.72, lagman 0.93, manti 0.70,
shashlik 0.74, non 0.63, norin 0.77, shurpa 0.82, chuchvara 0.59, achichuk 0.97.

Earlier 6-dish results with web images only (34% accuracy) are kept in `results/archive_6dish_web/`.

## Calorie ranges in the app

When the app is confident about a dish, it also shows a typical calorie range per 100 g.
This is a **lookup after classification**: the CNN does not measure calories, and a photo has
no portion size. The values are in `CALORIES_PER_100G` in `app/app.py`.

How we got them (2026-12-09): for each dish we took the top 10 listings in the
[health-diet.ru](https://health-diet.ru/calorie) calorie search (recipes, cafes and shop
products, kcal per 100 g). We dropped listings above 2.5× the median, which are per-portion
values, then used the middle half (25th–75th percentile) of the rest as the range.

| Dish | kcal per 100 g |
|---|---|
| Plov | 150–205 |
| Samsa | 265–300 |
| Lagman | 100–170 |
| Manti | 230–240 |
| Shashlik | 180–265 |
| Non | 245–280 |
| Shurpa | 65–110 |
| Chuchvara | 170–255 |
| Achichuk | 45–100 |
| Norin | no reliable listing found, so the app shows "n/a" |

Real values vary with the recipe (oil, fat in the meat) and with portion size.

## Built by us vs. reused

| Built by the team | Reused (disclosed) |
|---|---|
| Dataset assembly, manual review and labels mapping | PyTorch / torchvision (layers, optimizer, image transforms) |
| Cleaning pipeline (blur check, dHash duplicate detection, resizing) | Pillow, NumPy, Matplotlib |
| Plate-level split with a fixed test set | Streamlit (web UI framework) |
| CNN architectures and training loop | CC-licensed web images (Openverse, Wikimedia Commons): see `data/web_sources.csv` |
| Metrics (accuracy, F1, confusion matrix) | Central Asian Food Dataset sample (Karabay et al., 2023, CC BY-NC 4.0): `data/cafd_sources.csv` |
| Web app | AI coding assistant (Claude) helped write code and docs; the team reviewed and ran everything |

## Team

| Member | ID | Role |
|---|---|---|
| Member 1 | U2310134 | Coordination, GitHub repo, timeline, data collection |
| Member 2 | U2310133 | Data collection and labelling |
| Member 3 | U2310156 | Cleaning/preprocessing pipeline and augmentation |
| Member 4 | U2310128 | Model A (simple CNN) and baseline |
| Member 5 | U2310160 | Model B (deeper CNN), hyperparameter experiments |
| Member 6 | U2310141 | Web UI, README, report |
