# Q&A preparation: Gradient Descenders, PlovLens

The individual Q&A is worth 20 points. Each person should be able to explain **their own part
in their own words**, and know the six numbers in the box below. Short, honest answers beat
long ones. If you don't know, say which teammate owns it, then say what you do know.

**Format:** 6-minute talk, then 4 minutes of Q&A, then the live demo for the professor. Keep each
answer under 30 seconds. The person who presented the slide answers questions about it; nobody
else jumps in unless asked.

| Topic | Slides | Answers |
|---|---|---|
| Motivation, project organisation, what went wrong, the data audit (227 to 224 test images) | 1–2 | U2310134 |
| The 10 dishes, web images, manual review, CAFD and licences, class balance | 3–5 | U2310133 |
| Cleaning, blur check, duplicates, split by plate, leakage, augmentation, normalisation | 6–7 | U2310156 |
| Baseline, Model A, convolution, pooling, why train from scratch | 8–9 | U2310128 |
| Model B, batch norm, dropout, training settings, lessons, final model choice, run 8, is 77% good, error analysis, macro F1 | 10–12 | U2310160 |
| The app, "Not sure", calories, AI tools, built vs reused, limits and next steps, the demo | 13–17 | U2310141 |

> **Numbers everyone should know**
> - 10 dishes, **2,707** images after cleaning (290 open-web photos + 2,417 from CAFD)
> - Fixed test set: **224** images, chosen once, never used for training or model selection
> - Final model: Model B (DeeperCNN, 1.18M parameters), **76.8% test accuracy**, macro F1 **0.77**
> - Chance is 10%; the "always say plov" baseline gets 14%
> - Biggest gains: Model B vs A (+27 points), double the data (+5 points)
> - Hardest pairs: manti ↔ chuchvara, non ↔ samsa

---

## Questions anyone may get

**Why train from scratch instead of using a pretrained model (transfer learning)?**
The course asks us to build and train the model ourselves, so we can explain every layer. A
pretrained ResNet would likely score higher (90%+). We list that as the obvious next step, but
then the result would mostly show what ImageNet learned, not what we built.

**You took no photos yourselves. Is the data real?**
Yes, but we're upfront that none of it is ours. 290 photos are Creative Commons images from
Openverse and Wikimedia, each one checked by eye, with author and licence logged in
`data/web_sources.csv`. 2,417 come from the Central Asian Food Dataset (Karabay et al., 2023),
a published research dataset. Both sources are cited on the slides and in the README.

**Why is 77% good enough?**
It's 10 classes, several of which look alike, trained on a laptop CPU from random weights with
about 2,000 training images. Chance is 10%, and the baseline is 14%. The errors are mostly
between dishes that really look alike (see the confusion matrix), not random.

**Did you use AI tools?**
Yes: an AI coding assistant helped write code and documentation. We reviewed and ran every
step ourselves, chose the experiments, and can explain each file. This is disclosed in the
README. Answer this honestly if asked.

**What would you do with one more week?**
Take real phone photos in cafes as a "v3" test set, use more CAFD images (about 9,000 exist for
our classes), train at a higher resolution than 128 px, and add dishes like dimlama and
kazan kabob.

---

## U2310134: coordination, repo, data collection (presents slides 1–2)

**How did you organise the work?**
One GitHub repo with a fixed pipeline: `clean.py`, then `split.py`, then `train.py`, then the
app. Each step writes a file the next one reads, so anyone can re-run it. Each member owned one
step (see the Team slide).

**How did the web collection work?**
`tools/fetch_web_images.py` searches the Openverse and Wikimedia Commons APIs for each dish
with several queries (e.g. "plov", "osh", "uzbek pilaf"). It downloads only CC-licensed or
public-domain images and logs the author, licence and source page.

**Why does the file name have `p<NN>` in it?**
It's the "plate" ID. For web photos it's one number per photographer. `split.py` keeps
everything with the same ID in one split, so the same photographer's near-identical shots
can't be in both train and test.

**What went wrong during the project?**
Two things. First, the first web-only dataset gave only 34% on 6 dishes, so we added CAFD.
Second, a later download batch reused file names and overwrote 9 photos we had already
reviewed with non-food images: band photos and network hardware. We found them while
building the slides, removed them and re-scored everything. The test set went from 227 to
224 images.

---

## U2310133: data collection and labelling (presents slides 3–5)

**How did you check the web images?**
By eye, using contact sheets (`tools/contact_sheet.py`). Keyword search is very noisy:
"plov" returns the city of Plovdiv, "samsa" a band called Samsas Traum, "manti" praying
mantises. We removed about 3 of every 4 downloaded images. Every removal and its reason is in
`data/removed_by_review.csv`.

**What is CAFD and how did you use it?**
The Central Asian Food Dataset from ISSAI (Nazarbayev University), published in *Nutrients*
in 2023, with CC BY-NC licence. It has sub-classes we merged. For example, three kinds of
lagman (with soup, without soup, fried) became our single "lagman" class, and two kinds of
non became "non". We sampled 250 images per dish (`tools/fetch_cafd.py`).

**Why these 10 dishes?**
We started from the most famous Uzbek dishes. Dimlama and kazan kabob had too few usable
images anywhere, so we swapped in achichuk, which CAFD has.

**Is the dataset balanced?**
Roughly: 242 to 338 images per dish after cleaning. We report macro F1 as well as accuracy, so
a dish with fewer images counts just as much.

---

## U2310156: cleaning and augmentation (presents slides 6–7)

**What does `clean.py` do?**
For every raw image, in order:
1. Drop files that won't open.
2. Fix phone rotation (EXIF orientation).
3. Drop images with a short side under 100 px.
4. Drop blurry ones.
5. Drop near-duplicates.
6. Resize the short side to 160 px and centre-crop to a square.

Of 2,794 images it dropped 87: 58 too small, 9 blurry, 20 duplicates. Every decision is in
`results/cleaning_report.csv`.

**How does your blur check work?**
Variance of the Laplacian. The Laplacian is an edge filter: a pixel times −4 plus its four
neighbours. Sharp images have strong edges, so the result varies a lot. A blurry image gives
low variance. We drop images below 60, a threshold we picked by looking at examples.

**How does the duplicate detection (dHash) work?**
Shrink the image to 9×8 grey pixels and compare each pixel with its right neighbour: brighter
or not gives 64 bits. Similar images get hashes that differ in only a few bits. If two hashes
differ in 5 bits or fewer (Hamming distance), we keep only one. We wrote it ourselves in NumPy.

**What augmentation do you use, and why?**
Random resized crop (70–100% of the image), horizontal flip, rotation up to 15°, and colour
jitter for brightness, contrast and saturation. Each one imitates a real phone photo: different
framing, angle and lighting. A plate looks the same mirrored, so flipping is safe.
Augmentation is applied **only** to training images, never to validation or test.

**Normalisation?**
We compute the per-channel mean and standard deviation of the training images ourselves
(`mean_std` in `dataset.py`) and save them in the model file. The app uses exactly the same
values.

---

## U2310128: Model A and the baseline (presents slides 8–9)

**What is the baseline and why have one?**
It always predicts the most common training class (plov) and gets 14% accuracy. Any real model
must clearly beat it. It also shows that the classes are close to balanced: otherwise "always
plov" would score high.

**Describe Model A.**
`SimpleCNN`, 94,538 parameters. It has three blocks of 3×3 convolution, ReLU and 2×2 max
pooling, with 32, 64 and 128 filters (image 128 → 64 → 32 → 16 pixels). Then global average
pooling averages each of the 128 feature maps into one number, and one linear layer gives 10
outputs.

**Why global average pooling instead of flattening?**
Flattening 128×16×16 into a linear layer would need about 330,000 weights in that layer alone
and overfit easily. Averaging needs only 128 inputs and doesn't care where on the plate the
food is.

**Model A results?**
43% without augmentation and 47% with it (test accuracy). Augmentation helped the small model a
little. It's far above the baseline but limited: three layers can't learn the fine textures
that separate dumplings.

**What is a convolution, in one sentence?**
A small 3×3 filter slides over the image and computes a weighted sum at every position, so the
network learns local patterns like edges first, then textures, then parts of dishes.

---

## U2310160: Model B and hyperparameters (presents slides 10–12)

**Describe Model B.**
`DeeperCNN`, 1.18M parameters. It has four blocks, each with two 3×3 convolutions, each
followed by batch normalisation and ReLU, then max pooling. Filters go 32 → 64 → 128 → 256.
Then global average pooling, dropout 0.4, and a linear layer.

**What does batch normalisation do?**
It re-centres and re-scales the outputs of each layer over the batch. That keeps the values
in a stable range, so training is faster and less sensitive to the learning rate. It's the
main reason Model B beats Model A by about 27 points.

**What does dropout do?**
During training it randomly switches off 40% of the 256 features before the classifier, so the
model can't rely on a few features. This reduces overfitting. It's turned off at test time.

**Training settings?**
- Adam optimiser, learning rate 0.001, weight decay 1e-4, batch size 32, cross-entropy loss.
- Cosine schedule: the learning rate falls smoothly to near zero by the last epoch.
- We keep the epoch with the best **validation** macro F1, with early stopping.

**Why did augmentation hurt at first (#5) and then help (#7)?**
With augmentation the training task is harder. At 25 epochs, training accuracy was still below
validation accuracy, so the model was underfitting: it needed more time, not less augmentation.
With twice the data and 40 epochs, augmentation gave the best model.

**How did you pick the final model?**
By validation macro F1, never by test score. The test set is only used to report the final
number. Otherwise we'd be tuning on the test set and the result would be optimistic.

**Why macro F1 and not only accuracy?**
F1 combines precision and recall per dish. Macro means we average it over the 10 dishes
equally, so a weak dish can't hide behind strong ones. Accuracy alone can look good if a model
is great on the big classes only.

---

## U2310141: web app, README, report (presents slides 13–17, runs the demo)

**How does the app work?**
Streamlit, running locally (`streamlit run app/app.py`).
1. You upload a photo, or optionally use the camera.
2. It applies the same preprocessing as training: square resize and centre-crop, 128 px,
   normalised with the training mean and std saved in the model file.
3. The model runs, and softmax turns its outputs into probabilities.
4. It shows the dish, the confidence, the top 3 and a short description.

**What is the "Not sure" message?**
If the top probability is under 50%, the app shows its best guess with a warning instead of
pretending. For example, chak-chak isn't one of our dishes and gets "Not sure, Plov 29%". The
threshold is one line in `app/app.py` (`CONFIDENCE_THRESHOLD`).

**Is the model retrained when the app starts?**
No. It only loads `models/best.pt`. That file stores the weights, the class list, the image
size and the mean and std. The loaded model is cached, so later photos are instant.

**Why does a non-food photo still get a dish name?**
Softmax always sums to 100% over our 10 dishes: the model has no "other" class. That's why we
added the confidence threshold. A proper fix is an 11th "not Uzbek food" class, which is in our
next steps.

**What's in the README?**
How to run everything, the full results table, the analysis, and a "built vs reused" section
listing every library, dataset and tool we used, with licences.

**Does the model estimate calories?**
No. The CNN only names the dish. After that, the app looks up a typical calorie range per 100 g
for that dish, for example 150–205 kcal for plov. A photo has no portion size, and none of our
images has a calorie label, so the model cannot measure it.

**Where do the calorie numbers come from?**
From the health-diet.ru calorie search, checked on 9 December. For each dish we took the top 10
listings, dropped the ones above 2.5 times the median because they were per portion, and kept the
middle half of the rest. Norin had no reliable listing, so the app shows "n/a". The method and
table are in the README and the report.

**How would you estimate calories from the photo for real?**
You need the portion size: a depth camera or a reference object such as a coin or a hand in the
photo, plus training images labelled with measured calories or weights. That is future work.

---

## Hard questions, and honest answers

| Question | Answer |
|---|---|
| Is your test set from the same sources as training? | Yes. Web and CAFD images are in both, split by photographer. Real phone photos would probably score lower; we say so on the Limits slide. |
| Could the same photo be in train and test? | We remove near-duplicates with dHash *before* splitting, and keep each photographer in one split. |
| Why 128 px? | Training speed on a CPU. Larger images would help the dumpling pairs, but take about 4× longer per epoch. |
| How long does training take? | Model B on v2: about 1.5 hours for 40 epochs on a laptop CPU. |
| Is CAFD allowed? | Yes: CC BY-NC, non-commercial with attribution. This is a course project and we cite the paper. |
| Why did scores change from 227 to 224 test images? | The data audit removed 3 non-food test images that a later download had written over. Every model was re-scored on the cleaned set, so the comparison stays fair. |
| You retrained after the audit and got 74.6%. Why not use that model? | We pick the final model by validation F1, decided before we saw any test score. The retrained run (#8) scored 0.84 on validation vs 0.86 for #7, so #7 stays. The 2-point gap shows how much one training run varies by chance (random initialisation and batch order). |
