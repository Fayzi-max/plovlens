# Live demo script (about 3 minutes)

Photos are in [`demo/`](demo/README.md). Every result below was checked in the running app with
`models/best.pt`, so you know what will appear before you click.

## Before the presentation (10 minutes, on the laptop you will present from)

1. `pip install -r requirements.txt` (if not done yet).
2. Start the app: `streamlit run app/app.py`. The **first** start takes about 30 seconds while
   PyTorch loads, so start it before your talk begins and leave the tab open.
3. Check the sidebar says **best.pt**, **deep CNN** and shows the **Validation F1 0.86** card.
4. Open the `demo/` folder in File Explorer next to the browser, so you can drag photos in.
5. Zoom the browser to about 125% (Ctrl +) so the back row can read it.
6. Turn off notifications (Windows: Focus / Do not disturb). Plug in the charger.
7. Have the backup video open in a second window (see the end of this file).

## The demo, step by step

| # | Do | Say | You will see |
|---|---|---|---|
| 0 | Show the empty app | “This is PlovLens running locally. It only loads the saved model; nothing is trained here.” Point at the sidebar (model, F1 0.86), then the grid of the 10 dishes it knows. | Upload card, dish grid, sidebar |
| 1 | Drag in `1_plov.jpg` | “A plov photo from our test set: the model never saw it in training.” | **Plov, 100%** with the description, **150–205 kcal per 100 g** and the top-3 bars |
| 1b | Point at the calories card | “It also shows typical calories per 100 g. That is a lookup after the dish is recognised, not measured from the photo: a photo has no portion size.” | |
| 2 | Drag in `2_lagman.jpg` | “Noodles are easy for it: lagman had a 0.93 F1 on the test set.” | **Lagman, 100%** |
| 3 | Drag in `3_manti_lookalike.jpg` | “Now the hard case from our error analysis: manti and chuchvara are both dumplings.” Point at the bars. | **Manti, 64%**, with Chuchvara 36% second |
| 4 | Drag in `4_chak_chak_unknown_dish.jpg` | “Chak-chak is Uzbek, but not one of our 10 dishes. Instead of guessing, the app admits it.” | Yellow **“Not sure”**, best guess Plov 29% |
| 5 | Drag in `5_not_food_fish.jpg` | “And something that is not food at all.” | **“Not sure”**, best guess Manti 23% |
| 6 | Back to the slides | “Below 50% confidence it always says ‘Not sure’. That threshold is one line in app/app.py.” | |

Spare if time allows, or if a photo fails: `spare_shurpa.jpg` → **Shurpa, 100%**.

**Optional live photo:** if someone brings a real dish or a phone photo, try it last, after the safe
ones. Say upfront: “This is a photo from outside our dataset, so it may be wrong.” A wrong answer
here is fine and shows you understand the limits (slide 16).

## If something goes wrong

| Problem | Fix |
|---|---|
| App will not start | Play the backup video. Say: “Here is a recording of the same demo.” |
| Page loads forever | It's PyTorch loading; wait 30 s. Still stuck: refresh once, then use the video. |
| “No trained model found” | `models/best.pt` is missing: `git pull`, or copy `models/deep_aug_v2_lr0.001.pt` to `models/best.pt`. |
| Wrong result on a demo photo | It won't change unless the model changes. If `best.pt` was replaced, results differ: use the video. |
| Camera asked for permission | Ignore it; we use file upload. The camera is only on if “Use camera instead” is switched on. |

## Recording the backup video (2 minutes, do it today)

The demo tables above are the script. Record it on the presenting laptop:

1. Start the app as above and wait until the upload box shows.
2. Press **Win + Shift + R** (Snipping Tool screen recording; on older Windows: **Win + Alt + R**
   with the Xbox Game Bar). Select the browser window and click **Start**.
3. Do steps 0–5 from the table, pausing about 3 seconds on each result. No need to talk; a silent
   video is fine.
4. Stop the recording, save it as `plovlens_demo.mp4` and copy it to a USB stick and to the shared
   drive. Don't commit it to GitHub (it is large).
5. Watch it once from start to end to check it saved.
