# How to add photos

1. Put each photo in the folder of its dish: `data/raw/plov/`, `data/raw/samsa/`, and so on.
   Folder names must match `CLASSES` in `src/config.py`. The folder is the label.
2. **Name every file like this:** `<dish>_<member>_p<plate>_<n>.jpg`

   | Example | Meaning |
   |---|---|
   | `plov_m2_p03_01.jpg` | plov, member 2, plate 3, photo 1 |
   | `plov_m2_p03_02.jpg` | same plate, another angle |
   | `samsa_m5_p01_01.jpg` | samsa, member 5, plate 1, photo 1 |
   | `manti_web_p01_01.jpg` | image from the web. Record its source in `SOURCES.md`. Web images never go into the test set |

   A "plate" is one serving of food. Start a new plate number whenever the food is different,
   even if it is the same dish in the same café.

## Photo tips

- Take 3–6 photos per plate: from the top, at 45°, close up, and from further away.
- Vary the place (home, canteen, café, bazaar), the lighting, the plate and the background.
- The dish should fill most of the frame. Blurry or very dark photos are removed by `clean.py`.
- Aim for at least 15 different plates per dish. Different plates help the model more than
  extra photos of the same plate.

## Data versions

- **v1:** everything collected by the first data freeze. Run `python src/split.py --version v1`.
- **v2:** photos added afterwards. Run `python src/clean.py`, then `python src/split.py --version v2`.
  The test set from v1 stays fixed, so v1 and v2 results can be compared fairly.
