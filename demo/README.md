# Demo photos

Photos for the live demo, chosen because each one shows a different behaviour of the app.
Files 1–3 and the spare are from our **test set**: the model never saw them in training.
Files 4–5 are not one of our 10 dishes.

| File | What the app shows (models/best.pt) | Source |
|---|---|---|
| 1_plov.jpg | Plov, 100% | CAFD `test/plov/14305.jpg` |
| 2_lagman.jpg | Lagman, 100% | CAFD `train/lagman-fried/4309.jpg` |
| 3_manti_lookalike.jpg | Manti 64%, Chuchvara 36%: the look-alike pair | CAFD `train/manty/8417.jpg` |
| 4_chak_chak_unknown_dish.jpg | "Not sure" (best guess Plov 29%): a dish it never learned | "Chak-chak01.jpg" by Panpanchik, CC BY 4.0, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Chak-chak01.jpg) |
| 5_not_food_fish.jpg | "Not sure" (best guess Manti 23%): not food | "Catfish in the canal" by avlxyz, CC BY-SA 2.0, [Flickr](https://www.flickr.com/photos/10559879@N00/3447606034) |
| spare_shurpa.jpg | Shurpa, 100% (spare) | CAFD `train/shorpa/700.jpg` |

CAFD = Central Asian Food Dataset (Karabay et al., 2023), CC BY-NC 4.0. CAFD's own train/test
folders are not ours: we split CAFD again with our own code, and files 1–3 are in **our** test set.

The script for the demo is in [DEMO.md](../DEMO.md).
