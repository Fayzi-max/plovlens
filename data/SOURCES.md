# Image sources

No photos were taken by the team. The dataset has two sources:

1. **Openly licensed web images** collected by `tools/fetch_web_images.py` from Openverse and
   Wikimedia Commons. Author, licence and source page of every image: `web_sources.csv`.
   Images removed during the manual review: `removed_by_review.csv`.
   Named `<dish>_web_p<n>_<k>.jpg`, where p<n> is the photographer.
2. **Central Asian Food Dataset (CAFD)**: Karabay, A., Bolatov, A., Varol, H. A., Chan, M.-Y. (2023).
   A Central Asian Food Dataset for Personalized Dietary Interventions. *Nutrients*, 15(7), 1728.
   https://doi.org/10.3390/nu15071728 - licence CC BY-NC 4.0 (non-commercial use with attribution).
   Downloaded from https://huggingface.co/datasets/issai/Central_Asian_Food_Dataset by
   `tools/fetch_cafd.py`. Original CAFD path of every file: `cafd_sources.csv`.
   Named `<dish>_cafd_p<NNNN>_01.jpg`.

Web images may be in the test set (`split.py --web-test`).
