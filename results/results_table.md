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

Best: experiment #7 -> models/deep_aug_v2_lr0.001.pt
