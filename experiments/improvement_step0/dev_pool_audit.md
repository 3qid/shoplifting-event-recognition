# Step 0 Development-Pool Audit

Created: `2026-11-05T13:26:57.664665+00:00`

## Scope

- Read-only audit of the merged development pool: old 562-video training split + 111 included clean-validation videos.
- The 3 excluded validation videos were not added because their near-duplicate components contain training videos.
- The old test split and any `data/new_test` directory were not accessed.
- Development pool: **673 videos / 227 corrected components / 231 source groups**.

## Class and group counts

| Item | Value |
|---|---:|
| Videos | 673 |
| Normal | 308 |
| Shoplifting | 365 |
| Corrected components | 227 |
| Components containing Normal | 122 |
| Components containing Shoplifting | 183 |
| Pure Normal components | 44 |
| Pure Shoplifting components | 105 |
| Mixed-label components | 78 |
| Videos in mixed-label components | 318 |
| Singleton components | 52 |

### Component size distribution

| Videos in component | Components |
|---:|---:|
| 1 | 52 |
| 2 | 72 |
| 3 | 33 |
| 4 | 21 |
| 5 | 26 |
| 6 | 8 |
| 7 | 8 |
| 8 | 4 |
| 9 | 2 |
| 10 | 1 |

## Video metadata

| Attribute | Value |
|---|---|
| Resolution | 640x352: 673 |
| FPS | 30.0: 672, 30.022: 1 |
| Duration | min 2.53s, median 3.90s, mean 3.85s, max 21.05s |
| File size | median 1.18 MB, max 4.99 MB |
| Readable / last frame readable | True / True |

## Class-correlated metadata

| Feature | Normal median | Shoplifting median | AUC | Mann-Whitney p |
|---|---:|---:|---:|---:|
| duration_s | 3.8833 | 3.9333 | 0.6267 | 1.08e-08 |
| size_bytes | 1153302.0000 | 1185000.0000 | 0.5700 | 0.00174 |
| fps | 30.0000 | 30.0000 | 0.4984 | 0.278 |
| frame_count | 116.5000 | 118.0000 | 0.6267 | 1.08e-08 |

Grouped 5-fold metadata-only logistic classifier: accuracy **0.5914**, macro F1 **0.5682**, ROC-AUC **0.6053**.

Leave-one-out group-majority label accuracy: **0.7058**.

## Near-duplicates and duplicates

- Sample-hash duplicate videos in development pool: **0**
- Prior near-duplicate pairs with both videos in development pool: **12**
- Cross-label near-duplicate pairs in development pool: **5**
- Cross-component near-duplicate pairs in development pool: **0**

| Video A | Video B | Labels | Cosine | Cross-component |
|---|---|---|---:|---|
| `normal/normal/main143_Trim3.mp4` | `normal/normal/main179_Trim3.mp4` | Normal / Normal | 0.9986 | False |
| `normal/normal/main139_Trim1.mp4` | `normal/normal/main174_Trim1.mp4` | Normal / Normal | 0.9986 | False |
| `normal/normal/main143_Trim2.mp4` | `normal/normal/main179_Trim2.mp4` | Normal / Normal | 0.9980 | False |
| `shoplifting/shoplifting/main137_Trim1.mp4` | `shoplifting/shoplifting/main173_Trim1.mp4` | Shoplifting / Shoplifting | 0.9975 | False |
| `normal/normal/main143_Trim1.mp4` | `normal/normal/main179_Trim1.mp4` | Normal / Normal | 0.9970 | False |
| `shoplifting/shoplifting/main71_Trim1.mp4` | `shoplifting/shoplifting/main79_Trim1.mp4` | Shoplifting / Shoplifting | 0.9961 | False |
| `normal/normal/main189_Trim1.mp4` | `shoplifting/shoplifting/main189_Trim2.mp4` | Normal / Shoplifting | 0.9941 | False |
| `normal/normal/main184_Trim2.mp4` | `normal/normal/main184_Trim4.mp4` | Normal / Normal | 0.9924 | False |
| `normal/normal/main83_Trim2.mp4` | `shoplifting/shoplifting/main83_Trim1.mp4` | Normal / Shoplifting | 0.9917 | False |
| `normal/normal/main203_Trim3.mp4` | `shoplifting/shoplifting/main203_Trim2.mp4` | Normal / Shoplifting | 0.9916 | False |
| `normal/normal/main111_Trim1.mp4` | `shoplifting/shoplifting/main111_Trim2.mp4` | Normal / Shoplifting | 0.9914 | False |
| `normal/normal/main220_Trim2.mp4` | `shoplifting/shoplifting/main220_Trim3.mp4` | Normal / Shoplifting | 0.9901 | False |

Full per-component class-balance table: `experiments/improvement_step0/dev_pool_group_balance.csv`.
