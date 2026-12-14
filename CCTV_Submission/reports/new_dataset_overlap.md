# New dataset overlap check

Generated: `2026-11-24T14:53:07+00:00`

No training, tuning, or evaluation was run. No split, model, experiment-log, or final-test artifact was modified.

## Method

1. SHA-256 was computed over the full bytes of all 794 existing videos and all 182 new videos.
2. Every new video whose SHA-256 did not exactly match an existing video was hashed with a 64-bit DCT perceptual hash from 8 evenly spaced frames.
3. A new video was counted as near-identical when at least 6 of 8 sampled frames were within 10 Hamming bits of the corresponding existing-video frame and the mean Hamming distance was at most 8.0 bits.
4. Exact SHA-256 matches were not double-counted as near matches.

Perceptual hashes were computed for 794 existing videos and 182 nonexact new videos. pHash failures: 0.

## Result counts

| result | new_videos |
|---|---|
| identical_sha256 | 0 |
| near_perceptual_hash | 0 |
| total_overlapping | 0 |
| genuinely_new | 182 |

### Existing splits for any match

(no rows)

### Best existing split per overlapping new video

(no rows)

Existing source groups involved in overlap: (none)

## Genuinely new videos

Genuinely new videos: **182**

| class | videos |
|---|---|
| Normal | 90 |
| Shoplifting | 92 |

The new paths contain no explicit source-scene or camera identifier, so scene difference cannot be confirmed from folder or file names. Perceptual matching found no near-identical copy among the existing groups for the genuinely new videos. All exact and near match rows, including matched existing paths and splits, are in `reports/new_dataset_overlap.csv`. Perceptual hashes are in `reports/new_dataset_phashes.npz`; closest-candidate distances are in `reports/new_dataset_nearest_hamming.csv`.

## Closest nonexact candidates

From `reports/new_dataset_nearest_hamming.csv`, across all 182 nonexact new videos, the closest existing candidate had a mean Hamming distance of **15.875** bits at best; the median of each new video's best candidate was **20.875** bits, and the worst of those best candidates was **24.25** bits. Only **1** new video had any sampled frame within 10 bits of an existing frame.

## Recommendation

Recommendation: proceed only with the 182 videos that have no SHA-256 or perceptual-hash overlap with the existing project. Do not train, tune, or evaluate until a new leakage-safe protocol is defined with these paths.
