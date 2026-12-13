# Frozen anatomical annotation selection

The 77 fitting meshes induce 50 undirected pairs. Thirteen meshes already have validated original annotations. The remaining 64 require 512 region decisions. The nine reserved validation pairs use 18 additional meshes and require 144 decisions. At the prior pilot estimate of 2–3 minutes per mesh, visual annotation is estimated at 128–192 minutes for fitting and 36–54 minutes for validation, excluding preprocessing and rendering.

Validation identities are cow_03, dog_07, fox_03, lion_05, wolf_03. Fitting identities are cow_01, cow_02, cow_04, cow_05, cow_06, cow_07, cow_08, dog_01, dog_02, dog_03, dog_04, dog_05, dog_06, dog_08, dog_09, fox_01, fox_02, fox_04, lion_01, lion_02, lion_03, lion_04, wolf_01, wolf_02.

Mean directional overlap falls in four equal-width intervals. The fitting counts are 16 below 25%, 17 from 25% to below 50%, 12 from 50% to below 75%, and 5 at or above 75%. Size terciles use the frozen pilot vertex-count thresholds as a proxy for partiality.

## Meshes and batches

Existing annotations: cuts_0_cow_02, cuts_10_wolf_01, cuts_11_lion_04, cuts_12_cow_04, cuts_13_cow_07, cuts_16_lion_01, cuts_18_fox_04, cuts_21_dog_09, cuts_21_fox_01, cuts_22_dog_05, cuts_7_dog_05, cuts_8_fox_02, cuts_9_cow_05.

Batch 1 (fitting): cuts_19_fox_02, cuts_2_dog_01, cuts_17_lion_01, cuts_18_cow_06, cuts_1_wolf_01, cuts_20_dog_04, cuts_2_lion_03, cuts_4_lion_02, cuts_11_dog_01, cuts_8_cow_05, cuts_4_dog_05, cuts_13_fox_01.

Batch 2 (fitting): cuts_1_lion_04, cuts_20_fox_02, cuts_11_wolf_02, cuts_25_lion_02, cuts_12_fox_04, cuts_15_lion_03, cuts_12_dog_02, cuts_3_fox_02, cuts_9_dog_08, cuts_15_wolf_01, cuts_24_dog_01, cuts_12_cow_08, cuts_16_fox_04.

Batch 3 (fitting): cuts_16_dog_01, cuts_15_cow_01, cuts_8_wolf_02, cuts_16_lion_03, cuts_21_dog_01, cuts_22_cow_07, cuts_20_dog_06, cuts_14_dog_01, cuts_5_cow_02, cuts_23_cow_08, cuts_3_wolf_02, cuts_4_cow_07, cuts_3_cow_02.

Batch 4 (fitting): cuts_16_dog_02, cuts_6_cow_02, cuts_5_fox_01, cuts_15_lion_01, cuts_17_fox_02, cuts_5_wolf_01, cuts_14_dog_03, cuts_7_fox_01, cuts_7_dog_06, cuts_12_fox_02, cuts_19_dog_03, cuts_9_wolf_01, cuts_11_cow_05.

Batch 5 (fitting): cuts_1_dog_02, cuts_10_cow_08, cuts_15_cow_05, cuts_10_fox_02, cuts_12_lion_01, cuts_11_dog_04, cuts_5_wolf_02, cuts_14_lion_02, cuts_21_cow_04, cuts_19_cow_04, cuts_9_dog_01, cuts_5_cow_08, cuts_8_cow_08.

Batch 6 (validation): cuts_10_fox_03, cuts_12_fox_03, cuts_12_wolf_03, cuts_13_dog_07, cuts_14_dog_07, cuts_14_lion_05, cuts_18_wolf_03, cuts_20_cow_03, cuts_22_dog_07.

Batch 7 (validation): cuts_23_cow_03, cuts_24_cow_03, cuts_25_dog_07, cuts_3_wolf_03, cuts_4_wolf_03, cuts_6_cow_03, cuts_7_cow_03, cuts_9_dog_07, cuts_9_lion_05.

## Fitting pairs

| First mesh | Second mesh | Mean GT overlap |
|---|---|---:|
| cuts_0_cow_02 | cuts_22_dog_05 | 67.3% |
| cuts_10_cow_08 | cuts_15_cow_05 | 79.7% |
| cuts_10_fox_02 | cuts_12_lion_01 | 78.8% |
| cuts_10_wolf_01 | cuts_18_fox_04 | 51.3% |
| cuts_11_cow_05 | cuts_9_wolf_01 | 13.2% |
| cuts_11_dog_01 | cuts_13_fox_01 | 39.2% |
| cuts_11_dog_01 | cuts_1_lion_04 | 29.2% |
| cuts_11_dog_01 | cuts_8_cow_05 | 15.3% |
| cuts_11_dog_04 | cuts_5_wolf_02 | 57.5% |
| cuts_11_lion_04 | cuts_18_cow_06 | 16.5% |
| cuts_11_lion_04 | cuts_8_fox_02 | 9.4% |
| cuts_11_wolf_02 | cuts_15_lion_03 | 29.9% |
| cuts_11_wolf_02 | cuts_25_lion_02 | 46.8% |
| cuts_12_cow_04 | cuts_7_dog_05 | 16.0% |
| cuts_12_cow_08 | cuts_24_dog_01 | 32.4% |
| cuts_12_dog_02 | cuts_3_fox_02 | 27.1% |
| cuts_12_dog_02 | cuts_9_dog_08 | 12.3% |
| cuts_12_fox_02 | cuts_7_dog_06 | 9.8% |
| cuts_12_fox_04 | cuts_25_lion_02 | 38.1% |
| cuts_13_cow_07 | cuts_21_dog_09 | 74.7% |
| cuts_14_dog_01 | cuts_20_dog_06 | 55.2% |
| cuts_14_dog_03 | cuts_5_wolf_01 | 50.3% |
| cuts_14_lion_02 | cuts_21_cow_04 | 11.1% |
| cuts_15_cow_01 | cuts_16_dog_01 | 15.6% |
| cuts_15_lion_01 | cuts_5_fox_01 | 78.4% |
| cuts_15_wolf_01 | cuts_16_fox_04 | 37.1% |
| cuts_15_wolf_01 | cuts_24_dog_01 | 58.8% |
| cuts_16_dog_01 | cuts_8_wolf_02 | 13.0% |
| cuts_16_dog_02 | cuts_3_cow_02 | 20.7% |
| cuts_16_lion_01 | cuts_19_fox_02 | 68.4% |
| cuts_16_lion_03 | cuts_21_dog_01 | 32.9% |
| cuts_16_lion_03 | cuts_22_cow_07 | 30.2% |
| cuts_17_fox_02 | cuts_5_fox_01 | 72.1% |
| cuts_17_lion_01 | cuts_18_fox_04 | 39.6% |
| cuts_19_cow_04 | cuts_9_dog_01 | 82.4% |
| cuts_19_dog_03 | cuts_7_dog_06 | 15.3% |
| cuts_19_fox_02 | cuts_2_dog_01 | 35.1% |
| cuts_1_dog_02 | cuts_9_wolf_01 | 74.1% |
| cuts_1_wolf_01 | cuts_21_fox_01 | 21.9% |
| cuts_20_dog_04 | cuts_7_dog_05 | 41.6% |
| cuts_20_dog_06 | cuts_5_cow_02 | 22.1% |
| cuts_20_fox_02 | cuts_4_dog_05 | 42.5% |
| cuts_23_cow_08 | cuts_3_wolf_02 | 51.5% |
| cuts_23_cow_08 | cuts_4_cow_07 | 48.5% |
| cuts_2_dog_01 | cuts_4_lion_02 | 45.3% |
| cuts_2_lion_03 | cuts_9_cow_05 | 57.9% |
| cuts_3_cow_02 | cuts_6_cow_02 | 12.5% |
| cuts_4_dog_05 | cuts_8_cow_05 | 19.5% |
| cuts_5_cow_08 | cuts_8_cow_08 | 78.7% |
| cuts_5_wolf_01 | cuts_7_fox_01 | 49.6% |

## Validation pairs

| First mesh | Second mesh | Mean GT overlap |
|---|---|---:|
| cuts_10_fox_03 | cuts_14_dog_07 | 6.4% |
| cuts_12_fox_03 | cuts_23_cow_03 | 33.6% |
| cuts_12_wolf_03 | cuts_6_cow_03 | 31.4% |
| cuts_13_dog_07 | cuts_9_lion_05 | 43.2% |
| cuts_14_lion_05 | cuts_22_dog_07 | 72.7% |
| cuts_18_wolf_03 | cuts_20_cow_03 | 22.1% |
| cuts_24_cow_03 | cuts_3_wolf_03 | 27.4% |
| cuts_25_dog_07 | cuts_9_dog_07 | 9.6% |
| cuts_4_wolf_03 | cuts_7_cow_03 | 36.1% |
