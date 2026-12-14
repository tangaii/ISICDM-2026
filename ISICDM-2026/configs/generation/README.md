# Generation training profiles

`v2.json` records the auxiliary generator budget from its archived fitting checkpoint. V2 starts from a seeded random initialization. `v5.json` records the 3D residual fitting budget, patch sampling, optimizer and stopping rule. The V5 training monitor selects the correction gain on the fixed validation ROI.

The original V3 and V4 run archives are needed to supply the adaptation plan. The exported V4 weight retains the V1 blend anchor and all three frozen generator states. The original selection reports record the robust V3 mixture of 25% V1 and 75% adapted V3, then the V4 mixture of 75% of that result and 25% structure-adapted V4. The training driver records the tuning-selected mixtures and uses the original fractions for the final synthesis path. It keeps the two interpolations in their original order.

Provide an external JSON object with `v3` and `v4` entries.

| Plan field | Original run information |
| --- | --- |
| `profile` | Path to the corresponding fitting JSON, relative to the plan or absolute |
| `profile_sha256` | SHA256 of the profile |
| `initialization` | `v1_anchor`, `v2`, a previously completed `v3` stage, `external`, or `random`, according to the recorded source |
| `initialization_path`, `initialization_sha256` | Original checkpoint path and SHA256 for an external initialization |
| `workers`, `selection_batch` | Data-loader worker count and mixture selection batch size |

Each fitting JSON contains `recipe`, `epochs`, `batch`, `slices`, `seed`, `precision`, `channels_last`, `patience`, `min_epochs` and `initialization_source`. Set `initialization_source` to the identifier of the relevant original command or training record. Stage metadata records each source and checkpoint hash. The shared training code implements the original AdamW and cosine schedules, acquisition augmentations and recipe-specific losses.

When the original run used a checkpoint, it must contain the exact 2.5D generator `model` state. The V1 blend anchor is extracted from the verified formal V4 bundle. The stored V3/V4 adapted final tensors are used for frozen inference.
