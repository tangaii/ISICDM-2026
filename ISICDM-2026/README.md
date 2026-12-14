# Aortic Anatomical Prior-Guided CTA Synthesis and Global–Local Collaborative Diagnosis Network

## Introduction

This repository contains the method submitted to Track 4 of the ISICDM 2026 Medical Imaging AI Challenge. From a three-dimensional noncontrast CT (NCCT) volume, the pipeline synthesizes CT angiography (sCTA) and estimates the probability of aortic dissection. Inference uses one NCCT volume per patient. [ISICDM 2026](https://www.imagecomputing.org/isicdm2026/)

## Achievement

Team Jianwei Zhimai received the **Excellence Award** for Track 4. The certificate and the original defense presentation accompany the local reproduction. The presentation is pending release review. [Defense presentation](docx/ISICDM%202026.pptx)

<p align="center">
  <img src="docx/获奖证书.jpg" width="650" alt="ISICDM 2026 Award Certificate">
</p>

## Method overview

1. **Aortic anatomical prior-guided CTA synthesis.** A 2.5D Residual U-Net predicts center-slice HU residuals from five adjacent NCCT slices. The global prediction uses nested interpolation of the base, acquisition-robust and structure-adapted generators. A separately trained auxiliary generator provides a difference map. TotalSegmentator produces an aortic mask from NCCT using the 3 mm total model and a 6 mm localization model. A 3D residual refiner receives NCCT, the global sCTA, the auxiliary-minus-global difference, and a distance-decay prior. Dilations of 1, 2 and 3 supply local context. The tapered HU correction is projected back onto the original NCCT lattice.
2. **Global–local collaborative diagnosis.** Both branches encode NCCT and sCTA with a shared FlexiCT-3D backbone within each member. The models use 224 × 160 × 160 voxels at 1.5 mm spacing and 16-voxel patches. The global branch combines CLS tokens with gated HU enhancement differences. The local branch also pools both sets of patch tokens using aortic occupancy, then adds a learned residual to its own global logit.

Each model produces one logit. The frozen system averages the three global sigmoid probabilities and the two local sigmoid probabilities separately. It then weights the two branch means equally and applies the threshold `p_final >= 0.5`. Sigmoid and fusion use FP64.

## Repository structure

| Directory | Contents |
| --- | --- |
| `code/` | Paired data preparation, synthesis, classification, spatial processing, evaluation and inference |
| `configs/` | Frozen inference identity and audited fitting profiles |
| `scripts/` | Data preparation, training, inference, verification and packaging entry points |
| `weights/` | Expected local layout and checksums for frozen and initialization files |
| `visualization/` | Two defense figures and their renderer |
| `docx/` | Award certificate and defense presentation |
| `environment/`, `audit/` | Tested environment and reproduction record |

## Installation

The tested host used Python 3.12.3, PyTorch `2.9.0+ppu2.0.0` and two 96 GiB PPU-ZW810E cards. Inference and fitting use BF16 autocast. The PPU vendor's PyTorch package and accelerator driver must be installed on the host before creating the environment. Validation on other accelerators remains pending. [Runtime versions](environment/runtime_versions.txt)

The installable environment pairs NiBabel 5.4.0 with NumPy 1.26.0. The original host ran NiBabel 5.5.0, whose package metadata requires NumPy 2. The audit records the output comparison across the two environments. [Reproduction status](audit/reproduction_summary.json)

With the repository root as the current directory, choose a private work directory outside the project.

```bash
export PROJECT="$PWD"
export WORK=/path/to/private-reproduction
mkdir -p "$WORK"
python3.12 -m venv --system-site-packages "$WORK/.venv"
export PYTHON="$WORK/.venv/bin/python"
"$PYTHON" -m pip install --index-url https://pypi.org/simple -r "$PROJECT/requirements.txt"
```

## Data preparation

The paired development data use this layout. Each NCCT and real CTA pair must share native image geometry and a case ID.

```text
development/
  train/plain/<id>_plain_0000.nii.gz
  train/enhance/<id>_enhance.nii.gz
  val/plain/<id>_plain_0000.nii.gz
  val/enhance/<id>_enhance.nii.gz
```

Supply the authorized workbook externally. The challenge sheet is named `病例标签` and uses the columns `病例ID`, `患者分组ID`, `数据集` and `二分类标签`. Use the split values `训练集` and `验证集` with binary labels `0` and `1`. The synthesis stage uses 128 fitting and 32 tuning cases, with 40 independent development validation cases. Classification removes both records of one byte-identical NCCT/CTA pair, yielding 158 fitting cases. Patient groups are kept separate across splits and outer folds.

```bash
"$PROJECT/scripts/prepare_data.sh" --data /path/to/development \
  --labels /path/to/authorized-labels.xlsx --run "$WORK/data"
```

The V5 fitting monitor uses fixed CTA-derived evaluation ROIs. Pass an authorized directory of original ROI contexts, or rebuild reference masks from the validation CTA and a private CSV with `case_id,aorta_z_span_mm` for the archived quality check.

```bash
"$PROJECT/scripts/prepare_reference.sh" --data-run "$WORK/data" \
  --spans /path/to/validation-aortic-spans.csv --output-dir "$WORK/reference-masks"
```

## Training

The original V3 and V4 fitting records are required for a faithful full run. The recovered code contains the acquisition and structure losses, blending rules and an extractable V1 blend anchor. Supply the original adaptation launch parameters and their hashes in the external adaptation plan. [Adaptation plan format](configs/generation/README.md)

Run the independently reproducible auxiliary stage with:

```bash
"$PROJECT/scripts/train_generation.sh" --data-run "$WORK/data" \
  --run "$WORK/retrained/generation" --v2-only
```

With the original V3/V4 profiles, ROI contexts, and five patient-grouped folds, run:

```bash
"$PROJECT/scripts/train_all.sh" --data-run "$WORK/data" --run "$WORK/retrained" \
  --adaptation-plan /path/to/adaptation-plan.json \
  --reference-contexts /path/to/validation-roi-contexts \
  --folds /path/to/classifier-folds.json
```

Use `--reference-masks "$WORK/reference-masks"` with the rebuilt reference masks. The same generation options are accepted by `scripts/train_generation.sh`. This stage writes `generation_system.json` with the new generators and refiner. To build corresponding sCTA views and train the three global seeds (503, 1208, 2026) and two local seeds (503, 1208), run:

```bash
"$PROJECT/scripts/train_classification.sh" --data-run "$WORK/data" \
  --generation-config "$WORK/retrained/generation/generation_system.json" \
  --run "$WORK/retrained/classification"

"$PROJECT/scripts/cross_validate.sh" --data-run "$WORK/data" \
  --generation-config "$WORK/retrained/generation/generation_system.json" \
  --run "$WORK/retrained/classification" --folds /path/to/classifier-folds.json
```

Use `--prepare-only` to construct the sCTA and views separately, or `--branch system_c` and `--branch residual_aorta` for one branch at a time. The original classifier runs used cached sCTA generated by the frozen V5 system. The retraining entry point builds a cache bound to the newly fitted generators and refiner. The external fold JSON provides an ordered `folds` array with `fold`, `train_ids`, and `held_ids` per fold. The five-fold protocol measures classification with a fixed synthesizer trained on the development training split.

## Inference

Set `CUDA_VISIBLE_DEVICES` for single-device inference. A batch directory contains only NCCT NIfTI inputs with unique case IDs. To resume, repeat the command with the same output directory and input identities.

```bash
CUDA_VISIBLE_DEVICES=0 "$PROJECT/scripts/run_inference.sh" \
  --input-file /path/to/case_plain_0000.nii.gz --output-dir "$WORK/single"

CUDA_VISIBLE_DEVICES=0 "$PROJECT/scripts/run_inference.sh" \
  --input-dir /path/to/ncct --output-dir "$WORK/frozen"

GPU0=0 GPU1=1 "$PROJECT/scripts/run_dual_gpu.sh" \
  --input-dir /path/to/ncct --output-dir "$WORK/frozen-dual"
```

The default configuration selects the original frozen weights. A completed full retraining supplies its own `--config "$WORK/retrained/classification/retrained_system.json"` and output directory. Outputs include native-space int16 sCTA, a three-column predictions CSV, and resumable per-case records. The frozen protocol blocks cases with unusable aortic priors.

The formal competition mode accepts `--formal --input-manifest /path/to/private-frozen-inputs.json` with the complete authorized NCCT directory. The same manifest binds local competition packaging.

```bash
"$PROJECT/scripts/verify.sh" --input-dir /path/to/ncct \
  --run-dir "$WORK/frozen" --report "$WORK/frozen-verification.json"
```

For a dual-device run, point `--run-dir` to its output and add `--merge-shards 2`. Add `--trace-components` to inference and `--require-components` to verification to retain V2 and V4 native voxel hashes.

## Model weights

The manifest records three synthesis checkpoints, five complete classifier checkpoints, and two TotalSegmentator checkpoints with their nnU-Net plans and dataset metadata. The training-only FlexiCT-3D initialization is available from the upstream authors at the pinned revision. The frozen task weights are held locally for the audit. Obtain authorized copies and check their size and SHA256 before use. [Weight manifest](weights/manifest.json) · [Third-party notices](THIRD_PARTY_NOTICES.md)

```bash
"$PROJECT/scripts/verify.sh" --weights-only
"$PROJECT/scripts/verify.sh" --weights-only --training-weights
```

The binary files use Git LFS attributes for a future authorized release. Files exceeding GitHub's ordinary Git limit and artifacts pending distribution review are excluded from staging by default. [GitHub file-size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

## Visualization

The two original defense figures illustrate difficult synthesis cases and complementary contributions from the two diagnosis branches. Each panel uses a predefined anonymized validation example.

<p align="center">
  <img src="visualization/figures/困难病例分析.png" width="840" alt="Difficult case analysis">
  <img src="visualization/figures/全局—局部协同诊断的优势.png" width="840" alt="Global–local collaborative diagnosis examples">
</p>

```bash
"$PYTHON" "$PROJECT/visualization/code/render_presentation.py" \
  --manifest /path/to/authorized-figure-inputs.json \
  --font /path/to/NotoSansCJKsc-Regular.otf --output-dir "$WORK/figures"
```

The local figures and their authorized inputs are described in the [visualization guide](visualization/README.md).

## Results and limitations

The local audit compares frozen inference on the 40-case development validation split against archived outputs and the original inference code. The validation cohort also informed model development. A separate local development cohort contributed to historical candidate selection. The competition input queue remained separate and was evaluated under the frozen submission protocol. Full retraining from the authorized data awaits the original V3/V4 fitting provenance. [Reproduction status](audit/reproduction_summary.json)

Aortic segmentation quality affects both the location of synthesis corrections and the features entering the local diagnosis branch. Local HU refinement cannot guarantee fidelity of small vascular structures or patient-specific contrast patterns. The defense cases illustrate the approach on development data. Clinical generalizability requires independent validation.

## Acknowledgements and references

- Olaf Ronneberger, Philipp Fischer and Thomas Brox. “U-Net: Convolutional Networks for Biomedical Image Segmentation.” *MICCAI*, 2015. [DOI](https://doi.org/10.1007/978-3-319-24574-4_28)
- Jakob Wasserthal et al. “TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images.” *Radiology: Artificial Intelligence*, 2023. [DOI](https://doi.org/10.1148/ryai.230024)
- Fabian Isensee, Paul F. Jaeger, Simon A. A. Kohl, Jens Petersen and Klaus H. Maier-Hein. “nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.” *Nature Methods*, 2021. [DOI](https://doi.org/10.1038/s41592-020-01008-z)
- Yuheng Li, Yuan Gao, Haoyu Dong, Yuxiang Lai, Shansong Wang, Mojtaba Safari, James E. Baciak and Xiaofeng Yang. “Universal CT representations from anatomy to disease phenotype through stage-wise pretraining.” *npj Digital Medicine*, 2026. [DOI](https://doi.org/10.1038/s41746-026-03343-5) · [FlexiCT source](https://github.com/ricklisz/FlexiCT)
