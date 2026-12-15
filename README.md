# Aortic Anatomical Prior-Guided CTA Synthesis and Global–Local Collaborative Diagnosis Network

## Introduction

This repository presents our solution for Track 4 of the [ISICDM 2026 Medical Imaging AI Challenge](https://www.imagecomputing.org/isicdm2026/). Given a non-contrast CT (NCCT) volume, the system synthesizes CT angiography (sCTA) and estimates aortic dissection. It combines aortic-prior-guided synthesis with global–local diagnosis.

## Achievement

Team Jianwei Zhimai received the **Excellence Award** in Track 4 of the ISICDM 2026 Medical Imaging AI Challenge.

[Download the defense presentation (PPTX)](docx/ISICDM%202026.pptx).

<p align="center">
  <img src="docx/获奖证书.jpg" width="650" alt="ISICDM 2026 Track 4 Excellence Award certificate">
</p>

## Method Overview

- **Aortic Anatomical Prior-Guided CTA Synthesis.** A 2.5D Residual U-Net synthesizes sCTA from adjacent NCCT slices. TotalSegmentator provides aortic masks that guide 3D dilated residual refinement and localized HU correction.
- **Global–Local Collaborative Diagnosis.** Shared FlexiCT-3D encoders process NCCT and sCTA. HU enhancement-difference fusion enriches global features, while an aortic-local branch pools regional features and learns a residual correction to the global prediction.

## Installation

The verified runtime is Ubuntu 24.04, Python 3.12.3, vendor PyTorch `2.9.0+ppu2.0.0`, and two PPU-ZW810E accelerators. Install the vendor PyTorch build and accelerator driver before project dependencies. Runtime validation covers frozen single- and dual-device inference and selected training checks.

```bash
python3.12 -m venv --system-site-packages /path/to/venv
source /path/to/venv/bin/activate
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
export PROJECT="$PWD"
```

## Data Preparation

Challenge data and labels are not included. Supply authorized paired NCCT and CTA NIfTI volumes with matching case IDs and native geometry, together with a workbook containing case IDs, patient groups, split assignments, and binary labels. Keep patient groups disjoint between training and validation. The [preparation utility](code/datasets/prepare.py) defines the accepted workbook schema.

```text
development/
  train/plain/<id>_plain_0000.nii.gz
  train/enhance/<id>_enhance.nii.gz
  val/plain/<id>_plain_0000.nii.gz
  val/enhance/<id>_enhance.nii.gz
```

```bash
"$PROJECT/scripts/prepare_data.sh" --data /path/to/development \
  --labels /path/to/labels.xlsx --run /path/to/data-run
```

## Training

Training requires authorized prepared data and external run manifests. The V3/V4 synthesis stages require an adaptation plan specifying the original profiles and initialization provenance; see the [plan format](configs/generation/README.md). V5 fitting also requires fixed validation ROI contexts or masks. Complete end-to-end retraining has not been validated.

```bash
# Generation model
"$PROJECT/scripts/train_generation.sh" --data-run /path/to/data-run \
  --run /path/to/generation \
  --adaptation-plan /path/to/adaptation-plan.json \
  --reference-contexts /path/to/validation-roi-contexts

# Classification model using a retrained synthesis configuration
"$PROJECT/scripts/train_classification.sh" --data-run /path/to/data-run \
  --generation-config /path/to/generation/generation_system.json \
  --run /path/to/classification

# Full pipeline, including patient-grouped outer-fold evaluation
"$PROJECT/scripts/train_all.sh" --data-run /path/to/data-run --run /path/to/run \
  --adaptation-plan /path/to/adaptation-plan.json \
  --reference-contexts /path/to/validation-roi-contexts \
  --folds /path/to/folds.json
```

## Inference

Inference accepts NCCT NIfTI volumes, either one case or a directory of cases. Each case produces a native-space int16 sCTA NIfTI and a `predictions.csv` row with `case_id`, `predicted_label`, and `probability`.

```bash
CUDA_VISIBLE_DEVICES=0 "$PROJECT/scripts/run_inference.sh" \
  --input-file /path/to/case_plain_0000.nii.gz --output-dir /path/to/output

CUDA_VISIBLE_DEVICES=0 "$PROJECT/scripts/run_inference.sh" \
  --input-dir /path/to/ncct --output-dir /path/to/output

GPU0=0 GPU1=1 "$PROJECT/scripts/run_dual_gpu.sh" \
  --input-dir /path/to/ncct --output-dir /path/to/output
```

## Model Weights

Frozen submission checkpoints are stored as Git LFS objects. Retrieve the repository-hosted objects with `git lfs install` and `git lfs pull`, then verify file sizes and SHA-256 checksums against the [weight manifest](weights/manifest.json):

```bash
git lfs install
git lfs pull
"$PROJECT/scripts/verify.sh" --weights-only --training-weights
```

The TotalSegmentator checkpoints are also available from the [3 mm](https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset297_TotalSegmentator_total_3mm_1559subj.zip) and [6 mm](https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset298_TotalSegmentator_total_6mm_1559subj.zip) upstream archives. Obtain the FlexiCT-3D training initialization from its [pinned upstream model repository](https://huggingface.co/ricklisz123/FlexiCT-3D/tree/c1193169378523b7aa560c8fa620857f1808cf4e). The manifest records expected sizes, SHA-256 hashes, and per-file distribution conditions; classifier checkpoints are designated for local audit only. The FlexiCT-3D initialization is CC BY-NC-ND 4.0 and may carry original dataset terms. Git LFS access does not grant permission to use or redistribute weights. See [third-party notices](THIRD_PARTY_NOTICES.md) before use.

## Visualization

<p align="center">
  <img src="visualization/figures/困难病例分析.png" width="840" alt="Difficult Case Analysis"><br>
  <em><strong>Difficult Case Analysis.</strong> Representative cases illustrate synthesis behavior in challenging anatomy.</em>
</p>

<p align="center">
  <img src="visualization/figures/全局—局部协同诊断的优势.png" width="840" alt="Advantages of Global–Local Collaborative Diagnosis"><br>
  <em><strong>Advantages of Global–Local Collaborative Diagnosis.</strong> The figure highlights complementary global and aortic-local evidence.</em>
</p>

See the [visualization guide](visualization/README.md) for the rendering code and inputs.

## Acknowledgements

- Olaf Ronneberger, Philipp Fischer, and Thomas Brox. “U-Net: Convolutional Networks for Biomedical Image Segmentation.” *MICCAI*, 2015. [DOI](https://doi.org/10.1007/978-3-319-24574-4_28)
- Jakob Wasserthal et al. “TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images.” *Radiology: Artificial Intelligence*, 2023. [DOI](https://doi.org/10.1148/ryai.230024)
- Fabian Isensee et al. “nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.” *Nature Methods*, 2021. [DOI](https://doi.org/10.1038/s41592-020-01008-z)
- Yuheng Li et al. “Universal CT representations from anatomy to disease phenotype through stage-wise pretraining.” *npj Digital Medicine*, 2026. [DOI](https://doi.org/10.1038/s41746-026-03343-5) · [FlexiCT-3D source](https://github.com/ricklisz/FlexiCT)