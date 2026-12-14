# Third-party notices

## CTA synthesis

The generator and refiner implementations were recovered from the challenge team's synthesis repository. The linked revision records the transferred V5 training recipe and the nested V3/V4 blending rules. Public redistribution of the challenge team's code and frozen synthesis weights awaits author authorization. [Synthesis source revision](https://github.com/Estrella-yun/ISICDM-2026-Challenge-4/tree/f67509964336207797cf3bbd5a1b903d8751e50e)

## FlexiCT-3D and DINOv3

The retained FlexiCT backbone uses the upstream MIT notice. Source files derived from DINOv3 retain their upstream copyright and license headers. The corresponding agreements accompany the code. [FlexiCT source](https://github.com/ricklisz/FlexiCT) · [MIT notice](code/classification/flexi_ct/LICENSE) · [DINOv3 agreement](code/classification/flexi_ct/LICENSE-DINOv3.md)

The upstream FlexiCT-3D initialization is published under CC BY-NC-ND 4.0 and may carry original dataset terms. Obtain the original `model.safetensors` from its pinned revision and verify it before training. The frozen task-specific classifier checkpoints contain the fine-tuned backbone. Their internal metadata and the rights to distribute the fine-tuned weights require review before release. [Pinned initialization](https://huggingface.co/ricklisz123/FlexiCT-3D/tree/c1193169378523b7aa560c8fa620857f1808cf4e) · [Weight manifest](weights/manifest.json)

## TotalSegmentator and nnU-Net

The `total` task is listed upstream under Apache-2.0. Download Dataset297 and Dataset298 from the v2.0.0 weight release and place the extracted directories under `weights/totalsegmentator`. The manifest identifies the exact fold and pins the checkpoint, dataset, and plans files. TotalSegmentator and nnU-Net code are installed from their original Python distributions. [TotalSegmentator license](weights/totalsegmentator/LICENSE-TotalSegmentator.txt) · [Upstream task list](https://github.com/wasserth/TotalSegmentator) · [nnU-Net license](environment/LICENSE-nnUNet.txt)

## Presentation font

The original figure renderer uses Noto Sans CJK SC Regular 2.004 under the SIL Open Font License. Supply the font file from upstream at render time. [Noto CJK releases](https://github.com/notofonts/noto-cjk/releases/tag/Sans2.004)

The project authors will determine the license for the surrounding challenge code and original artifacts.
