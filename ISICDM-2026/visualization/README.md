# Defense figure reproduction

The two original 3840 × 2160 PNGs are stored in `figures/`. The difficult-case page uses F01 and F02. The global–local collaboration page uses S03 and F03. Only anonymous figure aliases appear on the rendered pages. The files contain derived validation imagery and remain local pending release approval.

Supply a private JSON manifest with a `cases` array containing the four aliases exactly once. All image paths can be absolute or relative to the manifest.

| Per-case key | Authorized input |
| --- | --- |
| `case_id` | One of F01, F02, S03 or F03 |
| `ncct`, `cta`, `scta` | Registered native-space NIfTI images |
| `reference_context` or `reference_mask` | Fixed evaluation ROI context NPZ or CTA-derived aorta NIfTI mask |
| `prior` | NCCT-derived prior in NPZ format with `mask` and `affine`, or a mask NIfTI |
| `true_label` | Authorized binary development label |
| `p_global`, `p_local_aorta`, `p_final` | Frozen branch and collaborative probabilities |
| Optional audit fields | `roi_mae_hu`, `roi_psnr_db`, `roi_ssim`, `representative_e07_slice` and `mechanism_e07_slice` |

The rendering code resamples onto the fixed evaluation lattice, crops a physical 92 mm field around the aorta and overlays the NCCT-derived aorta contour. It preserves the 800 HU window width, 200 HU level and shared absolute-error scale of 0 to 419.947456 HU. F01 and F02 show the slices with maximum ROI MAE. S03 and F03 show slices closest to each case's median ROI MAE. The original protocol first considers slices with at least 100 ROI voxels.

```bash
"$PYTHON" "$PROJECT/visualization/code/render_presentation.py" \
  --manifest /path/to/authorized-figure-inputs.json \
  --font /path/to/NotoSansCJKsc-Regular.otf --output-dir "$WORK/figures"
```

Use upstream Noto Sans CJK SC Regular 2.004 with SHA256 `2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b` and the pinned plotting environment. The renderer also uses Liberation Serif for numeric labels. [Noto Sans CJK font file](https://github.com/notofonts/noto-cjk/blob/Sans2.004/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf)

Both regenerated PNGs matched the defense originals by decoded pixels and SHA256.

| Figure | SHA256 |
| --- | --- |
| [Difficult case analysis](figures/困难病例分析.png) | `1f7bb02198e2cb11c1209a53b843b30f3fe32ad5dc58559db9fd5ffa3bd4c3bb` |
| [Global–local collaboration](figures/全局—局部协同诊断的优势.png) | `1f88e99e63ee501d9218dfaf01f6bb2fa1b6710b595e4dccd1bc81015e33d24a` |
