# Experiments

## Reproduce the HBW shape-space comparison

How closely can each model represent a measured body when the surface is known? This CPU evaluation fits the shape coefficients and a translation to registered HBW surfaces. Each body model sees the same 10,000 surface points. The other 10,000 points measure error in millimetres, with no additional alignment. The result is averaged over the ten validation subjects.

1. Obtain the validation SMPL-X registrations from HBW and the evaluation point maps from the SHAPY utility download. Use the directory containing the subject-level `.npy` files. [HBW access and SHAPY data setup](https://github.com/muelea/shapy/blob/master/documentation/DATA.md)
2. Obtain neutral SMPL and STAR models with 300 shape directions under their respective licenses. The evaluator accepts the official SMPL pickle or a numeric NPZ with `v_template` and `shapedirs`. [SMPL](https://smpl.is.tue.mpg.de/) · [STAR](https://star.is.tue.mpg.de/)
3. Substitute your local paths and run from the project directory.

```bash
python -m sparsehps.eval_hbw \
  --registrations data/HBW/smplx/val \
  --point-maps data/utility_files/evaluation/eval_point_set \
  --smpl-model third_party/TokenHMR/data/body_models/smpl/SMPL_NEUTRAL.pkl \
  --star-model models/star/neutral/model.npz \
  --output runs/hbw/held_out_points.csv
```

| Shape coefficients | SMPL error ↓ | STAR error ↓ | Subjects with lower STAR error |
| --- | ---: | ---: | ---: |
| 10 | 12.50 mm | **11.89 mm** | 8 / 10 |
| 300 | 4.38 mm | **3.26 mm** | 10 / 10 |

The table uses unconstrained least squares. Add `--beta-bound 4` to constrain each coefficient to the interval [−4, 4]. The CSV contains a row for each subject, model and capacity.

## Image-based results

Estimating a body from a 2D RGB monocular image also depends on the regressor, camera and available image evidence. These are the saved evaluation results for each method. The HBW regressor metric averages images within subjects first. The SSP-3D comparison uses matched fixed-pose silhouette fits with ten coefficients.

| Dataset and metric | SMPL / TokenHMR | Direct STAR | Tokenized STAR |
| --- | ---: | ---: | ---: |
| HBW image regression, surface error ↓ · 701 images, 10 subjects | **27.39 mm** | 31.37 mm | 38.27 mm |
| 3DPW, MPJPE ↓ · 35,515 instances | **71.95 mm** | 73.87 mm | 89.32 mm |
| 3DPW, PA-MPJPE ↓ | **42.61 mm** | 44.55 mm | 45.89 mm |

On SSP-3D, ground-truth silhouette IoU was 0.7545 for SMPL and 0.7547 for STAR across 311 images and 62 subjects. The subject-bootstrap 95% interval for STAR minus SMPL was −0.0015 to +0.0017. This comparison found no clear silhouette advantage. [SSP-3D dataset and annotations](https://github.com/akashsengupta1997/SSP-3D)

## How the thesis trained the STAR regressors

The thesis converted BEDLAM SMPL-X sequences into STAR targets using mesh correspondence and body-model fitting. A 7 mm mean vertex-error threshold retained 16,453 sequences. The image backbone feeds either a direct pose decoder or a token classifier with a pretrained pose tokenizer. Both heads also predict ten STAR shape coefficients and a crop camera. [BEDLAM](https://bedlam.is.tue.mpg.de/) · [BoMoTo](https://github.com/PerceivingSystems/bomoto) · [TokenHMR](https://github.com/saidwivedi/TokenHMR)

The thesis reports 100,000 iterations on four A100 GPUs, batch size 48 and learning rate 5 × 10⁻⁶. Loss weights were 0.05 for 3D joints, 0.01 for 2D joints, 0.001 for pose and 0.0005 for shape. The release provides inference for both trained heads. Repeating the original training run requires the separate training implementation and converted BEDLAM labels. [STAR inference command](../README.md#direct-star-prediction-and-other-workflows)
