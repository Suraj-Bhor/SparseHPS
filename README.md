# SparseHPS — 3D Human Pose and Shape Estimation using Sparse Statistical Body Models

[<img src="docs/figures/globe.svg" width="16" height="16" alt=""> Project website](https://suraj-bhor.github.io/sparsehps/)

SparseHPS estimates a person’s 3D pose and shape from a 2D RGB monocular image. The public demo estimates pose with TokenHMR, segments the person with Sapiens, and refines body shape against the silhouette while accounting for clothing. It saves an OBJ mesh, a visual comparison and fit metrics. The release also supports inference with the direct and tokenized STAR regressors when you supply their checkpoints.

[![Paired SMPL and STAR reconstructions on SSP-3D, 3DPW and HBW](docs/figures/reconstructions.webp)](https://suraj-bhor.github.io/sparsehps/#reconstructions)

## SMPL and STAR in motion

On the left, SMPL and STAR each fit ten shape coefficients to the same SAM 2 person silhouettes from 144 consecutive 3DPW frames. Each fit starts from its own direct regressor and keeps pose and camera fixed. On the right, a controlled experiment rotates only the left knee of a mean-shape body from T-pose to 90° and back.

[![Matched staircase reconstructions beside a single-knee sweep showing SMPL and STAR corrective weights and vertex displacements](docs/figures/stairs-and-knee.gif)](https://suraj-bhor.github.io/sparsehps/#video-demo)

| Left-knee experiment | SMPL | STAR 1.1 |
| --- | ---: | ---: |
| Active corrective blend shapes at T-pose | 0 / 207 | 0 / 93 |
| Active corrective blend shapes at 90° | 4 / 207 | 2 / 93 |
| Vertices with any corrective offset at 90° | 6,890 / 6,890 | 1,149 / 6,890 |
| Vertices with a corrective offset ≥ 0.1 mm at 90° | 6,883 | 1,148 |

STAR’s knee correction reaches **83.3% fewer vertices** in this sweep. Across the entire rotation-dependent corrective basis, **75.1%** of STAR’s coordinate weights are exactly zero, compared with **0.0%** for SMPL. One live weight is shown per model, sin(θ) for SMPL and sin(θ/2) for STAR, where θ is knee flexion. The heat map shows corrective displacement in millimetres before skinning. The bend itself comes from joint rotation and skinning. STAR’s 93 inputs include 92 rotation features and one shape-dependent feature, held at zero here. [Reproduce the knee sweep](docs/experiments.md#measure-pose-corrective-sparsity)

Footage from `downtown_stairs_00`, frames 30–173, by Timo von Marcard and colleagues, ECCV 2018. [3DPW dataset](https://virtualhumans.mpi-inf.mpg.de/3DPW/) · [STAR model](https://star.is.tue.mpg.de/) · [SMPL model](https://smpl.is.tue.mpg.de/)

## HBW results

We measured two things on the ten HBW validation subjects. Given a registered surface, STAR had lower held-out error for 8 of 10 subjects at ten shape coefficients and all ten at 300. For regression from 701 monocular images, SMPL had the lowest subject-averaged error. All values below are mean surface errors in millimetres. Lower is better.

| Evaluation | SMPL | STAR direct | STAR tokenized |
| --- | ---: | ---: | ---: |
| Image regression | **27.39** | 31.37 | 38.27 |

| Registered-surface fit | SMPL | STAR |
| --- | ---: | ---: |
| 10 shape coefficients | 12.50 | **11.89** |
| 300 shape coefficients | 4.38 | **3.26** |

[![Three selected HBW reconstructions showing paired meshes and per-image surface errors](docs/figures/hbw-comparisons.webp)](https://suraj-bhor.github.io/sparsehps/#hbw-examples)

These examples were selected for their improvement with the direct STAR regressor. The tables report the full evaluated set. [Reproduce the shape-space evaluation](docs/experiments.md#reproduce-the-hbw-shape-space-comparison)

## Method

**Learn the STAR regressor.** TokenHMR encodes the person crop and predicts pose, ten STAR shape coefficients and a camera. BoMoTo converts BEDLAM’s SMPL-X annotations into STAR supervision. Training compares the predicted and target keypoints, pose and shape.

![STAR regressor training, from the BEDLAM input and converted target to the supervision losses](docs/figures/star-regression.webp)

**Refine the mesh.** SparseHPS uses a whole-person silhouette and body-part masks to refine orientation, pose and shape with a differentiable renderer. Exposed skin constrains the fit from the inside and the clothed silhouette bounds it from the outside. The quickstart uses Sapiens to produce both masks.

![Silhouette-guided fitting stages and differentiable rendering](docs/figures/shape-fitting.webp)

## 1. Install

Use Linux, Python 3.10, an NVIDIA GPU and a CUDA toolkit compatible with PyTorch. The example uses PyTorch 2.4.1 and CUDA 11.8. PyTorch3D builds a CUDA extension, so check that `nvcc --version` reports the matching toolkit.

```bash
git clone https://github.com/Suraj-Bhor/SparseHPS.git
cd SparseHPS
conda create -n sparsehps python=3.10 -y
conda activate sparsehps
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install "setuptools<81" wheel
python -m pip install --no-build-isolation chumpy==0.70
python -m pip install ninja
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47'
```

## 2. Get the models

**TokenHMR and SMPL.** Register on the TokenHMR project page and accept the applicable licenses. Run the authors’ download script in your local checkout. Its basic-demo bundle supplies the baseline network, tokenizer, mean parameters and body assets, including SMPL-H used by the tokenizer. [TokenHMR registration](https://tokenhmr.is.tue.mpg.de/) · [Upstream setup](https://github.com/saidwivedi/TokenHMR#preparing-data-for-basic-setup-required-for-demo)

```bash
mkdir -p third_party
git clone https://github.com/saidwivedi/TokenHMR.git third_party/TokenHMR
git -C third_party/TokenHMR checkout e4c8577d9934432f99d53f44490e7454989b21f7
(cd third_party/TokenHMR && bash fetch_demo_data.sh)
```

**STAR.** Register on the STAR website, accept its license, and download the neutral STAR 1.1 model. Extract the neutral `model.npz` locally and place it at `models/star/neutral/model.npz`. Install the authors’ Python implementation separately. [STAR registration and downloads](https://star.is.tue.mpg.de/) · [STAR code and terms](https://github.com/ahmedosman/STAR)

```bash
mkdir -p models/star/neutral
python -m pip install --no-deps 'git+https://github.com/ahmedosman/STAR.git@bc6aa8d9be1192ce90d394fdf8898347ec31fe39'
```

**Sapiens.** Download the 1B Goliath segmentation **TorchScript** checkpoint. The code reads its class names from the matching Sapiens checkout. [Sapiens](https://github.com/facebookresearch/sapiens) · [Checkpoint and model terms](https://huggingface.co/facebook/sapiens-seg-1b-torchscript)

```bash
git clone https://github.com/facebookresearch/sapiens.git third_party/sapiens
git -C third_party/sapiens checkout 282497982a100cb99d78f154459195427684190d
mkdir -p models/sapiens
curl --fail --location --retry 3 \
  https://huggingface.co/facebook/sapiens-seg-1b-torchscript/resolve/main/sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2 \
  --output models/sapiens/seg-1b.pt2
```

## 3. Fit your first 2D RGB monocular image

Start with a single, full-body person centered in the image. Replace the filename below with your own. For an uncropped image, append `--box LEFT TOP RIGHT BOTTOM` to the prediction command using the person’s bounding box in original-image pixels. Run from the SparseHPS directory.

```bash
python -m sparsehps.predict --image path/to/person.jpg
python -m sparsehps.masks --sapiens-model models/sapiens/seg-1b.pt2
python -m sparsehps.fit --body-model star --betas-init convert --num-betas 10 \
  --star-model-path models/star/neutral/model.npz --iters 100
```

Open `runs/demo/fit_v2_out/star_convert/person_panel.png` to inspect the alignment, or load `person_final.obj` from the same directory into Blender. `person_fit.json` contains the initial and final silhouette scores. Use `--base-dir runs/another-image` consistently on all three commands for another image. To refit an existing output with different settings, pass `--overwrite` or choose a new `--output-dir`.

The demo holds pose and camera fixed while fitting shape. Add `--pose-iters 100` to refine root orientation and body pose before shape fitting. For a matched SMPL baseline, run the same fitter with `--body-model smpl --betas-init tokenhmr --num-betas 10 --iters 100`. For the 300-coefficient comparisons, use licensed models with all 300 shape directions.

## Direct STAR prediction and other workflows

- **STAR regressors.** The direct and tokenized checkpoints are separate from the public TokenHMR baseline. With your own authorized copy of a STAR checkpoint and its matching YAML configuration, run the command below. It writes 72 pose values, ten shape coefficients, crop camera parameters and 6,890 vertices in metres into `runs/direct/npz/person_0_output.npz`. Follow with the mask and fitting commands using `--base-dir runs/direct` and `--betas-init star` for direct STAR initialization.
- **HULK and SAM 2.** See the checkpoint names, download commands, mask convention and optional SAM 2.1 refinement in the [segmentation guide](docs/segmentation.md).
- **Evaluations.** See the [experiment guide](docs/experiments.md) for HBW shape-space evaluation and the STAR regressor training setup.

```bash
python -m sparsehps.predict --head star --image path/to/person.jpg \
  --checkpoint checkpoints/star.ckpt --config checkpoints/model_config.yaml \
  --star-model-path models/star/neutral/model.npz --base-dir runs/direct
```

The inference command also accepts a network-only `model.safetensors` via `--checkpoint`. It loads the initialization values from your local TokenHMR download. Both variants require the matching YAML and separately licensed neutral STAR model. The tokenized head also uses the upstream pose tokenizer.

SMPL, SMPL-H, SMPL-X, STAR, network checkpoints and dataset images are obtained separately under their owners’ terms. The source checkout contains no body model parameters, template meshes or trained weights.

## Acknowledgments

SparseHPS builds on [TokenHMR](https://github.com/saidwivedi/TokenHMR), [STAR](https://github.com/ahmedosman/STAR), [SMPL](https://smpl.is.tue.mpg.de/), [SMPL-X](https://github.com/vchoutas/smplx), [PyTorch](https://github.com/pytorch/pytorch) and [PyTorch3D](https://github.com/facebookresearch/pytorch3d). The silhouette and part-based fitting draws on [Differentiable Semantic Rendering](https://dsr.is.tue.mpg.de/). Segmentation uses [Sapiens](https://github.com/facebookresearch/sapiens), [HULK](https://github.com/OpenGVLab/Hulk) and [SAM 2](https://github.com/facebookresearch/sam2). TokenHMR builds on [4D Humans](https://github.com/shubham-goel/4D-Humans), [ViTPose](https://github.com/ViTAE-Transformer/ViTPose) and [T2M-GPT](https://github.com/Mael-zys/T2M-GPT).

We trained the STAR regressors on [BEDLAM](https://bedlam.is.tue.mpg.de/) with [BoMoTo](https://github.com/PerceivingSystems/bomoto) conversion, and evaluated on [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/), [SSP-3D](https://github.com/akashsengupta1997/SSP-3D) and [HBW / SHAPY](https://github.com/muelea/shapy). Mask encoding uses the [COCO API](https://github.com/cocodataset/cocoapi). Please cite the upstream projects and datasets you use.

## Contact

For code questions, contact [Suraj Vishwas Bhor](https://suraj-bhor.github.io/) at [suraj.bhor@tuebingen.mpg.de](mailto:suraj.bhor@tuebingen.mpg.de).

For commercial licensing and questions about business applications, contact [ps-licensing@tue.mpg.de](mailto:ps-licensing@tue.mpg.de).

## Citation

Use the first entry to cite the project and code, and the second to cite the research report.

```bibtex
@misc{bhor2025poseProject,
  author = {Bhor, Suraj Vishwas and Dwivedi, Sai Kumar and
            Brandt, Holger and Black, Michael J.},
  title  = {{3D Human Pose and Shape Estimation using Sparse Statistical Body Models}},
  year   = {2025},
  url    = {https://suraj-bhor.github.io/sparsehps/}
}

@misc{bhor2025pose,
  author = {Bhor, Suraj Vishwas},
  title  = {{3D Human Pose and Shape Estimation using Sparse Statistical Body Models}},
  howpublished = {University of T{\"u}bingen},
  year   = {2025}
}
```
