# Segmentation models

The fitter consumes two aligned 256 × 256 masks per person. The first is the whole-person silhouette. The second marks minimally clothed body regions, including visible limbs, face and hair. The clothing region is the person silhouette minus that second mask. All masks must use the exact square crop written by `sparsehps.predict`.

## Sapiens

Use the Goliath 1B segmentation TorchScript weights and class definitions from the [README setup](../README.md#2-get-the-models). The command `python -m sparsehps.masks --sapiens-model models/sapiens/seg-1b.pt2` predicts both masks. This is the backend used in the reproduced SSP-3D shape-fitting experiment. [Official Sapiens lite guide](https://github.com/facebookresearch/sapiens/tree/main/lite) · [TorchScript checkpoint](https://huggingface.co/facebook/sapiens-seg-1b-torchscript/tree/main)

## HULK

We used HULK to produce body-part masks for silhouette fitting. Use the authors’ HULK environment for inference. Its release includes separate task checkpoints. Task 17 is LIP parsing, and task 19 is H36M parsing. Choose the task matching the configuration and label vocabulary you use. The authors also require BERT under `experiments/release/`. [HULK installation and evaluation](https://github.com/OpenGVLab/Hulk) · [Task configuration](https://github.com/OpenGVLab/Hulk/blob/main/experiments/release/Hulk_vit-B.yaml) · [Official checkpoints](https://huggingface.co/OpenGVLab/Hulk/tree/main/Pretrain)

```bash
git clone https://github.com/OpenGVLab/Hulk.git third_party/Hulk
python -m pip install huggingface_hub
HULK_DIR=third_party/Hulk/experiments/release
mkdir -p "$HULK_DIR/checkpoints/Hulk_vit-B"
curl --fail --location --retry 3 \
  https://huggingface.co/OpenGVLab/Hulk/resolve/main/Pretrain/ckpt_task17_iter_newest.pth.tar \
  --output "$HULK_DIR/checkpoints/Hulk_vit-B/ckpt_task17_iter_newest.pth.tar"
hf download google-bert/bert-base-uncased --local-dir "$HULK_DIR/bert-base-uncased"
```

Run the matching parser on `runs/demo/crops/person_0_patch.png`. Save two grayscale PNGs with values 0 (background) and 255 (foreground). Use the union of person classes for `person.png`; map exposed body classes to `skin.png` using the vocabulary of your chosen HULK task. The mask importer also accepts manually prepared masks, which is useful when checking a difficult fit.

```bash
python -m sparsehps.masks --base-dir runs/demo --person-mask person.png --skin-mask skin.png
```

## SAM 2

SAM 2.1 can refine the whole-person silhouette. The SparseHPS adapter derives a box prompt from the current foreground, segments the square crop, and clips the skin mask to the resulting silhouette. SAM 2 does not supply clothing classes. Use a separate environment matching the current upstream PyTorch/CUDA requirements if needed. Install OpenCV, pycocotools and NumPy there to run the adapter. [Installation and checkpoint list](https://github.com/facebookresearch/sam2#installation) · [Official checkpoint script](https://github.com/facebookresearch/sam2/blob/main/checkpoints/download_ckpts.sh)

```bash
git clone https://github.com/facebookresearch/sam2.git third_party/sam2
python -m pip install -e third_party/sam2
mkdir -p models/sam2
curl --fail --location --retry 3 \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  --output models/sam2/sam2.1_hiera_large.pt
python -m sparsehps.masks --sapiens-model models/sapiens/seg-1b.pt2 \
  --sam2-model models/sam2/sam2.1_hiera_large.pt
```

In a separate environment, replace the Sapiens argument with `--person-mask person.png --skin-mask skin.png` if you already exported aligned masks.
