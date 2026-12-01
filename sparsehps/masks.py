"""Generate crop-aligned fitting masks using Sapiens, optionally refined with SAM 2."""

import argparse
import json
import runpy
from pathlib import Path


SKIN_LABELS = (
    "Face_Neck",
    "Hair",
    "Torso",
    "Left_Upper_Arm",
    "Right_Upper_Arm",
    "Left_Lower_Arm",
    "Right_Lower_Arm",
    "Left_Hand",
    "Right_Hand",
    "Left_Upper_Leg",
    "Right_Upper_Leg",
    "Left_Lower_Leg",
    "Right_Lower_Leg",
    "Left_Foot",
    "Right_Foot",
    "Lower_Lip",
    "Upper_Lip",
    "Lower_Teeth",
    "Upper_Teeth",
    "Tongue",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path("runs/demo"))
    parser.add_argument("--name", default="person")
    parser.add_argument("--sapiens-model", type=Path)
    parser.add_argument(
        "--sapiens-repo", type=Path, default=Path("third_party/sapiens")
    )
    parser.add_argument(
        "--sam2-model", type=Path, help="optional SAM 2.1 Hiera Large checkpoint"
    )
    parser.add_argument(
        "--skin-mask",
        type=Path,
        help="external 256×256 foreground-white minimal-clothing mask",
    )
    parser.add_argument(
        "--person-mask",
        type=Path,
        help="external 256×256 foreground-white whole-person mask",
    )
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("--name must be a filename stem")
    import cv2
    import numpy as np
    import torch
    from pycocotools import mask as coco

    crop = args.base_dir / "crops" / f"{args.name}_0_patch.png"
    bgr = cv2.imread(str(crop))
    if bgr is None or bgr.shape[:2] != (256, 256):
        parser.error(f"Expected a 256×256 prediction crop at {crop}")

    def supplied(path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (256, 256):
            parser.error(f"Expected a crop-aligned 256×256 mask at {path}")
        return image > 0

    if args.person_mask and args.skin_mask:
        full, skin = supplied(args.person_mask), supplied(args.skin_mask)
    else:
        if not args.sapiens_model or not args.sapiens_model.is_file():
            parser.error(
                "Provide --sapiens-model or both --person-mask and --skin-mask"
            )
        classes = runpy.run_path(
            str(args.sapiens_repo / "lite/demo/classes_and_palettes.py")
        )["GOLIATH_CLASSES"]
        rgb = cv2.cvtColor(cv2.resize(bgr, (768, 1024)), cv2.COLOR_BGR2RGB).astype(
            np.float32
        )
        rgb = (rgb - np.array([123.5, 116.5, 103.5], np.float32)) / np.array(
            [58.5, 57, 57.5], np.float32
        )
        inp = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).cuda()
        model = torch.jit.load(str(args.sapiens_model), map_location="cuda").eval()
        with torch.inference_mode():
            logits = torch.nn.functional.interpolate(
                model(inp), size=(256, 256), mode="bilinear", align_corners=False
            )
            labels = logits[0].argmax(dim=0).cpu().numpy()
        full = labels != classes.index("Background")
        skin = np.isin(labels, [classes.index(name) for name in SKIN_LABELS])
        if args.person_mask:
            full = supplied(args.person_mask)
        if args.skin_mask:
            skin = supplied(args.skin_mask)
        del model, inp, logits
    if not full.any():
        parser.error("No person was found in the crop")
    if args.sam2_model:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        rows, columns = np.nonzero(full)
        box = np.array([columns.min(), rows.min(), columns.max(), rows.max()])
        predictor = SAM2ImagePredictor(
            build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(args.sam2_model))
        )
        with torch.inference_mode():
            predictor.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            masks, scores, _ = predictor.predict(box=box, multimask_output=True)
            full = masks[scores.argmax()].astype(bool)
    if not full.any():
        parser.error("Empty person mask")
    skin &= full
    for folder, suffix, mask in (
        ("binary_masks", "binary", skin),
        ("clothing_masks", "clothing", full & ~skin),
    ):
        directory = args.base_dir / folder
        directory.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(
            str(directory / f"{args.name}_{suffix}_mask.png"),
            mask.astype(np.uint8) * 255,
        ):
            raise OSError("Could not write mask")
    sam_file = args.base_dir / "sam/sam_results.json"
    sam_file.parent.mkdir(parents=True, exist_ok=True)
    records = json.loads(sam_file.read_text()) if sam_file.exists() else {}
    rle = coco.encode(np.asfortranarray(full.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    records[crop.name] = {"annotations": [{"segmentation": rle}]}
    sam_file.write_text(json.dumps(records))
    print(sam_file)


if __name__ == "__main__":
    main()
