"""Predict a body from one person box. Writes the crop, pose and camera used by the fitter."""

import argparse
import os
import sys
import types
from pathlib import Path


def configure_upstream(root):
    # Load inference modules from the user's upstream installation. Importing
    # its training package would also initialize Lightning and logging tools.
    sys.path[:0] = [str(root / "tokenhmr"), str(root)]
    for name in ("models", "datasets", "utils"):
        package = types.ModuleType("lib." + name)
        package.__path__ = [str(root / "tokenhmr/lib" / name)]
        sys.modules[package.__name__] = package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--box",
        type=float,
        nargs=4,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="full-image pixel coordinates; default: the entire image (one person)",
    )
    parser.add_argument("--upstream", type=Path, default=Path("third_party/TokenHMR"))
    parser.add_argument("--base-dir", type=Path, default=Path("runs/demo"))
    parser.add_argument("--name", default="person")
    parser.add_argument(
        "--head",
        choices=("smpl", "star"),
        default="smpl",
        help="public TokenHMR initialization or trained STAR checkpoint",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--star-model-path", type=Path, help="licensed neutral STAR archive"
    )
    args = parser.parse_args()
    if args.head == "star" and not all(
        (args.checkpoint, args.config, args.star_model_path)
    ):
        parser.error(
            "--head star requires --checkpoint, --config and --star-model-path"
        )
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("--name must be a single filename stem")
    import cv2
    import numpy as np
    import torch
    import yaml
    from yacs.config import CfgNode

    root, image, dest = [
        p.resolve() for p in (args.upstream, args.image, args.base_dir)
    ]
    checkpoint = (
        args.checkpoint or root / "data/checkpoints/tokenhmr_model_latest.ckpt"
    ).resolve()
    config = (args.config or root / "data/checkpoints/model_config.yaml").resolve()
    star_file = args.star_model_path.resolve() if args.star_model_path else None
    for p in (image, config, checkpoint, root / "tokenhmr/lib/models/backbones/vit.py"):
        if not p.is_file():
            parser.error(f"Missing file: {p}")
    pixels = cv2.imread(str(image))
    if pixels is None:
        parser.error(f"Could not decode {image}")
    box = np.array(
        args.box if args.box else [0, 0, pixels.shape[1], pixels.shape[0]],
        dtype=np.float32,
    )
    if not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        parser.error("--box must be finite and have positive width and height")
    if not torch.cuda.is_available():
        parser.error("This demo requires a CUDA-enabled PyTorch installation")
    configure_upstream(root)
    os.chdir(root)  # Upstream config paths are relative to its checkout.
    from lib.datasets.vitdet_dataset import ViTDetDataset
    from lib.models.backbones import create_backbone
    from lib.models.heads import build_smpl_head

    cfg = CfgNode(yaml.safe_load(config.read_text()))
    if "BBOX_SHAPE" not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    if args.head == "star":
        if cfg.MODEL.STAR_HEAD.TYPE not in ("transformer_decoder", "token"):
            parser.error(
                "Expected a direct or tokenized STAR checkpoint with its matching config"
            )
        cfg.MODEL.SMPL_HEAD = cfg.MODEL.STAR_HEAD.clone()
    cfg.freeze()
    backbone, head = create_backbone(cfg, load_weights=False), build_smpl_head(cfg)
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(checkpoint))
        # Recover initialization buffers from the local licensed TokenHMR bundle.
        for key in ("init_body_pose", "init_betas", "init_cam"):
            state[args.head + "_head." + key] = getattr(head, key)
    else:
        # Official Lightning checkpoint files may contain non-tensor metadata.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)[
            "state_dict"
        ]
    for module, prefix in ((backbone, "backbone."), (head, args.head + "_head.")):
        module.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
            strict=True,
        )
        module.cuda().eval()
    del state
    patch = ViTDetDataset(cfg, pixels, box[None])[0]["img"]
    with torch.inference_mode():
        params, camera, _ = head(backbone(torch.from_numpy(patch).unsqueeze(0).cuda()))
        matrices = (
            torch.cat((params["global_orient"], params["body_pose"]), dim=1)[0]
            .cpu()
            .numpy()
        )
        pose = np.stack([cv2.Rodrigues(r)[0].ravel() for r in matrices]).astype(
            np.float32
        )
        betas = params["betas"][0].cpu().numpy()
        scale, tx, ty = camera[0].cpu().numpy()
        camera_t = np.array(
            [
                tx,
                ty,
                2 * cfg.EXTRA.FOCAL_LENGTH / (cfg.MODEL.IMAGE_SIZE * scale + 1e-9),
            ],
            dtype=np.float32,
        )
        if (
            not np.isfinite(pose).all()
            or not np.isfinite(betas).all()
            or not np.isfinite(camera_t).all()
        ):
            raise ValueError("Nonfinite prediction")
        if args.head == "star":
            from star.config import cfg as body_cfg
            from star.pytorch.star import STAR

            body_cfg.path_neutral_star = str(star_file)
            body = STAR(gender="neutral", num_betas=10).cuda()
            vertices = (
                body(
                    torch.from_numpy(pose.reshape(1, 72)).cuda(),
                    params["betas"],
                    torch.zeros((1, 3), device="cuda"),
                )[0]
                .cpu()
                .numpy()
            )
    rgb = (
        np.rint(
            (patch.transpose(1, 2, 0) * cfg.MODEL.IMAGE_STD + cfg.MODEL.IMAGE_MEAN)
            * 255
        )
        .clip(0, 255)
        .astype("uint8")
    )
    (dest / "npz").mkdir(parents=True, exist_ok=True)
    (dest / "crops").mkdir(exist_ok=True)
    if not cv2.imwrite(
        str(dest / "crops" / f"{args.name}_0_patch.png"),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
    ):
        raise OSError("Could not save crop")
    result = dict(
        smpl_global_orient_aa=pose[0],
        smpl_body_pose_aa=pose[1:],
        pred_betas=betas,
        pred_cam_t=camera_t,
        crop_camera=np.array([scale, tx, ty]),
        head=args.head,
    )
    if args.head == "star":
        result["vertices_m"] = vertices
    output = dest / "npz" / f"{args.name}_0_output.npz"
    np.savez(output, **result)
    print(output)


if __name__ == "__main__":
    main()
