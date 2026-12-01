"""Fit SMPL or STAR shape to a fixed-pose person crop with differentiable silhouette losses."""

import argparse
import json
import os
import random
from pathlib import Path
import time

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import smplx
from scipy.ndimage import distance_transform_edt
from pytorch3d.renderer import (
    BlendParams,
    HardPhongShader,
    MeshRasterizer,
    MeshRenderer,
    PointLights,
    RasterizationSettings,
    SoftSilhouetteShader,
    TexturesVertex,
)
from pytorch3d.structures import Meshes

from .fitting_utils import (
    create_weak_perspective_camera,
    compute_iou,
    decode_sam_mask,
    load_sam_masks,
)

# Convert the posed body vertices to renderer coordinates.
ROT = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
N_SMPL_VERTS = 6890
N_SMPL_FACES = 13776
LOG2 = float(np.log(2.0))


# --------------------------------------------------------------------------- args


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    base = "runs/demo"

    io = p.add_argument_group("io")
    io.add_argument("--base-dir", default=base)
    io.add_argument("--npz-dir", default=None)
    io.add_argument("--crop-dir", default=None)
    io.add_argument("--sam-json", default=None)
    io.add_argument(
        "--binary-mask-dir",
        default=None,
        help="minimal-clothing (skin) masks, <NAME>_binary_mask.png",
    )
    io.add_argument(
        "--clothing-mask-dir",
        default=None,
        help="clothing band, <NAME>_clothing_mask.png; derived as full & ~skin if absent",
    )
    io.add_argument(
        "--ref-dir", default=None, help="its sub-directories name the images to fit"
    )
    io.add_argument(
        "--names",
        nargs="*",
        default=None,
        help="explicit image names (overrides --ref-dir)",
    )
    io.add_argument(
        "--shard", type=int, default=0, help="this shard's index, 0 .. --n-shards-1"
    )
    io.add_argument(
        "--n-shards",
        type=int,
        default=1,
        help="split the resolved name list across N shards; 1 (the default) fits every "
        "name and leaves the run bit-identical to a run without these flags",
    )
    io.add_argument(
        "--output-dir",
        default=None,
        help="default: <base>/fit_v2_out/<body-model>_<betas-init>",
    )
    io.add_argument(
        "--overwrite",
        action="store_true",
        help="refit images that already have a fit json",
    )

    mdl = p.add_argument_group("model")
    mdl.add_argument("--body-model", choices=["smpl", "star"], default="smpl")
    mdl.add_argument(
        "--smpl-model-path", default="third_party/TokenHMR/data/body_models"
    )
    mdl.add_argument(
        "--star-model-path",
        default=None,
        help="override star.config.cfg.path_neutral_star",
    )
    mdl.add_argument("--gender", default="neutral")
    mdl.add_argument(
        "--num-betas",
        type=int,
        default=10,
        help="number of shape coefficients to optimize",
    )
    mdl.add_argument(
        "--betas-init",
        choices=["zeros", "tokenhmr", "convert", "star"],
        default="tokenhmr",
    )
    mdl.add_argument("--convert-iters", type=int, default=500)
    mdl.add_argument("--convert-lr", type=float, default=0.05)

    ren = p.add_argument_group("renderer")
    ren.add_argument("--image-size", type=int, default=256)
    ren.add_argument("--focal-length", type=float, default=5000.0)
    ren.add_argument("--sigma", type=float, default=1e-4)
    ren.add_argument("--gamma", type=float, default=1e-4)
    ren.add_argument("--faces-per-pixel", type=int, default=50)

    # The three data terms carry equal weight; the common factor is set so the data gradient at
    # the initialisation (~0.007 per unit weight, measured by --verify step [4]) balances the
    # prior's 2*lambda*|beta - beta_init| at a displacement of order one beta unit. The prior
    # therefore binds at the scale of TokenHMR's own betas (||beta|| ~ 2.5-3), not at 19.
    ls = p.add_argument_group("losses")
    ls.add_argument(
        "--w-inner",
        type=float,
        default=20.0,
        help="log-cosh Dice, skin mask must be covered by the render",
    )
    ls.add_argument(
        "--w-outer",
        type=float,
        default=20.0,
        help="log-cosh Dice, render must stay inside the full-body mask",
    )
    ls.add_argument(
        "--w-dt", type=float, default=20.0, help="asymmetric distance-transform term"
    )
    ls.add_argument(
        "--lambda-beta", type=float, default=0.1, help="lambda * ||beta - beta_init||^2"
    )
    ls.add_argument(
        "--beta-clamp",
        type=float,
        default=4.0,
        help="hard |beta| clamp after each step",
    )
    ls.add_argument(
        "--dt-reward-region",
        choices=["clothing", "fullbody"],
        default="clothing",
        help="where the inside-the-outline reward of the DT term applies",
    )
    ls.add_argument(
        "--dt-norm",
        choices=["shared", "separate"],
        default="shared",
        help="shared: both distance transforms scaled by max(inside_dt), so a pixel just "
        "outside the outline is penalised on the same length scale as the reward "
        "for depth inside it. separate uses independent scales, whose "
        "independent normalisation makes the outside penalty ~7x too weak.",
    )
    ls.add_argument("--dt-outside-penalty", type=float, default=1.0)

    opt = p.add_argument_group("optimisation")
    opt.add_argument(
        "--pose-iters",
        type=int,
        default=0,
        help="steps per optional orientation and body-pose stage before fitting shape",
    )
    opt.add_argument("--iters", type=int, default=1000)
    opt.add_argument("--lr", type=float, default=0.01)
    opt.add_argument("--lr-factor", type=float, default=0.5)
    opt.add_argument("--lr-patience", type=int, default=100)
    opt.add_argument(
        "--iou-patience",
        type=int,
        default=200,
        help="stop when full-body IoU has not improved for this many iterations",
    )
    opt.add_argument("--iou-min-delta", type=float, default=1e-4)
    opt.add_argument("--iou-target", type=float, default=0.98)
    opt.add_argument("--log-every", type=int, default=100)

    ver = p.add_argument_group("verification")
    ver.add_argument(
        "--verify",
        action="store_true",
        help="topology + gradient + STAR checks, then exit without fitting",
    )
    ver.add_argument(
        "--gradcheck-betas",
        type=int,
        default=6,
        help="how many beta components to finite-difference (0 disables the gate)",
    )
    ver.add_argument("--gradcheck-eps", type=float, default=0.05)
    ver.add_argument(
        "--gradcheck-min-cos",
        type=float,
        default=0.0,
        help="abort the run if cos(analytic, finite-difference) falls below this",
    )

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    for key, subpath in dict(
        npz_dir="npz",
        crop_dir="crops",
        sam_json="sam/sam_results.json",
        binary_mask_dir="binary_masks",
        clothing_mask_dir="clothing_masks",
    ).items():
        if getattr(args, key) is None:
            setattr(args, key, str(Path(args.base_dir) / subpath))
    if (
        args.pose_iters < 0
        or args.iters < 1
        or args.convert_iters < 1
        or args.log_every < 1
    ):
        p.error(
            "iteration counts and logging interval must be positive (--pose-iters may be zero)"
        )
    if args.num_betas < 1 or args.faces_per_pixel < 1:
        p.error("--num-betas and --faces-per-pixel must be positive")
    if args.image_size != 256:
        p.error("the prediction crops and camera calibration require --image-size 256")
    if (args.body_model == "star" or args.verify) and not args.star_model_path:
        p.error("--star-model-path must point to your licensed STAR model.npz")
    return args


# --------------------------------------------------------------------------- body models


class SmplWrapper:
    """SMPL at a fixed pose, parameterised by betas only."""

    name = "smpl"

    def __init__(self, model_path, gender, num_betas, device):
        self.model = smplx.create(
            model_path,
            model_type="smpl",
            gender=gender,
            use_face_contour=False,
            num_betas=num_betas,
            ext="npz",
        ).to(device)
        if self.model.shapedirs.shape[-1] != num_betas:
            raise ValueError(
                f"{self.name} model has only {self.model.shapedirs.shape[-1]} shape directions"
            )
        self.num_betas = num_betas
        self.device = device
        self.faces_np = np.asarray(self.model.faces, dtype=np.int64)
        self.faces = torch.tensor(self.faces_np, device=device)

    def set_pose(self, pose_24x3):
        self.pose = pose_24x3.reshape(1, 72)

    def __call__(self, betas):
        return self.model(
            body_pose=self.pose[:, 3:], global_orient=self.pose[:, :3], betas=betas
        ).vertices

    def tpose(self, betas):
        z = torch.zeros(1, 3, device=self.device)
        return self.model(
            body_pose=torch.zeros(1, 69, device=self.device),
            global_orient=z,
            betas=betas,
        ).vertices


class StarWrapper:
    """STAR at a fixed pose, parameterised by betas only. Same topology as SMPL."""

    name = "star"

    def __init__(self, model_path, gender, num_betas, device):
        from star.config import cfg

        if model_path is not None:
            cfg.path_neutral_star = model_path
            cfg.path_male_star = model_path
            cfg.path_female_star = model_path
        from star.pytorch.star import STAR

        # STAR registers torch.cuda.FloatTensor buffers, so it only constructs on a GPU.
        assert torch.cuda.is_available(), "STAR requires CUDA to construct"
        self.model = STAR(gender=gender, num_betas=num_betas).to(device)
        if self.model.shapedirs.shape[-1] != num_betas:
            raise ValueError(
                f"{self.name} model has only {self.model.shapedirs.shape[-1]} shape directions"
            )
        self.num_betas = num_betas
        self.device = device
        self.faces_np = np.asarray(self.model.f, dtype=np.int64)
        self.faces = torch.tensor(self.faces_np, device=device)
        self.trans = torch.zeros(1, 3, device=device)

    def set_pose(self, pose_24x3):
        self.pose = pose_24x3.reshape(1, 72)

    def __call__(self, betas):
        # positional (pose, betas, trans); returns the vertex tensor directly
        return self.model(self.pose, betas, self.trans)

    def tpose(self, betas):
        return self.model(torch.zeros(1, 72, device=self.device), betas, self.trans)


def build_body_model(args, device):
    if args.body_model == "smpl":
        m = SmplWrapper(args.smpl_model_path, args.gender, args.num_betas, device)
    else:
        m = StarWrapper(args.star_model_path, args.gender, args.num_betas, device)
    assert m.faces_np.shape == (N_SMPL_FACES, 3), f"{m.name}: {m.faces_np.shape} faces"
    return m


# --------------------------------------------------------------------------- rendering


def make_cameras(cam_t, image_size, focal_length, device):
    """Build the crop camera from the predicted translation."""
    return create_weak_perspective_camera(
        cam_t, (image_size, image_size), focal_length=focal_length, device=device
    )


def soft_renderer(cameras, args, device):
    """Differentiable silhouette. blur_radius/faces_per_pixel per the gradient diagnosis."""
    blur = float(np.log(1.0 / args.sigma - 1.0) * args.sigma)
    raster = RasterizationSettings(
        image_size=args.image_size,
        blur_radius=blur,
        faces_per_pixel=args.faces_per_pixel,
        perspective_correct=False,
        clip_barycentric_coords=False,
        cull_backfaces=False,
    )
    return MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster),
        shader=SoftSilhouetteShader(
            blend_params=BlendParams(sigma=args.sigma, gamma=args.gamma)
        ),
    ), blur


def metric_renderer(cameras, args, device):
    """Non-differentiable silhouette used for every reported IoU.

    Use one face per pixel, zero blur and a 0.5 threshold.
    """
    raster = RasterizationSettings(
        image_size=args.image_size,
        blur_radius=0.0,
        faces_per_pixel=1,
        perspective_correct=False,
        clip_barycentric_coords=False,
        cull_backfaces=False,
    )
    return MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster),
        shader=SoftSilhouetteShader(),
    )


def rotate(verts, device):
    rot = torch.tensor(ROT, device=device, dtype=verts.dtype)
    return torch.matmul(verts[0], rot.T)


def render_sil(renderer, verts, faces):
    return renderer(Meshes(verts=[verts], faces=[faces]))[0, ..., 3]


# --------------------------------------------------------------------------- losses


def logcosh(x):
    ax = x.abs()
    return ax + torch.nn.functional.softplus(-2.0 * ax) - LOG2


def logcosh_dice_recall(pred, target, eps=1e-6):
    """log-cosh(1 - Dice(pred*target, target)).

    Dice = 2*sum(p*t)/(sum(p*t) + sum(t)) is 1 iff the render covers every target pixel and, by
    construction, does not see the render outside the target -- the skin mask is an inner bound,
    a body larger than it must not be penalised here.
    """
    inter = (pred * target).sum()
    dice = (2.0 * inter + eps) / (inter + target.sum() + eps)
    return logcosh(1.0 - dice), dice


def logcosh_dice_precision(pred, bound, eps=1e-6):
    """log-cosh(1 - Dice(pred*bound, pred)), 1 iff the render lies entirely inside `bound`."""
    inter = (pred * bound).sum()
    dice = (2.0 * inter + eps) / (inter + pred.sum() + eps)
    return logcosh(1.0 - dice), dice


def build_dt_map(full, reward_region, outside_penalty, mode):
    """Asymmetric distance transform for the whole-person outline.

    Two changes: the target is the OUTER bound (the full-body outline) rather than the skin mask,
    and the reward for depth is confined to `reward_region` (the clothing band), so the term reads
    "expand into the clothing, do not cross the outline".
    """
    f = full.astype(np.float32)
    inside = distance_transform_edt(f)
    outside = distance_transform_edt(1.0 - f)
    if mode == "separate":
        inside = inside / (inside.max() + 1e-6)
        outside = outside / (outside.max() + 1e-6)
    else:
        scale = inside.max() + 1e-6
        inside = inside / scale
        outside = np.clip(outside / scale, 0.0, 1.0)
    return outside_penalty * outside - inside * reward_region.astype(np.float32)


def loss_terms(sil, masks, args):
    """Every term of the objective, separately. `sil` is the soft silhouette in [0, 1]."""
    l_inner, d_inner = logcosh_dice_recall(sil, masks["skin"])
    l_outer, d_outer = logcosh_dice_precision(sil, masks["full"])
    # Normalised by the person's area, not by the 65536 image pixels, so the term's scale does not
    # depend on how large the subject happens to be in frame (it is then commensurate with the two
    # scale-invariant Dice terms, and one --w-dt is valid across images).
    l_dt = (sil * masks["dt"]).sum() / masks["area_full"]
    return {
        "inner": l_inner,
        "outer": l_outer,
        "dt": l_dt,
        "dice_inner": d_inner.detach(),
        "dice_outer": d_outer.detach(),
    }


def data_loss(sil, masks, args):
    t = loss_terms(sil, masks, args)
    total = args.w_inner * t["inner"] + args.w_outer * t["outer"] + args.w_dt * t["dt"]
    return total, t


# --------------------------------------------------------------------------- geometry metrics


def mesh_volume_litres(verts, faces):
    """Divergence theorem on the closed mesh: sum(det(tri))/6 is the enclosed volume in m^3."""
    tri = verts[faces]
    return abs(float(torch.det(tri).sum() / 6.0)) * 1000.0


def tpose_height_m(model, betas):
    with torch.no_grad():
        v = model.tpose(betas)[0]
        return float(v[:, 1].max() - v[:, 1].min())


# --------------------------------------------------------------------------- data


def list_names(args):
    assert args.n_shards >= 1 and 0 <= args.shard < args.n_shards, (
        f"--shard {args.shard} out of range for --n-shards {args.n_shards}"
    )
    if args.names:
        names = list(args.names)
    elif args.ref_dir:
        names = sorted(
            d
            for d in os.listdir(args.ref_dir)
            if os.path.isdir(os.path.join(args.ref_dir, d))
        )
    else:
        names = sorted(
            p.name.removesuffix("_0_output.npz")
            for p in Path(args.npz_dir).glob("*_0_output.npz")
        )
    if args.n_shards > 1:
        # Strided over the SORTED list: the shards are balanced, and their union is exactly the
        # unsharded list however the names were resolved. Untouched at the default --n-shards 1.
        names = sorted(names)[args.shard :: args.n_shards]
    if not names:
        raise ValueError(f"No inputs to fit in {args.npz_dir}")
    return names


def load_masks(name, sam_all, args):
    """full (SAM person), skin (minimal clothing), clothing (band between them). All {0,1}."""
    key = f"{name}_0_patch"
    assert key in sam_all, f"no SAM entry for {key}"
    ann = sam_all[key]["annotations"]
    full = (decode_sam_mask(ann[0]["segmentation"]) > 0.5).astype(np.float32)

    skin_path = os.path.join(args.binary_mask_dir, f"{name}_binary_mask.png")
    assert os.path.exists(skin_path), f"missing skin mask {skin_path}"
    skin = cv2.imread(skin_path, cv2.IMREAD_GRAYSCALE)
    skin = (skin.astype(np.float32) / 255.0 > 0.5).astype(np.float32)

    cloth_path = os.path.join(args.clothing_mask_dir, f"{name}_clothing_mask.png")
    if os.path.exists(cloth_path):
        clothing = cv2.imread(cloth_path, cv2.IMREAD_GRAYSCALE)
        clothing = (clothing.astype(np.float32) / 255.0 > 0.5).astype(np.float32)
        cloth_src = "file"
    else:
        clothing = np.clip(full - skin, 0.0, 1.0)
        cloth_src = "derived(full & ~skin)"

    leak = float((skin * (1.0 - full)).sum())
    skin = skin * full  # the skin mask is contained in the person by construction
    return dict(
        full=full,
        skin=skin,
        clothing=clothing,
        clothing_source=cloth_src,
        skin_outside_full_px=leak,
    )


def load_case(name, sam_all, args, device):
    npz = np.load(
        os.path.join(args.npz_dir, f"{name}_0_output.npz"), allow_pickle=False
    )
    go = torch.tensor(
        npz["smpl_global_orient_aa"], dtype=torch.float32, device=device
    ).reshape(1, 3)
    bp = torch.tensor(
        npz["smpl_body_pose_aa"], dtype=torch.float32, device=device
    ).reshape(23, 3)
    pose = torch.cat([go, bp], dim=0).unsqueeze(0)  # (1, 24, 3)

    m = load_masks(name, sam_all, args)
    masks = {
        k: torch.tensor(m[k], dtype=torch.float32, device=device)
        for k in ("full", "skin", "clothing")
    }
    reward = m["clothing"] if args.dt_reward_region == "clothing" else m["full"]
    masks["dt"] = torch.tensor(
        build_dt_map(m["full"], reward, args.dt_outside_penalty, args.dt_norm),
        dtype=torch.float32,
        device=device,
    )
    masks["area_full"] = masks["full"].sum().clamp_min(1.0)

    crop = cv2.imread(os.path.join(args.crop_dir, f"{name}_0_patch.png"))
    if crop is not None:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        if crop.shape[:2] != (args.image_size, args.image_size):
            crop = cv2.resize(crop, (args.image_size, args.image_size))

    return dict(
        name=name,
        pose=pose,
        cam_t=np.asarray(npz["pred_cam_t"], dtype=np.float32).reshape(3),
        pred_betas=np.asarray(npz["pred_betas"], dtype=np.float32).reshape(1, -1),
        input_body=str(npz["head"]) if "head" in npz else "smpl",
        masks=masks,
        clothing_source=m["clothing_source"],
        skin_outside_full_px=m["skin_outside_full_px"],
        crop=crop,
    )


def pad_betas(b, n, device):
    out = torch.zeros(1, n, device=device, dtype=torch.float32)
    t = torch.as_tensor(np.asarray(b), device=device, dtype=torch.float32).reshape(
        1, -1
    )
    k = min(t.shape[1], n)
    out[:, :k] = t[:, :k]
    return out


# --------------------------------------------------------------------------- initialisation


def smpl_to_star_betas(case, args, device, log):
    """Fit STAR betas to the SMPL/TokenHMR mesh (identical topology -> direct v2v fit)."""
    smpl = SmplWrapper(args.smpl_model_path, args.gender, args.num_betas, device)
    smpl.set_pose(case["pose"])
    with torch.no_grad():
        target = smpl(pad_betas(case["pred_betas"], args.num_betas, device)).detach()

    star = build_body_model(args, device)
    star.set_pose(case["pose"])
    betas = torch.zeros(1, args.num_betas, device=device, requires_grad=True)
    opt = torch.optim.Adam([betas], lr=args.convert_lr)
    for _ in range(args.convert_iters):
        opt.zero_grad()
        v = star(betas)
        loss = ((v - target) ** 2).sum(-1).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            betas.clamp_(-args.beta_clamp, args.beta_clamp)
    with torch.no_grad():
        v = star(betas)
        v2v_mm = float(torch.norm(v - target, dim=-1).mean()) * 1000.0
        centroid_mm = float(torch.norm(v.mean(1) - target.mean(1))) * 1000.0
    log(
        f"    [convert] STAR<-SMPL betas fitted: v2v {v2v_mm:.2f} mm, centroid offset {centroid_mm:.2f} mm"
    )
    del star, smpl
    return betas.detach().clone(), v2v_mm, centroid_mm


def initial_betas(case, args, device, log):
    extra = {}
    if args.betas_init == "star":
        if args.body_model != "star" or case["input_body"] != "star":
            raise ValueError(
                "--betas-init star requires a STAR prediction and --body-model star"
            )
        b = pad_betas(case["pred_betas"], args.num_betas, device)
    elif args.betas_init == "zeros":
        b = torch.zeros(1, args.num_betas, device=device)
    elif args.betas_init == "tokenhmr":
        if case["input_body"] != "smpl":
            raise ValueError("--betas-init tokenhmr requires an SMPL prediction")
        if args.body_model == "star":
            raise SystemExit(
                "--betas-init tokenhmr is meaningless for STAR: TokenHMR's betas live in SMPL's "
                "shape space. Use --betas-init convert (fits STAR to the SMPL/TokenHMR mesh) or zeros."
            )
        b = pad_betas(case["pred_betas"], args.num_betas, device)
    else:
        if case["input_body"] != "smpl" or args.body_model != "star":
            raise ValueError(
                "--betas-init convert needs an SMPL prediction and --body-model star"
            )
        b, v2v, cen = smpl_to_star_betas(case, args, device, log)
        extra = {"convert_v2v_mm": v2v, "convert_centroid_offset_mm": cen}
    return b, extra


# --------------------------------------------------------------------------- fitting


def evaluate(model, betas, faces, mrend, masks, device):
    with torch.no_grad():
        verts = rotate(model(betas), device)
        sil = render_sil(mrend, verts, faces)
        return {
            "iou_fullbody": compute_iou(sil, masks["full"]),
            "iou_skin": compute_iou(sil, masks["skin"]),
            "volume_litres": mesh_volume_litres(verts, faces),
            "sil": sil.detach().cpu().numpy(),
        }


def fit_one(case, model, args, device, log):
    faces = model.faces
    cameras = make_cameras(case["cam_t"], args.image_size, args.focal_length, device)
    srend, blur = soft_renderer(cameras, args, device)
    mrend = metric_renderer(cameras, args, device)
    masks = case["masks"]

    b_init, extra = initial_betas(case, args, device, log)
    model.set_pose(case["pose"])
    init_eval = evaluate(model, b_init, faces, mrend, masks, device)
    if args.pose_iters:
        from .pose import refine_pose

        def silhouette(pose):
            model.set_pose(pose)
            return render_sil(srend, rotate(model(b_init), device), faces)

        pose = refine_pose(case["pose"], masks["full"], silhouette, args.pose_iters)
        model.set_pose(pose)
        extra["refined_pose_aa"] = pose.cpu().reshape(24, 3).tolist()

    betas = (
        b_init.detach().clamp(-args.beta_clamp, args.beta_clamp).requires_grad_(True)
    )
    b_ref = b_init.detach().clone()
    opt = torch.optim.Adam([betas], lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=args.lr_factor, patience=args.lr_patience
    )

    history = []
    best = {"loss": float("inf"), "betas": b_ref.clone(), "iter": -1}
    best_iou, since_improved, stop_reason = -1.0, 0, "max_iters"
    t0 = time.time()
    it = 0
    for it in range(args.iters):
        opt.zero_grad()
        verts = rotate(model(betas), device)
        sil = render_sil(srend, verts, faces)
        d_total, terms = data_loss(sil, masks, args)
        l_beta = args.lambda_beta * ((betas - b_ref) ** 2).sum()
        total = d_total + l_beta
        loss_v = float(total.detach())
        if loss_v < best["loss"]:
            best = {"loss": loss_v, "betas": betas.detach().clone(), "iter": it}
        total.backward()
        opt.step()
        with torch.no_grad():
            betas.clamp_(-args.beta_clamp, args.beta_clamp)
        sched.step(total)

        with torch.no_grad():
            iou_full = compute_iou(
                render_sil(mrend, verts.detach(), faces), masks["full"]
            )
        history.append(
            {
                "iter": it,
                "total": loss_v,
                "inner": float(terms["inner"]),
                "outer": float(terms["outer"]),
                "dt": float(terms["dt"]),
                "beta": float(l_beta),
                "dice_inner": float(terms["dice_inner"]),
                "dice_outer": float(terms["dice_outer"]),
                "iou_fullbody": iou_full,
                "lr": opt.param_groups[0]["lr"],
            }
        )

        if iou_full > best_iou + args.iou_min_delta:
            best_iou, since_improved = iou_full, 0
        else:
            since_improved += 1

        if it % args.log_every == 0 or it == args.iters - 1:
            h = history[-1]
            log(
                f"    it {it:4d}  total {h['total']:+.5f}  inner {h['inner']:.5f} "
                f"outer {h['outer']:.5f}  dt {h['dt']:+.5f}  beta {h['beta']:.5f}  "
                f"IoU_full {h['iou_fullbody']:.4f}  |b| {float(betas.norm()):.2f}  lr {h['lr']:.2e}"
            )

        if iou_full >= args.iou_target:
            stop_reason = "iou_target"
            break
        if since_improved >= args.iou_patience:
            stop_reason = "iou_plateau"
            break
    wall = time.time() - t0

    final_betas = best["betas"]
    final_eval = evaluate(model, final_betas, faces, mrend, masks, device)
    with torch.no_grad():
        verts = rotate(model(final_betas), device)

    rec = {
        "name": case["name"],
        "body_model": args.body_model,
        "betas_init_mode": args.betas_init,
        "num_betas": args.num_betas,
        "iou_fullbody_init": init_eval["iou_fullbody"],
        "iou_fullbody_final": final_eval["iou_fullbody"],
        "iou_skin_init": init_eval["iou_skin"],
        "iou_skin_final": final_eval["iou_skin"],
        "betas_l2": float(final_betas.norm()),
        "betas_absmax": float(final_betas.abs().max()),
        "betas_l2_init": float(b_ref.norm()),
        "betas_delta_l2": float((final_betas - b_ref).norm()),
        "mesh_volume_litres": final_eval["volume_litres"],
        "mesh_volume_litres_init": init_eval["volume_litres"],
        "tpose_height_m": tpose_height_m(model, final_betas),
        "tpose_height_m_init": tpose_height_m(model, b_ref),
        "iterations": it + 1,
        "best_iter": best["iter"],
        "best_loss": best["loss"],
        "stop_reason": stop_reason,
        "wall_time_s": wall,
        "blur_radius": blur,
        "clothing_source": case["clothing_source"],
        "skin_outside_full_px": case["skin_outside_full_px"],
        "betas": final_betas.reshape(-1).tolist(),
        "betas_init": b_ref.reshape(-1).tolist(),
        "history": history,
    }
    rec.update(extra)
    return rec, verts.detach(), init_eval["sil"], final_eval["sil"]


# --------------------------------------------------------------------------- outputs


def save_obj(path, verts, faces):
    v = verts.cpu().numpy()
    f = faces.cpu().numpy() + 1
    with open(path, "w") as fh:
        fh.write("\n".join(f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in v))
        fh.write("\n")
        fh.write("\n".join(f"f {a} {b} {c}" for a, b, c in f))
        fh.write("\n")


def shaded_overlay(verts, faces, cameras, crop, args, device):
    tex = TexturesVertex(
        verts_features=torch.tensor([[0.62, 0.72, 0.88]], device=device).expand(
            1, verts.shape[0], 3
        )
    )
    mesh = Meshes(verts=[verts], faces=[faces], textures=tex)
    raster = RasterizationSettings(
        image_size=args.image_size,
        blur_radius=0.0,
        faces_per_pixel=1,
        perspective_correct=False,
        cull_backfaces=False,
    )
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster)
    lights = PointLights(device=device, location=cameras.get_camera_center())
    shader = HardPhongShader(device=device, cameras=cameras, lights=lights)
    with torch.no_grad():
        frags = rasterizer(mesh)
        rgb = shader(frags, mesh)[0, ..., :3].clamp(0, 1).cpu().numpy()
        alpha = (frags.pix_to_face[0, ..., 0] >= 0).float().cpu().numpy()[..., None]
    bg = (
        np.zeros((args.image_size, args.image_size, 3), np.float32)
        if crop is None
        else crop.astype(np.float32) / 255.0
    )
    return np.clip(rgb * alpha * 0.85 + bg * (1.0 - 0.85 * alpha), 0, 1)


def overlay_rgb(sil, mask):
    """red = mask only, green = silhouette only, yellow = both."""
    s = (sil > 0.5).astype(np.float32)
    m = mask.astype(np.float32)
    return np.stack([m, s, np.zeros_like(m)], axis=-1)


def save_panel(path, case, rec, sil_init, sil_final, verts, faces, args, device):
    cameras = make_cameras(case["cam_t"], args.image_size, args.focal_length, device)
    full = case["masks"]["full"].cpu().numpy()
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
    ax[0].imshow(
        case["crop"] if case["crop"] is not None else np.zeros((args.image_size,) * 2)
    )
    ax[0].set_title("crop")
    ax[1].imshow(overlay_rgb(sil_init, full))
    ax[1].set_title(
        f"init vs full-body\nIoU {rec['iou_fullbody_init']:.3f}  vol {rec['mesh_volume_litres_init']:.0f} L"
    )
    ax[2].imshow(overlay_rgb(sil_final, full))
    ax[2].set_title(
        f"final vs full-body\nIoU {rec['iou_fullbody_final']:.3f}  vol {rec['mesh_volume_litres']:.0f} L"
    )
    ax[3].imshow(shaded_overlay(verts, faces, cameras, case["crop"], args, device))
    ax[3].set_title(f"final mesh  ||beta|| {rec['betas_l2']:.2f}")
    for a in ax:
        a.axis("off")
    fig.suptitle(
        f"{rec['body_model']}/{rec['betas_init_mode']}  {case['name'][:70]}",
        fontsize=10,
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- verification


def gradient_gate(case, model, args, device, log, tag=""):
    """Analytic vs central finite-difference gradient of the data loss w.r.t. betas."""
    faces = model.faces
    cameras = make_cameras(case["cam_t"], args.image_size, args.focal_length, device)
    srend, blur = soft_renderer(cameras, args, device)
    masks = case["masks"]
    model.set_pose(case["pose"])
    k = min(args.gradcheck_betas, args.num_betas)

    b0 = torch.zeros(1, args.num_betas, device=device, requires_grad=True)
    sil = render_sil(srend, rotate(model(b0), device), faces)
    total, _ = data_loss(sil, masks, args)
    total.backward()
    an = b0.grad.detach().cpu().numpy().reshape(-1)[:k].astype(np.float64)

    fd = np.zeros(k, dtype=np.float64)
    with torch.no_grad():
        base = torch.zeros(1, args.num_betas, device=device)
        for j in range(k):
            vals = []
            for s in (+1.0, -1.0):
                b = base.clone()
                b[0, j] += s * args.gradcheck_eps
                sj = render_sil(srend, rotate(model(b), device), faces)
                vals.append(float(data_loss(sj, masks, args)[0]))
            fd[j] = (vals[0] - vals[1]) / (2 * args.gradcheck_eps)

    na, nf = np.linalg.norm(an), np.linalg.norm(fd)
    cos = float(an @ fd / (na * nf)) if na > 1e-30 and nf > 1e-30 else float("nan")
    log(
        f"  [gradcheck{tag}] blur_radius={blur:.6g} faces_per_pixel={args.faces_per_pixel} "
        f"k={k} eps={args.gradcheck_eps}"
    )
    log(
        f"  [gradcheck{tag}] cos(analytic, finite_difference) = {cos:+.4f}   "
        f"|analytic| = {na:.5g}   |finite_difference| = {nf:.5g}   ratio = {na / max(nf, 1e-30):.4f}"
    )
    log(f"  [gradcheck{tag}] analytic = {np.array2string(an, precision=4)}")
    log(f"  [gradcheck{tag}] finite_d = {np.array2string(fd, precision=4)}")
    return {
        "cos": cos,
        "analytic_norm": float(na),
        "fd_norm": float(nf),
        "ratio": float(na / max(nf, 1e-30)),
        "analytic": an.tolist(),
        "fd": fd.tolist(),
        "blur_radius": blur,
        "k": k,
    }


def legacy_loss_gate(case, model, args, device, log):
    """Check the BCE and asymmetric-distance reference loss against finite differences."""
    from .fitting_utils import compute_asymmetric_dt_loss

    faces = model.faces
    cameras = make_cameras(case["cam_t"], args.image_size, args.focal_length, device)
    srend, _ = soft_renderer(cameras, args, device)
    target = case["masks"]["skin"]
    model.set_pose(case["pose"])

    def old_loss(sil):
        return 2.0 * torch.nn.functional.binary_cross_entropy(
            sil, target
        ) + 0.5 * compute_asymmetric_dt_loss(sil, target)

    b0 = torch.zeros(1, args.num_betas, device=device, requires_grad=True)
    old_loss(render_sil(srend, rotate(model(b0), device), faces)).backward()
    an = b0.grad.detach().cpu().numpy().reshape(-1).astype(np.float64)
    fd = np.zeros(args.num_betas, dtype=np.float64)
    with torch.no_grad():
        base = torch.zeros(1, args.num_betas, device=device)
        for j in range(args.num_betas):
            vals = []
            for s in (+1.0, -1.0):
                b = base.clone()
                b[0, j] += s * args.gradcheck_eps
                vals.append(
                    float(old_loss(render_sil(srend, rotate(model(b), device), faces)))
                )
            fd[j] = (vals[0] - vals[1]) / (2 * args.gradcheck_eps)
    cos = float(an @ fd / (np.linalg.norm(an) * np.linalg.norm(fd)))
    log(f"  [reference] gradient cosine for BCE and asymmetric distance = {cos:+.4f}")
    return cos


def term_scales(cases, model, args, device, log):
    """Per-term value and gradient norm at the initialisation, for weight calibration."""
    log("\n  term magnitudes at the initialisation (unweighted value | d/d beta norm)")
    log(f"  {'image':<34}{'inner':>22}{'outer':>22}{'dt':>22}{'|b-b0|^2':>12}")
    out = {}
    for c in cases:
        cameras = make_cameras(c["cam_t"], args.image_size, args.focal_length, device)
        srend, _ = soft_renderer(cameras, args, device)
        model.set_pose(c["pose"])
        b0, _ = initial_betas(c, args, device, log)
        b = b0.clone().requires_grad_(True)
        sil = render_sil(srend, rotate(model(b), device), model.faces)
        t = loss_terms(sil, c["masks"], args)
        row = {}
        for k in ("inner", "outer", "dt"):
            g = torch.autograd.grad(t[k], b, retain_graph=True)[0]
            row[k] = (float(t[k]), float(g.norm()))
        out[c["name"]] = row
        log(
            f"  {c['name'][:33]:<34}"
            + "".join(
                f"{row[k][0]:>10.5f}|{row[k][1]:>11.5f}"
                for k in ("inner", "outer", "dt")
            )
            + f"{float((b0**2).sum()):>12.4f}"
        )
    return out


def run_verify(cases, args, device, log):
    log("=" * 110)
    log("VERIFICATION")
    log("=" * 110)

    log("\n[1] topology")
    smpl = SmplWrapper(args.smpl_model_path, args.gender, args.num_betas, device)
    star = StarWrapper(args.star_model_path, args.gender, args.num_betas, device)
    smpl.set_pose(cases[0]["pose"])
    star.set_pose(cases[0]["pose"])
    with torch.no_grad():
        vs = smpl(torch.zeros(1, args.num_betas, device=device))
        vt = star(torch.zeros(1, args.num_betas, device=device))
    assert smpl.faces_np.shape == (N_SMPL_FACES, 3) == star.faces_np.shape
    assert vs.shape[1] == vt.shape[1] == N_SMPL_VERTS
    assert np.array_equal(smpl.faces_np, star.faces_np)
    log(f"  SMPL faces {smpl.faces_np.shape} verts {tuple(vs.shape)}")
    log(f"  STAR faces {star.faces_np.shape} verts {tuple(vt.shape)}")
    log(
        f"  face arrays identical: {np.array_equal(smpl.faces_np, star.faces_np)}  "
        f"(same rasterizer, masks and IoU apply to both)"
    )

    log("\n[2] gradient gate (data loss, SMPL, betas = 0)")
    g = gradient_gate(cases[0], smpl, args, device, log)
    ref = legacy_loss_gate(cases[0], smpl, args, device, log)

    log("\n[3] STAR forward + gradient flow")
    b = torch.zeros(1, args.num_betas, device=device, requires_grad=True)
    cameras = make_cameras(
        cases[0]["cam_t"], args.image_size, args.focal_length, device
    )
    srend, _ = soft_renderer(cameras, args, device)
    sil = render_sil(srend, rotate(star(b), device), star.faces)
    dl, _ = data_loss(sil, cases[0]["masks"], args)
    dl.backward()
    gn = float(b.grad.norm())
    assert torch.isfinite(b.grad).all() and gn > 0, "no gradient reaches STAR betas"
    log(
        f"  STAR forward ok, silhouette covers {int((sil > 0.5).sum())} px, "
        f"d(data loss)/d beta norm = {gn:.5g}, finite = {bool(torch.isfinite(b.grad).all())}"
    )

    log("\n[4] weight calibration evidence (SMPL)")
    scales = term_scales(cases, smpl, args, device, log)

    log("\n[5] baseline reproduction: full-body IoU at the TokenHMR initialisation")
    mrend_ious = []
    for c in cases:
        cams = make_cameras(c["cam_t"], args.image_size, args.focal_length, device)
        mr = metric_renderer(cams, args, device)
        smpl.set_pose(c["pose"])
        with torch.no_grad():
            s = render_sil(
                mr,
                rotate(
                    smpl(pad_betas(c["pred_betas"], args.num_betas, device)), device
                ),
                smpl.faces,
            )
        iou = compute_iou(s, c["masks"]["full"])
        mrend_ious.append(iou)
        log(f"  {c['name'][:60]:<62}{iou:.4f}")
    log(f"  mean {np.mean(mrend_ious):.4f}")

    return {
        "gradcheck": g,
        "legacy_loss_cos": ref,
        "term_scales": scales,
        "iou_fullbody_tokenhmr_init": {c["name"]: v for c, v in zip(cases, mrend_ious)},
        "iou_fullbody_tokenhmr_init_mean": float(np.mean(mrend_ious)),
    }


# --------------------------------------------------------------------------- main


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = args.output_dir or os.path.join(
        args.base_dir, "fit_v2_out", f"{args.body_model}_{args.betas_init}"
    )
    os.makedirs(out_dir, exist_ok=True)

    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(str(s))

    sam_all = load_sam_masks(args.sam_json)
    names = list_names(args)
    cases = [load_case(n, sam_all, args, device) for n in names]
    log(
        f"\n{len(cases)} images | body model {args.body_model} | init {args.betas_init} | "
        f"num_betas {args.num_betas} | out {out_dir}"
    )
    log(f"clothing masks: {cases[0]['clothing_source']}")

    if args.verify:
        v = run_verify(cases, args, device, log)
        with open(os.path.join(out_dir, "verify.json"), "w") as f:
            json.dump(v, f, indent=2)
        with open(os.path.join(out_dir, "verify.log"), "w") as f:
            f.write("\n".join(lines) + "\n")
        return

    model = build_body_model(args, device)

    if args.gradcheck_betas > 0:
        model.set_pose(cases[0]["pose"])
        g = gradient_gate(cases[0], model, args, device, log)
        if not np.isfinite(g["cos"]) or g["cos"] < args.gradcheck_min_cos:
            raise SystemExit(
                f"gradient gate FAILED: cos = {g['cos']:.4f} < {args.gradcheck_min_cos}. "
                "Refusing to optimise against a gradient that does not point downhill."
            )

    records = {}
    for c in cases:
        fit_json = os.path.join(out_dir, f"{c['name']}_fit.json")
        if os.path.exists(fit_json) and not args.overwrite:
            with open(fit_json) as f:
                records[c["name"]] = json.load(f)
            log(f"\n[skip] {c['name']} (fit json exists)")
            continue
        log(f"\n[fit] {c['name']}")
        rec, verts, sil_i, sil_f = fit_one(c, model, args, device, log)
        save_obj(os.path.join(out_dir, f"{c['name']}_final.obj"), verts, model.faces)
        save_panel(
            os.path.join(out_dir, f"{c['name']}_panel.png"),
            c,
            rec,
            sil_i,
            sil_f,
            verts,
            model.faces,
            args,
            device,
        )
        with open(fit_json, "w") as f:
            json.dump(rec, f, indent=2)
        records[c["name"]] = rec
        log(
            f"    -> IoU_full {rec['iou_fullbody_init']:.4f} -> {rec['iou_fullbody_final']:.4f} | "
            f"IoU_skin {rec['iou_skin_init']:.4f} -> {rec['iou_skin_final']:.4f} | "
            f"||beta|| {rec['betas_l2']:.2f} | {rec['mesh_volume_litres']:.1f} L | "
            f"{rec['iterations']} it | {rec['wall_time_s']:.1f} s | {rec['stop_reason']}"
        )

    keys = [
        "iou_fullbody_init",
        "iou_fullbody_final",
        "iou_skin_init",
        "iou_skin_final",
        "betas_l2",
        "betas_absmax",
        "mesh_volume_litres",
        "mesh_volume_litres_init",
        "tpose_height_m",
        "iterations",
        "wall_time_s",
    ]
    agg = {k: float(np.mean([r[k] for r in records.values()])) for k in keys}

    log("\n" + "=" * 118)
    log(
        f"{'image':<44}{'IoU_full i->f':>22}{'IoU_skin i->f':>22}{'||beta||':>10}{'absmax':>9}{'vol L':>9}{'it':>6}"
    )
    log("-" * 118)
    for n, r in records.items():
        log(
            f"{n[:43]:<44}{r['iou_fullbody_init']:>10.4f}->{r['iou_fullbody_final']:<11.4f}"
            f"{r['iou_skin_init']:>10.4f}->{r['iou_skin_final']:<11.4f}"
            f"{r['betas_l2']:>10.2f}{r['betas_absmax']:>9.2f}{r['mesh_volume_litres']:>9.1f}{r['iterations']:>6d}"
        )
    log("-" * 118)
    log(
        f"{'MEAN':<44}{agg['iou_fullbody_init']:>10.4f}->{agg['iou_fullbody_final']:<11.4f}"
        f"{agg['iou_skin_init']:>10.4f}->{agg['iou_skin_final']:<11.4f}"
        f"{agg['betas_l2']:>10.2f}{agg['betas_absmax']:>9.2f}{agg['mesh_volume_litres']:>9.1f}"
        f"{agg['iterations']:>6.0f}"
    )

    metrics = {
        "config": vars(args),
        "output_dir": out_dir,
        "aggregate": agg,
        "images": {
            n: {k: v for k, v in r.items() if k != "history"}
            for n, r in records.items()
        },
    }
    # Shards of one arm share --output-dir; the per-image outputs are disjoint but this one is not.
    metrics_name = (
        "metrics.json"
        if args.n_shards == 1
        else f"metrics_shard{args.shard}of{args.n_shards}.json"
    )
    with open(os.path.join(out_dir, metrics_name), "w") as f:
        json.dump(metrics, f, indent=2)
    log_name = (
        "run.log"
        if args.n_shards == 1
        else f"run_shard{args.shard}of{args.n_shards}.log"
    )
    with open(os.path.join(out_dir, log_name), "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"\nwrote {os.path.join(out_dir, metrics_name)}")


if __name__ == "__main__":
    main()
