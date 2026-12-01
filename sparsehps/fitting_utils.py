"""Camera and mask conventions shared by the released fitter."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from pycocotools import mask as mask_util
from pytorch3d.renderer import PerspectiveCameras


def load_sam_masks(path):
    records = json.loads(Path(path).read_text())
    return {Path(key).stem: value for key, value in records.items()}


def decode_sam_mask(annotation):
    mask = mask_util.decode(annotation)
    if mask.shape != (256, 256):
        mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
    return mask.astype(np.float32)


def compute_iou(pred, target):
    """Compute IoU between predicted and target masks."""
    intersection = torch.logical_and(pred > 0.5, target > 0.5).float().sum()
    union = torch.logical_or(pred > 0.5, target > 0.5).float().sum()
    return (intersection / union).item()


def create_weak_perspective_camera(
    pred_camera, image_size, focal_length=5000.0, bbox_info=None, device="cuda"
):
    """Create a weak perspective camera from prediction parameters."""
    if not isinstance(pred_camera, torch.Tensor):
        pred_camera = torch.tensor(pred_camera, device=device)

    pred_camera = pred_camera.view(-1)
    tx, ty, scale = pred_camera

    R = torch.eye(3, device=device).unsqueeze(0)
    R[:, 0, 0] *= -1.0
    R[:, 2, 2] *= -1.0

    T = torch.tensor([-tx, -ty, scale], device=device).unsqueeze(0)

    img_res = torch.tensor(
        [image_size[0] // 2, image_size[1] // 2], device=device
    ).unsqueeze(0)

    # Format focal length properly
    if isinstance(focal_length, np.ndarray):
        focal_length = torch.tensor([focal_length, focal_length], device=device)

    cameras = PerspectiveCameras(
        focal_length=focal_length,
        R=R,
        T=T,
        device=device,
        in_ndc=False,
        principal_point=img_res,
        image_size=((image_size[0], image_size[1]),),
    )
    return cameras


def compute_asymmetric_dt_loss(predicted_silhouette, target_mask):
    """Compute asymmetric distance transform loss with higher penalty for outside predictions."""
    target_np = target_mask.cpu().numpy()

    outside_dt = distance_transform_edt(1 - target_np)
    inside_dt = distance_transform_edt(target_np)

    outside_dt = torch.tensor(outside_dt, device=predicted_silhouette.device)
    inside_dt = torch.tensor(inside_dt, device=predicted_silhouette.device)

    outside_dt = outside_dt / (outside_dt.max() + 1e-6)
    inside_dt = inside_dt / (inside_dt.max() + 1e-6)

    outside_penalty = 1.0
    loss = torch.mean(predicted_silhouette * (outside_penalty * outside_dt - inside_dt))
    return loss
