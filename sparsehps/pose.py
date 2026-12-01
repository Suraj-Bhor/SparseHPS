"""Optional two-stage silhouette refinement adapted from the thesis pose optimizer."""

import torch
from scipy.ndimage import distance_transform_edt


def compute_contour_loss(predicted_silhouette, target_mask):
    """Compute contour-based loss using gradient computation."""
    if predicted_silhouette.dim() == 5:
        pred = predicted_silhouette.squeeze(0).squeeze(0)
    elif predicted_silhouette.dim() == 3:
        pred = predicted_silhouette
    else:
        pred = predicted_silhouette

    if pred.dim() == 2:
        pred = pred.unsqueeze(0).unsqueeze(0)
    elif pred.dim() == 3:
        pred = pred.unsqueeze(1)

    if target_mask.dim() == 2:
        target = target_mask.unsqueeze(0).unsqueeze(0)
    elif target_mask.dim() == 3:
        target = target_mask.unsqueeze(1)
    else:
        target = target_mask

    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=target.device
    ).float()
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=target.device
    ).float()

    sobel_x = sobel_x.view(1, 1, 3, 3)
    sobel_y = sobel_y.view(1, 1, 3, 3)

    target_grad_x = torch.nn.functional.conv2d(target, sobel_x, padding=1)
    target_grad_y = torch.nn.functional.conv2d(target, sobel_y, padding=1)
    pred_grad_x = torch.nn.functional.conv2d(pred, sobel_x, padding=1)
    pred_grad_y = torch.nn.functional.conv2d(pred, sobel_y, padding=1)

    target_grad = torch.sqrt(target_grad_x**2 + target_grad_y**2 + 1e-12)
    pred_grad = torch.sqrt(pred_grad_x**2 + pred_grad_y**2 + 1e-12)

    contour_loss = torch.mean(
        target_grad * torch.exp(-pred_grad) + pred_grad * torch.exp(-target_grad)
    )

    return contour_loss


def refine_pose(initial, mask, silhouette, steps):
    """Refine the root, then the remaining joints, at fixed camera and shape."""
    original = initial.detach().reshape(1, 24, 3)
    current = original.clone()
    target = mask.detach().cpu().numpy()
    outside, inside = distance_transform_edt(1 - target), distance_transform_edt(target)
    signed = outside / (outside.max() + 1e-6) - inside / (inside.max() + 1e-6)
    signed = torch.as_tensor(signed, device=mask.device, dtype=mask.dtype)
    for indices, lr, bound in [(slice(0, 1), 0.01, 0.1), (slice(1, 24), 0.001, 0.05)]:
        reference = original[:, indices]
        parameter = current[:, indices].detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([parameter], lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=50
        )
        best_loss, best_pose = float("inf"), current
        for _ in range(steps):
            optimizer.zero_grad()
            trial = current.detach().clone()
            trial[:, indices] = parameter
            prediction = silhouette(trial)
            loss = torch.nn.functional.binary_cross_entropy(prediction, mask)
            loss = (
                loss
                + 0.3 * (prediction * signed).mean()
                + 0.1 * compute_contour_loss(prediction, mask)
            )
            loss = loss + 0.5 * (parameter - reference).square().mean()
            if loss.item() < best_loss:
                best_loss, best_pose = loss.item(), trial.detach().clone()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                parameter.clamp_(reference - bound, reference + bound)
            scheduler.step(loss.item())
        current = best_pose
    return current
