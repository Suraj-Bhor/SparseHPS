"""Fit neutral SMPL and STAR shape spaces to HBW validation registrations.

Uses the published SHAPY matching point regressors and the shape blend shapes
(v_shaped) for both bodies. Fit translation and betas on the same deterministic
half of the surface samples, then evaluate the remaining points without further
alignment. Units are millimetres. The independent unit is an HBW subject.
"""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from scipy import linalg, optimize


def read_regressor(path):
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1").tocsr()


def read_shape_model(path):
    if path.suffix.lower() == ".pkl":
        with path.open("rb") as stream:
            model = pickle.load(stream, encoding="latin1")
        return np.asarray(model["v_template"]), np.asarray(model["shapedirs"])
    with np.load(path, allow_pickle=False) as model:
        return model["v_template"], model["shapedirs"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-maps", type=Path, required=True)
    parser.add_argument("--registrations", type=Path, required=True)
    parser.add_argument(
        "--smpl-model",
        type=Path,
        required=True,
        help="neutral licensed SMPL pickle or NPZ",
    )
    parser.add_argument(
        "--star-model", type=Path, required=True, help="neutral STAR NPZ"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--beta-bound",
        type=float,
        help="symmetric box constraint on shape coefficients",
    )
    args = parser.parse_args()
    if args.beta_bound is not None and args.beta_bound <= 0:
        parser.error("--beta-bound must be positive")
    reg_dir = args.point_maps
    pred_map = read_regressor(reg_dir / "HD_SMPL_sparse.pkl")
    gt_map = read_regressor(reg_dir / "HD_SMPLX_from_SMPL.pkl")
    subjects = sorted(args.registrations.glob("*.npy"))
    if not subjects:
        parser.error(f"No HBW validation registrations found in {args.registrations}")
    if pred_map.shape != (20000, 6890) or gt_map.shape != (20000, 10475):
        parser.error("Expected the two official SHAPY evaluation point maps")
    targets = np.stack([gt_map @ np.load(p) for p in subjects], axis=-1)
    rng = np.random.default_rng(20261201)
    train, test = np.split(rng.permutation(len(targets)), 2)
    models = {"smpl": args.smpl_model, "star": args.star_model}
    rows = []
    for model, path in models.items():
        vertices, directions = read_shape_model(path)
        if (
            directions.ndim != 3
            or directions.shape[:2] != (6890, 3)
            or directions.shape[-1] < 300
        ):
            parser.error(
                f"{model} evaluation requires a neutral 6,890-vertex model with at least 300 shape directions"
            )
        template = pred_map @ vertices.reshape(6890, 3)
        basis = (pred_map @ directions[:, :, :300].reshape(6890, -1)).reshape(
            20000, 3, 300
        )
        for k in (10, 300):
            a = basis[train, :, :k]
            b = targets[train] - template[train, :, None]
            a_mean = a.mean(axis=0)
            b_mean = b.mean(axis=0)
            design = (a - a_mean).reshape(-1, k)
            observations = (b - b_mean).reshape(-1, len(subjects))
            betas, _, rank, _ = linalg.lstsq(
                design, observations, lapack_driver="gelsy"
            )
            assert rank == k
            if args.beta_bound is not None:
                # The orthogonal residual has constant norm for all betas. The
                # smaller QR system gives the same constrained least-squares fit.
                q, r = linalg.qr(design, mode="economic")
                projected = q.T @ observations
                for j in range(len(subjects)):
                    if np.max(np.abs(betas[:, j])) > args.beta_bound:
                        fit = optimize.lsq_linear(
                            r,
                            projected[:, j],
                            bounds=(-args.beta_bound, args.beta_bound),
                            method="bvls",
                            tol=1e-10,
                        )
                        if not fit.success or fit.optimality > 1e-7:
                            raise ValueError(
                                f"Constrained fit failed for {subjects[j].stem}: {fit.message}"
                            )
                        betas[:, j] = fit.x
                assert np.max(np.abs(betas)) <= args.beta_bound + 1e-9
            translation = b_mean - a_mean @ betas
            estimate = (
                template[test, :, None] + basis[test, :, :k] @ betas + translation
            )
            error = np.linalg.norm(estimate - targets[test], axis=1).mean(axis=0) * 1000
            assert np.isfinite(error).all()
            for subject, value in zip(subjects, error):
                rows.append((subject.stem, model, k, float(value)))
            print(model, k, len(subjects), float(error.mean()), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "body_model", "num_betas", "held_out_p2p_mm"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
