"""Measure single-axis left-knee pose correctives at zero body shape."""

import argparse
import pickle
from pathlib import Path

import numpy as np


def read_basis(path):
    if path.suffix.lower() == ".pkl":
        with path.open("rb") as stream:
            data = pickle.load(stream, encoding="latin1")
        return np.asarray(data["posedirs"])
    with np.load(path, allow_pickle=False) as data:
        return data["posedirs"]


def measure(directions_array, model, degrees):
    width, joint_width = (207, 9) if model == "SMPL" else (93, 4)
    basis = directions_array.reshape(6890, 3, width)
    radians = np.deg2rad(degrees)
    if model == "SMPL":
        # Flatten R_x(angle) minus the identity in row-major order.
        c, s = np.cos(radians) - 1, np.sin(radians)
        weights = np.array([0, 0, 0, 0, c, -s, 0, s, c])
    else:
        # Quaternion vector part and scalar part minus one. Beta[1] is zero.
        weights = np.array([np.sin(radians / 2), 0, 0, np.cos(radians / 2) - 1])
    # Left knee is joint 4. The global orientation (joint 0) has no corrective.
    directions = basis[:, :, 3 * joint_width : 4 * joint_width]
    offsets_mm = 1000 * np.linalg.norm(directions @ weights, axis=1)
    rotation_basis = basis[:, :, : 23 * joint_width]
    zero_fraction = 1 - np.count_nonzero(rotation_basis) / rotation_basis.size
    return (
        np.count_nonzero(weights),
        width,
        np.count_nonzero(offsets_mm),
        (offsets_mm >= 0.1).sum(),
        100 * zero_fraction,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smpl-model",
        type=Path,
        required=True,
        help="licensed neutral SMPL PKL or NPZ",
    )
    parser.add_argument(
        "--star-model", type=Path, required=True, help="licensed neutral STAR 1.1 NPZ"
    )
    parser.add_argument("--degrees", type=float, nargs="+", default=[0, 30, 60, 90])
    args = parser.parse_args()
    if not all(0 <= angle <= 90 for angle in args.degrees):
        parser.error("this flexion sweep supports angles from 0 to 90 degrees")
    print(
        "model  angle  active/total  affected vertices  vertices >=0.1 mm  rotation basis zeros"
    )
    for model, path in (("SMPL", args.smpl_model), ("STAR", args.star_model)):
        basis = read_basis(path)
        for angle in args.degrees:
            active, total, affected, above, zero = measure(basis, model, angle)
            print(
                f"{model:5} {angle:5.1f}  {active:3}/{total:<3}       {affected:>4}               {above:>4}             {zero:.2f}%"
            )


if __name__ == "__main__":
    main()
