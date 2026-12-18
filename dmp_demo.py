"""Generate and compare offline Cartesian trajectories; never talks to ROS."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from movement_primitives.dmp import CartesianDMP
from scipy.spatial.transform import Rotation, Slerp

POSE_COLUMNS = ("t_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")


def read_pose_csv(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != POSE_COLUMNS:
            raise ValueError(f"expected CSV columns: {','.join(POSE_COLUMNS)}")
        return np.asarray([[float(row[k]) for k in POSE_COLUMNS] for row in reader])


def write_pose_csv(path, samples):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(POSE_COLUMNS)
        writer.writerows(samples)


def synthetic_pose():
    u = np.linspace(0, 1, 161)
    s = u**3 * (10 - 15 * u + 6 * u**2)
    xyz = np.column_stack((0.24 + 0.24 * s, -0.25 + 0.16 * s,
                           0.40 + 0.07 * np.sin(np.pi * s)**2))
    quat = Rotation.from_euler("z", 0.25 * s).as_quat()
    return np.column_stack((3.2 * u, xyz, quat))


def prepare(samples, max_gap):
    if samples.ndim != 2 or samples.shape[1] != 8 or len(samples) < 8:
        raise ValueError("expected at least 8 timed poses in one continuous free-space segment")
    if not np.isfinite(samples).all():
        raise ValueError("pose samples must be finite")
    t = samples[:, 0] - samples[0, 0]
    gaps = np.diff(t)
    if np.any(gaps <= 0) or np.max(gaps) > max_gap:
        raise ValueError(f"timestamps must increase with no gap above {max_gap:g} s")
    xyz = samples[:, 1:4]
    quat = samples[:, 4:8].copy()
    if np.any(np.abs(np.linalg.norm(quat, axis=1) - 1) > 1e-3):
        raise ValueError("expected unit XYZW quaternions")
    for i in range(1, len(quat)):
        if quat[i - 1] @ quat[i] < 0:
            quat[i] *= -1
    return t, xyz, quat


def sample_grid(duration, hz, minimum=2):
    return np.linspace(0.0, duration, max(minimum, math.ceil(duration * hz)) + 1)


def interpolate(t, xyz, quat, target):
    pos = np.column_stack([np.interp(target, t, col) for col in xyz.T])
    return pos, Slerp(t, Rotation.from_quat(quat))(target).as_quat()


def compare(samples, duration_scale, hz, max_gap):
    t, xyz, quat = prepare(samples, max_gap)
    train_t = sample_grid(t[-1], hz, 40)
    train_xyz, train_q = interpolate(t, xyz, quat, train_t)
    train_y = np.column_stack((train_xyz, train_q[:, [3, 0, 1, 2]]))
    dmp = CartesianDMP(
        execution_time=train_t[-1], dt=train_t[1], n_weights_per_dim=20,
        smooth_scaling=True)
    dmp.imitate(train_t, train_y, regularization_coefficient=1e-6)
    dmp.configure(start_y=train_y[0], goal_y=train_y[-1])
    execution_t = sample_grid(train_t[-1] * duration_scale, hz)
    dmp.execution_time_ = execution_t[-1]
    dmp.dt_ = execution_t[1]
    # DFKI uses WXYZ internally, whereas ROS and the CSV contract use XYZW.
    returned_t, poses = dmp.open_loop(run_t=execution_t[-1], step_function="rk4",
                                      quaternion_step_function="python")
    # The upstream arange can emit one extra sample past the requested horizon.
    if (len(returned_t) < len(execution_t) or
            not np.allclose(returned_t[:len(execution_t)], execution_t, rtol=1e-12, atol=1e-12)):
        raise ValueError("unexpected DMP time grid")
    poses = poses[:len(execution_t)]
    if poses.shape != (len(execution_t), 7) or not np.isfinite(poses).all():
        raise ValueError("DMP generated an invalid trajectory")
    ref_xyz, ref_q = interpolate(t, xyz, quat, np.linspace(0, t[-1], len(execution_t)))
    ref = np.column_stack((execution_t, ref_xyz, ref_q))
    replay = np.column_stack((execution_t, poses[:, :3], poses[:, [4, 5, 6, 3]]))
    return ref, replay


def motion_stats(samples):
    t, xyz, q = samples[:, 0], samples[:, 1:4], Rotation.from_quat(samples[:, 4:])
    v = np.gradient(xyz, t, axis=0, edge_order=2)
    a = np.gradient(v, t, axis=0, edge_order=2)
    return {
        "path_length_m": float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
        "peak_sampled_tcp_speed_m_s": float(np.linalg.norm(v, axis=1).max()),
        "peak_sampled_tcp_accel_m_s2": float(np.linalg.norm(a, axis=1).max()),
        "peak_sampled_angular_speed_rad_s": float(np.max((q[:-1].inv() * q[1:]).magnitude() / np.diff(t))),
    }


def errors(ref, replay):
    delta = 1000 * np.linalg.norm(ref[:, 1:4] - replay[:, 1:4], axis=1)
    angle = np.rad2deg((Rotation.from_quat(ref[:, 4:]).inv() *
                        Rotation.from_quat(replay[:, 4:])).magnitude())
    return {
        "rmse_position_mm": float(np.sqrt(np.mean(delta**2))),
        "max_position_mm": float(delta.max()),
        "final_position_mm": float(delta[-1]),
        "max_orientation_deg": float(angle.max()),
        "final_orientation_deg": float(angle[-1]),
    }


def plot_comparison(path, ref, same, fast_ref, fast):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (shape, speed) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for samples, label, style in (
        (ref, "Demonstration", "-"), (same, "DMP, original duration", "--"),
        (fast, "DMP, requested duration", ":"),
    ):
        shape.plot(samples[:, 1], samples[:, 3], style, label=label)
    for samples, label, style in (
        (ref, "Demonstration", "-"), (fast_ref, "Direct resample, requested duration", "--"),
        (fast, "DMP, requested duration", ":"),
    ):
        v = np.gradient(samples[:, 1:4], samples[:, 0], axis=0, edge_order=2)
        speed.plot(samples[:, 0], np.linalg.norm(v, axis=1), style, label=label)
    shape.set(xlabel="x (m)", ylabel="z (m)", title="Free-space path projection")
    speed.set(xlabel="Time (s)", ylabel="TCP speed (m/s)", title="Sampled speed")
    for ax in (shape, speed):
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Offline comparison only | no IK, collision or hardware validation")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="one free-space segment as CSV; defaults to synthetic")
    parser.add_argument("--frame", help="required frame ID for external CSV")
    parser.add_argument("--arm", choices=("left", "right"), help="required for external CSV")
    parser.add_argument("--duration-scale", type=float, default=0.70)
    parser.add_argument("--hz", type=float, default=50.0)
    parser.add_argument("--max-gap", type=float, default=0.10, help="maximum input gap in seconds")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.input and (not args.frame or not args.frame.strip() or not args.arm):
        parser.error("--input requires --frame and --arm")
    if any(not math.isfinite(x) or x <= 0 for x in (args.duration_scale, args.hz, args.max_gap)):
        parser.error("duration-scale, hz and max-gap must be finite and positive")
    try:
        samples = read_pose_csv(args.input) if args.input else synthetic_pose()
        ref, same = compare(samples, 1.0, args.hz, args.max_gap)
        fast_ref, fast = compare(samples, args.duration_scale, args.hz, args.max_gap)
        results = {
            "evidence": "input CSV, source not independently verified" if args.input else "synthetic",
            "input": str(args.input.resolve()) if args.input else None,
            "frame": args.frame if args.input else "synthetic_demo_frame",
            "arm": args.arm if args.input else "none",
            "duration_scale": args.duration_scale,
            "demonstration_s": float(ref[-1, 0]),
            "requested_duration_s": float(fast[-1, 0]),
            "original_dmp_errors": errors(ref, same),
            "requested_dmp_errors": errors(fast_ref, fast),
            "demonstration": motion_stats(ref),
            "direct_resample_at_requested_duration": motion_stats(fast_ref),
            "dmp_at_requested_duration": motion_stats(fast),
        }
        args.out.mkdir(parents=True, exist_ok=False)
        for name, poses in (("reference", ref), ("dmp_original", same),
                            ("direct_resample", fast_ref), ("dmp_requested", fast)):
            write_pose_csv(args.out / f"{name}.csv", poses)
        plot_comparison(args.out / "comparison.png", ref, same, fast_ref, fast)
        payload = json.dumps(results, indent=2, allow_nan=False)
        (args.out / "metrics.json").write_text(payload + "\n")
        print(payload)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
