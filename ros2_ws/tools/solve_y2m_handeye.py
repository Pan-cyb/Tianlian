"""Offline eye-to-hand fitting and pose-wise cross-validation; never deploys."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rigid(value):
    value = np.asarray(value, float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-6)
            or abs(np.linalg.det(value[:3, :3]) - 1) > 1e-6):
        raise ValueError("Expected a finite rigid transform, translations in metres")
    return value


def matrix(rotation, translation):
    value = np.eye(4)
    value[:3, :3], value[:3, 3] = rotation, np.asarray(translation).ravel()
    return value


def pose_mean(values):
    return matrix(
        Rotation.from_matrix(np.array([x[:3, :3] for x in values])).mean().as_matrix(),
        np.mean([x[:3, 3] for x in values], axis=0),
    )


def pack(X, Y):
    return np.r_[Rotation.from_matrix(X[:3, :3]).as_rotvec(), X[:3, 3],
                 Rotation.from_matrix(Y[:3, :3]).as_rotvec(), Y[:3, 3]]


def unpack(parameters):
    return (matrix(Rotation.from_rotvec(parameters[:3]).as_matrix(), parameters[3:6]),
            matrix(Rotation.from_rotvec(parameters[6:9]).as_matrix(), parameters[9:12]))


def geometry_diagnostics(rows):
    unique = {row["pose_id"]: row["G"] for row in rows}
    blocks, angles = [], []
    translations = np.array([g[:3, 3] for g in unique.values()])
    for a, b in combinations(unique.values(), 2):
        relative = a[:3, :3].T @ b[:3, :3]
        blocks.append(relative - np.eye(3))
        angles.append(float(np.degrees(Rotation.from_matrix(relative).magnitude())))
    singular = np.linalg.svd(np.vstack(blocks), compute_uv=False) if blocks else np.zeros(3)
    rank = int(np.sum(singular > max(1e-8, singular[0] * 1e-6)))
    ratio = float(singular[-1] / singular[0]) if singular[0] > 0 else 0.
    return dict(
        distinct_poses=len(unique), rotation_translation_rank=rank,
        rotation_translation_singular_values=singular.tolist(),
        minimum_to_maximum_singular_ratio=ratio,
        sufficient_rotation_axes=bool(len(unique) >= 4 and rank == 3 and ratio >= .03),
        maximum_pairwise_rotation_deg=max(angles, default=0.),
        wrist_position_span_m=np.ptp(translations, axis=0).tolist() if len(translations) else [],
    )


def residual(parameters, rows):
    X, Y = unpack(parameters)
    camera_base = np.linalg.inv(X)
    errors = []
    for row in rows:
        C = camera_base @ row["G"] @ Y
        pixel = cv2.projectPoints(
            row["objects"], cv2.Rodrigues(C[:3, :3])[0], C[:3, 3], row["K"], row["D"],
        )[0].reshape(-1, 2)
        errors.append((pixel - row["points"]).ravel())
    return np.concatenate(errors)


def evaluate(X, Y, rows):
    report = []
    camera_base = np.linalg.inv(X)
    for row in rows:
        C = camera_base @ row["G"] @ Y
        depth = (row["objects"] @ C[:3, :3].T + C[:3, 3])[:, 2]
        if not np.all(depth > 0):
            raise ValueError("Fitted board has points behind camera")
        predicted = cv2.projectPoints(
            row["objects"], cv2.Rodrigues(C[:3, :3])[0], C[:3, 3], row["K"], row["D"],
        )[0].reshape(-1, 2)
        differences = np.linalg.norm(predicted - row["points"], axis=1)
        observed = row["C"]
        report.append(dict(
            pose_id=row["pose_id"], image=row["image"],
            reprojection_rms_px=float(np.sqrt(np.mean(differences ** 2))),
            reprojection_max_px=float(differences.max()),
            board_origin_disagreement_m=float(np.linalg.norm(C[:3, 3] - observed[:3, 3])),
            board_orientation_disagreement_deg=float(np.degrees(Rotation.from_matrix(
                C[:3, :3].T @ observed[:3, :3]).magnitude())),
        ))
    per_pose = []
    for pose_id in dict.fromkeys(r["pose_id"] for r in report):
        subset = [r for r in report if r["pose_id"] == pose_id]
        per_pose.append(dict(
            pose_id=pose_id,
            reprojection_rms_px=float(np.sqrt(np.mean(
                [r["reprojection_rms_px"] ** 2 for r in subset]))),
            reprojection_max_px=max(r["reprojection_max_px"] for r in subset),
            board_origin_disagreement_mm=float(1000 * np.mean(
                [r["board_origin_disagreement_m"] for r in subset])),
            board_orientation_disagreement_deg=float(np.mean(
                [r["board_orientation_disagreement_deg"] for r in subset])),
        ))
    return dict(
        reprojection_rms_px=float(np.sqrt(np.mean(
            [r["reprojection_rms_px"] ** 2 for r in report]))),
        per_pose=per_pose, per_frame=report,
    )


def fit(rows):
    """Fit X C_i = G_i Y, using all pixels, with a fixed base-frame camera X."""
    if not rows:
        raise ValueError("No samples")
    geometry = geometry_diagnostics(rows)
    if not geometry["sufficient_rotation_axes"]:
        raise ValueError("Insufficient independent rotation axes for hand-eye translation")
    for row in rows:
        rigid(row["G"])
        rigid(row["C"])
        if (np.asarray(row["points"]).shape != (len(row["objects"]), 2)
                or not all(np.isfinite(row[k]).all()
                           for k in ("points", "objects", "K", "D"))):
            raise ValueError("Invalid image points or camera parameters")
    # Invert base<-wrist for the fixed-camera form of calibrateHandEye.
    inverted = [np.linalg.inv(row["G"]) for row in rows]
    initial = []
    for label, method in (("Tsai", cv2.CALIB_HAND_EYE_TSAI),
                          ("Park", cv2.CALIB_HAND_EYE_PARK),
                          ("Horaud", cv2.CALIB_HAND_EYE_HORAUD),
                          ("Andreff", cv2.CALIB_HAND_EYE_ANDREFF),
                          ("Daniilidis", cv2.CALIB_HAND_EYE_DANIILIDIS)):
        try:
            rotation, translation = cv2.calibrateHandEye(
                [g[:3, :3] for g in inverted], [g[:3, 3] for g in inverted],
                [r["C"][:3, :3] for r in rows], [r["C"][:3, 3] for r in rows],
                method=method,
            )
            X = rigid(matrix(rotation, translation))
            Y = pose_mean([g @ X @ row["C"] for g, row in zip(inverted, rows)])
            summary = evaluate(X, Y, rows)
            initial.append((summary["reprojection_rms_px"], label, X, Y))
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            continue
    if not initial:
        raise ValueError("All hand-eye initializers failed")
    results = []
    # Different closed-form initializers must converge to the same pixel fit.
    for rms, label, X, Y in sorted(initial, key=lambda x: x[0]):
        solution = least_squares(residual, pack(X, Y), args=(rows,),
                                 x_scale="jac", max_nfev=300,
                                 ftol=1e-9, xtol=1e-9, gtol=1e-9)
        if not solution.success or not np.isfinite(solution.x).all():
            continue
        X, Y = unpack(solution.x)
        try:
            summary = evaluate(X, Y, rows)
        except ValueError:
            continue
        singular = np.linalg.svd(solution.jac, compute_uv=False)
        results.append(dict(
            T_base_camera_m=X.tolist(), T_wrist_board_m=Y.tolist(),
            initializer=label, initial_reprojection_rms_px=rms,
            jacobian_singular_values=singular.tolist(),
            jacobian_condition=float(singular[0] / singular[-1]),
            **summary,
        ))
    if not results:
        raise ValueError("Pixel fitting failed")
    best = min(results, key=lambda x: x["reprojection_rms_px"])
    best["geometry"] = geometry
    best["initializer_comparison"] = [
        dict(initializer=r["initializer"], initial_rms_px=r["initial_reprojection_rms_px"],
             refined_rms_px=r["reprojection_rms_px"],
             refined_camera_translation_m=np.array(r["T_base_camera_m"])[:3, 3].tolist())
        for r in results
    ]
    return best


def load_session(root):
    rows, excluded = [], []
    reference = None
    for path in sorted(root.glob("pose_*/sample.json")):
        data = json.loads(path.read_text())
        if not data["stationary_reference_usable"]:
            excluded.append(dict(pose_id=path.parent.name, reasons=data["blockers"]))
            continue
        contract = (data["inner_corners"], data["square_size_m"],
                    data["base_frame"], data["wrist_frame"], data["image_topic"])
        if reference is None:
            reference = contract
        if contract != reference or contract[:2] != ([5, 4], .01):
            raise ValueError(f"Board or robot frame contract differs: {path}")
        objects = np.array([[x * .01, y * .01, 0.] for y in range(4) for x in range(5)])
        for frame in data["frames"]:
            transforms = {}
            for name in (data["wrist_frame"], "camera_link"):
                t = frame["transforms"][name]
                if t["stamp_ns"] != frame["stamp_ns"]:
                    raise ValueError(f"TF image stamp mismatch: {path}")
                transforms[name] = matrix(
                    Rotation.from_quat(t["quaternion_xyzw"]).as_matrix(), t["translation_m"],
                )
            info = frame["camera_info"]
            candidates = frame["board"]["candidates"]
            if not candidates or not frame["board"]["detected"]:
                raise ValueError(f"Accepted pose missing board: {path}")
            rows.append(dict(
                pose_id=path.parent.name, image=frame["image"], source=str(path),
                G=transforms[data["wrist_frame"]], L=transforms["camera_link"],
                C=np.array(candidates[0]["T_camera_board_m"]),
                candidates=[np.array(c["T_camera_board_m"]) for c in candidates],
                points=np.array(frame["board"]["corners_px"]), objects=objects.copy(),
                K=np.array(info["K"]).reshape(3, 3), D=np.array(info["D"]),
                image_path=str(path.parent / frame["image"]),
            ))
    return rows, excluded


def draw_review(rows, X, Y, output):
    thumbnails = []
    for pose_id in dict.fromkeys(row["pose_id"] for row in rows):
        row = next(r for r in rows if r["pose_id"] == pose_id)
        image = cv2.imread(row["image_path"])
        if image is None:
            raise ValueError(f"Missing original image: {row['image_path']}")
        C = np.linalg.inv(X) @ row["G"] @ Y
        projected = cv2.projectPoints(row["objects"], cv2.Rodrigues(C[:3, :3])[0],
                                     C[:3, 3], row["K"], row["D"])[0].reshape(-1, 2)
        for observed, predicted in zip(row["points"], projected):
            cv2.circle(image, tuple(np.rint(observed).astype(int)), 2, (0, 220, 0), 1)
            cv2.drawMarker(image, tuple(np.rint(predicted).astype(int)),
                           (0, 0, 255), cv2.MARKER_CROSS, 5, 1)
        for label, index in (("O", 0), ("X", 4), ("Y", 15)):
            point = tuple(np.rint(row["points"][index] + [4, -4]).astype(int))
            cv2.putText(image, label, point, cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 0), 1)
        points = row["points"]
        lo = np.maximum(np.floor(points.min(axis=0) - [45, 45]).astype(int), [0, 0])
        hi = np.minimum(np.ceil(points.max(axis=0) + [45, 55]).astype(int), [640, 480])
        crop = cv2.resize(image[lo[1]:hi[1], lo[0]:hi[0]], (300, 240))
        cv2.putText(crop, pose_id + "  green=observed red=fit", (5, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1, cv2.LINE_AA)
        thumbnails.append(crop)
    while len(thumbnails) % 4:
        thumbnails.append(np.zeros((240, 300, 3), np.uint8))
    sheet = np.vstack([np.hstack(thumbnails[i:i+4]) for i in range(0, len(thumbnails), 4)])
    if not cv2.imwrite(str(output), sheet):
        raise RuntimeError("Cannot save fit overlay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--extra-session", type=Path)
    parser.add_argument("--holdout-pose", action="append", default=[])
    parser.add_argument("--exclude-pose", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    rows, excluded = load_session(args.session)
    if args.extra_session:
        extra, rejected = load_session(args.extra_session)
        if {r["pose_id"] for r in rows} & {r["pose_id"] for r in extra}:
            parser.error("Session pose IDs overlap")
        rows.extend(extra)
        excluded.extend(rejected)
    known = {r["pose_id"] for r in rows}
    if not set(args.holdout_pose + args.exclude_pose) <= known:
        parser.error("Unknown holdout or excluded pose")
    if set(args.holdout_pose) & set(args.exclude_pose):
        parser.error("Holdout and exclusion must be disjoint")
    held_out = [r for r in rows if r["pose_id"] in args.holdout_pose]
    excluded.extend(dict(pose_id=p, reasons=["Explicit duplicate/exclusion"])
                    for p in args.exclude_pose)
    rows = [r for r in rows
            if r["pose_id"] not in args.holdout_pose + args.exclude_pose]
    result = fit(rows)
    X = np.array(result["T_base_camera_m"])
    Y = np.array(result["T_wrist_board_m"])
    pose_ids = list(dict.fromkeys(r["pose_id"] for r in rows))
    leave_out = []
    for pose_id in pose_ids:
        training = [r for r in rows if r["pose_id"] != pose_id]
        held = [r for r in rows if r["pose_id"] == pose_id]
        model = fit(training)
        x, y = np.array(model["T_base_camera_m"]), np.array(model["T_wrist_board_m"])
        holdout = evaluate(x, y, held)
        leave_out.append(dict(
            excluded_pose=pose_id, held_out_reprojection_rms_px=holdout["reprojection_rms_px"],
            camera_translation_change_mm=float(np.linalg.norm(x[:3, 3] - X[:3, 3]) * 1000),
            camera_rotation_change_deg=float(np.degrees(Rotation.from_matrix(
                X[:3, :3].T @ x[:3, :3]).magnitude())),
            T_base_camera_m=x.tolist(), per_pose=holdout["per_pose"],
        ))
    # Compare a camera-link-fixed model to the base-fixed hypothesis.
    link_rows = [{**r, "G": np.linalg.inv(r["L"]) @ r["G"]} for r in rows]
    linked = fit(link_rows)
    L0 = rows[0]["L"]
    camera_drifts = [
        dict(pose_id=r["pose_id"], image=r["image"],
             translation_mm=float(np.linalg.norm(r["L"][:3, 3] - L0[:3, 3]) * 1000),
             rotation_deg=float(np.degrees(Rotation.from_matrix(
                 L0[:3, :3].T @ r["L"][:3, :3]).magnitude())))
        for r in rows
    ]
    report = dict(
        offline_only=True, deployed=False, execution_allowed=False,
        status="candidate_not_accepted", calibration_complete=False,
        acceptance_reasons=[
            "No independent physical metric validation has been performed",
            "Pose-wise parameter sensitivity must be reviewed before use",
        ],
        source_session=str(args.session.resolve()), used_pose_ids=pose_ids,
        extra_session=str(args.extra_session.resolve()) if args.extra_session else None,
        held_out_pose_ids=args.holdout_pose,
        independent_pose_check=evaluate(X, Y, held_out) if held_out else None,
        frames=len(rows), excluded_captures=excluded,
        transform_convention="T_A_B maps B into A, translations in metres",
        equation="T_base_camera * T_camera_board_i = T_base_wrist_i * T_wrist_board",
        optical_camera_identity="/camera/camera_head/color/image_raw",
        result=result, leave_one_pose_out=leave_out,
        fixed_camera_link_sensitivity=dict(
            T_camera_link_optical_m=linked["T_base_camera_m"],
            reprojection_rms_px=linked["reprojection_rms_px"],
            T_base_camera_at_first_frame_m=(
                L0 @ np.array(linked["T_base_camera_m"])).tolist(),
        ),
        model_camera_link_drift=camera_drifts,
        limitations=[
            "Image reprojection and leave-one-pose-out errors are not physical grasp accuracy",
            ("Held-out image pose checked, but no independent measured base landmark"
             if held_out else "No independent newly captured validation pose or measured base landmark"),
            "Raw chessboard physical origin and planar ambiguity require review",
            "Small orientation coverage and estimated head feedback affect certainty",
            "T_wrist_board is the mounted calibration board, not the B grasp TCP",
            "No online TF or robot configuration has been changed",
        ],
    )
    args.output.mkdir(parents=True)
    with (args.output / "candidate.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    draw_review(rows, X, Y, args.output / "fit_review.png")
    print(json.dumps(dict(
        report=str(args.output / "candidate.json"), used_poses=len(pose_ids),
        reprojection_rms_px=result["reprojection_rms_px"],
        geometry=result["geometry"], T_base_camera_m=result["T_base_camera_m"],
        T_wrist_board_m=result["T_wrist_board_m"],
        leave_one_pose_out_max_rms_px=max(r["held_out_reprojection_rms_px"] for r in leave_out),
        leave_one_pose_out_max_translation_change_mm=max(
            r["camera_translation_change_mm"] for r in leave_out),
        leave_one_pose_out_max_rotation_change_deg=max(
            r["camera_rotation_change_deg"] for r in leave_out),
        fixed_camera_link_rms_px=linked["reprojection_rms_px"],
        status=report["status"],
    ), indent=2))


if __name__ == "__main__":
    main()
