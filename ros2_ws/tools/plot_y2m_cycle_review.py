"""Render saved candidate wrist paths; does not connect to ROS."""

import argparse
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_y2m_loading import ROOT, read
from y2m_cycle_geometry import make_fk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    config = read(args.run / "loading_config.json")
    targets = read(args.run / "targets.json")["targets"]
    steps = read(args.run / "tail_steps.json")
    fig = plt.figure(figsize=(13, 6), layout="constrained")
    ax = fig.add_subplot(121, projection="3d")
    top = fig.add_subplot(122)
    colors = {"left": "#c05c24", "right": "#167987"}
    for step in steps:
        if step["kind"] != "motion":
            continue
        directory = args.run / (step["name"]+"_plan")
        state = read(directory / "start_state.json")
        trajectory = read(directory / "trajectory.json")["joint_trajectory"]
        fk = make_fk(ROOT / config["model"], step["arm"])
        wrist_path, tip_path = [], []
        for point in trajectory["points"]:
            sample = deepcopy(state)
            mapping = dict(zip(trajectory["joint_names"], point["positions"]))
            js = sample["joint_state"]
            js["position"] = [mapping.get(n, q) for n, q in zip(js["name"], js["position"])]
            pose = fk(sample)
            wrist_path.append(pose[:3, 3])
            tip_path.append(pose[:3, 3]+pose[:3, :3] @ [0., 0., .2482474])
        wrist_path, tip_path = np.array(wrist_path), np.array(tip_path)
        color = colors[step["arm"]]
        ax.plot(*wrist_path.T, color=color, alpha=.7)
        top.plot(tip_path[:, 0], tip_path[:, 1], color=color, alpha=.7)
    point_names = (("fixture_place", "fixture_pick", "fastening", "output_place",
                    "right_home", "left_home") if "fixture_place" in targets else
                   ("right_fixture", "right_output", "right_home", "left_home"))
    for name in point_names:
        xyz = targets[name]["position_m"]
        ax.scatter(*xyz, color="#273a3e", s=30)
        ax.text(*xyz, name, fontsize=7)
    ax.set(xlabel="base X (m)", ylabel="base Y (m)", zlabel="base Z (m)",
           title="Wrist trajectories (model planning only)")
    top.set(xlabel="base X (m)", ylabel="base Y (m)",
            title="Estimated fingertips: orange=left, teal=right")
    top.set_aspect("equal", adjustable="datalim")
    top.grid(alpha=.25)
    fig.suptitle("Candidate full cycle: simulated process, no screwdriver I/O", fontsize=14)
    fig.savefig(args.run / "cycle_overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
