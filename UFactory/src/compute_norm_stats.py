#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_norm_stats.py  (xArm 6 전용)

Usage:
    python3 compute_norm_stats.py --data-dir /path/to/episodes
    python3 compute_norm_stats.py --data-dir /path/to/episodes --output norm_stats.json

Action 타입: delta joint (deg/frame) + absolute gripper (0.0 or 1.0)
  action[0:6] = joint[t+1] - joint[t]  (degrees/frame, xArm 6)
  action[6]   = gripper_state[t+1]      (0.0=open, 1.0=gripping)

Observation (state):
  state[0:6] = joint_angles[t]  (degrees)
  state[6]   = gripper_state[t] (0.0 or 1.0)

xArm 6 관절 범위 (xArm User Manual V2.0.0):
  J1: ±360°   J2: -118°~120°   J3: -225°~11°
  J4: ±360°   J5: -97°~180°    J6: ±360°
"""

import os
import sys
import argparse
import json
import numpy as np
from pathlib import Path

DATA_DIR = "/path/to/xarm_episodes"   # 실제 수집 경로로 교체
MIN_STD  = 1e-3


def _load_episode(ep_dir: Path):
    npy = ep_dir / "dataset.npy"
    if not npy.exists():
        return None
    data = np.load(npy, allow_pickle=True)
    if len(data) < 2:
        return None

    joints, grippers, modes = [], [], []
    for r in data:
        if "joint_angles" not in r:
            continue
        joints.append([float(v) for v in r["joint_angles"][:6]])
        grippers.append(float(r.get("gripper_state", 0)))
        modes.append(int(r.get("robot_mode", 0)))

    if len(joints) < 2:
        return None

    if any(m == 9 for m in modes):
        return None

    return {
        "joints":   np.array(joints,   dtype=np.float32),   # [T, 6]
        "grippers": np.array(grippers,  dtype=np.float32),   # [T]
    }


def _stats(arr: np.ndarray, min_std: float = MIN_STD) -> dict:
    return {
        "mean": arr.mean(axis=0).tolist(),
        "std":  np.maximum(arr.std(axis=0), min_std).tolist(),
        "min":  arr.min(axis=0).tolist(),
        "max":  arr.max(axis=0).tolist(),
        "q01":  np.percentile(arr, 1,  axis=0).tolist(),
        "q99":  np.percentile(arr, 99, axis=0).tolist(),
    }


def compute(data_dir: str) -> dict:
    data_dir = Path(data_dir)
    eps = sorted(d for d in data_dir.iterdir()
                 if d.is_dir() and d.name.isdigit())
    print(f"Found {len(eps)} episode folders in {data_dir}")

    obs_joints, obs_grippers = [], []
    act_delta_j, act_grippers = [], []

    ok, skip = 0, 0
    for ep in eps:
        ep_data = _load_episode(ep)
        if ep_data is None:
            skip += 1
            continue

        J = ep_data["joints"]    # [T, 6]
        G = ep_data["grippers"]  # [T]

        obs_joints.append(J[:-1])
        obs_grippers.append(G[:-1])

        # delta action: joint[t+1] - joint[t]
        act_delta_j.append(J[1:] - J[:-1])
        # absolute gripper action: gripper[t+1]
        act_grippers.append(G[1:])
        ok += 1

    print(f"Loaded: {ok} episodes  Skipped: {skip}")
    if ok == 0:
        print("ERROR: no valid episodes found")
        sys.exit(1)

    obs_J  = np.concatenate(obs_joints,   axis=0)             # [N, 6]
    obs_G  = np.concatenate(obs_grippers, axis=0).reshape(-1, 1)  # [N, 1]
    act_dJ = np.concatenate(act_delta_j,  axis=0)             # [N, 6]
    act_G  = np.concatenate(act_grippers, axis=0).reshape(-1, 1)  # [N, 1]

    obs_all = np.concatenate([obs_J, obs_G],  axis=1)  # [N, 7]
    act_all = np.concatenate([act_dJ, act_G], axis=1)  # [N, 7]

    dims = ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]
    print(f"\n{'='*72}")
    print(f"{'dim':<10} {'obs_mean':>9} {'obs_std':>8} "
          f"{'act_mean':>9} {'act_std':>8} {'act_q01':>8} {'act_q99':>8}")
    print(f"{'-'*72}")
    obs_s = _stats(obs_all)
    act_s = _stats(act_all)
    for i, name in enumerate(dims):
        print(f"{name:<10} "
              f"{obs_s['mean'][i]:>9.3f} {obs_s['std'][i]:>8.4f} "
              f"{act_s['mean'][i]:>9.3f} {act_s['std'][i]:>8.4f} "
              f"{act_s['q01'][i]:>8.3f} {act_s['q99'][i]:>8.3f}")

    print(f"\nTotal frames: {len(obs_J)}")

    norm_stats = {
        "action": act_s,
        "observation.state": obs_s,
        "_meta": {
            "n_episodes":   ok,
            "n_frames":     int(len(obs_J)),
            "robot":        "xArm 6",
            "action_type":  "delta_joint_absolute_gripper",
            "action_dim":   7,
            "joint_names":  dims,
            "joint_ranges": {
                "j1": [-360, 360], "j2": [-118, 120], "j3": [-225, 11],
                "j4": [-360, 360], "j5": [-97, 180],  "j6": [-360, 360],
            },
            "gripper_range_mm": [0, 85],
            "min_std":      MIN_STD,
            "data_dir":     str(data_dir),
        },
    }
    return norm_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--output",   default="norm_stats.json")
    args = parser.parse_args()

    ns = compute(args.data_dir)

    with open(args.output, "w") as f:
        json.dump(ns, f, indent=2)
    print(f"\nSaved → {args.output}")
