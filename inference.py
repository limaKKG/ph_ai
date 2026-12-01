import runtime

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import jax
import numpy as np
import torch
from ml_collections import ConfigDict
from mujoco_playground import registry, wrapper_torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from config import ENV_NAME


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Нужен хотя бы один эпизод")
    runtime.configure_torch()
    jax.config.update("jax_default_matmul_precision", "highest")
    started = time.monotonic()
    metadata = json.loads((args.checkpoint.parent / "config.json").read_text())
    env_cfg = ConfigDict(metadata["env"])
    env_cfg.impl = "jax"
    env = registry.load(ENV_NAME, config=env_cfg)
    actor_cfg = deepcopy(metadata["runner"]["actor"])
    actor_cfg.pop("class_name")
    obs_size = env.observation_size
    dimensions = obs_size if isinstance(obs_size, dict) else {"state": obs_size}
    dummy = TensorDict({key: torch.zeros(1, size) for key, size in dimensions.items()}, batch_size=[1])
    actor = MLPModel(dummy, metadata["runner"]["obs_groups"], "actor", env.action_size, **actor_cfg)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    rows = []
    trajectories = {}
    for episode in range(args.episodes):
        state = reset(jax.random.PRNGKey(args.seed + episode))
        qpos = []
        max_z = float(state.data.qpos[env._obj_qposadr + 2])
        reward = 0.0
        initial = np.asarray(state.data.qpos).copy()
        for _ in range(env_cfg.episode_length):
            obs = state.obs if isinstance(state.obs, dict) else {"state": state.obs}
            obs = TensorDict({key: wrapper_torch._jax_to_torch(value).unsqueeze(0) for key, value in obs.items()}, batch_size=[1])
            with torch.inference_mode():
                action = actor(obs).squeeze(0).clip(-1, 1)
            state = step(state, wrapper_torch._torch_to_jax(action))
            current = np.asarray(state.data.qpos).copy()
            qpos.append(current)
            max_z = max(max_z, float(current[env._obj_qposadr + 2]))
            reward += float(state.reward)
            if bool(state.done):
                break
        target = np.asarray(state.info["target_pos"]).reshape(3)
        final = qpos[-1]
        distance = float(np.linalg.norm(target - final[env._obj_qposadr:env._obj_qposadr + 3]))
        finite = bool(np.isfinite(final).all() and np.isfinite(distance))
        rows.append({
            "episode": episode + 1,
            "seed": args.seed + episode,
            "steps": len(qpos),
            "success": bool(finite and distance < 0.05),
            "final_distance_m": distance,
            "max_cube_z_m": max_z,
            "reached_box": bool(state.info["reached_box"]),
            "episode_return": reward,
            "final_arm_displacement": float(np.linalg.norm(final[env._robot_arm_qposadr] - initial[env._robot_arm_qposadr])),
            "early_termination": bool(state.done),
        })
        trajectories[f"qpos_{episode}"] = np.asarray(qpos)
        trajectories[f"target_{episode}"] = target
        print(json.dumps(rows[-1]), flush=True)
    output = args.output or args.checkpoint.parent / "evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "episodes": args.episodes,
        "seed": args.seed,
        "success_threshold_m": 0.05,
        "successes": sum(row["success"] for row in rows),
        "success_rate": sum(row["success"] for row in rows) / args.episodes,
        "mean_episode_return": float(np.mean([row["episode_return"] for row in rows])),
        "mean_final_distance_m": float(np.mean([row["final_distance_m"] for row in rows])),
        "elapsed_seconds": time.monotonic() - started,
        "per_episode": rows,
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(output.with_name("trajectories.npz"), **trajectories)
    print(f"SR: {result['successes']}/{args.episodes}", flush=True)


if __name__ == "__main__":
    main()
