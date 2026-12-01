import runtime

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import jax
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, EXPERIMENTS, build_env_cfg, build_runner_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", default="baseline")
    parser.add_argument("--experiment", choices=list(EXPERIMENTS))
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--max_iters", type=int, default=1001)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save_interval", type=int, default=250)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--reward", action="append", default=[])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.num_envs, args.max_iters, args.save_interval) <= 0:
        parser.error("Число сред, итераций и интервал сохранения должны быть положительными")
    if Path(args.exp_name).name != args.exp_name or args.exp_name in (".", ".."):
        parser.error("Некорректное имя эксперимента")
    runtime.configure_torch()
    jax.config.update("jax_default_matmul_precision", "highest")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    experiment = args.experiment or (args.exp_name if args.exp_name in EXPERIMENTS else "baseline")
    change = deepcopy(EXPERIMENTS[experiment])
    reward = change.get("reward", {})
    for entry in args.reward:
        key, value = entry.split("=", 1)
        reward[key] = float(value)
    num_envs = int(args.num_envs * change.get("num_envs_factor", 1))
    if num_envs < 1:
        parser.error("После изменения масштаба нужна хотя бы одна среда")
    log_dir = Path("logs") / args.exp_name
    log_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    env_cfg = build_env_cfg(reward)
    raw_env = registry.load(ENV_NAME, config=env_cfg)
    cfg = build_runner_cfg(raw_env.observation_size)
    cfg.update(seed=args.seed, max_iterations=args.max_iters, save_interval=args.save_interval)
    if args.learning_rate is not None:
        cfg["algorithm"]["learning_rate"] = args.learning_rate
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "exp_name": args.exp_name,
        "command": [sys.executable, *sys.argv],
        "num_envs": num_envs,
        "max_iters": args.max_iters,
        "seed": args.seed,
        "device": args.device,
        "env": env_cfg.to_dict(),
        "runner": deepcopy(cfg),
        "reward_changes": reward,
        "versions": {name: importlib.metadata.version(name) for name in ("playground", "rsl-rl-lib", "jax", "torch", "mujoco", "mujoco-mjx")},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_hashes": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ("train.py", "config.py", "runtime.py")},
    }
    (log_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    vector = wrapper_torch.RSLRLBraxWrapper(raw_env, num_envs, args.seed, env_cfg.episode_length, 1, device_rank=int(args.device.split(":")[-1]) if args.device.startswith("cuda:") else None)
    vector.device = torch.device(args.device)
    vector.cfg = metadata["env"]
    runner = OnPolicyRunner(vector, deepcopy(cfg), str(log_dir), device=args.device)
    original_log = runner.logger.log
    final = {}
    with (log_dir / "metrics.jsonl").open("w") as metrics:
        def record(**values):
            original_log(**values)
            row = {
                "iteration": values["it"],
                "mean_reward": statistics.mean(runner.logger.rewbuffer) if runner.logger.rewbuffer else None,
                "mean_episode_length": statistics.mean(runner.logger.lenbuffer) if runner.logger.lenbuffer else None,
                "collect_seconds": values["collect_time"],
                "learn_seconds": values["learn_time"],
                "elapsed_seconds": time.monotonic() - started,
                "learning_rate": values["learning_rate"],
                "loss": values["loss_dict"],
            }
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            final.clear()
            final.update(row)
        runner.logger.log = record
        runner.learn(args.max_iters, init_at_random_ep_len=False)
    final.update(status="completed", num_envs=num_envs, max_iters=args.max_iters, transitions=num_envs * args.max_iters * cfg["num_steps_per_env"], checkpoint=f"model_{runner.current_learning_iteration}.pt", total_seconds=time.monotonic() - started)
    (log_dir / "result.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
