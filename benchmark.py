import runtime

import argparse
import json
from pathlib import Path
import time

import jax
import torch
from mujoco_playground import registry, wrapper_torch

from config import ENV_NAME, build_env_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    runtime.configure_torch()
    jax.config.update("jax_default_matmul_precision", "highest")
    start = time.monotonic()
    cfg = build_env_cfg()
    env = registry.load(ENV_NAME, config=cfg)
    vector = wrapper_torch.RSLRLBraxWrapper(env, args.num_envs, 1, cfg.episode_length, 1)
    vector.device = torch.device("cpu")
    obs = vector.reset()
    print(f"reset: {time.monotonic() - start:.1f}s; obs: {obs.shape}", flush=True)
    action = torch.zeros(args.num_envs, env.action_size)
    vector.step(action)
    compiled = time.monotonic() - start
    print(f"compile: {compiled:.1f}s", flush=True)
    start = time.monotonic()
    for i in range(args.steps):
        vector.step(action)
        if i % 20 == 19:
            print(f"step: {i + 1}; elapsed: {time.monotonic() - start:.1f}s", flush=True)
    elapsed = time.monotonic() - start
    result = {"num_envs": args.num_envs, "steps": args.steps, "compile_seconds": compiled, "step_seconds": elapsed / args.steps, "transitions_per_second": args.num_envs * args.steps / elapsed}
    Path("artifacts").mkdir(exist_ok=True)
    Path(f"artifacts/benchmark_{args.num_envs}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
