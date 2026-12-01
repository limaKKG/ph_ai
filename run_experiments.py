import argparse
import json
from pathlib import Path
import subprocess
import sys

from config import EXPERIMENTS


def run(command, name):
    Path("artifacts").mkdir(exist_ok=True)
    with Path(f"artifacts/{name}.log").open("a") as output:
        subprocess.run([sys.executable, "safe_run.py", "--timeout-min", "40", "--stats", f"artifacts/{name}_resources.json", "--", sys.executable, "-u", *command], stdout=output, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--max_iters", type=int, default=1001)
    args = parser.parse_args()
    for experiment in args.experiments:
        folder = Path("logs") / experiment
        result_path = folder / "result.json"
        if not result_path.exists():
            print(f"Обучение: {experiment}", flush=True)
            run(["train.py", "--exp_name", experiment, "--num_envs", str(args.num_envs), "--max_iters", str(args.max_iters)], experiment)
        result = json.loads(result_path.read_text())
        config = json.loads((folder / "config.json").read_text())
        expected_envs = int(args.num_envs * EXPERIMENTS[experiment].get("num_envs_factor", 1))
        if result["status"] != "completed" or result["max_iters"] != args.max_iters or config["num_envs"] != expected_envs:
            raise ValueError(f"Существующий запуск {experiment} имеет другую конфигурацию")
        if not (folder / "evaluation.json").exists():
            print(f"Оценка на 10 эпизодах: {experiment}", flush=True)
            run(["inference.py", "--checkpoint", str(folder / result["checkpoint"]), "--episodes", "10"], f"{experiment}_inference")
        evaluation = json.loads((folder / "evaluation.json").read_text())
        print(f"{experiment}: mean_reward={result['mean_reward']:.3f}; SR={evaluation['successes']}/10", flush=True)


if __name__ == "__main__":
    main()
