import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from config import EXPERIMENTS


def main():
    output = Path("results")
    output.mkdir(exist_ok=True)
    summaries = []
    base_config = json.loads(Path("logs/baseline/config.json").read_text())
    base_result = json.loads(Path("logs/baseline/result.json").read_text())
    base_evaluation = json.loads(Path("logs/baseline/evaluation.json").read_text())
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    for experiment, ax in zip(EXPERIMENTS, axes.flat):
        source = Path("logs") / experiment
        config = json.loads((source / "config.json").read_text())
        result = json.loads((source / "result.json").read_text())
        evaluation = json.loads((source / "evaluation.json").read_text())
        checkpoint = source / result["checkpoint"]
        if result["status"] != "completed" or result["iteration"] != config["max_iters"] - 1:
            raise ValueError(f"Обучение {experiment} не завершено")
        if evaluation["episodes"] != 10 or evaluation["seed"] != 42 or evaluation["success_threshold_m"] != 0.05:
            raise ValueError(f"Некорректный протокол оценки: {experiment}")
        if evaluation["checkpoint_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
            raise ValueError(f"Оценён другой checkpoint: {experiment}")
        with np.load(source / "trajectories.npz") as trajectories:
            for episode, row in enumerate(evaluation["per_episode"]):
                states = trajectories[f"qpos_{episode}"]
                target = trajectories[f"target_{episode}"]
                distance = float(np.linalg.norm(states[-1, 9:12] - target))
                if not np.isfinite(states).all() or not np.isclose(distance, row["final_distance_m"], atol=1e-6) or bool(distance < 0.05) != row["success"] or len(states) != row["steps"] or row["seed"] != 42 + episode:
                    raise ValueError(f"Метрики не совпадают с траекторией: {experiment}, эпизод {episode + 1}")
        if len(evaluation["per_episode"]) != 10 or evaluation["successes"] != sum(row["success"] for row in evaluation["per_episode"]):
            raise ValueError(f"Неверный подсчёт SR: {experiment}")
        expected_env = json.loads(json.dumps(base_config["env"]))
        expected_env["reward_config"]["scales"].update(EXPERIMENTS[experiment].get("reward", {}))
        expected_count = int(base_config["num_envs"] * EXPERIMENTS[experiment].get("num_envs_factor", 1))
        if config["runner"] != base_config["runner"] or config["env"] != expected_env or config["num_envs"] != expected_count or config["seed"] != base_config["seed"]:
            raise ValueError(f"Нарушен принцип одного изменения: {experiment}")
        if any(config[key] != base_config[key] for key in ("versions", "source_hashes", "device")):
            raise ValueError(f"Между экспериментами изменилось окружение или код: {experiment}")
        destination = output / experiment
        destination.mkdir(exist_ok=True)
        for name in ("config.json", "result.json", "evaluation.json", "metrics.jsonl", "trajectories.npz", result["checkpoint"]):
            shutil.copy2(source / name, destination / name)
        for pattern in ("events.out.tfevents.*", "rollout.mp4", "episode_*.png"):
            for path in source.glob(pattern):
                shutil.copy2(path, destination / path.name)
        for suffix in ("resources", "inference_resources", "render_resources"):
            path = Path("artifacts") / f"{experiment}_{suffix}.json"
            if path.exists():
                shutil.copy2(path, destination / f"{suffix}.json")
        command = f"python train.py --exp_name {experiment} --num_envs {base_config['num_envs']} --max_iters {config['max_iters']}"
        change = "; ".join(f"env_cfg.reward_config.scales.{key} = {value}" for key, value in config["reward_changes"].items()) or "—"
        summaries.append({
            "experiment": experiment,
            "num_envs": config["num_envs"],
            "max_iters": config["max_iters"],
            "code_change": change,
            "command": command,
            "mean_reward": result["mean_reward"],
            "successes": evaluation["successes"],
            "episodes": evaluation["episodes"],
            "delta_mean_reward": result["mean_reward"] - base_result["mean_reward"],
            "delta_successes": evaluation["successes"] - base_evaluation["successes"],
            "training_seconds": result["total_seconds"],
            "mean_final_distance_m": evaluation["mean_final_distance_m"],
            "reached_box_episodes": sum(row["reached_box"] for row in evaluation["per_episode"]),
            "lifted_above_0_2m_episodes": sum(row["max_cube_z_m"] > 0.2 for row in evaluation["per_episode"]),
            "mean_final_arm_displacement": float(np.mean([row["final_arm_displacement"] for row in evaluation["per_episode"]])),
            "checkpoint_sha256": evaluation["checkpoint_sha256"],
        })
        metrics = [json.loads(line) for line in (source / "metrics.jsonl").read_text().splitlines()]
        rows = [row for row in metrics if row["mean_reward"] is not None]
        events = EventAccumulator(str(source), size_guidance={"scalars": 0}).Reload().Scalars("Train/mean_reward")
        if len(events) != len(rows) or any(event.step != row["iteration"] or not np.isclose(event.value, row["mean_reward"], rtol=1e-6) for event, row in zip(events, rows)):
            raise ValueError(f"TensorBoard и журнал метрик различаются: {experiment}")
        x = np.array([row["iteration"] for row in rows])
        y = np.array([row["mean_reward"] for row in rows])
        ax.plot(x, y, color="#3267a8", alpha=0.25, linewidth=1)
        if len(y) >= 20:
            ax.plot(x[19:], np.convolve(y, np.ones(20) / 20, mode="valid"), color="#3267a8", linewidth=1.5)
        ax.set_title(f"{experiment} | SR {evaluation['successes']}/10")
        ax.set_xlabel("PPO iteration")
        ax.set_ylabel("Mean episode reward")
        ax.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)
    (output / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n")
    aborted = []
    for path in sorted(Path("artifacts/aborted").glob("*/*_resources.json")):
        resource = json.loads(path.read_text())
        resource["attempt"] = path.parent.name
        aborted.append(resource)
    (output / "interrupted_attempts.json").write_text(json.dumps(aborted, indent=2) + "\n")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
