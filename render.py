import runtime

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
from ml_collections import ConfigDict
import mujoco
from mujoco_playground import registry
import numpy as np
from PIL import Image, ImageDraw

from config import ENV_NAME


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.folder / "config.json").read_text())
    evaluation = json.loads((args.folder / "evaluation.json").read_text())
    cfg = ConfigDict(metadata["env"])
    cfg.impl = "jax"
    env = registry.load(ENV_NAME, config=cfg)
    data = mujoco.MjData(env.mj_model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.55, 0, 0.2]
    camera.distance = 1.65
    camera.azimuth = 135
    camera.elevation = -25
    output = args.output or args.folder / "rollout.mp4"
    with np.load(args.folder / "trajectories.npz") as trajectories, mujoco.Renderer(env.mj_model, height=480, width=640) as renderer, imageio.get_writer(output, fps=25, codec="libx264", quality=7, ffmpeg_params=["-threads", "1"]) as writer:
        for episode, result in enumerate(evaluation["per_episode"]):
            data.mocap_pos[env._mocap_target] = trajectories[f"target_{episode}"]
            for frame, qpos in enumerate(trajectories[f"qpos_{episode}"]):
                if frame % 2:
                    continue
                data.qpos[:] = qpos
                mujoco.mj_forward(env.mj_model, data)
                renderer.update_scene(data, camera=camera)
                picture = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(picture)
                draw.rectangle((0, 0, 640, 28), fill=(15, 20, 28))
                draw.text((10, 8), f"{args.folder.name} | episode {episode + 1}/10 | final distance {result['final_distance_m']:.3f} m | success {int(result['success'])}", fill="white")
                writer.append_data(np.asarray(picture))
                if episode in (0, 1, 2) and frame == len(trajectories[f"qpos_{episode}"]) - 2:
                    picture.save(output.with_name(f"episode_{episode + 1}.png"))
    print(output, flush=True)


if __name__ == "__main__":
    main()
