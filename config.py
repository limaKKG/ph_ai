from copy import deepcopy

ENV_NAME = "PandaPickCube"
ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = "elu"
INIT_NOISE_STD = 1.0
EXPERIMENTS = {
    "baseline": {},
    "num_envs_half": {"num_envs_factor": 0.5},
    "box_target_strong": {"reward": {"box_target": 40.0}},
    "qpos_strong": {"reward": {"robot_target_qpos": 30.0}},
    "box_target_weak": {"reward": {"box_target": 4.0}},
}


def build_runner_cfg(obs_size):
    from mujoco_playground.config import manipulation_params

    cfg = deepcopy(manipulation_params.rsl_rl_config(ENV_NAME).to_dict())
    cfg.pop("policy", None)
    cfg["actor"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": ACTOR_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": INIT_NOISE_STD,
        },
    }
    cfg["critic"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": CRITIC_HIDDEN_DIMS,
        "activation": ACTIVATION,
    }
    cfg["obs_groups"] = {
        "actor": ["state"],
        "critic": ["privileged_state" if isinstance(obs_size, dict) else "state"],
    }
    cfg["logger"] = "tensorboard"
    return cfg


def build_env_cfg(reward=None):
    from mujoco_playground import registry

    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    for key, value in (reward or {}).items():
        if key not in cfg.reward_config.scales:
            raise ValueError(f"Неизвестный вес награды: {key}")
        cfg.reward_config.scales[key] = float(value)
    return cfg
