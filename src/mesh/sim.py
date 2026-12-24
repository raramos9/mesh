from __future__ import annotations

import os
import platform
import subprocess
from collections import deque
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import (
    descriptor_features,
    make_env,
    make_env_pre_post_processors,
    make_task_env,
    validate_checkpoint,
)
from lerobot.envs.configs import AlohaEnvConfig, LiberoEnvConfig
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.io_utils import write_video
from lerobot.utils.random_utils import set_seed

from mesh.config import RunConfig, libero_case
from mesh.trial import Episode, Provenance


def cpu_model() -> str:
    if platform.system() == "Darwin":
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
    fields = dict(
        (k.strip(), v.strip()) for k, _, v in (line.partition(":") for line in Path("/proc/cpuinfo").read_text().splitlines())
    )
    if "model name" in fields:
        return fields["model name"]
    return f"arm implementer {fields.get('CPU implementer', '?')} part {fields.get('CPU part', '?')}"


RENAME_MAP = {
    "aloha": {},
    "libero": {
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    },
}


class DelayedActions:
    def __init__(self, env, steps: int):
        self._env, self._steps, self._pending = env, steps, deque()

    def __getattr__(self, name: str):
        return getattr(self._env, name)

    def reset(self, *args, **kwargs):
        self._pending.clear()
        return self._env.reset(*args, **kwargs)

    def step(self, action):
        if not self._pending:
            self._pending.extend([action] * self._steps)
        self._pending.append(action)
        return self._env.step(self._pending.popleft())


class Sim:
    def __init__(self, run: RunConfig, variant_name: str, revision: str | None = None):
        torch.set_num_threads(1)
        variant = run.variants[variant_name]
        revision = revision or HfApi().model_info(variant.checkpoint, revision=variant.revision).sha
        self.provenance = Provenance(
            checkpoint=variant.checkpoint,
            checkpoint_revision=revision,
            config_hash=run.variant_hash(variant_name),
            image=os.environ.get("MESH_IMAGE", "local"),
            cpu_model=cpu_model(),
            gpu_model=torch.cuda.get_device_name(0) if run.device == "cuda" else None,
        )

        rename_map = RENAME_MAP[run.env]
        policy_cfg = PreTrainedConfig.from_pretrained(
            variant.checkpoint,
            revision=revision,
            cli_overrides=[f"--n_action_steps={variant.n_action_steps}"],
        )
        policy_cfg.pretrained_path = Path(variant.checkpoint)
        policy_cfg.device = run.device

        self.run_config, self.delay = run, variant.action_delay_steps
        if run.env == "libero":
            env_cfg = LiberoEnvConfig(task=run.task, episode_length=run.episode_steps)
            first = make_task_env(env_cfg, run.task)
            self.task_ids = first.tasks[run.task]
            descriptor = first.descriptor
            first.close()
            self.env = None
        else:
            env_cfg = AlohaEnvConfig(task=run.task, episode_length=run.episode_steps)
            envs = make_env(env_cfg, n_envs=1)
            self.env = next(env for tasks in envs.values() for env in tasks.values())
            if self.delay:
                self.env = DelayedActions(self.env, self.delay)
            descriptor = getattr(self.env, "descriptor", None)
        self.env_cfg = env_cfg
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
        if descriptor is not None:
            env_cfg.features = descriptor_features(descriptor)
            validate_checkpoint(
                descriptor, policy_cfg, rename_map, env_preprocessor=self.env_pre, env_postprocessor=self.env_post
            )

        self.policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map=rename_map)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=policy_cfg.pretrained_path,
            pretrained_revision=revision,
            preprocessor_overrides={
                "device_processor": {"device": run.device},
                "rename_observations_processor": {"rename_map": rename_map},
            },
        )
        self.fps = env_cfg.fps

    def trial_env(self, seed: int):
        if self.env is not None:
            return self.env
        task_id, layout = libero_case(seed, self.task_ids)
        env = make_task_env(self.env_cfg, self.run_config.task, task_id)
        env._build()
        for sub in env._envs:
            sub.unwrapped.init_state_id = layout
        return DelayedActions(env, self.delay) if self.delay else env

    def run(self, seed: int, video: Path | None) -> Episode:
        env = self.trial_env(seed)
        set_seed(seed)
        frames: list[np.ndarray] = []
        render = (lambda env: frames.append(env.call("render")[0])) if video else None
        try:
            with torch.no_grad():
                out = rollout(
                    env=env,
                    policy=self.policy,
                    env_preprocessor=self.env_pre,
                    env_postprocessor=self.env_post,
                    preprocessor=self.pre,
                    postprocessor=self.post,
                    seeds=[seed],
                    render_callback=render,
                )
        finally:
            if env is not self.env:
                env.close()
        done = out["done"][0].numpy()
        steps = int(np.argmax(done)) + 1 if done.any() else len(done)
        if video:
            video.parent.mkdir(parents=True, exist_ok=True)
            write_video(video, frames, fps=self.fps)
        return Episode(
            rewards=out["reward"][0, :steps].numpy(),
            actions=out["action"][0, :steps].numpy(),
            success_stage=self.run_config.success_stage,
        )
