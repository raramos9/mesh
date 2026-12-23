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
from lerobot.envs import descriptor_features, make_env, make_env_pre_post_processors, validate_checkpoint
from lerobot.envs.configs import AlohaEnvConfig
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.io_utils import write_video
from lerobot.utils.random_utils import set_seed

from mesh.config import RunConfig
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
        )

        env_cfg = AlohaEnvConfig(task=run.task, episode_length=run.episode_steps)
        policy_cfg = PreTrainedConfig.from_pretrained(
            variant.checkpoint,
            revision=revision,
            cli_overrides=[f"--n_action_steps={variant.n_action_steps}"],
        )
        policy_cfg.pretrained_path = Path(variant.checkpoint)
        policy_cfg.device = "cpu"

        envs = make_env(env_cfg, n_envs=1)
        self.env = next(env for tasks in envs.values() for env in tasks.values())
        if variant.action_delay_steps:
            self.env = DelayedActions(self.env, variant.action_delay_steps)
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
        descriptor = getattr(self.env, "descriptor", None)
        if descriptor is not None:
            env_cfg.features = descriptor_features(descriptor)
            validate_checkpoint(
                descriptor, policy_cfg, {}, env_preprocessor=self.env_pre, env_postprocessor=self.env_post
            )

        self.policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=policy_cfg.pretrained_path,
            pretrained_revision=revision,
            preprocessor_overrides={
                "device_processor": {"device": "cpu"},
                "rename_observations_processor": {"rename_map": {}},
            },
        )
        self.fps = env_cfg.fps

    def run(self, seed: int, video: Path | None) -> Episode:
        set_seed(seed)
        frames: list[np.ndarray] = []
        render = (lambda env: frames.append(env.call("render")[0])) if video else None
        with torch.no_grad():
            out = rollout(
                env=self.env,
                policy=self.policy,
                env_preprocessor=self.env_pre,
                env_postprocessor=self.env_post,
                preprocessor=self.pre,
                postprocessor=self.post,
                seeds=[seed],
                render_callback=render,
            )
        done = out["done"][0].numpy()
        steps = int(np.argmax(done)) + 1 if done.any() else len(done)
        if video:
            video.parent.mkdir(parents=True, exist_ok=True)
            write_video(video, frames, fps=self.fps)
        return Episode(rewards=out["reward"][0, :steps].numpy(), actions=out["action"][0, :steps].numpy())
