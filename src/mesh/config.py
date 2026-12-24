from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

SUCCESS_STAGE = {"aloha": 4, "libero": 1}
DEVICES = {"aloha": {"cpu"}, "libero": {"cpu", "cuda"}}


@dataclass(frozen=True)
class Variant:
    name: str
    checkpoint: str
    revision: str
    n_action_steps: int
    action_delay_steps: int = 0


@dataclass(frozen=True)
class RunConfig:
    task: str
    episode_steps: int
    seed_start: int
    seed_count: int
    variants: dict[str, Variant]
    env: str = "aloha"
    device: str = "cpu"

    def to_dict(self) -> dict:
        raw = asdict(self)
        if self.device == "cpu":
            del raw["device"]
        return raw

    @property
    def success_stage(self) -> int:
        return SUCCESS_STAGE[self.env]

    @property
    def seeds(self) -> range:
        return range(self.seed_start, self.seed_start + self.seed_count)

    def variant_hash(self, name: str) -> str:
        body = {"task": self.task, "episode_steps": self.episode_steps, **asdict(self.variants[name])}
        del body["name"]
        if self.env != "aloha":
            body["env"] = self.env
        if self.device != "cpu":
            body["device"] = self.device
        if not body["action_delay_steps"]:
            del body["action_delay_steps"]
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def libero_case(seed: int, task_ids: list[int]) -> tuple[int, int]:
    return task_ids[seed % len(task_ids)], seed // len(task_ids)


def load(path: Path) -> RunConfig:
    raw = yaml.safe_load(path.read_text())
    env = str(raw.get("env", "aloha"))
    if env not in SUCCESS_STAGE:
        raise ValueError(f"{path}: env must be one of {sorted(SUCCESS_STAGE)}, found {env!r}")
    device = str(raw.get("device", "cpu"))
    if device not in DEVICES[env]:
        raise ValueError(f"{path}: env {env} supports device {sorted(DEVICES[env])}, found {device!r}")
    variants = {
        name: Variant(
            name=name,
            checkpoint=str(v["checkpoint"]),
            revision=str(v.get("revision", "main")),
            n_action_steps=int(v["n_action_steps"]),
            action_delay_steps=int(v.get("action_delay_steps", 0)),
        )
        for name, v in raw["variants"].items()
    }
    if len(variants) != 2:
        raise ValueError(f"{path}: a run compares exactly 2 variants, found {len(variants)}")
    return RunConfig(
        task=str(raw["task"]),
        episode_steps=int(raw["episode_steps"]),
        seed_start=int(raw["seeds"]["start"]),
        seed_count=int(raw["seeds"]["count"]),
        variants=variants,
        env=env,
        device=device,
    )


def max_cost_usd(path: Path) -> float | None:
    raw = yaml.safe_load(path.read_text())
    return float(raw["max_cost_usd"]) if "max_cost_usd" in raw else None
