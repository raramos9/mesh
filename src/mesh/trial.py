from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np

class Outcome(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    SYSTEM_ERROR = "system_error"


@dataclass(frozen=True)
class TrialKey:
    run_id: str
    variant: str
    seed: int

    @property
    def id(self) -> str:
        return f"{self.run_id}/{self.variant}/{self.seed}"


@dataclass(frozen=True)
class Episode:
    rewards: np.ndarray
    actions: np.ndarray
    success_stage: int

    @property
    def steps(self) -> int:
        return len(self.rewards)

    @property
    def max_stage(self) -> int:
        return int(self.rewards.max(initial=0))

    @property
    def outcome(self) -> Outcome:
        return Outcome.SUCCESS if self.max_stage >= self.success_stage else Outcome.FAILURE

    @property
    def action_sha256(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.actions, dtype=np.float32).tobytes()).hexdigest()


@dataclass(frozen=True)
class Provenance:
    checkpoint: str
    checkpoint_revision: str
    config_hash: str
    image: str
    cpu_model: str
    gpu_model: str | None = None

    def to_dict(self) -> dict:
        raw = asdict(self)
        if raw["gpu_model"] is None:
            del raw["gpu_model"]
        return raw


@dataclass(frozen=True)
class TrialRecord:
    key: TrialKey
    outcome: Outcome
    max_stage: int | None
    steps: int | None
    action_sha256: str | None
    provenance: Provenance
    duration_s: float
    attempts: int
    video: str | None
    error: str | None = None

    @classmethod
    def from_episode(
        cls, key: TrialKey, episode: Episode, provenance: Provenance, duration_s: float, video: str | None
    ) -> TrialRecord:
        return cls(
            key=key,
            outcome=episode.outcome,
            max_stage=episode.max_stage,
            steps=episode.steps,
            action_sha256=episode.action_sha256,
            provenance=provenance,
            duration_s=duration_s,
            attempts=1,
            video=video,
        )

    @classmethod
    def from_error(cls, key: TrialKey, provenance: Provenance, duration_s: float, error: str) -> TrialRecord:
        return cls(
            key=key,
            outcome=Outcome.SYSTEM_ERROR,
            max_stage=None,
            steps=None,
            action_sha256=None,
            provenance=provenance,
            duration_s=duration_s,
            attempts=1,
            video=None,
            error=error,
        )

    @classmethod
    def from_dict(cls, raw: dict) -> TrialRecord:
        return cls(
            **{
                **raw,
                "key": TrialKey(**raw["key"]),
                "outcome": Outcome(raw["outcome"]),
                "provenance": Provenance(**raw["provenance"]),
            }
        )

    def to_json(self) -> str:
        raw = asdict(self)
        raw["provenance"] = self.provenance.to_dict()
        return json.dumps(raw, indent=2)
