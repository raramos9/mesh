from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from enum import StrEnum

from mesh.config import RunConfig
from mesh.trial import Episode, Outcome, Provenance, TrialKey, TrialRecord


class Refused(Exception):
    pass


class Verdict(StrEnum):
    EXACT = "exact"
    SAME_OUTCOME = "same outcome"
    DIFFERENT_OUTCOME = "different outcome"


@dataclass(frozen=True)
class Replay:
    key: TrialKey
    verdict: Verdict
    recorded_outcome: Outcome
    replayed_outcome: Outcome
    recorded_steps: int
    replayed_steps: int
    recorded_action_sha256: str
    replayed_action_sha256: str
    recorded_image: str
    recorded_cpu_model: str
    provenance: Provenance
    video: str | None

    def to_json(self) -> str:
        raw = asdict(self)
        raw["provenance"] = self.provenance.to_dict()
        return json.dumps(raw, indent=2)

    def line(self) -> str:
        cpu = "" if self.provenance.cpu_model == self.recorded_cpu_model else (
            f" (recorded on {self.recorded_cpu_model}, replayed on {self.provenance.cpu_model})"
        )
        return (
            f"{self.key.id} {self.verdict}: recorded {self.recorded_outcome} in {self.recorded_steps} steps, "
            f"replayed {self.replayed_outcome} in {self.replayed_steps} steps{cpu}"
        )

    @classmethod
    def from_dict(cls, raw: dict) -> Replay:
        return cls(
            **{
                **raw,
                "key": TrialKey(**raw["key"]),
                "verdict": Verdict(raw["verdict"]),
                "recorded_outcome": Outcome(raw["recorded_outcome"]),
                "replayed_outcome": Outcome(raw["replayed_outcome"]),
                "provenance": Provenance(**raw["provenance"]),
            }
        )


def check(run: RunConfig, record: TrialRecord, published: frozenset[str]) -> None:
    if record.action_sha256 is None:
        raise Refused(f"{record.key.id} ended in a system error, so there is nothing to replay")
    variant = run.variants[record.key.variant]
    if record.provenance.checkpoint_revision not in published:
        raise Refused(
            f"{record.key.id} names checkpoint revision {record.provenance.checkpoint_revision!r}, "
            f"which is not a commit in the history of {variant.checkpoint}@{variant.revision}"
        )
    expected = run.variant_hash(record.key.variant)
    if record.provenance.config_hash != expected:
        raise Refused(
            f"{record.key.id} ran with config {record.provenance.config_hash}, the run's config is now {expected}"
        )


def judge(record: TrialRecord, episode: Episode) -> Verdict:
    if episode.action_sha256 == record.action_sha256:
        return Verdict.EXACT
    if episode.outcome == record.outcome:
        return Verdict.SAME_OUTCOME
    return Verdict.DIFFERENT_OUTCOME


def build(record: TrialRecord, episode: Episode, provenance: Provenance, video: str | None) -> Replay:
    return Replay(
        key=record.key,
        verdict=judge(record, episode),
        recorded_outcome=record.outcome,
        replayed_outcome=episode.outcome,
        recorded_steps=record.steps,
        replayed_steps=episode.steps,
        recorded_action_sha256=record.action_sha256,
        replayed_action_sha256=episode.action_sha256,
        recorded_image=record.provenance.image,
        recorded_cpu_model=record.provenance.cpu_model,
        provenance=provenance,
        video=video,
    )


def sample(keys: list[TrialKey], count: int, sampling_seed: int) -> list[TrialKey]:
    picked = random.Random(sampling_seed).sample(keys, min(count, len(keys)))
    return sorted(picked, key=lambda k: (k.seed, k.variant))


def parse_key(text: str) -> TrialKey:
    run_id, variant, seed = text.rsplit("/", 2)
    return TrialKey(run_id, variant, int(seed))


def stem(key: TrialKey) -> str:
    return f"replays/{key.run_id}/{key.variant}/{key.seed}"
