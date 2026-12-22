from pathlib import Path

import numpy as np
import pytest

from mesh import config
from mesh.trial import Episode, Outcome

CONFIG = Path(__file__).parent.parent / "configs" / "transfer_cube.yaml"


def episode(stages: list[int]) -> Episode:
    return Episode(rewards=np.array(stages, dtype=np.float32), actions=np.zeros((len(stages), 14)))


def test_outcome_follows_highest_stage():
    assert episode([0, 1, 4]).outcome is Outcome.SUCCESS
    assert episode([0, 1, 3, 2]).outcome is Outcome.FAILURE
    assert episode([0, 3, 2]).max_stage == 3


def test_action_hash_changes_with_any_action():
    a = episode([0, 1])
    b = Episode(rewards=a.rewards, actions=a.actions.copy())
    b.actions[1, 3] = 1e-6
    assert a.action_sha256 != b.action_sha256


def test_config_expands_seeds_and_hashes_variants_apart():
    run = config.load(CONFIG)
    assert set(run.variants) == {"A", "B"}
    assert len(run.seeds) == 500
    assert run.variant_hash("A") != run.variant_hash("B")


@pytest.mark.sim
def test_seed_replays_exactly_within_a_process():
    from mesh.sim import Sim

    sim = Sim(config.load(CONFIG), "A")
    first = sim.run(1000, video=None)
    sim.run(995, video=None)
    again = sim.run(1000, video=None)
    assert first.action_sha256 == again.action_sha256
    assert first.outcome is again.outcome
