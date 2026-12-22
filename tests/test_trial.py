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


def test_zero_delay_keeps_existing_config_hashes():
    run = config.load(CONFIG)
    assert run.variant_hash("A") == "8c7ffc2ed484861b"
    assert run.variant_hash("B") == "460e082956d8c544"


def test_delayed_actions_apply_each_action_k_steps_late():
    from mesh.sim import DelayedActions

    class Recorder:
        def __init__(self):
            self.applied = []

        def reset(self, **kwargs):
            return None

        def step(self, action):
            self.applied.append(action)

    inner = Recorder()
    env = DelayedActions(inner, 2)
    env.reset(seed=0)
    for a in [10, 11, 12, 13]:
        env.step(a)
    assert inner.applied == [10, 10, 10, 11]
    env.reset(seed=1)
    env.step(20)
    assert inner.applied[-1] == 20
