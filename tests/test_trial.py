import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from mesh import config
from mesh.trial import Episode, Outcome, Provenance, TrialKey, TrialRecord

CONFIG = Path(__file__).parent.parent / "configs" / "transfer_cube.yaml"
CONFIGS = Path(__file__).parent.parent / "configs"
LIBERO = CONFIGS / "libero_object.yaml"
needs_libero = pytest.mark.skipif(importlib.util.find_spec("libero") is None, reason="LIBERO runs only on Linux")


def episode(stages: list[int]) -> Episode:
    return Episode(rewards=np.array(stages, dtype=np.float32), actions=np.zeros((len(stages), 14)), success_stage=4)


def test_outcome_follows_highest_stage():
    assert episode([0, 1, 4]).outcome is Outcome.SUCCESS
    assert episode([0, 1, 3, 2]).outcome is Outcome.FAILURE
    assert episode([0, 3, 2]).max_stage == 3


def test_action_hash_changes_with_any_action():
    a = episode([0, 1])
    b = Episode(rewards=a.rewards, actions=a.actions.copy(), success_stage=4)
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


def test_libero_config_hashes_apart_from_aloha_and_succeeds_at_stage_one():
    run = config.load(LIBERO)
    assert run.env == "libero" and run.success_stage == 1
    aloha = dataclasses.replace(run, env="aloha")
    assert run.variant_hash("A") != aloha.variant_hash("A")


def test_unknown_env_is_refused(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(LIBERO.read_text().replace("env: libero", "env: robocasa"))
    with pytest.raises(ValueError, match="env must be one of"):
        config.load(path)


def test_seeds_walk_every_task_before_the_next_layout():
    tasks = list(range(10))
    cases = [config.libero_case(seed, tasks) for seed in range(500)]
    assert cases[:3] == [(0, 0), (1, 0), (2, 0)]
    assert cases[10] == (0, 1) and cases[499] == (9, 49)
    assert len(set(cases)) == 500


@pytest.mark.sim
@needs_libero
def test_libero_seed_replays_exactly_within_a_process():
    from mesh.sim import Sim

    sim = Sim(config.load(LIBERO), "A")
    first = sim.run(3, video=None)
    other = sim.run(13, video=None)
    again = sim.run(3, video=None)
    assert first.action_sha256 == again.action_sha256
    assert first.action_sha256 != other.action_sha256


def write_config(tmp_path, env="libero", device=None):
    text = LIBERO.read_text().replace("env: libero", f"env: {env}")
    path = tmp_path / "run.yaml"
    path.write_text(text + (f"device: {device}\n" if device else ""))
    return path


def test_device_defaults_to_cpu_and_cuda_is_allowed_for_libero(tmp_path):
    assert config.load(LIBERO).device == "cpu"
    assert config.load(write_config(tmp_path, device="cuda")).device == "cuda"


def test_unsupported_device_pairs_are_refused_naming_the_file(tmp_path):
    for env, device in [("aloha", "cuda"), ("libero", "tpu")]:
        path = write_config(tmp_path, env, device)
        with pytest.raises(ValueError, match=f"{path}.*supports device"):
            config.load(path)


def test_cpu_hashes_are_unchanged_and_cuda_hashes_differ():
    run = config.load(LIBERO)
    assert run.variant_hash("A") == "97a8f4e12cd346e6"
    assert run.variant_hash("W") == "6eb335f3c0fa71ca"
    assert config.load(CONFIGS / "transfer_cube.yaml").variant_hash("A") == "8c7ffc2ed484861b"
    cuda = dataclasses.replace(run, device="cuda")
    assert cuda.variant_hash("A") != run.variant_hash("A")


def test_gpu_config_is_a_cuda_libero_run_with_a_milder_delay():
    run = config.load(CONFIGS / "libero_object_gpu.yaml")
    assert (run.env, run.device) == ("libero", "cuda")
    assert run.variants["W"].action_delay_steps == 4


def test_stored_config_omits_device_only_for_cpu():
    run = config.load(LIBERO)
    assert "device" not in run.to_dict()
    assert dataclasses.replace(run, device="cuda").to_dict()["device"] == "cuda"


def test_provenance_omits_gpu_model_unless_set():
    cpu = Provenance("c", "r", "h", "img", "cpu")
    gpu = dataclasses.replace(cpu, gpu_model="NVIDIA L4")
    assert "gpu_model" not in cpu.to_dict()
    assert gpu.to_dict()["gpu_model"] == "NVIDIA L4"
    for provenance in (cpu, gpu):
        record = TrialRecord.from_error(TrialKey("r", "A", 0), provenance, 1.0, "boom")
        raw = json.loads(record.to_json())
        assert ("gpu_model" in raw["provenance"]) == (provenance.gpu_model is not None)
        assert TrialRecord.from_dict(raw) == record
