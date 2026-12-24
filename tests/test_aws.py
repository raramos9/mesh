from datetime import datetime, timezone

from mesh import aws, config
from mesh.config import RunConfig

STACK = aws.Stack("db", "arn", "warn", "bucket", "123.dkr.ecr/mesh", "profile", "sg")


def run(env: str, device: str) -> RunConfig:
    return RunConfig("t", 10, 0, 2, {}, env=env, device=device)


def image(digest: str, minute: int, *tags: str) -> dict:
    return {"imageDigest": digest, "imageTags": list(tags), "imagePushedAt": datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc)}


def test_latest_image_matches_exact_env_tags():
    images = [
        image("aloha", 1, "aloha-r11", "aloha-r12"),
        image("old", 2, "libero-r12"),
        image("cpu", 3, "libero-r13"),
        image("gpu", 4, "libero-cuda-r1"),
    ]
    assert aws.newest_image_digest(images, "libero") == "cpu"
    assert aws.newest_image_digest(images, "libero-cuda") == "gpu"
    assert aws.newest_image_digest(images, "aloha") == "aloha"
    assert aws.newest_image_digest(images, "robocasa") is None
    assert aws.newest_image_digest([image("x", 1, "libero-r1-dirty", "libero-rx")], "libero") is None


def test_platform_is_chosen_by_env_and_device():
    assert aws.platform(run("aloha", "cpu")).instance_type == "c7g.xlarge"
    assert aws.platform(run("libero", "cpu")).instance_type == "c7i.2xlarge"
    gpu = aws.platform(run("libero", "cuda"))
    assert (gpu.instance_type, gpu.image_tag, gpu.root_gb) == ("g6.xlarge", "libero-cuda", 100)
    assert gpu.hourly_usd == 0.8048 + 100 * aws.GP3_USD_PER_GB_HOUR
    assert aws.platform(run("libero", "cpu")).root_gb == 40


def test_every_valid_device_pair_has_a_platform():
    for env, devices in config.DEVICES.items():
        for device in devices:
            assert aws.platform(run(env, device))


def test_only_cuda_workers_get_gpus():
    for key, platform in aws.PLATFORMS.items():
        script = aws.user_data(STACK, "tag", "img", "worker", 60, platform.docker_args)
        assert ("--gpus all" in script) == (key[1] == "cuda")
    assert "NVIDIA_DRIVER_CAPABILITIES=all" in aws.user_data(STACK, "t", "i", "w", 1, aws.PLATFORMS[("libero", "cuda")].docker_args)


def test_gpu_machines_refuse_more_processes_than_fit_in_memory():
    import pytest

    gpu = aws.PLATFORMS[("libero", "cuda")]
    aws.check_procs(gpu, 3)
    for procs in (0, 4):
        with pytest.raises(SystemExit, match="g6.xlarge runs 1 to 3"):
            aws.check_procs(gpu, procs)
