# mesh

mesh compares two versions of a robot policy in simulation and tells you whether one is really better. It runs hundreds of seeded trials per variant on a fleet of AWS Spot machines. Every trial gets a record, a video and an action hash. The report says whether the difference between the variants is real or within noise.

A policy is the model that controls the robot. It reads camera images and joint positions, and for vision-language-action models a text instruction, and outputs motor commands many times a second. A variant is a policy checkpoint plus the settings it runs with.

## What it guarantees

- **Paired trials.** Both variants run the same seeds, so seed 17 means the same starting scene for A and for B.
- **Exact replay.** Each trial stores a SHA-256 of every action it sent. `mesh replay` reruns a trial and checks the hash matches. Replays run on the same CPU type that recorded the trial, because floating-point paths differ between CPUs.
- **Crashes are not failures.** A worker that dies mid-trial loses its 60-second lease, and the trial is retried. After three system errors the trial is marked as such and left out of the comparison.
- **Pinned provenance.** Records name the checkpoint commit, the config hash, the worker image digest and the CPU model. Replay refuses a trial whose config has changed since it ran.

## Environments

| env | tasks | trial | success | workers |
|---|---|---|---|---|
| `aloha` | `AlohaTransferCube-v0` | seed | reward reaches stage 4 | c7g.xlarge (Graviton, ARM) |
| `libero` | a LIBERO suite, e.g. `libero_object` | seed → task and starting layout | LIBERO's success flag | c7i.2xlarge (x86), or g6.xlarge (NVIDIA L4) with `device: cuda` |

For LIBERO, seed `s` runs task `s mod n` at starting layout `s ÷ n`, where `n` is the number of tasks in the suite. With 10 tasks and 50 layouts per task, seeds 0 to 499 cover every task and layout once. LIBERO only installs on Linux, so LIBERO trials run in the x86 worker image, never on a Mac.

Never compare trials from different machines in one run. macOS and Linux renderers, and ARM and x86 CPUs, produce different actions from the same seed.

## Configs

A run config names the env, the task, the episode length, the seeds and exactly two variants.

```yaml
env: libero
task: libero_object
episode_steps: 280
seeds: {start: 0, count: 500}
variants:
  A:
    checkpoint: lerobot/smolvla_libero
    revision: main
    n_action_steps: 10
  W:
    checkpoint: lerobot/smolvla_libero
    revision: main
    n_action_steps: 10
    action_delay_steps: 12
```

`env` defaults to `aloha`. `revision` is a branch or commit of the Hugging Face checkpoint, resolved to a commit when a worker starts. `action_delay_steps` delays every action by that many control steps. It is a deliberately weakened control for checking that mesh can detect a regression.

Configs in `configs/`:

- `transfer_cube.yaml` compares ACT with 100 vs 50 actions per chunk on the ALOHA cube task, 500 seeds.
- `weakened.yaml` compares ACT against itself with a 240 ms action delay.
- `short.yaml` is a 20-seed, 50-step ALOHA config for tests.
- `libero_object.yaml` compares SmolVLA against itself with an action delay on `libero_object`.
- `libero_object_gpu.yaml` is the same comparison on a GPU, with a milder 4-step delay.

`device` is `cpu` or `cuda` and defaults to `cpu`. `device: cuda` is only valid for `libero`. It runs on g6.xlarge Spot machines (NVIDIA L4) with EGL rendering and needs a `libero-cuda-rN` worker image. A g6.xlarge fits at most 3 worker processes (each holds about 3.4 GB of memory), and launches with more are refused. A GPU run never shares a config hash with a CPU run, and its records name the GPU model. Actions from the same seed repeat exactly across GPU processes and machines, but not across CPU and GPU.

## Commands

```sh
mesh trial CONFIG --variant A --seed 0 1 2       # run trials locally, one JSON record and MP4 each
mesh compare CONFIG --run-id R --machines 4 --procs 4 --max-cost 10   # queue a run and launch Spot workers
mesh launch --run-id R --machines 2 --procs 4    # add workers to a queued run
mesh status --run-id R                           # count trials by state and outcome, and show spend
mesh verify --run-id R                           # check every trial ended with exactly one kept result
mesh report --run-id R                           # success rates, difference and 95% interval
mesh replay R/A/17 --fleet                       # rerun trials on the recording CPU type and compare hashes
mesh replay --run-id R --failures 20 --fleet     # replay a sample of a run's failures
mesh browse                                      # local page to filter trials and watch videos side by side
```

`mesh compare` picks the machine type and worker image from the config's env. Workers shut themselves down when the run has no trials left, or after 150 minutes at most.

Every run needs a budget in USD, set with `max_cost_usd` in its config or `--max-cost`. `mesh launch --max-cost` changes it. Before any machine starts, mesh reserves its worst case: the on-demand price plus its disk, for its whole life plus 5 minutes to boot and shut down. Spot is never billed above on-demand, so real spend stays under the reservation. When the budget is nearly gone, new machines get a shorter life and shut themselves down early. A launch is refused once less than 10 minutes of machine time is left. The cap covers machines only, not the shared database or storage. `replay --fleet` caps its machine the same way, at one full machine life unless `--max-cost` says otherwise.

## AWS setup

`infra/stack.yaml` is a CloudFormation stack named `mesh` in `us-east-1`. It holds the Postgres queue (RDS), the video bucket (S3), the image repository (ECR), and the worker role and security group. Its parameters are the VPC and the one operator address allowed to reach Postgres.

Worker images are tagged by env, and launches pick the newest image with the env's prefix:

```sh
docker build -t mesh-worker:aloha-rN .
docker buildx build --platform linux/amd64 --load -t mesh-worker:libero-rN \
  --build-arg 'EXTRAS=[libero]' \
  --build-arg 'PREFETCH=lerobot/smolvla_libero@<commit> HuggingFaceTB/SmolVLM2-500M-Video-Instruct@<commit>' .
docker buildx build --platform linux/amd64 --load -t mesh-worker:libero-cuda-rN \
  --build-arg 'EXTRAS=[libero]' --build-arg TORCH_BACKEND=cu132 --build-arg GL=egl \
  --build-arg 'PREFETCH=lerobot/smolvla_libero@<commit> HuggingFaceTB/SmolVLM2-500M-Video-Instruct@<commit>' .
docker tag mesh-worker:aloha-rN $REPO:aloha-rN && docker push $REPO:aloha-rN
```

`PREFETCH` bakes checkpoints into the image so workers don't download them at start.

The RDS instance can be stopped between runs. Start it 5 to 10 minutes before any command that uses the database. AWS restarts a stopped instance by itself after 7 days.

## Development

```sh
uv sync
docker run -d --name mesh-pg -p 5544:5432 -e POSTGRES_USER=mesh -e POSTGRES_PASSWORD=mesh -e POSTGRES_DB=mesh postgres:16
MESH_TEST_DB=postgresql://mesh:mesh@localhost:5544/mesh .venv/bin/pytest -q -m "not sim" tests
.venv/bin/pytest -q -m sim tests          # runs the real simulator; LIBERO tests skip off Linux
```

Set `MESH_DB` to use a local database for any command instead of the AWS stack.
