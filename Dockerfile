FROM python:3.12-slim
ARG EXTRAS=""
ARG TORCH_BACKEND=cpu
ARG GL=osmesa
ARG PREFETCH="lerobot/act_aloha_sim_transfer_cube_human@27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f"
ENV MUJOCO_GL=${GL} PYOPENGL_PLATFORM=${GL} HF_HOME=/opt/hf PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 libgl1 libegl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml ./
RUN mkdir -p src/mesh && touch src/mesh/__init__.py \
    && uv pip install --system --no-cache --torch-backend ${TORCH_BACKEND} ".${EXTRAS}" && rm -rf src
RUN for spec in ${PREFETCH}; do python -c "import sys; from huggingface_hub import snapshot_download; repo, rev = sys.argv[1].split('@'); snapshot_download(repo, revision=rev)" "$spec"; done
RUN if python -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('libero') is None)"; then echo n | python -c "import os, libero.libero as l; from huggingface_hub import snapshot_download; snapshot_download('lerobot/libero-assets', repo_type='dataset', revision='0b3ea86be5fe169d0fd036ae63d1070ec09e90f6', local_dir=os.path.join(os.path.dirname(l.__file__), 'assets'))"; fi
COPY src ./src
COPY configs ./configs
RUN uv pip install --system --no-cache --no-deps .
ENTRYPOINT ["mesh"]
