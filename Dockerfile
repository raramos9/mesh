FROM python:3.12-slim
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa HF_HOME=/opt/hf PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml ./
RUN mkdir -p src/mesh && touch src/mesh/__init__.py \
    && uv pip install --system --no-cache --torch-backend cpu . && rm -rf src
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('lerobot/act_aloha_sim_transfer_cube_human', revision='27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f')"
COPY src ./src
COPY configs ./configs
RUN uv pip install --system --no-cache --no-deps .
ENTRYPOINT ["mesh"]
