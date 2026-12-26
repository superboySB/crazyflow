# Build from the repository root. Triton compiles its launcher at runtime.
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    SCIPY_ARRAY_API=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/nav/src:/nav/refs/up:/nav/refs/ScaleNav/src
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git gcc libc6-dev libgomp1 libglib2.0-0 libgl1 \
        fonts-noto-cjk fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /nav/src
COPY docker/torch-requirements.txt /opt/torch-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install pip==26.3.1 \
    && python -m pip install --only-binary=:all: -r /opt/torch-requirements.txt \
    && python -m pip check
COPY . .
RUN python -c "from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration; \
from fla.ops.gated_delta_rule import chunk_gated_delta_rule; from torch.utils.tensorboard import SummaryWriter" \
    && python -c "import av; from aer_pear.hud import _font; av.Codec('libx264', 'w'); _font(20, True, True)"
CMD ["python", "-m", "aer_pear.weights", "--help"]
