# Build from the repository root with -f aer/Dockerfile.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ARG TORCH_CHANNEL=cu128

ENV AER=/nav RUN=/nav/runs HOME=/nav/cache TMPDIR=/nav/tmp USER=runner \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/nav/src:/nav/refs:/nav/refs/open_solved_jepa/src:/nav/refs/SADL/src/model \
    XDG_CACHE_HOME=/nav/cache HF_HOME=/nav/cache/hf TORCH_HOME=/nav/cache/torch \
    TRITON_CACHE_DIR=/nav/cache/triton CUDA_CACHE_PATH=/nav/cache/cuda \
    TORCHINDUCTOR_CACHE_DIR=/nav/cache/inductor JAX_COMPILATION_CACHE_DIR=/nav/cache/jax \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30 \
    SCIPY_ARRAY_API=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4

WORKDIR /nav/src
# GCC and libc headers are used by Triton at runtime. Physics runs on CPU.
RUN mkdir -p /nav/runs /nav/cache /nav/tmp \
    && chmod 1777 /nav/runs /nav/cache /nav/tmp \
    && sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates gcc libc6-dev libgl1 libegl1 libglfw3 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY aer/requirements.txt aer/
RUN case "$TORCH_CHANNEL" in cu128|cpu) ;; *) exit 2 ;; esac \
    && python -m pip install --index-url "https://download.pytorch.org/whl/$TORCH_CHANNEL" \
        torch==2.11.0 torchvision==0.26.0 \
    && python -m pip install -r aer/requirements.txt

# Cache verified upstream sources and original SigLIP files independently of flight code.
COPY aer/__init__.py aer/setup_refs.py aer/
RUN python -m aer.setup_refs --root /nav --siglip

COPY LICENSE README.md pyproject.toml ./
COPY crazyflow/ crazyflow/
RUN python -m pip install --no-deps --no-index --no-build-isolation . && python -m pip check \
    && rm -rf build crazyflow.egg-info

COPY aer/*.py aer/*.sh aer/
COPY aer/tests/*.py aer/tests/
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN python -m aer.setup_refs --root /nav --siglip --verify --smoke \
    && python -c "from torch.utils.tensorboard import SummaryWriter" \
    && python -m pytest -q -p no:cacheprovider aer/tests

CMD ["python", "-m", "aer.setup_refs", "--root", "/nav", "--siglip", "--verify", "--smoke"]
