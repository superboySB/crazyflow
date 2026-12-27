FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=6 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install --no-install-recommends -y git build-essential curl cmake libgl1 libegl1 libglvnd0 libglfw3 libosmesa6 libglib2.0-0 libxrender1 libxext6 libsm6 libxkbcommon-x11-0 libxcb-xinerama0 xvfb xauth python3-tk tk ffmpeg && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0+cu128 torchvision==0.22.0+cu128
RUN git clone --quiet --branch v0.5.1 --depth 1 https://github.com/acados/acados.git /opt/acados && cd /opt/acados && test "$(git rev-parse HEAD)" = 48e223e85f0408ebfd1d8c6d6fb0589e9c41b3aa && git submodule update --init --depth=1 external/blasfeo external/hpipm && cmake -S . -B build -DACADOS_INSTALL_DIR=/opt/acados -DBLASFEO_TARGET=GENERIC && cmake --build build -j6 && cmake --install build
ENV ACADOS_SOURCE_DIR=/opt/acados LD_LIBRARY_PATH=/opt/acados/lib
RUN --mount=type=cache,target=/root/.cache/pip pip install numpy==1.26.4 scipy==1.15.3 casadi==3.7.0 -e /opt/acados/interfaces/acados_template
RUN mkdir -p /opt/acados/bin && curl --retry 4 -fsSL https://github.com/acados/tera_renderer/releases/download/v0.2.0/t_renderer-v0.2.0-linux-amd64 -o /opt/acados/bin/t_renderer && echo '1973ddd1b536dcd4a059a22f7259c3b0e6b6c878cbfbe7e9b962eba195f361d9  /opt/acados/bin/t_renderer' | sha256sum -c - && chmod +x /opt/acados/bin/t_renderer
RUN --mount=type=cache,target=/root/.cache/pip pip install \
    numpy==1.26.4 scipy==1.15.3 hydra-core==1.3.2 omegaconf==2.3.0 \
    huggingface-hub==0.15.1 diffusers==0.11.1 accelerate==0.24.0 timm==0.9.7 \
    dm-control==1.0.30 dm-env==1.6 mujoco==3.3.2 loop-rate-limiters==1.1.0 \
    opencv-python==4.9.0.80 matplotlib==3.10.3 imageio==2.37.0 imageio-ffmpeg==0.6.0 \
    dill==0.4.0 h5py==3.13.0 einops==0.8.1 ipython==9.3.0 pynput==1.8.1 \
    pandas==2.2.3 wandb==0.20.1 numba==0.61.2 numcodecs==0.11.0 zarr==2.12.0 \
    imagecodecs==2025.3.30 gymnasium==1.1.1 scikit-learn==1.7.0 tqdm==4.67.1 \
    tensorboard==2.20.0 pyyaml==6.0.2 && pip check
ENV PYTHONPATH=/work:/work/outputs/upstream/am_mujoco_ws:/work/outputs/upstream/am_mujoco_ws/universal_manipulation_interface:/work/outputs/upstream/am_mujoco_ws/policy_learning OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /work
RUN --mount=type=cache,target=/root/.cache/pip pip install control==0.10.1 && pip check
