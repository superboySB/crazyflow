# Extend the companion's CUDA PyTorch image. Build with an empty context via stdin.
ARG TORCH_BASE=scale-nav:torch
FROM ${TORCH_BASE}
RUN apt-get update && apt-get install -y --no-install-recommends fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir \
        tensorboard==2.21.0 matplotlib==3.11.2 av==16.1.0 Pillow==13.0.0 \
    && python -m pip check \
    && python -c "import av, matplotlib, tensorboard, torch; from PIL import ImageFont; av.codec.Codec('libx264', 'w')"
