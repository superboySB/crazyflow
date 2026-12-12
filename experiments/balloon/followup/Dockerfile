FROM crazyflow:dani
COPY torch.lock /opt/torch.lock
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --no-deps -r /opt/torch.lock && python -m pip check && \
    python -c "import torch, einops; assert torch.__version__=='2.7.0+cpu' and einops.__version__=='0.8.2'"
