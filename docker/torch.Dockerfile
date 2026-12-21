FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgomp1 libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
COPY torch-requirements.txt /opt/torch-requirements.txt
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.11.0 torchvision==0.26.0 && \
    python -m pip install --no-cache-dir -r /opt/torch-requirements.txt && python -m pip check
WORKDIR /nav/src
CMD ["python"]
