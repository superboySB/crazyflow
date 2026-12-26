# Build with the aer_pear directory as the context.
FROM python:3.12-slim-bookworm
WORKDIR /gui
COPY gui.py gui.html ./
USER 65534:65534
ENTRYPOINT ["python", "-I", "-B", "-u", "/gui/gui.py"]
