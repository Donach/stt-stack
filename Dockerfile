# syntax=docker/dockerfile:1
# CPU by default. For a CUDA build pass --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/data/hf \
    STT_HOME=/data/state \
    STT_HOST=0.0.0.0 \
    STT_PORT=8766

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --index-url "$TORCH_INDEX" torch \
 && pip install .

VOLUME /data
EXPOSE 8766
ENTRYPOINT ["stt-stack"]
CMD ["serve"]
