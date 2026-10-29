FROM nvidia/cuda:12.8.1-base-ubuntu24.04

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates python3 python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.7.1

COPY federated_variant_calling /opt/federated_variant_calling
COPY workflows/brev/gpu_probe.py workflows/brev/prepare_flower_smoke.py \
     workflows/brev/run_smoke.sh /opt/dvfed-brev/

RUN python -m pip install --no-cache-dir -e /opt/federated_variant_calling

ENTRYPOINT ["/opt/dvfed-brev/run_smoke.sh"]
