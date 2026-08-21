# IconEdge StarVector bridge — custom container for HF Inference Endpoints.
# Base matches starvector's torch pin (2.5.1) so pip keeps the CUDA wheels.
# flash-attn installed from the prebuilt wheel (source build ≈ 30 min otherwise).
# Listens on $PORT (HF default 8080). Public model weights download at startup.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

# libcairo2: cairosvg (transitive starvector dep, imported at package load)
# needs the system cairo lib — same fix as the upstream star-vector Dockerfile.
RUN apt-get update && apt-get install -y --no-install-recommends git libcairo2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Prebuilt flash-attn 2.7.3 for torch 2.5.1 / cu12 / cp311 (satisfies starvector's pin)
RUN pip install --no-cache-dir \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"

# StarVector package (Apache-2.0) — pinned deps now satisfied, no source builds
RUN pip install --no-cache-dir "git+https://github.com/joanrod/star-vector.git"

COPY requirements.txt server.py ./
RUN pip install --no-cache-dir -r requirements.txt

ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "python server.py"]
