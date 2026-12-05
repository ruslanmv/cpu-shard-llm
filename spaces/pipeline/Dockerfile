# Docker Space image for one pipeline stage (CPU only). Build context: repository root.
#   docker build -f spaces/pipeline/Dockerfile -t cpu-shard-pipeline .
FROM python:3.12-slim-bookworm

RUN useradd --create-home --uid 1000 user
# llama.cpp CPU build for the single-Space GGUF reference (STAGE_ROLE=llamacpp), same pin as runtime/.
ADD --checksum=sha256:59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b \
    https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-ubuntu-x64.tar.gz /tmp/llama.tar.gz
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/llama && tar -xzf /tmp/llama.tar.gz -C /opt/llama --strip-components=1 && rm /tmp/llama.tar.gz
WORKDIR /home/user/app
COPY pipeline/requirements.txt pipeline/requirements.txt
RUN pip install --no-cache-dir -r pipeline/requirements.txt
COPY --chown=user transport/__init__.py transport/wire.py transport/client.py transport/server.py transport/probe.py ./transport/
COPY --chown=user pipeline/__init__.py pipeline/model.py pipeline/quant.py pipeline/runtime.py pipeline/runtime_stage.py pipeline/serve.py pipeline/split.py ./pipeline/
USER user
ENV PYTHONUNBUFFERED=1 PORT=7860 HF_HOME=/home/user/.cache/huggingface LD_LIBRARY_PATH=/opt/llama
EXPOSE 7860
# STAGE_ROLE is "coordinator" on stage 0, "stage" elsewhere, or "llamacpp" for the GGUF reference. Secrets: STAGE_KEY,
# and CPU_MESH_API_KEY on stage 0. See docs/pipeline.md.
CMD ["sh", "-c", "exec python -m pipeline.serve ${STAGE_ROLE:-stage}"]
