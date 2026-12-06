# Docker Space image for one stage-transport endpoint. CPU only, standard library only.
# Build context is the repository root:
#   docker build -f spaces/stage-transport/Dockerfile -t cpu-shard-stage .
FROM python:3.12-slim-bookworm

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app
COPY --chown=user transport/__init__.py transport/wire.py transport/client.py transport/server.py transport/probe.py transport/ws.py transport/ws_probe.py ./transport/
USER user
ENV PYTHONUNBUFFERED=1 PORT=7860
EXPOSE 7860
# STAGE_KEY comes from a Space secret. STAGE_NEXT_URL is set on the first stage only.
CMD ["python", "-m", "transport.server"]
