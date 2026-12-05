FROM ubuntu:24.04 AS upstream

ARG TARGETARCH
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Match the upstream Dec 4 v1.1.1 CPU release, including its RPC backend.
RUN --mount=type=secret,id=proxy_ca set -eu; \
    case "${TARGETARCH:-amd64}" in \
        amd64) arch=x64; sha=59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b ;; \
        arm64) arch=arm64; sha=529eec8ca95e3efda5bfe0adc5d9b14ea034dfeb43d6916028f75e74aa071b8d ;; \
        *) echo "Unsupported CPU image architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    tag=b12977; \
    if [ -f /run/secrets/proxy_ca ]; then \
        cat /etc/ssl/certs/ca-certificates.crt /run/secrets/proxy_ca > /tmp/ca-bundle.crt; \
        export CURL_CA_BUNDLE=/tmp/ca-bundle.crt; \
    fi; \
    curl --fail --location --silent --show-error --retry 3 \
        "https://github.com/ggml-org/llama.cpp/releases/download/${tag}/llama-${tag}-bin-ubuntu-${arch}.tar.gz" \
        -o /tmp/llama.tar.gz; \
    echo "${sha}  /tmp/llama.tar.gz" | sha256sum --check; \
    mkdir -p /opt/llama; \
    tar -xzf /tmp/llama.tar.gz -C /opt/llama --strip-components=1

FROM ubuntu:24.04

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates libgomp1 libssl3t64 libstdc++6 libzstd1 python3 zlib1g \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home cpu-mesh \
    && install -d -o cpu-mesh -g cpu-mesh /cache \
    && install -d -m 755 /app/runtime

COPY --from=upstream /opt/llama /opt/llama
COPY --chmod=644 runtime/launch.py /app/runtime/launch.py

ENV PATH="/opt/llama:${PATH}" LLAMA_CACHE=/cache PYTHONUNBUFFERED=1
WORKDIR /app
USER cpu-mesh
EXPOSE 8080
CMD ["python3", "/app/runtime/launch.py", "coordinator"]
