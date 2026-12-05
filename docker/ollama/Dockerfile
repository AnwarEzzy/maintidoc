FROM ubuntu:24.04

ARG OLLAMA_VERSION=0.40.16
ARG OLLAMA_SHA256=87bfafb2acbc89b2e6a1be0a9043de6aa75fb450696f86bc426e65fc448f788d

# Keep the CPU runner and the CUDA 12 runner used by this NVIDIA setup.
RUN --mount=type=cache,target=/var/cache/ollama,sharing=locked \
    set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl zstd libopenblas0 libvulkan1; \
    archive="/var/cache/ollama/ollama-${OLLAMA_VERSION}.tar.zst"; \
    if ! echo "$OLLAMA_SHA256  $archive" | sha256sum -c --status; then \
      curl --fail --location --silent --show-error --retry 3 --continue-at - \
        "https://github.com/ollama/ollama/releases/download/v${OLLAMA_VERSION}/ollama-linux-amd64.tar.zst" \
        -o "$archive"; \
    fi; \
    echo "$OLLAMA_SHA256  $archive" | sha256sum -c; \
    tar --zstd -xf "$archive" -C /usr/local \
      --exclude='*/cuda_v13' --exclude='*/vulkan'; \
    rm -f "$archive"; \
    rm -rf /var/lib/apt/lists/*; \
    test -x /usr/local/bin/ollama

ENV OLLAMA_HOST=0.0.0.0:11434 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 11434
ENTRYPOINT ["ollama"]
CMD ["serve"]
