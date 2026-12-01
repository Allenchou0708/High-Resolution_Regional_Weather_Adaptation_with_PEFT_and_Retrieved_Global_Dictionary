# Reference runtime: Python 3.10.16 and PyTorch 2.11.0+cu128.
FROM mambaorg/micromamba:1.5.10-jammy

USER root
RUN apt-get update && apt-get install -y --no-install-recommends git git-lfs zstd && rm -rf /var/lib/apt/lists/*

COPY Stage1_and_Stage3/environment_settings/environment.yml /tmp/environment.yml
# The source file records the original machine-specific prefix; the image uses /opt/conda/env.
RUN sed -i '/^prefix:/d' /tmp/environment.yml && \
    micromamba create -y -p /opt/conda/env -f /tmp/environment.yml && \
    micromamba clean --all --yes

SHELL ["micromamba", "run", "-p", "/opt/conda/env", "/bin/bash", "-c"]
RUN python -m pip install --no-cache-dir \
      torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
      --index-url https://download.pytorch.org/whl/cu128

ENV PATH=/opt/conda/env/bin:${PATH}
WORKDIR /workspace
CMD ["/bin/bash"]
