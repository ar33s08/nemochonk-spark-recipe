FROM nvcr.io/nvidia/pytorch:26.07-py3

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1

# Mistral vLLM fork + SM12x (GB10) PR #7
RUN git clone --depth 1 https://github.com/mistral/Mistral5-NemoChonk-Preview.git /opt/vllm
COPY pr7.diff /tmp/pr7.diff
RUN cd /opt/vllm && git apply /tmp/pr7.diff

# CUDA 13 torch + build deps
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.0"
RUN cd /opt/vllm && pip install --no-cache-dir -r requirements/build/cuda.txt
RUN cd /opt/vllm && pip install --no-cache-dir --pre -r requirements/cuda.txt

# Precompiled vLLM extensions (fork pins this upstream commit for the wheel)
ENV VLLM_USE_PRECOMPILED=1
ENV VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
RUN cd /opt/vllm && pip install --no-cache-dir -e . --no-build-isolation

WORKDIR /opt/vllm
CMD ["bash"]

RUN pip install --no-cache-dir runai-model-streamer==0.18.1
