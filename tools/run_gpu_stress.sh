#!/bin/bash
# Stress a SINGLE GPU inside the vLLM CUDA image to shake out an intermittent
# GPU/PCIe fault. The target GPU must be FREE (stop the vLLM service first),
# because we need its VRAM.
#
# Usage:
#   ./run_gpu_stress.sh <gpu_index> [minutes]
#
# Typical session:
#   sudo systemctl stop vllm            # free the GPUs
#   ./run_gpu_stress.sh 0 20            # hammer GPU 0 for 20 min
#   sudo systemctl start vllm           # bring inference back
#
# Watch the fault log in another terminal while it runs:
#   tail -f /var/log/gpu-health/events.log
set -euo pipefail

GPU="${1:?usage: run_gpu_stress.sh <gpu_index> [minutes]}"
MIN="${2:-15}"
IMAGE="${STRESS_IMAGE:-vllm/vllm-openai:latest}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Stressing GPU ${GPU} for ${MIN} min using image:"
echo "  ${IMAGE}"
echo "(target GPU must be free; watch /var/log/gpu-health/events.log)"

exec docker run --rm \
  --gpus "device=${GPU}" \
  --entrypoint python \
  -v "${DIR}:/stress:ro" \
  "${IMAGE}" \
  /stress/gpu_stress.py --minutes "${MIN}"
