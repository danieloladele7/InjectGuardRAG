
#!/usr/bin/env bash
set -euo pipefail
# Run the primary Qwen camera-ready config and the second-model Llama 3.2 1B config.
# The Llama model must be downloaded to models/Llama-3.2-1B-Instruct or the config path changed.
bash run_camera_ready.sh configs/camera_ready_qwen.yaml 42
bash run_camera_ready.sh configs/camera_ready_llama32_1b.yaml 42
