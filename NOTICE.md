# NOTICE

`stt-stack` (Apache-2.0) uses the following third-party components and model
weights. Each keeps its own license.

## Models

| Component | Source | License |
| --- | --- | --- |
| Nemotron Speech Streaming EN 0.6B | `nvidia/nemotron-speech-streaming-en-0.6b` on Hugging Face | NVIDIA Open Model License — https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/ |
| Distil-Whisper large-v3.5 | `distil-whisper/distil-large-v3.5` on Hugging Face | MIT |
| spokenly/cleanup-1 (Q8 GGUF) | `spokenly/cleanup-1-gguf` on Hugging Face | Apache-2.0 |

Model weights are downloaded by the user at runtime; they are not bundled in
this repository.

## Software

| Component | License |
| --- | --- |
| PyTorch | BSD-3-Clause |
| Transformers | Apache-2.0 |
| FastAPI | MIT |
| Uvicorn | BSD-3-Clause |
| websockets | BSD-3-Clause |
| NumPy | BSD-3-Clause |
| Hugging Face Hub | Apache-2.0 |
| soundfile | BSD-3-Clause |
| llama.cpp (`llama-server`, optional) | MIT |
| FFmpeg (system dependency for decoding) | LGPL/GPL (varies by build) |
