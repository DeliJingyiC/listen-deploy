# LISTEN-Deploy

An end-to-end audio emotion and sarcasm analysis system, built to demonstrate the full pipeline from model inference to deployable API and interactive demo.

**Model**: Qwen2-Audio-7B-Instruct | **Device**: NVIDIA A100 80GB | **Framework**: FastAPI + Gradio

---

## What This Does

Given an audio file, the system outputs:

```json
{
  "emotion": "angry",
  "sarcasm": false,
  "confidence": 1.0,
  "lexical_evidence": "words imply threat or confrontation",
  "acoustic_evidence": "tone is sharp and elevated in pitch",
  "conflict": false,
  "reasoning": "The anger in tone reinforces the negative sentiment of the words.",
  "transcript": "You are cruising for a bruising."
}
```

---

## System Architecture
Audio Input (.wav / .mp3 / .flac)
↓
Audio Preprocessing         librosa: resample to 16kHz mono
↓
Qwen2-Audio-7B-Instruct     end-to-end audio LLM (no separate ASR step)
↓
XML Output Parsing          robust to apostrophes and mixed quotes
↓
Pydantic Validation         ensures consistent output schema
↓
FastAPI Service             POST /predict  GET /health
↓
Gradio Demo                 interactive upload + visualization

---

## Design Decisions

**Why Qwen2-Audio instead of ASR + text model?**
Qwen2-Audio processes audio end-to-end, preserving prosody, tone, and intonation that would be lost in a transcription step. This is critical for sarcasm detection where tone contradicts words.

**Why XML output format instead of JSON?**
LLMs produce unstable JSON when values contain apostrophes or mixed quotes. XML tag boundaries are unambiguous regardless of content. For production, constrained decoding via `outlines` would be the next step.

**Why singleton model loading?**
Model loading takes ~35s. Singleton pattern ensures the model loads once per process, not once per request. Critical for API latency.

**Why `torch.no_grad()` during inference?**
Disables gradient computation during inference, saving ~30% GPU memory. Gradients are only needed during training.

**Why fp16 (`torch_dtype=torch.float16`)?**
Halves memory usage vs fp32 (14GB vs 28GB for 7B model) with negligible quality loss on A100 hardware.

**Why separate `download_model.py`?**
Pre-downloading weights means API startup loads from local cache (~35s) instead of downloading on first request.

---

## Setup

### Requirements
- Python 3.10
- NVIDIA GPU (tested on A100 80GB; minimum ~16GB VRAM for fp16)
- CUDA 12.x

### Install
```bash
conda create -n listen-deploy python=3.10 -y
conda activate listen-deploy
pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Configure
```bash
cp .env.example .env
# Edit .env and add your HuggingFace token
```

### Download Model
```bash
python scripts/download_model.py
```

---

## Usage

### Run FastAPI Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Run Gradio Demo
```bash
python demo/app.py
```

### API Endpoints

**Health check**
```bash
curl http://localhost:8000/health
# {"status":"ok","device":"cuda","gpu":"NVIDIA A100-SXM4-80GB"}
```

**Predict**
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@sample.wav;type=audio/wav" \
  | python3 -m json.tool
```

### Batch Evaluation
```bash
python scripts/eval_batch.py --input_dir sample_data/ --output results.md
```

---

## Docker

```bash
# Build
docker build -t listen-deploy .

# Run API (requires NVIDIA Container Toolkit for GPU)
docker run --gpus all -p 8000:8000 listen-deploy

# Run without GPU (CPU fallback, slower)
docker run -p 8000:8000 listen-deploy
```

---

## Batch Evaluation Results

| Metric | Value |
|--------|-------|
| Samples evaluated | 2 |
| Success rate | 100% |
| Avg confidence | 1.00 |
| Avg latency (cold start) | 53s |
| Avg latency (warm) | 4.86s |

**Latency note**: First request loads the model (~35s). Subsequent requests run in ~5s on A100.

---

## Known Limitations & Production Improvements

| Limitation | Production Solution |
|------------|-------------------|
| LLM output format instability | Constrained decoding via `outlines` library |
| No request queuing | Add Celery + Redis for async job queue |
| Single model instance | Horizontal scaling with load balancer |
| No authentication | API key middleware |
| Warm latency ~5s | Model quantization (int8/int4) or smaller model |
| No monitoring | Prometheus + Grafana metrics |

---

## Project Structure
listen-deploy/
├── app/
│   ├── model.py        # Model loading (singleton pattern)
│   ├── pipeline.py     # Inference logic + XML parsing
│   └── main.py         # FastAPI endpoints
├── demo/
│   └── app.py          # Gradio interface
├── scripts/
│   ├── download_model.py   # Pre-download model weights
│   ├── test_inference.py   # Single-file sanity check
│   └── eval_batch.py       # Batch evaluation + report
├── sample_data/            # Test audio files
├── Dockerfile
├── requirements.txt
├── .env.example
└── results.md              # Latest batch eval report
