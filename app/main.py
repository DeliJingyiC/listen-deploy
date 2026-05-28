"""
main.py - FastAPI service layer

Wraps the inference pipeline as HTTP endpoints.
This is the deployment layer: once this runs, anyone can call the model
via HTTP without knowing anything about PyTorch or Qwen2-Audio.

Endpoints:
    GET  /health       - service health check
    POST /predict      - analyze a single audio file
    GET  /docs         - auto-generated API documentation (FastAPI built-in)
"""

import time
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import os

from app.pipeline import analyze_audio, AnalysisResult


# ── App setup ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="LISTEN-Deploy",
    description="Audio emotion and sarcasm analysis API using Qwen2-Audio",
    version="1.0.0",
)

# Allow cross-origin requests (needed for Gradio demo to call this API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """
    Health check endpoint.
    
    Why this matters: in production, load balancers ping /health to decide
    whether to route traffic to this instance. If it returns non-200, the
    instance is taken out of rotation automatically.
    """
    return {
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


@app.post("/predict", response_model=AnalysisResult)
async def predict(file: UploadFile = File(...)):
    """
    Analyze an uploaded audio file for emotion and sarcasm.
    
    Args:
        file: audio file (wav, mp3, flac, m4a)
    
    Returns:
        AnalysisResult with emotion, sarcasm, confidence, evidence, reasoning
    
    Why we use a temp file:
        librosa needs a file path, not a byte stream.
        We write the upload to a temp file, process it, then delete it.
        This avoids accumulating files on disk.
    """
    # Validate file type
    allowed_types = {"audio/wav", "audio/mpeg", "audio/flac", "audio/mp4",
                     "audio/x-wav", "audio/x-m4a", "video/mp4",
                     "application/octet-stream"}
    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. Use wav, mp3, or flac."
        )

    # Write upload to temp file
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    # Run inference
    try:
        start = time.time()
        result = analyze_audio(tmp_path)
        elapsed = round(time.time() - start, 2)
        print(f"[main] Inference completed in {elapsed}s")
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Always clean up temp file, even if inference fails
        os.unlink(tmp_path)
