"""
model.py - Loads and manages the Qwen2-Audio model

Design principles:
- Singleton pattern: model is loaded only once to avoid redundant GPU memory usage
- Lazy loading: model loads on first call, does not block service startup
- Automatic device detection: uses GPU if available, falls back to CPU
"""

import os
import torch
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from dotenv import load_dotenv

load_dotenv()

# Global singleton - model is loaded only once
_model = None
_processor = None


def get_device() -> str:
    """Detect the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model():
    """
    Load Qwen2-Audio model using singleton pattern.
    On first call: downloads and loads the model.
    On subsequent calls: returns the cached instance.
    """
    global _model, _processor

    if _model is not None:
        return _model, _processor

    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen2-Audio-7B-Instruct")
    hf_token = os.getenv("HF_TOKEN")
    device = get_device()

    print(f"[model] Loading: {model_name}")
    print(f"[model] Device: {device}")

    _processor = AutoProcessor.from_pretrained(
        model_name,
        token=hf_token,
        trust_remote_code=True,
    )

    _model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_name,
        token=hf_token,
        trust_remote_code=True,
        torch_dtype=torch.float16,  # fp16 halves memory usage; A100 supports this natively
        device_map="auto",          # automatically distributes across available GPUs
    )

    print(f"[model] Model loaded successfully")
    return _model, _processor


def get_model():
    """Public interface for other modules to access the model."""
    return load_model()
