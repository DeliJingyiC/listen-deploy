"""
download_model.py - Pre-download Qwen2-Audio model weights

Why a separate download script?
Running this once upfront means the API server starts instantly.
Without pre-downloading, the first request would trigger a multi-GB download
mid-request, causing a timeout.
"""

import os
from dotenv import load_dotenv
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

load_dotenv()

model_name = os.getenv("MODEL_NAME", "Qwen/Qwen2-Audio-7B-Instruct")
hf_token = os.getenv("HF_TOKEN")

print(f"Downloading: {model_name}")
print("This will take a few minutes (~15GB)...")

processor = AutoProcessor.from_pretrained(
    model_name,
    token=hf_token,
    trust_remote_code=True,
)
print("Processor downloaded.")

model = Qwen2AudioForConditionalGeneration.from_pretrained(
    model_name,
    token=hf_token,
    trust_remote_code=True,
    torch_dtype="auto",
    device_map="auto",
)
print("Model downloaded and loaded successfully.")
print(f"Model device: {next(model.parameters()).device}")
