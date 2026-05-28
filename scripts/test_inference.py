"""
test_inference.py - Quick sanity check for the full pipeline

Run this before starting the API server to verify:
1. Model loads correctly on GPU
2. Audio preprocessing works
3. Model generates output
4. Output parses to AnalysisResult correctly
"""

import time
import sys
import os

# Make sure app/ is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.pipeline import analyze_audio

audio_path = "sample_data/test.wav"

print("=" * 50)
print("LISTEN-Deploy Inference Test")
print("=" * 50)

print("\n[1/3] Loading model (first time takes ~30s)...")
start = time.time()

result = analyze_audio(audio_path)

elapsed = round(time.time() - start, 2)

print(f"\n[2/3] Inference completed in {elapsed}s")
print("\n[3/3] Result:")
print(f"  emotion:           {result.emotion}")
print(f"  sarcasm:           {result.sarcasm}")
print(f"  confidence:        {result.confidence}")
print(f"  conflict:          {result.conflict}")
print(f"  lexical_evidence:  {result.lexical_evidence}")
print(f"  acoustic_evidence: {result.acoustic_evidence}")
print(f"  reasoning:         {result.reasoning}")
print(f"  transcript:        {result.transcript}")
print("\nTest passed!" if result.emotion else "Test failed: no emotion returned")
