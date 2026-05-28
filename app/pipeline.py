"""
pipeline.py - Core inference logic for audio emotion and sarcasm analysis
"""

import re
import librosa
from typing import Optional
from pydantic import BaseModel

from app.model import get_model


class AnalysisResult(BaseModel):
    emotion: str
    sarcasm: bool
    confidence: float
    lexical_evidence: str
    acoustic_evidence: str
    conflict: bool
    reasoning: str
    transcript: Optional[str] = None


SYSTEM_PROMPT = """You are an expert audio emotion analyst. Listen to the audio carefully.

You MUST output ALL 8 tags below. Do not skip any tag. Do not add any other text. Respond in English only.

Step 1 - Transcribe what you hear:
<transcript>write the exact words spoken</transcript>

Step 2 - Identify the primary emotion:
<emotion>choose one: happy, sad, angry, fearful, disgusted, surprised, neutral</emotion>

Step 3 - Detect sarcasm:
<sarcasm>true or false</sarcasm>

Step 4 - Rate your confidence:
<confidence>a number between 0.0 and 1.0</confidence>

Step 5 - Describe what the words suggest:
<lexical_evidence>explain what the spoken words imply about emotion</lexical_evidence>

Step 6 - Describe what the voice tone suggests:
<acoustic_evidence>explain what the pitch, pace, and tone suggest</acoustic_evidence>

Step 7 - Check for conflict between words and tone:
<conflict>true if tone contradicts words, false otherwise</conflict>

Step 8 - Explain your final decision:
<reasoning>2-3 sentences explaining your overall judgment</reasoning>"""


def extract_tag(text: str, tag: str) -> Optional[str]:
    """Extract content between XML tags. Returns None if tag not found."""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def parse_model_output(raw_output: str) -> dict:
    """
    Parse XML-tagged model output into a dict.

    XML tags are robust to apostrophes, quotes, and special characters inside
    values. The regex only needs to match tag boundaries, not parse string syntax.
    Missing tags get safe default values so the API never returns an error.
    """
    return {
        "emotion":           extract_tag(raw_output, "emotion") or "neutral",
        "sarcasm":           (extract_tag(raw_output, "sarcasm") or "false").lower() == "true",
        "confidence":        float(extract_tag(raw_output, "confidence") or 0.0),
        "lexical_evidence":  extract_tag(raw_output, "lexical_evidence") or "not provided",
        "acoustic_evidence": extract_tag(raw_output, "acoustic_evidence") or "not provided",
        "conflict":          (extract_tag(raw_output, "conflict") or "false").lower() == "true",
        "reasoning":         extract_tag(raw_output, "reasoning") or "not provided",
        "transcript":        extract_tag(raw_output, "transcript"),
    }


def analyze_audio(audio_path: str) -> AnalysisResult:
    """
    Main inference function.

    Args:
        audio_path: path to audio file (wav, mp3, flac, etc.)

    Returns:
        AnalysisResult with emotion, sarcasm, confidence, evidence, reasoning
    """
    import torch

    model, processor = get_model()

    # Step 1: preprocess audio to 16kHz mono
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)

    # Step 2: build conversation prompt with step-by-step instructions
    conversation = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": "placeholder"},
                {"type": "text", "text": "Follow all 8 steps. Output all 8 XML tags."},
            ],
        },
    ]

    # Step 3: apply chat template
    text_prompt = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )

    # Step 4: tokenize text + audio together
    inputs = processor(
        text=text_prompt,
        audios=audio,
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Step 5: generate
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
        )

    # Step 6: decode only newly generated tokens
    input_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[:, input_len:]
    raw_output = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    print(f"[pipeline] Raw model output:\n{raw_output}")

    # Step 7: parse XML output and validate
    try:
        parsed = parse_model_output(raw_output)
        result = AnalysisResult(**parsed)
    except (ValueError, KeyError) as e:
        print(f"[pipeline] Parse error: {e}")
        result = AnalysisResult(
            emotion="neutral",
            sarcasm=False,
            confidence=0.0,
            lexical_evidence="parse error",
            acoustic_evidence="parse error",
            conflict=False,
            reasoning=f"Model output could not be parsed: {raw_output[:200]}",
            transcript=None,
        )

    return result
