#!/usr/bin/env python3
"""
Groq Whisper Transcription
==========================
Fast, accurate speech-to-text using Groq's Whisper API.
Handles mixed language (Dutch/Afrikaans/English) well.

Usage:
    python3 transcribe.py <audio_file>
    python3 transcribe.py <audio_file> --language en
    python3 transcribe.py <audio_file> --model whisper-large-v3

Models available:
    - whisper-large-v3-turbo (default, fastest)
    - whisper-large-v3 (most accurate)
"""

import sys
import os
import argparse

def transcribe(audio_path: str, api_key: str, language: str = "nl", model: str = "whisper-large-v3-turbo") -> str:
    from groq import Groq
    client = Groq(api_key=api_key)
    with open(audio_path, "rb") as f:
        result = client.audio.transcriptions.create(
            file=(os.path.basename(audio_path), f.read()),
            model=model,
            language=language,
            response_format="text"
        )
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Groq Whisper transcription")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("--language", default="nl", help="Language code (default: nl)")
    parser.add_argument("--model", default="whisper-large-v3-turbo", help="Whisper model")
    args = parser.parse_args()

    # Load API key from secrets or env
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        import json
        secrets_path = os.path.expanduser("~/.openclaw/workspace/.secrets.json")
        try:
            with open(secrets_path) as f:
                secrets = json.load(f)
            api_key = secrets.get("groq", {}).get("apiKey")
        except Exception:
            pass

    if not api_key:
        print("Error: GROQ_API_KEY not set and not found in .secrets.json", file=sys.stderr)
        sys.exit(1)

    result = transcribe(args.audio, api_key, args.language, args.model)
    print(result)
