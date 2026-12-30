"""Check a running server with a Base model or a CustomVoice model (--speaker ryan)."""
import argparse
import io
import json
import wave
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    voice = parser.add_mutually_exclusive_group()
    voice.add_argument("--speaker")
    voice.add_argument("--embedding", help="JSON response from /v1/speaker_embedding for a Base model")
    parser.add_argument("--greedy", action="store_true", help="Force greedy decoding and English")
    args = parser.parse_args()
    with urlopen(args.url + "/health", timeout=10) as response:
        health = json.load(response)
    if not health["model_loaded"] or not all(health["models"].get(k) for k in ("tts", "decoder")):
        raise RuntimeError(f"Missing model in /health: {health}")

    # An incorrectly inferred predictor head width used to produce repeated
    # syllables until the token limit, even with an HTTP 200 response.
    embedding = None
    if args.embedding:
        with open(args.embedding, encoding="utf-8") as file:
            embedding = json.load(file)["embedding"]
    limit = 80
    for text in ("Welcome to Subtitle Edit.", "Good morning.", "Welcome to Subtitle Edit."):
        body = dict(text=text, max_tokens=limit)
        if args.greedy:
            body.update(language="en", temperature=0.0)
        if args.speaker:
            body["speaker"] = args.speaker
        if embedding:
            body["embedding"] = embedding
        request = Request(args.url + "/v1/synthesize", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            data = response.read()
        with wave.open(io.BytesIO(data)) as wav:
            samples = wav.getnframes()
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (24000, 1, 2):
                raise RuntimeError("Expected 24 kHz mono PCM16")
            if not 2400 < samples < limit * 1920 or not any(wav.readframes(samples)):
                raise RuntimeError(f"Silent, empty or token-limited response: {samples} samples")
            print(f"{text}  {samples / 24000:.2f} s")


if __name__ == "__main__":
    main()
