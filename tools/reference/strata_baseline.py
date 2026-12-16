import json
from pathlib import Path
import sys
import time
import urllib.request


root = Path(sys.argv[1])
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
model = "qwen4-35b-a3b-gsq-rco-iq3_xxs"
words = "La carte graphique traite des vecteurs pendant que le processeur prépare les prochaines étapes. "
for trial in range(3):
    message = (
        f"Essai Vega {251 + trial}.\n{words * 8}"
        "Écris une nouvelle d'au moins deux cents mots à partir de cette situation."
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "reasoning_effort": "off",
        "temperature": 0,
        "seed": 211,
        "max_tokens": 32,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:8090/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    first_token_s = None
    start = time.monotonic()
    with http.open(request, timeout=180) as response:
        for line in response:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                chunk = json.loads(line[6:])
                chunks.append(chunk)
                if first_token_s is None and any(choice.get("delta", {}).get("content")
                                                 for choice in chunk.get("choices", [])):
                    first_token_s = time.monotonic() - start
    elapsed = time.monotonic() - start
    usage = next((chunk["usage"] for chunk in reversed(chunks) if chunk.get("usage")), {})
    timings = next((chunk["timings"] for chunk in reversed(chunks) if chunk.get("timings")), {})
    result = {"usage": usage, "timings": timings, "first_token_s": first_token_s, "wall_s": elapsed}
    print(trial, json.dumps(result))
    (root / f"strata-{trial}.json").write_text(json.dumps({"request": body, "chunks": chunks, **result}) + "\n")
    if not all(timings.get(field, 0) > 0 for field in ("prompt_per_second", "predicted_per_second")):
        raise SystemExit("Strata did not return both engine timing counters")
    if timings["cache_n"] != 0 or timings["predicted_n"] != 32:
        raise SystemExit("Strata reused prompt tokens or stopped before 32 tokens")
    if usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0) != 0 or first_token_s is None:
        raise SystemExit("Strata did not produce visible text with reasoning off")
