# test_openrouter.py
import os, requests, json

OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1/embeddings")
MODEL = os.getenv("OPENROUTER_EMBED_MODEL", "openai/text-embedding-3-small")

if not OPENROUTER_KEY:
    raise SystemExit("Set OPENROUTER_API_KEY in your environment before running this test.")

headers = {"Authorization": f"Bearer {OPENROUTER_KEY}", "Content-Type": "application/json"}
payload = {"model": MODEL, "input": ["test embedding"]}

print("POST", OPENROUTER_URL)
print("MODEL:", MODEL)
r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=30)
print("STATUS:", r.status_code)
try:
    j = r.json()
    print("JSON RESPONSE:")
    print(json.dumps(j, indent=2))
except Exception:
    print("NON-JSON RESPONSE:")
    print(r.text)
