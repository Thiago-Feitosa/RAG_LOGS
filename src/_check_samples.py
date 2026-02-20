import json
from pathlib import Path

def head_jsonl(path: str, n: int = 5):
    p = Path(path)
    print(f"\n== {p} ==")
    with p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            print(json.loads(line))

head_jsonl("data/processed/access.jsonl", 3)
head_jsonl("data/processed/auth_sshd.jsonl", 3)
