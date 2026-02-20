# src/06_rag.py
from __future__ import annotations

import argparse
import json
import pickle
import re
import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def load_offsets(index_dir: Path) -> List[int]:
    op = index_dir / "offsets.pkl"
    if op.exists():
        with op.open("rb") as f:
            return pickle.load(f)

    # build offsets
    dpath = index_dir / "docs.jsonl"
    offs: List[int] = []
    pos = 0
    with dpath.open("rb") as f:
        while True:
            offs.append(pos)
            line = f.readline()
            if not line:
                offs.pop()
                break
            pos = f.tell()
    with op.open("wb") as out:
        pickle.dump(offs, out)
    return offs


def read_doc_by_index(index_dir: Path, offsets: List[int], idx: int) -> Dict[str, Any]:
    dpath = index_dir / "docs.jsonl"
    with dpath.open("rb") as f:
        f.seek(offsets[idx])
        line = f.readline().decode("utf-8", errors="replace")
    return json.loads(line)


def load_faiss(index_dir: Path) -> faiss.Index:
    return faiss.read_index(str(index_dir / "vectors.faiss"))


def load_bm25(index_dir: Path) -> BM25Okapi:
    with (index_dir / "bm25.pkl").open("rb") as f:
        obj = pickle.load(f)
    return obj["bm25"]


@dataclass
class Hit:
    bucket: str   # "high" or "context"
    idx: int
    score: float
    source: str   # "faiss", "bm25", "faiss+bm25"


def search_faiss(index: faiss.Index, model: SentenceTransformer, query: str, top_k: int) -> List[Tuple[int, float]]:
    qv = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
    qv = np.asarray(qv, dtype=np.float32)
    scores, ids = index.search(qv, top_k)
    res: List[Tuple[int, float]] = []
    for i, s in zip(ids[0].tolist(), scores[0].tolist()):
        if i == -1:
            continue
        res.append((int(i), float(s)))
    return res


def search_bm25(bm25: BM25Okapi, query: str, top_k: int) -> List[Tuple[int, float]]:
    qt = tokenize(query)
    scores = bm25.get_scores(qt)  # O(N)
    if top_k >= len(scores):
        idxs = np.argsort(-scores)
    else:
        idxs_part = np.argpartition(-scores, top_k)[:top_k]
        idxs = idxs_part[np.argsort(-scores[idxs_part])]
    return [(int(i), float(scores[i])) for i in idxs]


def _normalize_scores(hits: List[Hit]) -> None:
    if not hits:
        return
    vals = np.array([h.score for h in hits], dtype=np.float32)
    vmin = float(vals.min())
    vmax = float(vals.max())
    if abs(vmax - vmin) < 1e-9:
        for h in hits:
            h.score = 1.0
        return
    for h in hits:
        h.score = (h.score - vmin) / (vmax - vmin)


def merge_hits(
    faiss_hits: List[Hit],
    bm25_hits: List[Hit],
    w_faiss: float,
    w_bm25: float,
    limit: int,
) -> List[Hit]:
    _normalize_scores(faiss_hits)
    _normalize_scores(bm25_hits)

    agg: Dict[Tuple[str, int], Hit] = {}

    for h in faiss_hits:
        key = (h.bucket, h.idx)
        agg[key] = Hit(bucket=h.bucket, idx=h.idx, score=w_faiss * h.score, source="faiss")

    for h in bm25_hits:
        key = (h.bucket, h.idx)
        if key in agg:
            agg[key].score += w_bm25 * h.score
            agg[key].source = "faiss+bm25"
        else:
            agg[key] = Hit(bucket=h.bucket, idx=h.idx, score=w_bm25 * h.score, source="bm25")

    merged = sorted(agg.values(), key=lambda x: x.score, reverse=True)
    return merged[:limit]


def build_prompt(question: str, evidence: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("Você é um analista forense de segurança (incidente em logs).")
    lines.append("Use APENAS as evidências fornecidas. Se não houver dado suficiente, diga que não dá para concluir.")
    lines.append("Não atribua ferramenta específica (ex.: sqlmap) sem indicador explícito nas evidências (ex.: user-agent, assinatura textual).")
    lines.append("")
    lines.append(f"PERGUNTA: {question}")
    lines.append("")
    lines.append("EVIDÊNCIAS (cite IDs ao justificar):")

    for i, d in enumerate(evidence, start=1):
        rid = d.get("_retrieval", {})
        score = rid.get("score", 0.0)
        try:
            score_s = f"{float(score):.3f}"
        except Exception:
            score_s = str(score)

        lines.append(f"\n[{i}] ID={d.get('id')}  bucket={rid.get('bucket')}  src={rid.get('source')}  score={score_s}")
        lines.append(f"time_utc={d.get('timestamp_utc')} ip={d.get('src_ip')} user={d.get('user')} service={d.get('service')}")
        lines.append(f"tags={d.get('tags')}")
        lines.append(f"raw={d.get('raw')}")

    lines.append("\nRESPONDA COM OS TÓPICOS:")
    lines.append("1) Sumário")
    lines.append("2) Evidências e interpretação (com IDs)")
    lines.append("3) Hipóteses e incertezas")
    lines.append("4) IOCs extraídos")
    lines.append("5) Próximos passos recomendados")
    return "\n".join(lines)


def ollama_generate(url: str, model: str, prompt: str, temperature: float, num_predict: int, timeout_read: int) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 1200,  # limita saída e ajuda no tempo
        },
    }
    # timeout: (connect, read)
    # r = requests.post(url, json=payload, timeout=(10, timeout_read))
    r = requests.post(url, json=payload, timeout=3000)
    r.raise_for_status()
    data = r.json()
    return data.get("response", "")


def main() -> None:
    ap = argparse.ArgumentParser(description="RAG forense (6+7+8): query+retrieve+generate via Ollama.")
    ap.add_argument("--q", required=True, help="Pergunta/consulta")

    ap.add_argument("--index-high", default="index/high", help="Diretório do índice HIGH")
    ap.add_argument("--index-context", default="index/context", help="Diretório do índice CONTEXT (opcional)")
    ap.add_argument("--no-context", action="store_true", help="Ignora CONTEXT mesmo que exista")

    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--topk-faiss", type=int, default=30)
    ap.add_argument("--topk-bm25", type=int, default=15)
    ap.add_argument("--limit", type=int, default=12)

    ap.add_argument("--no-bm25", action="store_true", help="Desliga BM25 (somente vetorial)")
    ap.add_argument("--w-faiss", type=float, default=0.7)
    ap.add_argument("--w-bm25", type=float, default=0.3)

    ap.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    ap.add_argument("--llm-model", default="qwen2.5:3b")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--num-predict", type=int, default=300, help="Limite de tokens gerados (Ollama)")
    ap.add_argument("--timeout-read", type=int, default=900, help="Timeout de leitura do Ollama (segundos)")

    ap.add_argument("--show-evidence", action="store_true", help="Imprime evidências recuperadas")
    ap.add_argument("--show-prompt", action="store_true", help="Imprime o prompt enviado ao LLM (pode ser grande)")

    ap.add_argument("--save-case", action="store_true", help="Salva query/answer/evidence em runs/cases/*.json")
    ap.add_argument("--cases-dir", default="runs/cases", help="Diretório de saída dos casos")
    args = ap.parse_args()

    question = args.q.strip()
    embed_model = SentenceTransformer(args.embed_model, device="cpu")

    def run_bucket(index_dir: Path, bucket: str):
        faiss_index = load_faiss(index_dir)
        offs = load_offsets(index_dir)

        f_pairs = search_faiss(faiss_index, embed_model, question, args.topk_faiss)
        faiss_hits = [Hit(bucket=bucket, idx=i, score=s, source="faiss") for i, s in f_pairs]

        bm25_hits: List[Hit] = []
        if not args.no_bm25:
            bm25 = load_bm25(index_dir)
            b_pairs = search_bm25(bm25, question, args.topk_bm25)
            bm25_hits = [Hit(bucket=bucket, idx=i, score=s, source="bm25") for i, s in b_pairs]

        return faiss_hits, bm25_hits, offs

    high_dir = Path(args.index_high)
    high_f, high_b, high_offs = run_bucket(high_dir, "high")

    ctx_f: List[Hit] = []
    ctx_b: List[Hit] = []
    ctx_offs: List[int] = []
    ctx_dir = Path(args.index_context)
    ctx_exists = (ctx_dir / "vectors.faiss").exists() and (ctx_dir / "docs.jsonl").exists()

    if (not args.no_context) and ctx_exists:
        ctx_f, ctx_b, ctx_offs = run_bucket(ctx_dir, "context")

    merged = merge_hits(
        faiss_hits=high_f + ctx_f,
        bm25_hits=high_b + ctx_b,
        w_faiss=args.w_faiss,
        w_bm25=(0.0 if args.no_bm25 else args.w_bm25),
        limit=args.limit,
    )

    evidence: List[Dict[str, Any]] = []
    for h in merged:
        if h.bucket == "high":
            d = read_doc_by_index(high_dir, high_offs, h.idx)
        else:
            d = read_doc_by_index(ctx_dir, ctx_offs, h.idx)
        d["_retrieval"] = {"bucket": h.bucket, "source": h.source, "score": h.score}
        evidence.append(d)

    if args.show_evidence:
        print("\n=== EVIDÊNCIAS (top) ===\n")
        for d in evidence:
            r = d["_retrieval"]
            print(
                f"[{r['bucket'].upper()} | {r['source']} | score={r['score']:.3f}] "
                f"id={d.get('id')} service={d.get('service')} time={d.get('timestamp_utc')} "
                f"ip={d.get('src_ip')} user={d.get('user')}"
            )
            print(f"tags={d.get('tags')}")
            print(f"raw={d.get('raw')}")
            print("-" * 80)

    prompt = build_prompt(question, evidence)
    if args.show_prompt:
        print("\n=== PROMPT ===\n")
        print(prompt)

    answer = ollama_generate(
        args.ollama_url,
        args.llm_model,
        prompt,
        args.temperature,
        args.num_predict,
        args.timeout_read,
    )

    print("\n=== RESPOSTA (QWEN) ===\n")
    print(answer)

    # ✅ salvar caso (agora answer já existe e indentação correta)
    if args.save_case:
        Path(args.cases_dir).mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:40] or "query"
        outp = Path(args.cases_dir) / f"{ts}_{slug}.json"

        obj = {
            "query": question,
            "answer": answer,
            "evidence": evidence,
            "meta": {
                "embed_model": args.embed_model,
                "llm_model": args.llm_model,
                "limit": args.limit,
                "topk_faiss": args.topk_faiss,
                "topk_bm25": 0 if args.no_bm25 else args.topk_bm25,
                "no_bm25": bool(args.no_bm25),
                "no_context": bool(args.no_context),
                "num_predict": args.num_predict,
                "generated_at": ts,
            },
        }
        outp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[case] salvo em: {outp}")


if __name__ == "__main__":
    main()