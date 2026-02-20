# src/07_bench.py
from __future__ import annotations

import argparse
import csv
import json
import pickle
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def load_faiss(index_dir: Path) -> faiss.Index:
    return faiss.read_index(str(index_dir / "vectors.faiss"))


def load_bm25(index_dir: Path) -> BM25Okapi:
    with (index_dir / "bm25.pkl").open("rb") as f:
        obj = pickle.load(f)
    return obj["bm25"]


def load_offsets(index_dir: Path) -> List[int]:
    op = index_dir / "offsets.pkl"
    if op.exists():
        with op.open("rb") as f:
            return pickle.load(f)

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


@dataclass
class Hit:
    bucket: str  # high/context
    idx: int
    score: float
    source: str  # faiss/bm25/faiss+bm25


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


def merge_hits(faiss_hits: List[Hit], bm25_hits: List[Hit], w_faiss: float, w_bm25: float, limit: int) -> List[Hit]:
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


def build_prompt(question: str, evidence: List[Dict[str, Any]], raw_top: int = 5) -> str:
    # Prompt enxuto (controle de tamanho): raw só para os primeiros raw_top itens
    lines: List[str] = []
    lines.append("Você é um analista forense de segurança. Use APENAS as evidências fornecidas.")
    lines.append("Não atribua ferramenta específica sem indicador explícito nas evidências (ex.: user-agent, assinatura textual).")
    lines.append("")
    lines.append(f"PERGUNTA: {question}")
    lines.append("")
    lines.append("EVIDÊNCIAS (cite IDs):")

    for i, d in enumerate(evidence, start=1):
        rid = d.get("_retrieval", {})
        lines.append(f"\n[{i}] ID={d.get('id')} bucket={rid.get('bucket')} src={rid.get('source')} score={rid.get('score'):.3f}")
        lines.append(f"time_utc={d.get('timestamp_utc')} service={d.get('service')} ip={d.get('src_ip')} user={d.get('user')}")
        lines.append(f"tags={d.get('tags')}")
        if i <= raw_top:
            lines.append(f"raw={d.get('raw')}")
        else:
            lines.append(f"doc_text={d.get('doc_text')}")

    lines.append("\nRESPONDA COM OS TÓPICOS:")
    lines.append("1) Sumário")
    lines.append("2) Evidências e interpretação (com IDs)")
    lines.append("3) Hipóteses e incertezas")
    lines.append("4) IOCs extraídos")
    lines.append("5) Próximos passos recomendados")
    return "\n".join(lines)


def ollama_generate(url: str, model: str, prompt: str, temperature: float, num_predict: int, timeout_read_s: int) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    # timeout: (connect, read)
    r = requests.post(url, json=payload, timeout=(10, timeout_read_s))
    r.raise_for_status()
    data = r.json()
    return data.get("response", "")


def estimate_tokens(text: str) -> int:
    # heurística simples (tokens ~ palavras * 1.3 ou chars/4)
    # use para métrica comparativa, não absoluta.
    words = len(text.split())
    return int(max(words * 1.3, len(text) / 4))


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    return float(np.percentile(np.array(xs, dtype=np.float32), p))


def load_queries(path: Path) -> List[str]:
    qs: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            q = line.strip()
            if q and not q.startswith("#"):
                qs.append(q)
    return qs


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark do RAG (tempos + tamanhos + proporção HIGH).")
    ap.add_argument("--queries-file", required=True, help="Arquivo .txt com 1 query por linha")
    ap.add_argument("--out-csv", default="runs/bench.csv")
    ap.add_argument("--out-json", default="runs/bench_summary.json")

    ap.add_argument("--index-high", default="index/high")
    ap.add_argument("--index-context", default="index/context")
    ap.add_argument("--no-context", action="store_true")

    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--topk-faiss", type=int, default=50)
    ap.add_argument("--topk-bm25", type=int, default=20)
    ap.add_argument("--limit", type=int, default=12)

    ap.add_argument("--no-bm25", action="store_true")
    ap.add_argument("--w-faiss", type=float, default=0.7)
    ap.add_argument("--w-bm25", type=float, default=0.3)

    ap.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    ap.add_argument("--llm-model", default="qwen2.5:3b")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--num-predict", type=int, default=300)
    ap.add_argument("--timeout-read", type=int, default=900)

    ap.add_argument("--no-generate", action="store_true", help="Mede retrieval/prompt mas não chama o LLM")
    ap.add_argument("--raw-top", type=int, default=5, help="Quantos evidences incluem raw no prompt")
    args = ap.parse_args()

    queries = load_queries(Path(args.queries_file))
    if not queries:
        raise SystemExit("Nenhuma query encontrada no arquivo.")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Load models/indices once
    t0 = time.perf_counter()
    embed_model = SentenceTransformer(args.embed_model, device="cpu")
    t_embed_load = time.perf_counter() - t0

    high_dir = Path(args.index_high)
    high_faiss = load_faiss(high_dir)
    high_offs = load_offsets(high_dir)
    high_bm25 = None if args.no_bm25 else load_bm25(high_dir)

    ctx_dir = Path(args.index_context)
    ctx_exists = (ctx_dir / "vectors.faiss").exists() and (ctx_dir / "docs.jsonl").exists()
    use_ctx = (not args.no_context) and ctx_exists

    ctx_faiss = None
    ctx_offs: List[int] = []
    ctx_bm25 = None
    if use_ctx:
        ctx_faiss = load_faiss(ctx_dir)
        ctx_offs = load_offsets(ctx_dir)
        ctx_bm25 = None if args.no_bm25 else load_bm25(ctx_dir)

    rows: List[Dict[str, Any]] = []
    t_retrievals: List[float] = []
    t_generations: List[float] = []
    prompt_tokens: List[int] = []
    answer_tokens: List[int] = []
    high_ratio_list: List[float] = []

    for q in queries:
        # 6+7: retrieve
        t1 = time.perf_counter()

        # FAISS high
        f_high = search_faiss(high_faiss, embed_model, q, args.topk_faiss)
        faiss_hits: List[Hit] = [Hit(bucket="high", idx=i, score=s, source="faiss") for i, s in f_high]

        bm25_hits: List[Hit] = []
        if not args.no_bm25 and high_bm25 is not None:
            b_high = search_bm25(high_bm25, q, args.topk_bm25)
            bm25_hits += [Hit(bucket="high", idx=i, score=s, source="bm25") for i, s in b_high]

        # FAISS context
        if use_ctx and ctx_faiss is not None:
            f_ctx = search_faiss(ctx_faiss, embed_model, q, args.topk_faiss)
            faiss_hits += [Hit(bucket="context", idx=i, score=s, source="faiss") for i, s in f_ctx]
            if not args.no_bm25 and ctx_bm25 is not None:
                b_ctx = search_bm25(ctx_bm25, q, args.topk_bm25)
                bm25_hits += [Hit(bucket="context", idx=i, score=s, source="bm25") for i, s in b_ctx]

        merged = merge_hits(faiss_hits, bm25_hits, args.w_faiss, (0.0 if args.no_bm25 else args.w_bm25), args.limit)

        # Fetch evidence docs
        evidence: List[Dict[str, Any]] = []
        n_high = 0
        for h in merged:
            if h.bucket == "high":
                d = read_doc_by_index(high_dir, high_offs, h.idx)
                n_high += 1
            else:
                d = read_doc_by_index(ctx_dir, ctx_offs, h.idx)
            d["_retrieval"] = {"bucket": h.bucket, "source": h.source, "score": h.score}
            evidence.append(d)

        t_retrieval = time.perf_counter() - t1

        # prompt metrics
        prompt = build_prompt(q, evidence, raw_top=args.raw_top)
        p_tok = estimate_tokens(prompt)

        # generation
        answer = ""
        t_gen = 0.0
        a_tok = 0
        if not args.no_generate:
            t2 = time.perf_counter()
            answer = ollama_generate(
                args.ollama_url,
                args.llm_model,
                prompt,
                args.temperature,
                args.num_predict,
                args.timeout_read,
            )
            t_gen = time.perf_counter() - t2
            a_tok = estimate_tokens(answer)

        ratio_high = n_high / max(len(merged), 1)

        row = {
            "query": q,
            "use_context": int(use_ctx),
            "topk_faiss": args.topk_faiss,
            "topk_bm25": 0 if args.no_bm25 else args.topk_bm25,
            "limit": args.limit,
            "retrieval_s": round(t_retrieval, 4),
            "generation_s": round(t_gen, 4),
            "prompt_chars": len(prompt),
            "prompt_words": len(prompt.split()),
            "prompt_tokens_est": p_tok,
            "answer_chars": len(answer),
            "answer_words": len(answer.split()),
            "answer_tokens_est": a_tok,
            "high_ratio": round(ratio_high, 4),
        }
        rows.append(row)

        t_retrievals.append(t_retrieval)
        if not args.no_generate:
            t_generations.append(t_gen)
            answer_tokens.append(a_tok)
        prompt_tokens.append(p_tok)
        high_ratio_list.append(ratio_high)

        print(f"[bench] q='{q[:50]}' retrieval={t_retrieval:.2f}s gen={t_gen:.1f}s high_ratio={ratio_high:.2f}")

    # write CSV
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "n_queries": len(queries),
        "embed_model": args.embed_model,
        "llm_model": args.llm_model,
        "use_context": bool(use_ctx),
        "no_bm25": bool(args.no_bm25),
        "limit": args.limit,
        "topk_faiss": args.topk_faiss,
        "topk_bm25": 0 if args.no_bm25 else args.topk_bm25,
        "embed_load_s": round(t_embed_load, 4),
        "retrieval_s": {
            "mean": round(float(np.mean(t_retrievals)), 4),
            "p50": round(percentile(t_retrievals, 50), 4),
            "p95": round(percentile(t_retrievals, 95), 4),
            "max": round(float(np.max(t_retrievals)), 4),
        },
        "generation_s": {
            "mean": round(float(np.mean(t_generations)), 4) if t_generations else 0.0,
            "p50": round(percentile(t_generations, 50), 4) if t_generations else 0.0,
            "p95": round(percentile(t_generations, 95), 4) if t_generations else 0.0,
            "max": round(float(np.max(t_generations)), 4) if t_generations else 0.0,
        },
        "prompt_tokens_est": {
            "mean": int(np.mean(prompt_tokens)),
            "p50": int(np.percentile(prompt_tokens, 50)),
            "p95": int(np.percentile(prompt_tokens, 95)),
            "max": int(np.max(prompt_tokens)),
        },
        "answer_tokens_est": {
            "mean": int(np.mean(answer_tokens)) if answer_tokens else 0,
            "p50": int(np.percentile(answer_tokens, 50)) if answer_tokens else 0,
            "p95": int(np.percentile(answer_tokens, 95)) if answer_tokens else 0,
            "max": int(np.max(answer_tokens)) if answer_tokens else 0,
        },
        "high_ratio": {
            "mean": round(float(np.mean(high_ratio_list)), 4),
            "p50": round(float(np.percentile(high_ratio_list, 50)), 4),
            "p95": round(float(np.percentile(high_ratio_list, 95)), 4),
        },
        "outputs": {
            "csv": str(out_csv),
        },
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()