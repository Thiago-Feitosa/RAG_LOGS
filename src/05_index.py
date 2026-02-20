# src/05_index.py
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
from tqdm import tqdm
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def tokenize(text: str) -> List[str]:
    # tokenização simples, boa para logs
    return TOKEN_RE.findall(text.lower())


def build_index(
    in_jsonl: Path,
    out_dir: Path,
    model_name: str,
    batch_size: int,
) -> None:
    """
    Cria:
      - FAISS index: out_dir/vectors.faiss
      - metadados: out_dir/docs.jsonl (um por linha, mesmo order do vetor)
      - BM25: out_dir/bm25.pkl
    """
    ensure_dir(out_dir)

    # 1) Carregar modelo de embeddings (CPU)
    model = SentenceTransformer(model_name, device="cpu")

    # 2) Vamos fazer 2 passes:
    #    Passo A: contar e coletar textos (sem manter tudo em memória de uma vez)
    #    Passo B: embed em batches e adicionar no FAISS
    # Para BM25, precisamos dos tokens de todos docs -> vamos armazenar tokens list em memória
    # (na prática é ok para high/context; se ficar grande, migramos para BM25 em SQLite/FTS)
    docs_meta_path = out_dir / "docs.jsonl"
    faiss_path = out_dir / "vectors.faiss"
    bm25_path = out_dir / "bm25.pkl"

    # 3) Inicializar FAISS (IndexFlatIP com vetores normalizados = cosine sim)
    dim = model.get_sentence_embedding_dimension()
    index = faiss.IndexFlatIP(dim)

    # 4) Abrir writer de metadados
    tokens_corpus: List[List[str]] = []
    doc_count = 0

    # Para não fazer o arquivo crescer duplicado ao reindexar:
    if docs_meta_path.exists():
        docs_meta_path.unlink()
    with docs_meta_path.open("w", encoding="utf-8") as meta_out:
        batch_texts: List[str] = []
        batch_metas: List[Dict[str, Any]] = []

        for ev in tqdm(read_jsonl(in_jsonl), desc=f"Indexing {in_jsonl.name}", unit="doc"):
            doc_text = ev.get("doc_text")
            if not doc_text or not isinstance(doc_text, str):
                continue

            # tokens para BM25
            tokens_corpus.append(tokenize(doc_text))

            # metadados mínimos (mantém o raw também, útil em forense; se ficar pesado, remova raw)
            meta = {
                "id": ev.get("id"),
                "service": ev.get("service"),
                "event_type": ev.get("event_type"),
                "action": ev.get("action"),
                "outcome": ev.get("outcome"),
                "severity": ev.get("severity"),
                "timestamp_utc": ev.get("timestamp_utc"),
                "timestamp_local": ev.get("timestamp_local"),
                "src_ip": ev.get("src_ip"),
                "user": ev.get("user"),
                "tags": ev.get("tags"),
                "doc_text": doc_text,  # manter para debug/recall
                "raw": ev.get("raw"),   # evidência forense
            }

            batch_texts.append(doc_text)
            batch_metas.append(meta)

            if len(batch_texts) >= batch_size:
                # embeddings
                emb = model.encode(batch_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
                emb = np.asarray(emb, dtype=np.float32)
                index.add(emb)

                # persistir metadados na mesma ordem dos vetores adicionados
                for m in batch_metas:
                    meta_out.write(json.dumps(m, ensure_ascii=False) + "\n")

                doc_count += len(batch_texts)
                batch_texts = []
                batch_metas = []

        # flush final
        if batch_texts:
            emb = model.encode(batch_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
            emb = np.asarray(emb, dtype=np.float32)
            index.add(emb)
            for m in batch_metas:
                meta_out.write(json.dumps(m, ensure_ascii=False) + "\n")
            doc_count += len(batch_texts)

    # 5) Salvar FAISS
    faiss.write_index(index, str(faiss_path))

    # 6) Construir e salvar BM25
    bm25 = BM25Okapi(tokens_corpus)
    with bm25_path.open("wb") as f:
        pickle.dump(
            {
                "bm25": bm25,
                "tokenizer": "TOKEN_RE:[A-Za-z0-9_./:-]+ lower()",
                "doc_count": doc_count,
            },
            f,
        )

    print(f"[index] in={in_jsonl} out={out_dir}")
    print(f"[index] docs={doc_count} dim={dim}")
    print(f"[index] faiss={faiss_path}")
    print(f"[index] meta={docs_meta_path}")
    print(f"[index] bm25={bm25_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Indexação local (FAISS + BM25) para JSONL denoised.")
    ap.add_argument("--in", dest="infile", required=True, help="Entrada JSONL (high/context)")
    ap.add_argument("--out-dir", required=True, help="Diretório de saída do índice")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="Modelo de embeddings")
    ap.add_argument("--batch-size", type=int, default=128, help="Batch de embeddings (default=128)")
    args = ap.parse_args()

    build_index(
        in_jsonl=Path(args.infile),
        out_dir=Path(args.out_dir),
        model_name=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
