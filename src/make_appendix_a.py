#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_appendix_a.py
Gera um Apêndice A (LaTeX) a partir de "casos" salvos em JSON.

Entrada esperada: uma pasta contendo arquivos *.json, 1 por consulta, com o seguinte formato mínimo:
{
  "query": "tentativas de brute force no ssh",
  "answer": "texto do relatório gerado...",
  "evidence": [
     {
       "id": "sshd:....",
       "service": "sshd",
       "timestamp_utc": "2025-10-27T08:51:14Z",
       "src_ip": "1.2.3.4",
       "user": "root",
       "tags": ["ssh","auth","fail"],
       "raw": "... linha original ...",
       "_retrieval": {"bucket":"high","source":"faiss","score":0.71}
     },
     ...
  ],
  "meta": {
     "embed_model": "...",
     "llm_model": "...",
     "limit": 12,
     "topk_faiss": 50,
     "no_bm25": true,
     "no_context": true,
     "generated_at": "2026-02-20T13:05:00-03:00"
  }
}

Saída: um arquivo appendix_a.tex pronto para \input{} no artigo.

Uso:
  python tools/make_appendix_a.py --in runs/cases --out tex/appendix_a.tex

Dicas:
- Se você ainda não salva os casos em JSON, eu incluí abaixo um "mini export" para o seu 06_rag.py.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List


# --- LaTeX escaping (texto comum) ---
_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

def latex_escape(s: str) -> str:
    return "".join(_LATEX_SPECIALS.get(ch, ch) for ch in s)


def slugify(s: str, maxlen: int = 48) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s[:maxlen] or "query"


def load_cases(in_dir: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for fp in sorted(in_dir.glob("*.json")):
        with fp.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        obj["_file"] = fp.name
        cases.append(obj)
    return cases


def format_evidence_table(evidence: List[Dict[str, Any]], max_rows: int = 12) -> str:
    """
    Tabela compacta: ID, service, time, ip, bucket, score.
    Evita colocar 'raw' (muito grande) no corpo da tabela.
    """
    rows = []
    rows.append(r"\begin{tabular}{p{0.36\linewidth} p{0.10\linewidth} p{0.16\linewidth} p{0.13\linewidth} p{0.09\linewidth} p{0.08\linewidth}}")
    rows.append(r"\hline")
    rows.append(r"\textbf{ID} & \textbf{Srv} & \textbf{Time (UTC)} & \textbf{IP} & \textbf{Bkt} & \textbf{Score} \\")
    rows.append(r"\hline")

    for d in evidence[:max_rows]:
        rid = d.get("_retrieval") or {}
        _id = latex_escape(str(d.get("id", "")))
        srv = latex_escape(str(d.get("service", "")))
        ts = latex_escape(str(d.get("timestamp_utc", "")))
        ip = latex_escape(str(d.get("src_ip", "")))
        bkt = latex_escape(str(rid.get("bucket", "")))
        score = rid.get("score", "")
        try:
            score_s = f"{float(score):.3f}"
        except Exception:
            score_s = latex_escape(str(score))

        rows.append(f"{_id} & {srv} & {ts} & {ip} & {bkt} & {score_s} \\\\")
    rows.append(r"\hline")
    rows.append(r"\end{tabular}")
    return "\n".join(rows)


def format_raw_list(evidence: List[Dict[str, Any]], raw_top: int = 5, max_chars: int = 600) -> str:
    """
    Lista curta com raw das primeiras evidências, truncado para não explodir o apêndice.
    """
    blocks = []
    blocks.append(r"\vspace{2mm}")
    blocks.append(r"\noindent\textbf{Trechos brutos (raw) das evidências principais:}")
    blocks.append(r"\begin{enumerate}")
    for d in evidence[:raw_top]:
        _id = latex_escape(str(d.get("id", "")))
        raw = str(d.get("raw", "")).strip()
        if len(raw) > max_chars:
            raw = raw[:max_chars] + " [...]"
        raw = latex_escape(raw)
        blocks.append(rf"\item \textbf{{{_id}}}: \texttt{{{raw}}}")
    blocks.append(r"\end{enumerate}")
    return "\n".join(blocks)


def build_appendix_tex(
    cases: List[Dict[str, Any]],
    section_title: str,
    max_evidence_rows: int,
    raw_top: int,
    include_raw: bool,
) -> str:
    out: List[str] = []
    out.append(r"% Auto-gerado por make_appendix_a.py")
    out.append(r"% Requer: \usepackage{booktabs} (opcional), \usepackage{url} (opcional)")
    out.append(r"\appendix")
    out.append(rf"\section{{{latex_escape(section_title)}}}")
    out.append("")

    out.append(r"\noindent Este apêndice apresenta exemplos de consultas submetidas ao sistema e os respectivos relatórios gerados, acompanhados das principais evidências recuperadas (top-k).")
    out.append("")

    for i, c in enumerate(cases, start=1):
        q = str(c.get("query", "")).strip()
        ans = str(c.get("answer", "")).strip()
        ev = c.get("evidence") or []
        meta = c.get("meta") or {}

        title = latex_escape(q) if q else f"Caso {i}"
        label = f"app:case:{i}-{slugify(q)}"

        out.append(rf"\subsection{{Consulta {i}: {title}}}\label{{{label}}}")
        out.append("")

        # Metadados experimentais (curto)
        meta_bits = []
        if meta.get("llm_model"):
            meta_bits.append(f"LLM={meta['llm_model']}")
        if meta.get("embed_model"):
            meta_bits.append(f"Emb={meta['embed_model']}")
        if meta.get("limit") is not None:
            meta_bits.append(f"top-k={meta['limit']}")
        if meta.get("topk_faiss") is not None:
            meta_bits.append(f"FAISS-k={meta['topk_faiss']}")
        if meta.get("no_bm25") is True:
            meta_bits.append("BM25=off")
        if meta.get("no_context") is True:
            meta_bits.append("CTX=off")
        if meta.get("generated_at"):
            meta_bits.append(f"t={meta['generated_at']}")

        if meta_bits:
            out.append(r"\noindent\textbf{Configuração:} " + latex_escape(" | ".join(map(str, meta_bits))) + r"\\")
            out.append("")

        # Evidências
        out.append(r"\noindent\textbf{Evidências recuperadas (resumo):}")
        out.append(r"\begin{center}")
        out.append(format_evidence_table(ev, max_rows=max_evidence_rows))
        out.append(r"\end{center}")
        out.append("")

        if include_raw and ev:
            out.append(format_raw_list(ev, raw_top=raw_top))
            out.append("")

        # Resposta (use verbatim para não precisar escapar tudo)
        out.append(r"\noindent\textbf{Relatório gerado:}")
        out.append(r"\begin{verbatim}")
        out.append(ans)
        out.append(r"\end{verbatim}")
        out.append("")

    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Gera Apêndice A (LaTeX) com consultas+relatórios+evidências.")
    ap.add_argument("--in", dest="in_dir", required=True, help="Pasta com arquivos .json de casos (runs/cases)")
    ap.add_argument("--out", dest="out_tex", required=True, help="Arquivo .tex de saída (ex.: tex/appendix_a.tex)")
    ap.add_argument("--title", default="Apêndice A — Consultas e Relatórios Gerados", help="Título da seção do apêndice")
    ap.add_argument("--max-evidence-rows", type=int, default=12, help="Máx. linhas de evidência na tabela")
    ap.add_argument("--include-raw", action="store_true", help="Inclui raw das N primeiras evidências (truncado)")
    ap.add_argument("--raw-top", type=int, default=5, help="Qtd. de raw incluído (se --include-raw)")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_tex = Path(args.out_tex)
    out_tex.parent.mkdir(parents=True, exist_ok=True)

    cases = load_cases(in_dir)
    if not cases:
        raise SystemExit(f"Nenhum *.json encontrado em: {in_dir}")

    tex = build_appendix_tex(
        cases=cases,
        section_title=args.title,
        max_evidence_rows=args.max_evidence_rows,
        raw_top=args.raw_top,
        include_raw=args.include_raw,
    )

    with out_tex.open("w", encoding="utf-8") as f:
        f.write(tex)

    print(f"[ok] Gerado: {out_tex} (casos={len(cases)})")


if __name__ == "__main__":
    main()