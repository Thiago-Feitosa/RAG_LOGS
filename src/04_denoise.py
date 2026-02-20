# src/04_denoise.py
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

STATIC_EXT_RE = re.compile(r".*\.(css|js|png|jpg|jpeg|gif|svg|ico|woff|woff2|ttf|eot|map)(?:$|\?)", re.IGNORECASE)
TRIVIAL_PATH_RE = re.compile(r"^/(favicon\.ico|robots\.txt|sitemap\.xml)$", re.IGNORECASE)

SENSITIVE_HINTS = [
    "/wp-login", "/xmlrpc", "/phpmyadmin", "/admin", "/login", "/.env",
    "/config", "/setup", "/manager", "/shell", "/cgi-bin", "/actuator",
    "/server-status", "/.git", "/.svn",
]

SUSPICIOUS_UA_HINTS = [
    "sqlmap", "nikto", "nmap", "masscan", "curl", "wget", "python-requests",
    "httpclient", "go-http-client", "powershell", "scrapy",
]


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write3(
    in_path: Path,
    out_high: Path,
    out_ctx: Path,
    out_drop: Path,
    classify_fn,
) -> None:
    out_high.parent.mkdir(parents=True, exist_ok=True)
    out_ctx.parent.mkdir(parents=True, exist_ok=True)
    out_drop.parent.mkdir(parents=True, exist_ok=True)

    total = high = ctx = drop = 0

    with out_high.open("w", encoding="utf-8") as fh, \
         out_ctx.open("w", encoding="utf-8") as fc, \
         out_drop.open("w", encoding="utf-8") as fd:

        for ev in read_jsonl(in_path):
            total += 1
            bucket, reason = classify_fn(ev)

            if bucket == "high":
                high += 1
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            elif bucket == "context":
                ctx += 1
                ev2 = dict(ev)
                ev2["context_reason"] = reason
                fc.write(json.dumps(ev2, ensure_ascii=False) + "\n")
            else:
                drop += 1
                ev2 = dict(ev)
                ev2["drop_reason"] = reason
                fd.write(json.dumps(ev2, ensure_ascii=False) + "\n")

    print(f"[denoise] in={in_path} total={total} high={high} context={ctx} dropped={drop}")
    print(f"[denoise] high_out={out_high}")
    print(f"[denoise] ctx_out={out_ctx}")
    print(f"[denoise] drop_out={out_drop}")


def is_sensitive_path(path: Optional[str]) -> bool:
    if not path:
        return False
    low = path.lower()
    return any(h in low for h in SENSITIVE_HINTS)


def is_suspicious_ua(ua: Optional[str]) -> bool:
    if not ua:
        return False
    low = ua.lower()
    return any(h in low for h in SUSPICIOUS_UA_HINTS)


def classify_nginx(ev: Dict[str, Any]) -> Tuple[str, str]:
    http = ev.get("http") or {}
    status = http.get("status")
    sc = http.get("status_class")
    method = (http.get("method") or "").upper()
    path = http.get("path") or ""
    ua = http.get("user_agent")

    # HIGH-SIGNAL: 5xx sempre
    if sc == "5xx":
        return "high", "5xx"

    # HIGH-SIGNAL: 4xx sempre (varredura, tentativa, erro)
    if sc == "4xx":
        # sensível ganha ainda mais relevância mas continua high de qualquer forma
        return "high", "4xx"

    # HIGH-SIGNAL: métodos incomuns mesmo com 2xx/3xx
    if method in {"PUT", "DELETE", "TRACE", "CONNECT", "PATCH"}:
        return "high", "rare_method"

    # HIGH-SIGNAL: paths sensíveis
    if is_sensitive_path(path):
        return "high", "sensitive_path"

    # HIGH-SIGNAL: user-agent suspeito (mesmo 2xx/3xx)
    if is_suspicious_ua(ua):
        return "high", "suspicious_ua"

    # CONTEXT: 2xx/3xx em paths não triviais (pode ser útil para reconstruir narrativa)
    if sc in {"2xx", "3xx"}:
        if TRIVIAL_PATH_RE.match(path):
            return "drop", "trivial_path"
        if STATIC_EXT_RE.match(path):
            # assets estáticos quase sempre ruído forense; mas às vezes ajudam (ex.: /app.js carregado após /login)
            # então: guardamos como CONTEXT, não drop.
            return "context", "static_asset"
        # requests “normais” sem sinal → context (não high) para manter trilha mínima
        return "context", "successful_request"

    # fallback
    return "context", "fallback"


def classify_sshd(ev: Dict[str, Any]) -> Tuple[str, str]:
    ssh = ev.get("ssh") or {}
    event = ssh.get("event")
    user = ev.get("user")

    # HIGH-SIGNAL: autenticação (falha/sucesso) é sempre relevante em forense
    if event in {"failed_password", "invalid_user", "auth_failure", "accepted"}:
        return "high", event

    # CONTEXT: disconnect ajuda a fechar sessões e comportamento
    if event == "disconnect":
        return "context", "disconnect"

    # outros do sshd: context por padrão (não jogar fora no começo do projeto)
    return "context", "sshd_other"


def classify_event(ev: Dict[str, Any]) -> Tuple[str, str]:
    svc = ev.get("service")
    if svc == "nginx":
        return classify_nginx(ev)
    if svc == "sshd":
        return classify_sshd(ev)
    return "drop", "unknown_service"


def main() -> None:
    ap = argparse.ArgumentParser(description="Denoise forense (high-signal + context + dropped) para JSONL normalizado.")
    ap.add_argument("--in", dest="infile", required=True, help="Entrada JSONL normalizada")
    ap.add_argument("--out-high", required=True, help="Saída JSONL high-signal (index principal)")
    ap.add_argument("--out-context", required=True, help="Saída JSONL context (index secundário/opcional)")
    ap.add_argument("--out-dropped", required=True, help="Saída JSONL dropped (auditoria)")
    args = ap.parse_args()

    in_path = Path(args.infile)
    out_high = Path(args.out_high)
    out_ctx = Path(args.out_context)
    out_drop = Path(args.out_dropped)

    write3(in_path, out_high, out_ctx, out_drop, classify_event)


if __name__ == "__main__":
    main()