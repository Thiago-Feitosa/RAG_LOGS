# src/03_normalize.py
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

try:
    # Python 3.9+
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None  # type: ignore

LOCAL_TZ_NAME = "America/Fortaleza"

QUERY_RE = re.compile(r"\?.*$")


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: Path, rows: Iterator[Dict[str, Any]]) -> Tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    b = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            s = json.dumps(row, ensure_ascii=False)
            f.write(s + "\n")
            n += 1
            b += len(s.encode("utf-8", errors="replace")) + 1
    return n, b


def iso_to_dt(iso: Optional[str]) -> Optional[datetime]:
    if not iso:
        return None
    try:
        # aceita Z
        if iso.endswith("Z"):
            iso = iso.replace("Z", "+00:00")
        return datetime.fromisoformat(iso)
    except Exception:
        return None


def to_local_iso(dt_utc: Optional[datetime], tz_name: str = LOCAL_TZ_NAME) -> Optional[str]:
    if dt_utc is None:
        return None
    if ZoneInfo is None:
        return None
    try:
        tz = ZoneInfo(tz_name)
        # se dt não tiver tzinfo, assume UTC
        if dt_utc.tzinfo is None:
            from datetime import timezone
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        dt_local = dt_utc.astimezone(tz)
        return dt_local.isoformat()
    except Exception:
        return None


def hash_id(prefix: str, raw: str) -> str:
    h = hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()
    return f"{prefix}:{h}"


def status_class(status: Optional[int]) -> Optional[str]:
    if status is None:
        return None
    if 100 <= status <= 199:
        return "1xx"
    if 200 <= status <= 299:
        return "2xx"
    if 300 <= status <= 399:
        return "3xx"
    if 400 <= status <= 499:
        return "4xx"
    if 500 <= status <= 599:
        return "5xx"
    return "other"


def outcome_from_http_status(status: Optional[int]) -> str:
    if status is None:
        return "unknown"
    if 200 <= status <= 399:
        return "success"
    if 400 <= status <= 599:
        return "failure"
    return "unknown"


def severity_http(status: Optional[int], path: Optional[str]) -> str:
    """
    Heurística simples e ajustável:
    - 5xx: high
    - 4xx em paths sensíveis: warning
    - resto: info
    """
    if status is None:
        return "info"
    if 500 <= status <= 599:
        return "high"
    if 400 <= status <= 499:
        if path and any(p in path.lower() for p in ["/wp-login", "/xmlrpc", "/admin", "/login", "/phpmyadmin"]):
            return "warning"
        return "info"
    return "info"


def normalize_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    # remove querystring
    path = QUERY_RE.sub("", path)
    # evita paths muito grandes
    if len(path) > 2048:
        path = path[:2048]
    return path


def shorten_user_agent(ua: Optional[str]) -> Optional[str]:
    if not ua:
        return None
    ua = ua.strip()
    # limita tamanho para index/embedding
    if len(ua) > 180:
        ua = ua[:180] + "…"
    return ua


def normalize_nginx(ev: Dict[str, Any]) -> Dict[str, Any]:
    raw = ev.get("raw", "")
    ts_utc_str = ev.get("timestamp_utc")
    dt_utc = iso_to_dt(ts_utc_str)
    ts_local = to_local_iso(dt_utc)

    ip = ev.get("remote_addr")
    method = ev.get("method")
    path = normalize_path(ev.get("path"))
    status = ev.get("status")
    sc = status_class(status)

    outcome = outcome_from_http_status(status)
    sev = severity_http(status, path)

    tags = ["web", "http"]
    if sc:
        tags.append(sc)
    if method:
        tags.append(method.lower())
    if path:
        # tags simples por “família” de path (ajuda muito recuperação)
        low = path.lower()
        if low.startswith("/wp-") or "wordpress" in low:
            tags.append("wordpress")
        if "login" in low:
            tags.append("login")
        if low.endswith(".php"):
            tags.append("php")

    ua = shorten_user_agent(ev.get("http_user_agent"))
    ref = ev.get("http_referer")

    doc_text_parts = [
        "NGINX http_request",
        f"src_ip={ip}" if ip else None,
        f"method={method}" if method else None,
        f"path={path}" if path else None,
        f"status={status}" if status is not None else None,
        f"ua={ua}" if ua else None,
        f"ref={ref}" if ref else None,
        f"time_utc={ts_utc_str}" if ts_utc_str else None,
    ]
    doc_text = " ".join([p for p in doc_text_parts if p])

    return {
        "id": hash_id("nginx", raw),
        "source": ev.get("source"),
        "service": "nginx",
        "event_type": "http_request",
        "action": "request",
        "outcome": outcome,
        "severity": sev,
        "timestamp_utc": ts_utc_str,
        "timestamp_local": ts_local,
        "src_ip": ip,
        "user": ev.get("remote_user"),
        "http": {
            "method": method,
            "path": path,
            "protocol": ev.get("protocol"),
            "status": status,
            "status_class": sc,
            "bytes": ev.get("body_bytes_sent"),
            "referer": ref,
            "user_agent": ua,
        },
        "ssh": None,
        "tags": tags,
        "doc_text": doc_text,
        "raw": raw,
    }


def outcome_from_sshd(event_type: Optional[str]) -> str:
    if event_type in ("accepted",):
        return "success"
    if event_type in ("failed_password", "auth_failure", "invalid_user"):
        return "failure"
    return "unknown"


def severity_ssh(event_type: Optional[str]) -> str:
    if event_type == "accepted":
        return "info"
    if event_type in ("failed_password", "invalid_user", "auth_failure"):
        return "warning"
    if event_type == "disconnect":
        return "info"
    return "info"


def normalize_sshd(ev: Dict[str, Any]) -> Dict[str, Any]:
    raw = ev.get("raw", "")
    ts_utc_str = ev.get("timestamp_utc")
    dt_utc = iso_to_dt(ts_utc_str)
    ts_local = to_local_iso(dt_utc)

    event_type = ev.get("event_type")
    ip = ev.get("ip")
    user = ev.get("user")
    port = ev.get("port")

    outcome = outcome_from_sshd(event_type)
    sev = severity_ssh(event_type)

    tags = ["ssh", "auth", "sshd"]
    if event_type:
        tags.append(event_type)

    # auth_method já vem em accepted; nos failed_password fica None — podemos inferir "password" pela frase, mas
    # manteremos como None aqui; se quiser inferir, fazemos no denoise/feature stage.
    auth_method = ev.get("auth_method")
    proto = ev.get("proto")

    doc_text_parts = [
        "SSHD ssh_auth",
        f"event={event_type}" if event_type else None,
        f"src_ip={ip}" if ip else None,
        f"user={user}" if user else None,
        f"port={port}" if port is not None else None,
        f"auth_method={auth_method}" if auth_method else None,
        f"proto={proto}" if proto else None,
        f"time_utc={ts_utc_str}" if ts_utc_str else None,
        f"msg={ev.get('message')}" if ev.get("message") else None,
    ]
    doc_text = " ".join([p for p in doc_text_parts if p])

    return {
        "id": hash_id("sshd", raw),
        "source": ev.get("source"),
        "service": "sshd",
        "event_type": "ssh_auth",
        "action": "login" if event_type in ("accepted", "failed_password", "invalid_user", "auth_failure") else "other",
        "outcome": outcome,
        "severity": sev,
        "timestamp_utc": ts_utc_str,
        "timestamp_local": ts_local,
        "src_ip": ip,
        "user": user,
        "http": None,
        "ssh": {
            "event": event_type,
            "port": port,
            "auth_method": auth_method,
            "proto": proto,
            "detail": ev.get("detail"),
        },
        "tags": tags,
        "doc_text": doc_text,
        "raw": raw,
    }


def detect_kind(ev: Dict[str, Any]) -> str:
    # Heurística: nginx tem remote_addr e status; sshd tem event_type e process=sshd no parse
    if "remote_addr" in ev and ("status" in ev or "method" in ev):
        return "nginx"
    if ev.get("event_type") is not None and (ev.get("process") or "").find("sshd") >= 0:
        return "sshd"
    # fallback: pelo "source"
    src = (ev.get("source") or "").lower()
    if "access" in src:
        return "nginx"
    if "auth" in src:
        return "sshd"
    return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="Normalização estruturada para eventos parseados (JSONL).")
    ap.add_argument("--in", dest="infile", required=True, help="Entrada JSONL parseada")
    ap.add_argument("--out", dest="outfile", required=True, help="Saída JSONL normalizada")
    args = ap.parse_args()

    in_path = Path(args.infile)
    out_path = Path(args.outfile)

    parsed = 0
    written = 0
    dropped = 0

    def gen():
        nonlocal parsed, written, dropped
        for ev in read_jsonl(in_path):
            parsed += 1
            kind = detect_kind(ev)
            if kind == "nginx":
                row = normalize_nginx(ev)
            elif kind == "sshd":
                row = normalize_sshd(ev)
            else:
                dropped += 1
                continue
            written += 1
            yield row

    n, b = write_jsonl(out_path, gen())
    mb = b / (1024 * 1024)
    print(f"[normalize] in={in_path} out={out_path} parsed={parsed} written={n} dropped={dropped} size={mb:.2f} MB")


if __name__ == "__main__":
    main()
