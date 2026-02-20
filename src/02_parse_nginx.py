# src/03_parse_nginx.py
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional


# Padrão clássico (combined / comum):
# 127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /apache_pb.gif HTTP/1.0" 200 2326
# "http://example.com/start.html" "Mozilla/4.08 [en] (Win98; I ;Nav)"
NGINX_COMBINED_RE = re.compile(
    r'^(?P<remote_addr>\S+)\s+'
    r'(?P<remote_user_ident>\S+)\s+'              # normalmente "-" (identd)
    r'(?P<remote_user>\S+)\s+'                    # normalmente "-" ou usuário
    r'\[(?P<time_local>[^\]]+)\]\s+'
    r'"(?P<request>[^"]*)"\s+'
    r'(?P<status>\d{3})\s+'
    r'(?P<body_bytes_sent>\S+)\s*'
    r'(?:'
        r'"(?P<http_referer>[^"]*)"\s+'
        r'"(?P<http_user_agent>[^"]*)"'
    r')?'
    r'.*$'
)

# Tenta capturar request decompondo método, path, protocolo
REQUEST_RE = re.compile(r'^(?P<method>[A-Z]+)\s+(?P<path>\S+)(?:\s+(?P<protocol>HTTP/\d\.\d))?$')

# Nginx time_local ex: 10/Oct/2000:13:55:36 -0700
TIME_LOCAL_FMT = "%d/%b/%Y:%H:%M:%S %z"


@dataclass(frozen=True)
class NginxAccessEvent:
    source: str
    raw: str
    remote_addr: str
    remote_user: Optional[str]
    time_local: str
    timestamp_utc: Optional[str]
    method: Optional[str]
    path: Optional[str]
    protocol: Optional[str]
    status: Optional[int]
    body_bytes_sent: Optional[int]
    http_referer: Optional[str]
    http_user_agent: Optional[str]


def parse_time_local_to_utc_iso(time_local: str) -> Optional[str]:
    try:
        dt = datetime.strptime(time_local, TIME_LOCAL_FMT)
        dt_utc = dt.astimezone(timezone.utc)
        return dt_utc.isoformat().replace("+00:00", "Z")
    except Exception:
        return None


def safe_int(x: Optional[str]) -> Optional[int]:
    if x is None:
        return None
    if x == "-" or x == "":
        return None
    try:
        return int(x)
    except Exception:
        return None


def normalize_dash(x: Optional[str]) -> Optional[str]:
    if x is None:
        return None
    return None if x == "-" else x


def parse_nginx_line(line: str, source: str = "access.log") -> Optional[NginxAccessEvent]:
    line = line.rstrip("\n")
    if not line.strip():
        return None

    m = NGINX_COMBINED_RE.match(line)
    if not m:
        return None

    gd = m.groupdict()

    request = gd.get("request") or ""
    rm = REQUEST_RE.match(request.strip())
    method = rm.group("method") if rm else None
    path = rm.group("path") if rm else None
    protocol = rm.group("protocol") if rm else None

    time_local = gd.get("time_local") or ""
    ts_utc = parse_time_local_to_utc_iso(time_local)

    event = NginxAccessEvent(
        source=source,
        raw=line,
        remote_addr=gd.get("remote_addr") or "",
        remote_user=normalize_dash(gd.get("remote_user")),
        time_local=time_local,
        timestamp_utc=ts_utc,
        method=method,
        path=path,
        protocol=protocol,
        status=safe_int(gd.get("status")),
        body_bytes_sent=safe_int(gd.get("body_bytes_sent")),
        http_referer=normalize_dash(gd.get("http_referer")),
        http_user_agent=normalize_dash(gd.get("http_user_agent")),
    )
    return event


def iter_lines(path: Path, encoding: str = "utf-8") -> Iterator[str]:
    # errors="replace" evita quebrar em logs com bytes estranhos
    with path.open("r", encoding=encoding, errors="replace") as f:
        for line in f:
            yield line


def write_jsonl(events: Iterable[Dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True, help="Caminho do access.log")
    ap.add_argument("--out", dest="outfile", required=True, help="Saída JSONL")
    ap.add_argument("--encoding", default="utf-8")
    args = ap.parse_args()

    in_path = Path(args.infile)
    out_path = Path(args.outfile)

    parsed = 0
    dropped = 0

    def gen():
        nonlocal parsed, dropped
        for line in iter_lines(in_path, encoding=args.encoding):
            ev = parse_nginx_line(line, source=in_path.name)
            if ev is None:
                dropped += 1
                continue
            parsed += 1
            yield asdict(ev)

    write_jsonl(gen(), out_path)
    print(f"[nginx] parsed={parsed} dropped={dropped} out={out_path}")


if __name__ == "__main__":
    main()
