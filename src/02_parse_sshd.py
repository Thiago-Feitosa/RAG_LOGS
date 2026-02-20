# src/03_parse_sshd.py
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional


# Exemplo (Ubuntu/Debian):
# Feb 11 14:23:10 hostname sshd[12345]: Failed password for invalid user admin from 1.2.3.4 port 54321 ssh2
# Feb 11 14:24:10 hostname sshd[12345]: Accepted password for user from 1.2.3.4 port 54321 ssh2
SYSLOG_RE = re.compile(
    r'^(?P<month>\w{3})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+'
    r'(?P<host>\S+)\s+'
    r'(?P<proc>[\w\-\/]+)(?:\[(?P<pid>\d+)\])?:\s+'
    r'(?P<msg>.*)$'
)

# Subpadrões do sshd
FAILED_PW_RE = re.compile(
    r'^Failed password for (invalid user )?(?P<user>\S+) from (?P<ip>\S+) port (?P<port>\d+)\s*(?P<proto>\S+)?'
)
ACCEPTED_PW_RE = re.compile(
    r'^Accepted (?P<auth_method>\S+) for (?P<user>\S+) from (?P<ip>\S+) port (?P<port>\d+)\s*(?P<proto>\S+)?'
)
INVALID_USER_RE = re.compile(
    r'^Invalid user (?P<user>\S+) from (?P<ip>\S+)'
)
DISCONNECT_RE = re.compile(
    r'^(?P<action>Disconnected from|Received disconnect from)\s+(?P<ip>\S+)(?:\s+port\s+(?P<port>\d+))?:\s*(?P<detail>.*)$'
)
AUTH_FAILURE_RE = re.compile(
    r'^authentication failure;.*rhost=(?P<ip>\S+)\s+user=(?P<user>\S*)'
)

MONTHS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


@dataclass(frozen=True)
class SshdEvent:
    source: str
    raw: str

    # syslog fields
    host: Optional[str]
    process: Optional[str]
    pid: Optional[int]
    message: str

    # timestamp
    timestamp_utc: Optional[str]

    # sshd extracted
    event_type: Optional[str]      # failed_password, accepted, invalid_user, disconnect, auth_failure, other
    user: Optional[str]
    ip: Optional[str]
    port: Optional[int]
    auth_method: Optional[str]
    proto: Optional[str]
    detail: Optional[str]


def safe_int(x: Optional[str]) -> Optional[int]:
    if not x:
        return None
    try:
        return int(x)
    except Exception:
        return None


def parse_syslog_timestamp_to_utc_iso(month: str, day: str, hhmmss: str, year: Optional[int] = None) -> Optional[str]:
    """
    auth.log normalmente não tem ano. Usamos o ano atual por default.
    (Isso é OK para detecção e análises recentes; se você estiver indexando logs históricos,
     é melhor passar o ano via argumento/config.)
    """
    try:
        if year is None:
            year = datetime.now().year
        m = MONTHS.get(month)
        if not m:
            return None
        dt = datetime.strptime(f"{year:04d}-{m:02d}-{int(day):02d} {hhmmss}", "%Y-%m-%d %H:%M:%S")
        # syslog geralmente é hora local; como não temos TZ no log, assumimos local e convertemos?
        # Para manter previsível em RAG, marcamos como UTC "naive" convertido para UTC com timezone local desconhecido.
        # Estratégia: registrar como "Z" mas isso pode deslocar. Alternativa: manter None.
        # Aqui vamos manter como UTC naive => UTC (sem deslocar). Se quiser, ajustamos depois na normalização.
        dt_utc = dt.replace(tzinfo=timezone.utc)
        return dt_utc.isoformat().replace("+00:00", "Z")
    except Exception:
        return None


def parse_sshd_message(msg: str) -> Dict[str, Optional[str]]:
    msg = msg.strip()

    m = FAILED_PW_RE.match(msg)
    if m:
        return {
            "event_type": "failed_password",
            "user": m.group("user"),
            "ip": m.group("ip"),
            "port": m.group("port"),
            "auth_method": None,
            "proto": m.group("proto"),
            "detail": None,
        }

    m = ACCEPTED_PW_RE.match(msg)
    if m:
        return {
            "event_type": "accepted",
            "user": m.group("user"),
            "ip": m.group("ip"),
            "port": m.group("port"),
            "auth_method": m.group("auth_method"),
            "proto": m.group("proto"),
            "detail": None,
        }

    m = INVALID_USER_RE.match(msg)
    if m:
        return {
            "event_type": "invalid_user",
            "user": m.group("user"),
            "ip": m.group("ip"),
            "port": None,
            "auth_method": None,
            "proto": None,
            "detail": None,
        }

    m = DISCONNECT_RE.match(msg)
    if m:
        return {
            "event_type": "disconnect",
            "user": None,
            "ip": m.group("ip"),
            "port": m.group("port"),
            "auth_method": None,
            "proto": None,
            "detail": f"{m.group('action')}: {m.group('detail')}".strip(),
        }

    m = AUTH_FAILURE_RE.match(msg)
    if m:
        user = m.group("user") or None
        return {
            "event_type": "auth_failure",
            "user": user,
            "ip": m.group("ip"),
            "port": None,
            "auth_method": None,
            "proto": None,
            "detail": None,
        }

    return {
        "event_type": "other",
        "user": None,
        "ip": None,
        "port": None,
        "auth_method": None,
        "proto": None,
        "detail": None,
    }


def parse_auth_line(line: str, source: str = "auth.log", year: Optional[int] = None) -> Optional[SshdEvent]:
    line = line.rstrip("\n")
    if not line.strip():
        return None

    m = SYSLOG_RE.match(line)
    if not m:
        return None

    gd = m.groupdict()
    proc = gd.get("proc") or ""
    msg = gd.get("msg") or ""

    # filtra só sshd (mas você pode remover esse filtro se quiser indexar tudo depois)
    if "sshd" not in proc:
        return None

    ts_utc = parse_syslog_timestamp_to_utc_iso(gd["month"], gd["day"], gd["time"], year=year)
    extracted = parse_sshd_message(msg)

    return SshdEvent(
        source=source,
        raw=line,
        host=gd.get("host"),
        process=proc,
        pid=safe_int(gd.get("pid")),
        message=msg,
        timestamp_utc=ts_utc,
        event_type=extracted["event_type"],
        user=extracted["user"],
        ip=extracted["ip"],
        port=safe_int(extracted["port"]),
        auth_method=extracted["auth_method"],
        proto=extracted["proto"],
        detail=extracted["detail"],
    )


def iter_lines(path: Path, encoding: str = "utf-8") -> Iterator[str]:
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
    ap.add_argument("--in", dest="infile", required=True, help="Caminho do auth.log")
    ap.add_argument("--out", dest="outfile", required=True, help="Saída JSONL")
    ap.add_argument("--encoding", default="utf-8")
    ap.add_argument("--year", type=int, default=None, help="Ano do log (auth.log não inclui ano).")
    args = ap.parse_args()

    in_path = Path(args.infile)
    out_path = Path(args.outfile)

    parsed = 0
    dropped = 0

    def gen():
        nonlocal parsed, dropped
        for line in iter_lines(in_path, encoding=args.encoding):
            ev = parse_auth_line(line, source=in_path.name, year=args.year)
            if ev is None:
                dropped += 1
                continue
            parsed += 1
            yield asdict(ev)

    write_jsonl(gen(), out_path)
    print(f"[sshd] parsed={parsed} dropped={dropped} out={out_path}")


if __name__ == "__main__":
    main()