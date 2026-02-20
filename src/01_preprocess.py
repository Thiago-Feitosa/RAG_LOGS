# src/01_preprocess.py
from __future__ import annotations

import argparse
import gzip
import io
import os
import re
from pathlib import Path
from typing import Iterable, Iterator, Optional, TextIO


# Heurística simples para identificar início de linha "nova" do syslog (auth.log, etc.)
# Ex.: "Feb 11 14:23:10 hostname ..."
SYSLOG_START_RE = re.compile(r"^[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+")


def iter_input_files(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            # pega tudo do diretório; ordena para previsibilidade
            files.extend(sorted([x for x in p.iterdir() if x.is_file()]))
        else:
            files.append(p)
    # ordena pelo nome (útil para access.log, access.log.1, etc.)
    return sorted(files, key=lambda x: x.name)


def open_text_stream(path: Path, encoding: str) -> TextIO:
    """
    Abre arquivo texto ou gzip em modo streaming.
    errors='replace' evita quebrar quando tiver bytes inválidos.
    """
    if path.suffix.lower() == ".gz":
        # gzip.open retorna um stream binário/texteável; TextIOWrapper garante decode incremental
        gz = gzip.open(path, "rb")
        return io.TextIOWrapper(gz, encoding=encoding, errors="replace", newline="")
    else:
        return path.open("r", encoding=encoding, errors="replace", newline="")


def normalize_line_basic(line: str) -> str:
    # remove \r\n de Windows, mantém apenas \n logicamente
    line = line.replace("\r\n", "\n").replace("\r", "\n")
    # remove NUL e outros caracteres de controle comuns
    line = line.replace("\x00", "")
    return line


def should_drop_line(line: str, min_len: int) -> bool:
    # drop vazia ou muito curta (heurística)
    s = line.strip()
    if not s:
        return True
    if len(s) < min_len:
        return True
    return False


def iter_preprocessed_lines(
    files: list[Path],
    encoding: str,
    filter_contains: Optional[str],
    min_len: int,
    max_line_len: int,
) -> Iterator[str]:
    """
    Gera linhas pré-processadas, já filtradas e sanitizadas.
    """
    for fp in files:
        with open_text_stream(fp, encoding=encoding) as f:
            for raw in f:
                line = normalize_line_basic(raw)

                # corta linhas absurdamente longas (evita explodir memória em casos patológicos)
                if max_line_len > 0 and len(line) > max_line_len:
                    line = line[:max_line_len] + "\n"

                if should_drop_line(line, min_len=min_len):
                    continue

                if filter_contains and filter_contains not in line:
                    continue

                # garante termina com \n para escrita consistente
                if not line.endswith("\n"):
                    line += "\n"

                yield line


def collapse_multiline_syslog(lines: Iterable[str], start_re: re.Pattern) -> Iterator[str]:
    """
    Agrupa linhas de syslog em eventos:
    - se uma linha NÃO parece início de syslog, ela vira continuação da anterior.
    Isso é opcional e útil quando há stacktraces/linhas quebradas.
    """
    buffer: list[str] = []
    for line in lines:
        if start_re.match(line):
            # flush do evento anterior
            if buffer:
                yield "".join(buffer)
                buffer = []
            buffer.append(line)
        else:
            # continuação
            if not buffer:
                # não sabemos a que pertence; trata como evento isolado
                buffer.append(line)
            else:
                # anexa como continuação (com separador)
                buffer.append(line)

    if buffer:
        yield "".join(buffer)


def write_output(
    out_path: Path,
    lines: Iterable[str],
    flush_every: int = 5000,
) -> tuple[int, int]:
    """
    Escreve streaming no output. Retorna (written_lines, written_bytes).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written_lines = 0
    written_bytes = 0

    with out_path.open("w", encoding="utf-8", newline="") as out:
        for i, line in enumerate(lines, start=1):
            out.write(line)
            written_lines += 1
            written_bytes += len(line.encode("utf-8", errors="replace"))

            if flush_every and (i % flush_every == 0):
                out.flush()

    return written_lines, written_bytes


def main() -> None:
    ap = argparse.ArgumentParser(description="Pré-processamento streaming para logs grandes.")
    ap.add_argument(
        "--in",
        dest="inputs",
        required=True,
        nargs="+",
        help="Arquivos e/ou diretórios de entrada (aceita .log e .gz).",
    )
    ap.add_argument("--out", dest="out", required=True, help="Arquivo de saída (texto limpo).")
    ap.add_argument("--encoding", default="utf-8", help="Encoding de leitura (default: utf-8).")

    # filtros/limpeza
    ap.add_argument("--filter-contains", default=None, help="Mantém apenas linhas contendo essa substring.")
    ap.add_argument("--min-len", type=int, default=10, help="Descarta linhas menores que isso (default: 10).")
    ap.add_argument(
        "--max-line-len",
        type=int,
        default=0,
        help="Trunca linhas muito longas para esse tamanho (0 = não truncar).",
    )

    # multiline (especialmente útil em syslog/auth)
    ap.add_argument(
        "--collapse-multiline",
        action="store_true",
        help="Agrupa multiline tipo syslog (linhas que não começam com timestamp viram continuação).",
    )

    args = ap.parse_args()

    files = iter_input_files(args.inputs)
    if not files:
        raise SystemExit("Nenhum arquivo encontrado na entrada.")

    out_path = Path(args.out)

    base_lines = iter_preprocessed_lines(
        files=files,
        encoding=args.encoding,
        filter_contains=args.filter_contains,
        min_len=args.min_len,
        max_line_len=args.max_line_len,
    )

    if args.collapse_multiline:
        final_lines = collapse_multiline_syslog(base_lines, SYSLOG_START_RE)
    else:
        final_lines = base_lines

    written_lines, written_bytes = write_output(out_path, final_lines)

    mb = written_bytes / (1024 * 1024)
    print(f"[preprocess] files={len(files)} out={out_path} lines={written_lines} size={mb:.2f} MB")


if __name__ == "__main__":
    main()
