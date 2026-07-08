"""Descarrega os Anexos a 30 dias da ANSR para `data/raw/`.

Cada Anexo cobre 3 anos (ano-corrente + 2 anos anteriores com comparação).
Para cobrir 2013–2024 sem sobreposição usamos 4 anexos: 2015, 2018, 2021, 2024.

A página oficial — https://observatorioansr.pt/sinistralidade/ — é varrida
para descobrir os URLs dos XLSX correspondentes; em alternativa, URLs
explícitos podem ser fornecidos em `config/anexos_urls.txt`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urljoin

import requests

from src import ensure_utf8_stdout

ANSR_PAGE = "https://observatorioansr.pt/sinistralidade/"
TARGET_YEARS = (2020, 2021, 2022, 2023, 2024)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
URLS_FILE = PROJECT_ROOT / "config" / "anexos_urls.txt"


def discover_xlsx_urls(page_url: str = ANSR_PAGE) -> list[str]:
    """Procura na página da ANSR todos os URLs de XLSX dos Anexos a 30 dias."""
    headers = {"User-Agent": USER_AGENT}
    resp = requests.get(page_url, headers=headers, timeout=30)
    resp.raise_for_status()
    html = resp.text

    pattern = re.compile(
        r'href="([^"]+?Anexo[^"]*?30[^"]*?\.xlsx)"', re.IGNORECASE
    )
    matches = pattern.findall(html)
    return [urljoin(page_url, href) for href in matches]


def filter_target_years(urls: list[str], years: tuple[int, ...]) -> dict[int, str]:
    """Mantém apenas um URL por ano alvo (o primeiro que bater)."""
    chosen: dict[int, str] = {}
    for url in urls:
        for year in years:
            if str(year) in url and year not in chosen:
                chosen[year] = url
    return chosen


def load_overrides(path: Path = URLS_FILE) -> dict[int, str]:
    """Lê URLs explícitos do `config/anexos_urls.txt` (formato `ano = url`)."""
    if not path.exists():
        return {}
    overrides: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        year_s, url = (s.strip() for s in line.split("=", 1))
        try:
            overrides[int(year_s)] = url
        except ValueError:
            continue
    return overrides


def download_file(url: str, dest: Path, *, chunk: int = 1 << 15) -> None:
    """Stream HTTP → ficheiro local, criando pastas se necessário."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}
    with requests.get(url, headers=headers, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for block in resp.iter_content(chunk_size=chunk):
                fh.write(block)


def main(argv: list[str] | None = None) -> int:
    ensure_utf8_stdout()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[download] destino: {RAW_DIR}")
    overrides = load_overrides()
    if overrides:
        print(f"[download] overrides em {URLS_FILE.name}: {sorted(overrides)}")

    try:
        all_urls = discover_xlsx_urls()
        print(f"[download] descobertos {len(all_urls)} XLSX em {ANSR_PAGE}")
    except requests.RequestException as exc:
        print(f"[download] AVISO: falhou descoberta automática: {exc}")
        all_urls = []

    by_year = filter_target_years(all_urls, TARGET_YEARS)
    by_year.update(overrides)

    missing: list[int] = []
    for year in TARGET_YEARS:
        dest = RAW_DIR / f"anexo_30dias_{year}.xlsx"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[download] {year}: já existe ({dest.stat().st_size // 1024} KB)")
            continue
        url = by_year.get(year)
        if not url:
            missing.append(year)
            continue
        print(f"[download] {year}: a descarregar {url}")
        download_file(url, dest)
        print(f"[download] {year}: OK ({dest.stat().st_size // 1024} KB)")

    if missing:
        print(
            f"[download] FALTAM anos {missing}. "
            f"Adicionar URLs a {URLS_FILE} (formato `ano = url`) e voltar a correr.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
