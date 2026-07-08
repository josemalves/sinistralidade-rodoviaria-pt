"""Leitura de baixo nível dos XLSX da ANSR.

Cada Anexo a 30 dias tem ~64 folhas: a 1ª é índice, a 2ª é "Siglas", e o
resto são quadros numerados em 6 secções (1.x Sinistralidade, 2.x Veículos,
3.x Vítimas, 4.x Peões, 5.x Passageiros, 6.x Condutores).

Este módulo fornece helpers para:
  - listar folhas de um Anexo,
  - ler um quadro identificado por código (e.g. "1.1") como DataFrame,
  - extrair o ano de cobertura do ficheiro a partir do nome.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import pandas as pd


def list_sheets(xlsx_path: Path) -> list[str]:
    """Devolve a lista de folhas (sheets) de um Anexo."""
    with pd.ExcelFile(xlsx_path, engine="openpyxl") as xf:
        return list(xf.sheet_names)


def year_from_filename(xlsx_path: Path) -> int:
    """Extrai o ano (4 dígitos) do nome do ficheiro."""
    match = re.search(r"(20\d{2})", xlsx_path.name)
    if not match:
        raise ValueError(f"Sem ano no nome do ficheiro: {xlsx_path.name}")
    return int(match.group(1))


def iter_anexos(raw_dir: Path) -> Iterator[tuple[int, Path]]:
    """Itera (ano_anexo, caminho) ordenado por ano."""
    files = list(raw_dir.glob("anexo_30dias_*.xlsx"))
    pairs = [(year_from_filename(f), f) for f in files]
    pairs.sort()
    yield from pairs


def read_sheet(
    xlsx_path: Path,
    sheet: str,
    *,
    skiprows: int = 0,
    header: int | list[int] | None = 0,
) -> pd.DataFrame:
    """Lê uma folha específica como DataFrame.

    `skiprows` e `header` ajustam-se ao quadro porque a ANSR alterna entre
    cabeçalhos simples e *multi-index* dependendo do indicador.
    """
    return pd.read_excel(
        xlsx_path,
        sheet_name=sheet,
        engine="openpyxl",
        skiprows=skiprows,
        header=header,
    )


def find_sheet_by_code(xlsx_path: Path, code: str) -> str | None:
    """Devolve o nome da folha cujo título começa por `code` (e.g. "1.1.1")."""
    for sheet in list_sheets(xlsx_path):
        if sheet.strip().startswith(code):
            return sheet
    return None
