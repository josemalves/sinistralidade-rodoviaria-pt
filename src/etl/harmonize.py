"""Harmonização de categorias entre anos.

Os XLSX da ANSR mudam os *labels* das categorias entre anos (e.g.
`2.ª feira` / `2ª feira` / `Segunda`; `15-19` com hífen / `15–19` com
travessão). Sem unificação, a mesma categoria aparece sob nomes diferentes
e os pivots cross-ano não alinham. Aplicamos `config/mappings.yaml` sobre
uma forma *normalizada* (minúsculas, sem acentos, travessões e pontos
unificados) para reduzir todas as variantes a uma taxonomia canónica.

Operações vetoriais: normalização vetorizada com `Series.str`, mapeamento
via `Series.map`.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAPPINGS = PROJECT_ROOT / "config" / "mappings.yaml"

_DASHES = re.compile(r"[‐‑‒–—−]")  # ‐‑‒–—−
_WS = re.compile(r"\s+")


def load_mappings(path: Path = DEFAULT_MAPPINGS) -> dict:
    """Carrega o YAML de mappings (dimensão → variante → canónico)."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def normalize_scalar(x: object) -> str:
    """Chave de normalização para uma string única.

    minúsculas · travessões→`-` · sem acentos/compatibilidade (NFKD) ·
    sem pontos · espaços colapsados.
    """
    text = str(x).strip().lower()
    text = _DASHES.sub("-", text)
    text = text.replace("_", "-")  # '15_19' e '15-19' colapsam
    text = "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )
    text = text.replace(".", "")
    return _WS.sub(" ", text).strip()


def normalize_text(s: pd.Series) -> pd.Series:
    """Versão vetorizada de `normalize_scalar` para uma Series."""
    return s.map(normalize_scalar)


def apply_mapping(
    s: pd.Series,
    dimension: str,
    mappings: dict | None = None,
    *,
    strict: bool = False,
) -> pd.Series:
    """Mapeia valores de uma coluna para a taxonomia canónica.

    Tanto os valores como as *chaves* do mapping são normalizados com
    `normalize_scalar`, pelo que o YAML pode conter qualquer variante
    legível (com ou sem acentos, pontos ou travessões).

    - `strict`: se True, levanta `ValueError` para valores não mapeados.
    """
    mappings = mappings if mappings is not None else load_mappings()
    raw_table = mappings.get(dimension, {}) or {}
    # Normaliza as chaves do YAML uma única vez
    table = {normalize_scalar(k): v for k, v in raw_table.items()}

    normalized = normalize_text(s)
    out = normalized.map(lambda v: table.get(v, v))

    if strict:
        missing = sorted(set(normalized) - set(table) - {"nan", ""})
        if missing:
            raise ValueError(f"Valores não mapeados em '{dimension}': {missing[:10]}…")
    return out
