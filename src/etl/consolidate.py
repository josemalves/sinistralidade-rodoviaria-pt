"""Consolida os Anexos ANSR num único CSV long em `data/processed/`.

Robustez face à heterogeneidade dos anexos
==========================================

Dois problemas reais dos XLSX da ANSR (verificados nos anexos 2020–2024)
obrigam a um parser defensivo:

1. *Renumeração de quadros.* Os quadros da secção 3 (Vítimas) mudam de
   número entre anos — `sexo` é o quadro 3.4 nos anexos 2020–2022 mas 3.3
   nos de 2023–2024; `grupo etário` é 3.5 vs 3.4. Por isso NÃO casamos
   quadros por número fixo: identificamo-los pelo **título** da folha.

2. *Posição variável do cabeçalho.* O anexo 2020 tem uma linha em branco
   extra, deslocando o cabeçalho da linha 2 para a 3. Por isso NÃO lemos
   linhas fixas: **detetamos dinamicamente** a linha que contém os
   indicadores (AcV/VM/FG/FL) e tratamos a seguinte como a linha de anos.

Esquema de saída (long): (anexo, ano, secao, dimensao, categoria,
indicador, valor).

Operações vetoriais: `Series.ffill`, máscaras booleanas, `pd.to_numeric`.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

from src import ensure_utf8_stdout
from src.etl.harmonize import apply_mapping, load_mappings
from src.etl.load import iter_anexos

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_CSV = PROCESSED_DIR / "sinistralidade_long.csv"

INDICATORS = {"acv": "AcV", "vm": "VM", "fg": "FG", "fl": "FL"}
TOTAIS = {"total", "total geral", "portugal", "total continente", "continente"}


def _norm(s: object) -> str:
    """Normaliza texto: minúsculas, sem acentos, espaços colapsados."""
    text = str(s).strip().lower()
    text = "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )
    return re.sub(r"\s+", " ", text)


# Secção 1 (Sinistralidade): a numeração das folhas é ESTÁVEL entre anexos
# (verificado 2020–2024), por isso casamos por nome da folha — robusto mesmo
# quando o título não está na 1.ª linha.
SECTION1_BY_CODE: dict[str, str] = {
    "1.1":  "mes",
    "1.2":  "dia_da_semana",
    "1.3":  "periodo_horario",
    "1.4":  "condicoes_atmosfericas",
    "1.5":  "luminosidade",
    "1.6":  "natureza_acidente",
    "1.8":  "localizacao",
    "1.9":  "tipo_de_via",
    "1.10": "distrito",
}

# Secção 3 (Vítimas): a numeração MUDA entre anexos (sexo é 3.4 em 2020–2022 e
# 3.3 em 2023–2024). Casamos por título, mas só entre folhas cujo nome começa
# por "3." — evitando contaminação com quadros homónimos de outras secções
# (e.g. 4.6 "Peões por fatores atmosféricos").
SECTION3_RULES: list[tuple[str, object]] = [
    ("categoria_utente",  lambda t: "categoria de utente" in t),
    ("categoria_veiculo", lambda t: "categoria de veiculo" in t),
    ("sexo",              lambda t: "por sexo" in t and "milhao" not in t and "grupo" not in t),
    ("grupo_etario",      lambda t: "grupo etario" in t and "milhao" not in t),
]


def _find_header_row(raw: pd.DataFrame, max_scan: int = 10) -> int | None:
    """Devolve o índice da linha que contém ≥ 2 indicadores (AcV/VM/FG/FL)."""
    for r in range(min(max_scan, len(raw))):
        cells = [_norm(x) for x in raw.iloc[r, 1:].tolist()]
        if sum(c in INDICATORS for c in cells) >= 2:
            return r
    return None


def parse_quadro(
    raw: pd.DataFrame, *, anexo_year: int, secao: str, dimensao: str
) -> pd.DataFrame:
    """Lê um quadro (já carregado sem cabeçalho) e devolve formato long.

    Deteta dinamicamente a linha de indicadores e a de anos; extrai todas
    as combinações (indicador × ano) válidas.
    """
    ind_row = _find_header_row(raw)
    if ind_row is None or ind_row + 1 >= len(raw):
        return pd.DataFrame()
    year_row = ind_row + 1

    # Indicadores propagados (ffill) ao longo das colunas
    indicators = raw.iloc[ind_row, 1:].ffill().tolist()
    years = raw.iloc[year_row, 1:].tolist()

    valid_cols: list[tuple[int, str, int]] = []  # (col_idx_no_df, indicador, ano)
    for offset, (ind_raw, yr_raw) in enumerate(zip(indicators, years)):
        ind = INDICATORS.get(_norm(ind_raw))
        if ind is None:
            continue
        try:
            year = int(float(yr_raw))
        except (TypeError, ValueError):
            continue
        if 2000 <= year <= 2030:
            valid_cols.append((offset + 1, ind, year))

    if not valid_cols:
        return pd.DataFrame()

    data = raw.iloc[year_row + 1:].copy()
    data = data[data[0].notna()]
    cat_norm = data[0].astype(str).str.strip()
    data = data[~cat_norm.str.lower().isin(TOTAIS)]

    records: list[dict] = []
    cats = data[0].astype(str).str.strip()
    for col_idx, indicador, ano in valid_cols:
        vals = pd.to_numeric(data[col_idx], errors="coerce")
        mask = vals.notna()
        for cat, val in zip(cats[mask], vals[mask]):
            records.append({
                "anexo": anexo_year,
                "ano": ano,
                "secao": secao,
                "dimensao": dimensao,
                "categoria": cat,
                "indicador": indicador,
                "valor": float(val),
            })
    return pd.DataFrame(records)


def _read_title(xf: pd.ExcelFile, sheet: str) -> str:
    """Devolve o título do quadro, procurando "Quadro X.Y …" nas 1.ªs linhas.

    Alguns anexos não colocam o título na linha 0 (e.g. anexo 2021 tem "*"),
    por isso varremos as primeiras linhas à procura da célula que começa por
    "quadro".
    """
    try:
        head = pd.read_excel(xf, sheet_name=sheet, header=None, nrows=5)
    except Exception:
        return ""
    for r in range(len(head)):
        cell = head.iloc[r, 0]
        if isinstance(cell, str) and _norm(cell).startswith("quadro"):
            return cell
    return ""


def discover_quadros(xlsx_path: Path) -> list[tuple[str, str, str]]:
    """Para um anexo, devolve [(sheet, dimensao, secao)].

    Abordagem híbrida: secção 1 por nome de folha (numeração estável),
    secção 3 por título restrito a folhas `3.x` (numeração instável).
    Cada dimensão é atribuída a no máximo uma folha.
    """
    xf = pd.ExcelFile(xlsx_path, engine="openpyxl")
    encontrados: dict[str, tuple[str, str, str]] = {}
    for sheet in xf.sheet_names:
        name = str(sheet).strip()
        # --- Secção 1: por código de folha ---
        if name in SECTION1_BY_CODE:
            dim = SECTION1_BY_CODE[name]
            encontrados.setdefault(dim, (sheet, dim, "Sinistralidade"))
            continue
        # --- Secção 3: por título, só entre folhas 3.x ---
        if name.startswith("3."):
            t = _norm(_read_title(xf, sheet))
            for dim, pred in SECTION3_RULES:
                if dim not in encontrados and pred(t):
                    encontrados[dim] = (sheet, dim, "Vitimas")
                    break
    return list(encontrados.values())


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Cada (ano, dimensão) é servido por UM só anexo, escolhido assim:

    1. *Preferência pelo anexo do próprio ano* — para `ano = 2021` usamos o
       anexo 2021, onde 2021 é o ano de referência (coluna final, mais
       autoritativa). Isto evita um erro real da ANSR: o quadro
       meteorológico do anexo 2022 traz as colunas de ano trocadas.
    2. *Fallback para o anexo mais recente que cobre o ano* — usado para
       2019 (ano-base sem anexo próprio na cobertura 2020–2024).

    Servir cada (ano, dimensão) por um único anexo elimina o
    double-counting que resultaria de misturar variantes de rótulos.
    """
    key = ["ano", "dimensao"]
    has_own = df.assign(own=df["anexo"] == df["ano"]).groupby(key)["own"].transform("any")
    max_anexo = df.groupby(key)["anexo"].transform("max")
    target = df["ano"].where(has_own, max_anexo)
    df = df[df["anexo"] == target]
    keys = ["ano", "dimensao", "categoria", "indicador"]
    return df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ensure_utf8_stdout()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    mappings = load_mappings()
    frames: list[pd.DataFrame] = []

    for year, xlsx in iter_anexos(RAW_DIR):
        quadros = discover_quadros(xlsx)
        for sheet, dimensao, secao in quadros:
            raw = pd.read_excel(xlsx, sheet_name=sheet, header=None, engine="openpyxl")
            df = parse_quadro(raw, anexo_year=year, secao=secao, dimensao=dimensao)
            if df.empty:
                print(f"[consolidate] anexo {year} '{sheet}' ({dimensao}): VAZIO", file=sys.stderr)
                continue
            df["categoria"] = apply_mapping(df["categoria"], dimensao, mappings)
            frames.append(df)
            print(f"[consolidate] anexo {year} '{sheet}' → {dimensao}: {len(df)} linhas")

    if not frames:
        print("[consolidate] ERRO: nenhum quadro lido.", file=sys.stderr)
        return 1

    long_df = deduplicate(pd.concat(frames, ignore_index=True))
    long_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print(f"\n[consolidate] OK: {len(long_df):,} linhas → {OUTPUT_CSV}")
    print(f"[consolidate] anos: {sorted(int(a) for a in long_df['ano'].unique())}")
    print(f"[consolidate] dimensões: {sorted(long_df['dimensao'].unique())}")
    # Mini-relatório de cobertura para deteção precoce de gaps
    cobertura = long_df[long_df.indicador == "VM"].pivot_table(
        index="dimensao", columns="ano", values="categoria", aggfunc="nunique", fill_value=0
    )
    print("\n[consolidate] cobertura (nº categorias com VM por ano):")
    print(cobertura.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
