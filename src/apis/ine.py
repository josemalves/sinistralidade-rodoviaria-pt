"""Cliente para a API JSON do INE — população residente por distrito.

A ANSR reporta por **distrito** (18 distritos do continente + Açores e
Madeira), mas o INE, na divisão NUTS-2013, já não publica o nível de
distrito diretamente. A solução robusta: descarregar a população residente
ao nível do **município** (indicador 0008273, estimativas anuais) e agregar
para distrito usando o código Dicofre.

Os geocódigos de município do INE terminam no código Dicofre de 4 dígitos
(e.g. Lisboa = `1701106` → `1106`; Porto = `11A1312` → `1312`). Os dois
primeiros dígitos do Dicofre identificam o distrito. Açores (41–49) e
Madeira (31–32) são agregados nas respetivas Regiões Autónomas, alinhando
com a granularidade da ANSR.

Filtramos os totais (sexo = HM, idade = Total) para obter a população
residente total de cada município.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

from src import ensure_utf8_stdout

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "ine_cache"
OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "populacao_distrito.csv"

INDICATOR_ID = "0008273"  # População residente (estimativas anuais), NUTS-2013
BASE_URL = "https://www.ine.pt/ine/json_indicador/pindica.jsp"
USER_AGENT = "Mozilla/5.0 (ADA-EDA-Project; academic use)"

# Código de distrito (2 primeiros dígitos do Dicofre) → nome alinhado com a ANSR
DISTRITO_POR_CODIGO: dict[int, str] = {
    1: "Aveiro", 2: "Beja", 3: "Braga", 4: "Bragança", 5: "Castelo Branco",
    6: "Coimbra", 7: "Évora", 8: "Faro", 9: "Guarda", 10: "Leiria",
    11: "Lisboa", 12: "Portalegre", 13: "Porto", 14: "Santarém",
    15: "Setúbal", 16: "Viana do Castelo", 17: "Vila Real", 18: "Viseu",
    # Regiões Autónomas (Dicofre 31–32 = Madeira; 41–49 = Açores)
    31: "Madeira", 32: "Madeira",
    41: "Açores", 42: "Açores", 43: "Açores", 44: "Açores", 45: "Açores",
    46: "Açores", 47: "Açores", 48: "Açores", 49: "Açores",
}


def _fetch_year_raw(year: int) -> list | None:
    """Descarrega (com cache) o JSON do indicador para um ano."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"pop_{INDICATOR_ID}_{year}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    params = {"op": "2", "varcd": INDICATOR_ID, "Dim1": f"S7A{year}", "lang": "PT"}
    resp = requests.get(params=params, url=BASE_URL,
                        headers={"User-Agent": USER_AGENT}, timeout=90)
    resp.raise_for_status()
    payload = resp.json()
    # Resposta de erro vem como {"Sucesso": {"Falso": [...]}}
    if not payload or "Dados" not in payload[0]:
        return None
    cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def _municipio_dicofre(geocod: str) -> int | None:
    """Extrai o código de distrito (2 díg.) do Dicofre no fim do geocódigo.

    Município = geocódigo cujos últimos 4 caracteres são dígitos (Dicofre).
    """
    if len(geocod) < 4:
        return None
    tail = geocod[-4:]
    if not tail.isdigit():
        return None
    return int(tail[:2])


def fetch_population_year(year: int) -> pd.DataFrame:
    """População residente total por distrito num ano (agregada de municípios)."""
    payload = _fetch_year_raw(year)
    if payload is None:
        return pd.DataFrame(columns=["distrito", "ano", "populacao"])
    dados = payload[0]["Dados"][str(year)]
    acc: dict[str, int] = {}
    for rec in dados:
        # Totais: ambos os sexos (T) e todas as idades (T)
        if rec.get("dim_3") != "T" or rec.get("dim_4") != "T":
            continue
        cod = _municipio_dicofre(str(rec.get("geocod", "")))
        if cod is None or cod not in DISTRITO_POR_CODIGO:
            continue
        distrito = DISTRITO_POR_CODIGO[cod]
        try:
            valor = int(rec["valor"])
        except (KeyError, ValueError, TypeError):
            continue
        acc[distrito] = acc.get(distrito, 0) + valor
    return pd.DataFrame(
        [{"distrito": d, "ano": year, "populacao": p} for d, p in sorted(acc.items())]
    )


def build_population_panel(years: list[int]) -> pd.DataFrame:
    """Painel (distrito × ano) → população, para os anos pedidos."""
    frames = []
    for y in years:
        df = fetch_population_year(y)
        if df.empty:
            print(f"[ine] {y}: sem dados (indicador pode não cobrir o ano)")
            continue
        print(f"[ine] {y}: {len(df)} distritos, pop. total {df['populacao'].sum():,}")
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["distrito", "ano", "populacao"])
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    ensure_utf8_stdout()
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    panel = build_population_panel(years)
    if panel.empty:
        print("[ine] ERRO: nenhum dado obtido do INE.")
        return 1
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\n[ine] OK: {len(panel)} linhas → {OUTPUT_CSV}")
    print(f"[ine] anos cobertos: {sorted(int(a) for a in panel['ano'].unique())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
