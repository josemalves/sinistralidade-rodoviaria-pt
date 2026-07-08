"""Mapas coropléticos distritais — tendência (Q1) e sobre-risco (Q3).

Limites administrativos: CAOP — Carta Administrativa Oficial de Portugal
(DGT), via GeoJSON derivado publicado em `github.com/nmota/caop_GeoJSON`
(Portugal continental, EPSG:3763). O ficheiro é descarregado uma única vez
para `data/raw/geo_cache/` e reutilizado nas execuções seguintes.

A junção com os resultados analíticos usa o código de distrito (`DI`,
2 dígitos Dicofre) — o mesmo referencial usado na agregação INE — em vez
do nome, evitando fragilidade a acentos/maiúsculas.

As Regiões Autónomas (Açores, Madeira) não constam dos limites
continentais; os seus valores estão nas figuras de ranking (Q1/Q3) e a
omissão é assinalada na legenda de cada mapa.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from src.apis.ine import DISTRITO_POR_CODIGO
from src.viz.style import apply_style

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGS = PROJECT_ROOT / "figs"
FIGS.mkdir(exist_ok=True)

GEOJSON_URL = (
    "https://raw.githubusercontent.com/nmota/caop_GeoJSON/master/"
    "ContinenteDistritos.geojson"
)
GEO_CACHE = PROJECT_ROOT / "data" / "raw" / "geo_cache" / "distritos_continente.geojson"

# Tolerância de simplificação da geometria (m, EPSG:3763): só para visualização
SIMPLIFY_M = 150


def ensure_geojson(dest: Path = GEO_CACHE) -> Path:
    """Garante o GeoJSON dos distritos em cache local (download se faltar)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    import requests  # import local: só é preciso no primeiro run

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[mapas] a descarregar limites distritais: {GEOJSON_URL}")
    resp = requests.get(GEOJSON_URL, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def load_distritos():
    """GeoDataFrame dos 18 distritos continentais, com nomes alinhados à ANSR."""
    import geopandas as gpd  # import pesado: adiado para quem só usa Q1–Q5

    gdf = gpd.read_file(ensure_geojson())
    # Junção por código DI (= 2 primeiros dígitos do Dicofre), não por nome
    gdf["distrito"] = gdf["DI"].astype(int).map(DISTRITO_POR_CODIGO)
    gdf["geometry"] = gdf.geometry.simplify(SIMPLIFY_M)
    return gdf[["distrito", "geometry"]]


def _choropleth(
    gdf,
    values: pd.Series,
    *,
    center: float,
    cbar_label: str,
    title: str,
    note: str,
    dest: Path,
) -> None:
    """Mapa coroplético divergente centrado em `center` (0 = declive; 1 = razão)."""
    apply_style()
    plot_df = gdf.merge(values.rename("valor"), left_on="distrito", right_index=True)

    vmin, vmax = plot_df["valor"].min(), plot_df["valor"].max()
    norm = TwoSlopeNorm(vcenter=center, vmin=min(vmin, center - 1e-9),
                        vmax=max(vmax, center + 1e-9))
    fig, ax = plt.subplots(figsize=(6.0, 7.5))
    plot_df.plot(
        column="valor", cmap="RdYlGn_r", norm=norm, ax=ax,
        edgecolor="white", linewidth=0.6,
        legend=True, legend_kwds={"label": cbar_label, "shrink": 0.55},
    )
    # Rótulos curtos no ponto representativo de cada distrito
    for _, row in plot_df.iterrows():
        pt = row.geometry.representative_point()
        ax.annotate(
            row["distrito"], (pt.x, pt.y),
            ha="center", va="center", fontsize=6.5, color="#222222",
        )
    ax.set_axis_off()
    ax.set_title(title)
    fig.text(0.5, 0.04, note, ha="center", fontsize=8, style="italic",
             color="#555555")
    fig.savefig(dest)
    plt.close(fig)
    return fig


def map_q1_declives(gdf) -> None:
    """Mapa do declive OLS da taxa de mortalidade (Q1)."""
    q1 = pd.read_csv(PROCESSED / "q1_declives_distrito.csv").set_index("distrito")
    _choropleth(
        gdf,
        q1["declive"],
        center=0.0,
        cbar_label="Declive anual (Δ taxa por 100 000 hab. / ano)",
        title="Tendência da mortalidade rodoviária por distrito (2019–2023)\n"
              "verde = redução · vermelho = agravamento",
        note="RA dos Açores (−0,41/ano) e da Madeira (−2,30/ano) não representadas "
             "no mapa continental.",
        dest=FIGS / "q1_mapa_declives.png",
    )


def map_q3_sobre_risco(gdf) -> None:
    """Mapa da razão quota de mortes / quota populacional (Q3)."""
    q3 = pd.read_csv(PROCESSED / "q3_sobre_risco_distrito.csv").set_index("distrito")
    _choropleth(
        gdf,
        q3["ratio_sobre_risco"],
        center=1.0,
        cbar_label="Razão média (quota de mortes / quota populacional)",
        title="Sobre-risco distrital — média 2019–2023\n"
              "razão > 1 → mais mortes do que a quota populacional sugere",
        note="RA dos Açores (1,26×) e da Madeira (1,14×) não representadas "
             "no mapa continental.",
        dest=FIGS / "q3_mapa_sobre_risco.png",
    )


def run(verbose: bool = True) -> None:
    gdf = load_distritos()
    map_q1_declives(gdf)
    map_q3_sobre_risco(gdf)
    if verbose:
        print(f"Mapas gravados em {FIGS.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    run()
