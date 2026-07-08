"""Q5 — Perfil sociodemográfico das vítimas mortais.

Pergunta: como mudou o perfil sociodemográfico das vítimas mortais entre
2019 e 2024 — distribuição por sexo, grupo etário e categoria de utente
(peão / condutor / passageiro)? Que grupos ganharam ou perderam
representação relativa?

Operações vetoriais: agregação `pd.DataFrame.pivot_table`, normalização
por linha (broadcasting), diferenças anuais via `np.diff` sobre arrays
NumPy.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz.style import CATEGORICAL_PALETTE, PALETTE, apply_style

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGS = PROJECT_ROOT / "figs"
FIGS.mkdir(exist_ok=True)


import re

_AGE_PATTERN = re.compile(r"\d|\+")

# Faixas etárias estáveis entre anexos (os de 2024 separam 75–79 e 80+; os
# anteriores têm só 75+). Colapsamos para faixas de 10 anos, somando.
_AGE_COARSE = {
    "0–14": "0–14",
    "15–19": "15–24", "20–24": "15–24",
    "25–29": "25–34", "30–34": "25–34",
    "35–39": "35–44", "40–44": "35–44",
    "45–49": "45–54", "50–54": "45–54",
    "55–59": "55–64", "60–64": "55–64",
    "65–69": "65–74", "70–74": "65–74",
    "75–79": "75+", "80+": "75+", "75+": "75+",
}
_AGE_ORDER = ["0–14", "15–24", "25–34", "35–44", "45–54", "55–64", "65–74", "75+"]


def composicao(dimensao: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devolve (contagens_VM, percentagens) por ano × categoria."""
    df = pd.read_csv(PROCESSED / "sinistralidade_long.csv")
    sub = df[(df.dimensao == dimensao) & (df.indicador == "VM")].copy()
    # Filtros vetoriais por dimensão para limpar artefactos
    if dimensao == "grupo_etario":
        # Mantém só faixas etárias reais e colapsa em faixas estáveis
        sub = sub[sub["categoria"].isin(_AGE_COARSE)]
        sub["categoria"] = sub["categoria"].map(_AGE_COARSE)
    elif dimensao == "sexo":
        sub = sub[sub["categoria"].isin(["F", "M"])]
    contagens = (
        sub.pivot_table(
            index="ano", columns="categoria", values="valor", aggfunc="sum",
        )
        .fillna(0)
    )
    if dimensao == "grupo_etario":
        cols = [c for c in _AGE_ORDER if c in contagens.columns]
        contagens = contagens[cols]
    # Normalização por linha (broadcasting NumPy)
    totals = contagens.values.sum(axis=1, keepdims=True)
    perc = pd.DataFrame(
        contagens.values / np.where(totals > 0, totals, 1) * 100,
        index=contagens.index, columns=contagens.columns,
    )
    return contagens, perc


def plot_stack(perc: pd.DataFrame, titulo: str, dest: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = np.zeros(len(perc))
    anos = perc.index.values
    for i, col in enumerate(perc.columns):
        ax.bar(anos, perc[col].values, bottom=bottom,
               color=CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)],
               edgecolor="white", linewidth=0.4, label=col)
        bottom += perc[col].values
    ax.set_ylim(0, 100)
    ax.set_xticks(anos)
    ax.set_xlabel("Ano")
    ax.set_ylabel("% das vítimas mortais")
    ax.set_title(titulo)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=min(len(perc.columns), 4), fontsize=8)
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)
    return fig


def plot_piramide_idade(perc_idade: pd.DataFrame, dest: Path) -> None:
    """Pirâmide horizontal: composição etária em 2019 vs 2024."""
    apply_style()
    if 2019 not in perc_idade.index or 2024 not in perc_idade.index:
        return
    cats = list(perc_idade.columns)
    y_pos = np.arange(len(cats))
    val_2019 = perc_idade.loc[2019, cats].values
    val_2024 = perc_idade.loc[2024, cats].values

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(y_pos - 0.18, val_2019, height=0.36, color=PALETTE["neutral"],
            label="2019", edgecolor="white", linewidth=0.5)
    ax.barh(y_pos + 0.18, val_2024, height=0.36, color=PALETTE["accent"],
            label="2024", edgecolor="white", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats)
    ax.set_xlabel("% das vítimas mortais")
    ax.set_title("Composição etária das vítimas mortais — 2019 vs 2024")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)
    return fig


def delta_relativo(perc: pd.DataFrame) -> pd.DataFrame:
    """Δ pontos percentuais 2024−2019 por categoria."""
    if 2019 not in perc.index or 2024 not in perc.index:
        return pd.DataFrame()
    delta = (perc.loc[2024] - perc.loc[2019]).sort_values()
    return delta.to_frame("delta_pp")


def run(verbose: bool = True) -> dict[str, pd.DataFrame]:
    apply_style()
    out: dict[str, pd.DataFrame] = {}
    for dim, label in [
        ("sexo", "Sexo das vítimas mortais"),
        ("grupo_etario", "Grupo etário das vítimas mortais"),
        ("categoria_utente", "Categoria de utente das vítimas mortais"),
    ]:
        contagens, perc = composicao(dim)
        out[dim] = perc
        plot_stack(perc, f"{label} (% por ano)", FIGS / f"q5_stack_{dim}.png")
        delta = delta_relativo(perc)
        if verbose:
            print(f"\n=== {label} ===")
            print("Percentagens:")
            print(perc.round(1).to_string())
            if not delta.empty:
                print("\nΔ pontos percentuais 2024−2019:")
                print(delta.round(2).to_string())
    # Pirâmide etária dedicada
    _, perc_idade = composicao("grupo_etario")
    plot_piramide_idade(perc_idade, FIGS / "q5_piramide_idade.png")
    if verbose:
        print(f"\nFiguras gravadas em {FIGS.relative_to(PROJECT_ROOT)}/")
    return out


if __name__ == "__main__":
    run()
