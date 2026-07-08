"""Q3 — Concentração espacial da sinistralidade grave.

Pergunta: a distribuição geográfica das vítimas mortais segue a distribuição
populacional, ou existem distritos com sobre-risco persistente ao longo do
período 2019–2024?

Método: comparamos a quota de mortes do distrito com a sua quota da
população (índice de concentração); aplicamos a curva de Lorenz e o
coeficiente de Gini para quantificar a desigualdade. Identificamos
distritos persistentemente acima/abaixo do esperado (sobre-risco em todos
os 6 anos).

Operações vetoriais: cálculo do Gini via `np.cumsum` e produto interno;
máscara booleana para detetar sobre-risco persistente.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz.style import PALETTE, apply_style

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGS = PROJECT_ROOT / "figs"
FIGS.mkdir(exist_ok=True)


def build_panel() -> pd.DataFrame:
    """Painel (distrito × ano) com VM e população."""
    df = pd.read_csv(PROCESSED / "sinistralidade_long.csv")
    pop = pd.read_csv(PROCESSED / "populacao_distrito.csv")
    vm = (
        df[(df.dimensao == "distrito") & (df.indicador == "VM")]
        .rename(columns={"categoria": "distrito", "valor": "vm"})
        .groupby(["distrito", "ano"], as_index=False)["vm"].sum()
    )
    return vm.merge(pop, on=["distrito", "ano"], how="inner")


def lorenz(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pontos (x, y) da curva de Lorenz a partir de um vetor de valores."""
    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    cum = np.cumsum(sorted_vals) / sorted_vals.sum()
    x = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    y = np.concatenate([[0.0], cum])
    return x, y


def gini(values: np.ndarray) -> float:
    """Coeficiente de Gini (definição via integral da curva de Lorenz).

    G = (n + 1 − 2 · Σᵢ((n + 1 − i) yᵢ) / Σ yᵢ) / n,  com y ordenado crescente.
    Equivalente a 1 − 2 · ∫ Lorenz(p) dp via trapézios.
    """
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    if n == 0 or v.sum() == 0:
        return float("nan")
    ranks = np.arange(1, n + 1)
    return float((2 * np.sum(ranks * v) - (n + 1) * v.sum()) / (n * v.sum()))


def sobre_risco(panel: pd.DataFrame) -> pd.DataFrame:
    """Razão (quota_mortes / quota_populacao) por distrito × ano."""
    panel = panel.copy()
    # Operações vetoriais por grupo (ano)
    grouped = panel.groupby("ano")
    panel["quota_vm"] = panel["vm"] / grouped["vm"].transform("sum")
    panel["quota_pop"] = panel["populacao"] / grouped["populacao"].transform("sum")
    panel["ratio_sobre_risco"] = panel["quota_vm"] / panel["quota_pop"]
    return panel


def plot_lorenz(panel: pd.DataFrame, dest: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    # Primeiro vs último ano disponível
    anos = sorted(panel["ano"].unique())
    for ano, color in [(anos[0], PALETTE["neutral"]), (anos[-1], PALETTE["primary"])]:
        sub = panel[panel.ano == ano]
        x, y = lorenz(sub["vm"].to_numpy())
        g = gini(sub["vm"].to_numpy())
        ax.plot(x, y, color=color, linewidth=2.0, label=f"{ano} · G = {g:.3f}")
    # Diagonal de igualdade perfeita
    ax.plot([0, 1], [0, 1], color="#888", linestyle="--", linewidth=0.8,
            label="Igualdade perfeita")
    ax.set_xlabel("Quota cumulativa de distritos (ordenados)")
    ax.set_ylabel("Quota cumulativa de vítimas mortais")
    ax.set_title("Curva de Lorenz — vítimas mortais por distrito")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)
    return fig


def plot_sobre_risco(panel: pd.DataFrame, dest: Path) -> None:
    apply_style()
    sr = sobre_risco(panel)
    media = (
        sr.groupby("distrito")["ratio_sobre_risco"].mean()
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = np.where(media.values > 1, PALETTE["accent"], PALETTE["good"])
    y = np.arange(len(media))
    ax.barh(y, media.values, color=colors, edgecolor="white", linewidth=0.5)
    ax.axvline(1, color="#222", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(media.index)
    anos = sorted(sr["ano"].unique())
    yr = f"{anos[0]}–{anos[-1]}"
    ax.set_xlabel("Razão média (quota de mortes / quota populacional)")
    ax.set_title(f"Sobre-risco distrital persistente — média {yr}\n"
                 "Razão > 1 → distrito tem mais mortes do que a sua quota populacional sugere")
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)
    return fig


def run(verbose: bool = True) -> pd.DataFrame:
    apply_style()
    panel = build_panel()
    sr = sobre_risco(panel)
    media = sr.groupby("distrito")["ratio_sobre_risco"].mean()
    persistente = (
        sr.assign(acima=lambda d: d["ratio_sobre_risco"] > 1)
        .groupby("distrito")["acima"].sum()
        .rename("anos_acima_de_1")
    )
    resumo = pd.concat([media, persistente], axis=1).sort_values(
        "ratio_sobre_risco", ascending=False
    )

    # Gini por ano (lista)
    ginis = (
        panel.groupby("ano")["vm"].apply(lambda v: gini(v.to_numpy()))
        .rename("gini_vm")
    )

    if verbose:
        print("=" * 60)
        print("Q3 — Concentração espacial e sobre-risco distrital")
        print("=" * 60)
        print("\nGini das vítimas mortais por ano:")
        print(ginis.round(3).to_string())
        print("\nDistritos com sobre-risco persistente (mais anos acima de 1):")
        print(resumo.head(10).round(3).to_string())
        print("\nDistritos com sub-risco persistente (mais anos abaixo de 1):")
        print(resumo.tail(8).round(3).to_string())

    plot_lorenz(panel, FIGS / "q3_lorenz.png")
    plot_sobre_risco(panel, FIGS / "q3_sobre_risco.png")
    resumo.to_csv(PROCESSED / "q3_sobre_risco_distrito.csv")
    if verbose:
        print(f"\nFiguras gravadas em {FIGS.relative_to(PROJECT_ROOT)}/")
    return resumo


if __name__ == "__main__":
    run()
