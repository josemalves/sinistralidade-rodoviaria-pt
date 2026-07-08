"""Q1 — Evolução geográfica da mortalidade rodoviária por distrito.

Pergunta: como evoluiu a mortalidade *por 100 000 habitantes* em cada
distrito entre 2019 e 2024? Que distritos divergiram da tendência nacional?

Método: para cada distrito, ajustamos uma regressão linear simples
    taxa_100k(distrito, ano) = β₀ + β₁ · ano + ε
via mínimos quadrados ordinários implementados de raiz em NumPy
(ver `src/analysis/regression.py`). O declive β₁ é a variação anual em
mortes por 100 000 habitantes; β₁ < 0 indica melhoria.

Produz três figuras em `figs/`:
  - q1_taxa_spaghetti.png      — uma linha por distrito ao longo do tempo
  - q1_declives_ranking.png    — distritos ordenados por declive estimado
  - q1_regressao_destaques.png — distritos com melhor/pior declive
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.regression import fit_ols
from src.viz.style import CATEGORICAL_PALETTE, PALETTE, apply_style

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGS = PROJECT_ROOT / "figs"
FIGS.mkdir(exist_ok=True)


def load_panel() -> pd.DataFrame:
    """Devolve painel (distrito × ano) com VM, população e taxa por 100 000."""
    df = pd.read_csv(PROCESSED / "sinistralidade_long.csv")
    pop = pd.read_csv(PROCESSED / "populacao_distrito.csv")

    vm = (
        df[(df.dimensao == "distrito") & (df.indicador == "VM")]
        .rename(columns={"categoria": "distrito", "valor": "vm"})
        [["distrito", "ano", "vm"]]
        .groupby(["distrito", "ano"], as_index=False)["vm"].sum()
    )
    panel = vm.merge(pop, on=["distrito", "ano"], how="inner")
    # Operação vetorial: taxa por 100 000 hab.
    panel["taxa_100k"] = panel["vm"].to_numpy() / panel["populacao"].to_numpy() * 100_000
    return panel


def _year_range(panel: pd.DataFrame) -> str:
    """String '2019–2023' a partir dos anos efetivamente presentes."""
    anos = sorted(panel["ano"].unique())
    return f"{anos[0]}–{anos[-1]}"


def fit_district_trends(panel: pd.DataFrame) -> pd.DataFrame:
    """Ajusta uma regressão `taxa_100k ~ ano` por distrito.

    Devolve DataFrame com colunas:
      distrito, n, intercepto, declive, declive_se, r2, taxa_media
    """
    rows: list[dict] = []
    for distrito, sub in panel.groupby("distrito"):
        sub = sub.sort_values("ano")
        if len(sub) < 3:
            continue
        x = sub["ano"].to_numpy(dtype=float)
        y = sub["taxa_100k"].to_numpy(dtype=float)
        # Centrar `ano` em 2019 para que o intercepto seja interpretável
        # como taxa estimada em 2019; o declive não muda.
        x_centered = x - x.min()
        res = fit_ols(x_centered, y)
        rows.append({
            "distrito": distrito,
            "n": res.n,
            "intercepto_2019": float(res.beta[0]),
            "declive": float(res.beta[1]),
            "declive_se": float(res.se[1]),
            "r2": res.r_squared,
            "taxa_media": float(y.mean()),
        })
    out = pd.DataFrame(rows).sort_values("declive").reset_index(drop=True)
    # IC 95% via aproximação normal (β̂ ± 1.96·SE)
    out["declive_lo"] = out["declive"] - 1.96 * out["declive_se"]
    out["declive_hi"] = out["declive"] + 1.96 * out["declive_se"]
    return out


def plot_spaghetti(panel: pd.DataFrame, dest: Path) -> None:
    apply_style()
    yr = _year_range(panel)
    fig, ax = plt.subplots(figsize=(9, 5))
    distritos = sorted(panel["distrito"].unique())
    highlight = {"Lisboa", "Porto", "Madeira", "Bragança"}
    for i, d in enumerate(distritos):
        sub = panel[panel["distrito"] == d].sort_values("ano")
        if d in highlight:
            ax.plot(sub["ano"], sub["taxa_100k"], marker="o", linewidth=2.0,
                    label=d, color=CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)])
        else:
            ax.plot(sub["ano"], sub["taxa_100k"], color="#cccccc",
                    linewidth=0.8, alpha=0.7)

    # Média nacional ponderada (operação vetorial)
    nat = (
        panel.groupby("ano")
        .apply(lambda g: g["vm"].sum() / g["populacao"].sum() * 100_000,
               include_groups=False)
        .rename("taxa_pt")
    )
    ax.plot(nat.index, nat.values, color=PALETTE["accent"], linewidth=2.5,
            linestyle="--", label="Portugal (média ponderada)")

    ax.set_title(f"Mortalidade rodoviária por distrito ({yr})")
    ax.set_xlabel("Ano")
    ax.set_ylabel("Vítimas mortais por 100 000 habitantes")
    ax.legend(loc="upper right", fontsize=8, ncol=1)
    ax.set_xticks(sorted(panel["ano"].unique()))
    fig.savefig(dest)
    plt.close(fig)
    return fig


def plot_declives_ranking(trends: pd.DataFrame, dest: Path, yr: str = "") -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 7))
    order = trends.sort_values("declive")
    colors = np.where(order["declive"].values < 0,
                      PALETTE["good"], PALETTE["accent"])
    y_pos = np.arange(len(order))
    ax.barh(y_pos, order["declive"].values, color=colors,
            edgecolor="white", linewidth=0.5)
    # Barras de erro horizontais (IC 95%)
    err = 1.96 * order["declive_se"].values
    ax.errorbar(order["declive"].values, y_pos, xerr=err,
                fmt="none", ecolor="#444444", capsize=2.5, linewidth=0.8)
    ax.axvline(0, color="#222", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order["distrito"].values)
    ax.set_xlabel("Declive anual (Δ taxa por 100 000 hab. / ano)")
    ax.set_title(f"Tendência da mortalidade rodoviária por distrito ({yr})\n"
                 "Verde = redução · Vermelho = subida · barras = IC 95 %")
    fig.savefig(dest)
    plt.close(fig)
    return fig


def plot_regressao_destaques(panel: pd.DataFrame, trends: pd.DataFrame, dest: Path) -> None:
    apply_style()
    melhor = trends.iloc[0]["distrito"]
    pior = trends.iloc[-1]["distrito"]
    destaques = [melhor, pior, "Lisboa", "Porto"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, distrito in zip(axes.ravel(), destaques):
        sub = panel[panel["distrito"] == distrito].sort_values("ano")
        x = sub["ano"].to_numpy(dtype=float)
        y = sub["taxa_100k"].to_numpy(dtype=float)
        x_c = x - x.min()
        res = fit_ols(x_c, y)
        x_line = np.linspace(x.min(), x.max(), 50)
        y_line = res.beta[0] + res.beta[1] * (x_line - x.min())

        ax.scatter(x, y, s=45, color=PALETTE["primary"], zorder=3)
        ax.plot(x_line, y_line, color=PALETTE["accent"], linewidth=2.0)
        ax.set_title(f"{distrito}: β̂₁ = {res.beta[1]:+.3f} · R² = {res.r_squared:.2f}",
                     fontsize=11)
        ax.set_ylabel("Taxa /100 k")
        ax.set_xticks(sorted(panel["ano"].unique()))
    for ax in axes[-1]:
        ax.set_xlabel("Ano")
    fig.suptitle("Regressão linear da mortalidade — distritos em destaque",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)
    return fig


def run(verbose: bool = True) -> pd.DataFrame:
    panel = load_panel()
    trends = fit_district_trends(panel)
    if verbose:
        print("=" * 60)
        print("Q1 — Tendência da mortalidade rodoviária por distrito")
        print("=" * 60)
        print(trends.to_string(index=False, formatters={
            "intercepto_2019": "{:.2f}".format,
            "declive": "{:+.3f}".format,
            "declive_se": "{:.3f}".format,
            "r2": "{:.3f}".format,
            "taxa_media": "{:.2f}".format,
            "declive_lo": "{:+.3f}".format,
            "declive_hi": "{:+.3f}".format,
        }))
        print()
        print(f"Melhor: {trends.iloc[0]['distrito']} ({trends.iloc[0]['declive']:+.3f}/ano)")
        print(f"Pior:   {trends.iloc[-1]['distrito']} ({trends.iloc[-1]['declive']:+.3f}/ano)")

    yr = _year_range(panel)
    plot_spaghetti(panel, FIGS / "q1_taxa_spaghetti.png")
    plot_declives_ranking(trends, FIGS / "q1_declives_ranking.png", yr)
    plot_regressao_destaques(panel, trends, FIGS / "q1_regressao_destaques.png")
    trends.to_csv(PROCESSED / "q1_declives_distrito.csv", index=False)
    if verbose:
        print(f"\nFiguras gravadas em {FIGS.relative_to(PROJECT_ROOT)}/")
        print(f"Resumo em {PROCESSED.relative_to(PROJECT_ROOT)}/q1_declives_distrito.csv")
    return trends


if __name__ == "__main__":
    run()
