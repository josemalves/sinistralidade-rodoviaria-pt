"""Q2 — Letalidade por fator de risco (hora, dia, via, meteo).

Pergunta: qual é a *letalidade* — definida como vítimas mortais / total de
vítimas (VM + FG + FL) — associada a cada fator isoladamente? As diferenças
observadas entre categorias são estatisticamente significativas?

Método: para cada fator, agregamos contagens de VM, FG, FL ao longo de
2019–2024, calculamos a letalidade pontual e o intervalo de confiança
bootstrap a partir das observações ano-a-ano. Para testar associação
categoria × {morte / sobrevivência} usamos o teste χ² de independência
(`scipy.stats.chi2_contingency`).

Operações vetoriais: agregação via `pd.DataFrame.pivot_table`, máscaras
booleanas para *slicing* por dimensão, *bootstrap* totalmente vetorizado em
`src/analysis/bootstrap.py`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from src.analysis.bootstrap import bootstrap_ratio_ci
from src.viz.style import CATEGORICAL_PALETTE, PALETTE, apply_style

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGS = PROJECT_ROOT / "figs"
FIGS.mkdir(exist_ok=True)

FATORES = [
    ("periodo_horario", "Período horário"),
    ("dia_da_semana",   "Dia da semana"),
    ("tipo_de_via",     "Tipo de via"),
    ("condicoes_atmosfericas", "Condições atmosféricas"),
]


def build_panel(dimensao: str) -> pd.DataFrame:
    """Devolve painel (categoria × ano × indicador) só para a dimensão pedida."""
    df = pd.read_csv(PROCESSED / "sinistralidade_long.csv")
    sub = df[df.dimensao == dimensao].copy()
    if sub.empty:
        return sub
    wide = sub.pivot_table(
        index=["categoria", "ano"], columns="indicador", values="valor",
        aggfunc="sum",
    ).reset_index()
    for col in ("VM", "FG", "FL"):
        if col not in wide:
            wide[col] = 0.0
    wide["total_vitimas"] = wide["VM"] + wide["FG"] + wide["FL"]
    wide["letalidade"] = np.where(
        wide["total_vitimas"] > 0,
        wide["VM"] / wide["total_vitimas"],
        np.nan,
    )
    return wide


def letalidade_por_categoria(wide: pd.DataFrame) -> pd.DataFrame:
    """Para cada categoria, letalidade global 2019–2024 com IC bootstrap."""
    rows: list[dict] = []
    for cat, sub in wide.groupby("categoria"):
        sub = sub.dropna(subset=["letalidade"])
        if sub["total_vitimas"].sum() == 0:
            continue
        # Bootstrap preserva a correlação ano-a-ano entre VM e total
        pt, lo, hi = bootstrap_ratio_ci(
            sub["VM"].to_numpy(),
            sub["total_vitimas"].to_numpy(),
            n_boot=5000,
        )
        rows.append({
            "categoria": cat,
            "vm_total": int(sub["VM"].sum()),
            "vitimas_total": int(sub["total_vitimas"].sum()),
            "letalidade": pt,
            "letalidade_lo": lo,
            "letalidade_hi": hi,
        })
    return (
        pd.DataFrame(rows)
        .sort_values("letalidade", ascending=False)
        .reset_index(drop=True)
    )


def teste_chi2(wide: pd.DataFrame) -> dict:
    """Teste χ² categoria × {morte, sobrevivência}.

    Construímos a tabela de contingência somando VM e (FG+FL) por categoria
    ao longo do período. Devolve estatística χ², g.l. e p-value.
    """
    contig = (
        wide.groupby("categoria")[["VM", "FG", "FL"]]
        .sum()
        .assign(sobreviventes=lambda d: d["FG"] + d["FL"])
        .rename(columns={"VM": "mortes"})
        [["mortes", "sobreviventes"]]
    )
    contig = contig[(contig.sum(axis=1) > 0)]
    chi2, p, dof, _ = chi2_contingency(contig.values)
    return {
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p),
        "n_categorias": int(len(contig)),
    }


def plot_letalidade(
    titulo: str, leta: pd.DataFrame, chi2_res: dict, dest: Path
) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.35 * len(leta) + 1.5)))
    order = leta.sort_values("letalidade", ascending=True)
    y_pos = np.arange(len(order))
    colors = [PALETTE["accent"] if v == order["letalidade"].max() else PALETTE["primary"]
              for v in order["letalidade"]]
    ax.barh(y_pos, order["letalidade"].values * 100, color=colors,
            edgecolor="white", linewidth=0.5)
    # IC 95% bootstrap
    err_lo = (order["letalidade"].values - order["letalidade_lo"].values) * 100
    err_hi = (order["letalidade_hi"].values - order["letalidade"].values) * 100
    ax.errorbar(order["letalidade"].values * 100, y_pos,
                xerr=np.vstack([err_lo, err_hi]),
                fmt="none", ecolor="#444444", capsize=2.5, linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order["categoria"].values, fontsize=9)
    ax.set_xlabel("Letalidade (mortos / total de vítimas, %)")
    p = chi2_res["p_value"]
    p_str = f"p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    ax.set_title(
        f"Letalidade por {titulo} (2019–2024)\n"
        f"χ² = {chi2_res['chi2']:.1f}, gl = {chi2_res['dof']}, {p_str} · IC 95 % bootstrap",
        fontsize=11,
    )
    fig.savefig(dest)
    plt.close(fig)
    return fig


def run(verbose: bool = True) -> dict[str, pd.DataFrame]:
    apply_style()
    resultados: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict] = []
    for dim, label in FATORES:
        wide = build_panel(dim)
        if wide.empty:
            if verbose:
                print(f"[Q2] {dim}: sem dados — salto.")
            continue
        leta = letalidade_por_categoria(wide)
        chi2_res = teste_chi2(wide)
        resultados[dim] = leta
        plot_letalidade(label, leta, chi2_res, FIGS / f"q2_letalidade_{dim}.png")
        if verbose:
            print(f"\n=== {label} ===")
            print(leta.to_string(index=False, formatters={
                "letalidade": "{:.2%}".format,
                "letalidade_lo": "{:.2%}".format,
                "letalidade_hi": "{:.2%}".format,
            }))
            print(f"χ² = {chi2_res['chi2']:.2f}, dof = {chi2_res['dof']}, p = {chi2_res['p_value']:.2e}")
        top = leta.iloc[0]
        summary_rows.append({
            "fator": label,
            "categoria_max_letalidade": top["categoria"],
            "letalidade_max": top["letalidade"],
            "chi2": chi2_res["chi2"],
            "p_value": chi2_res["p_value"],
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(PROCESSED / "q2_letalidade_top.csv", index=False)
    if verbose:
        print("\n=== Resumo Q2 — fator com maior letalidade ===")
        print(summary.to_string(index=False, formatters={
            "letalidade_max": "{:.2%}".format,
            "p_value": "{:.2e}".format,
        }))
    return resultados


if __name__ == "__main__":
    run()
