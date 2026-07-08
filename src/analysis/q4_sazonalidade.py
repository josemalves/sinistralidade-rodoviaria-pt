"""Q4 — Sazonalidade da sinistralidade grave e efeito das condições meteo.

Pergunta: existe padrão sazonal (mês, época do ano) na sinistralidade
grave? Quanto desse padrão é atribuível a condições meteorológicas
adversas?

Método:
  1. Sazonalidade — média mensal de VM e AcV ao longo de 2019–2024;
     intervalos via desvio padrão entre anos.
  2. Efeito meteo — cruzamento das contagens por condição atmosférica
     (Bom tempo, Chuva, Nevoeiro, …) por ano e cálculo da letalidade
     em cada cenário, como proxy do efeito climático no risco.
  3. Regressão linear múltipla com dummies mensais sobre as VM totais
     mensais (Portugal), via `np.linalg.lstsq` from-scratch, para
     quantificar o efeito de cada mês relativo à média.

Operações vetoriais: agregações por grupo, dummies via `pd.get_dummies`
(internamente vetorizado), regressão em NumPy puro.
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

MES_ORDEM = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
             "Jul", "Ago", "Set", "Out", "Nov", "Dez"]


def panel_mensal() -> pd.DataFrame:
    """Painel (mês × ano × indicador) — quadro 1.1."""
    df = pd.read_csv(PROCESSED / "sinistralidade_long.csv")
    sub = df[df.dimensao == "mes"].copy()
    # Normalizar nome do mês (capitalize first 3 chars)
    sub["mes"] = sub["categoria"].str.strip().str[:3].str.title()
    sub = sub[sub["mes"].isin(MES_ORDEM)]
    wide = sub.pivot_table(
        index=["mes", "ano"], columns="indicador", values="valor", aggfunc="sum",
    ).reset_index().fillna(0)
    # Categórico ordenado para gráficos respeitarem Jan-Dez
    wide["mes"] = pd.Categorical(wide["mes"], categories=MES_ORDEM, ordered=True)
    return wide.sort_values(["ano", "mes"])


def panel_meteo() -> pd.DataFrame:
    """Painel (condição atmosférica × ano × indicador) — quadro 1.4."""
    df = pd.read_csv(PROCESSED / "sinistralidade_long.csv")
    sub = df[df.dimensao == "condicoes_atmosfericas"].copy()
    return sub.pivot_table(
        index=["categoria", "ano"], columns="indicador", values="valor",
        aggfunc="sum",
    ).reset_index().fillna(0).rename(columns={"categoria": "condicao"})


def plot_sazonalidade(panel: pd.DataFrame, dest: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    medias = panel.groupby("mes", observed=False)["VM"].mean()
    desvios = panel.groupby("mes", observed=False)["VM"].std()
    x = np.arange(len(MES_ORDEM))
    ax.errorbar(x, medias.values, yerr=desvios.values, fmt="o-",
                color=PALETTE["primary"], ecolor=PALETTE["neutral"],
                capsize=3, linewidth=1.5, markersize=6)
    ax.axhline(medias.mean(), color=PALETTE["accent"], linestyle="--",
               linewidth=1.0, label=f"Média anual ({medias.mean():.0f})")
    ax.set_xticks(x)
    ax.set_xticklabels(MES_ORDEM)
    ax.set_xlabel("Mês")
    ax.set_ylabel("Vítimas mortais por mês (média 2019–2024)")
    ax.set_title("Sazonalidade da mortalidade rodoviária (2019–2024)\n"
                 "Barras de erro = desvio padrão entre anos")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)
    return fig


def regressao_mensal(panel: pd.DataFrame) -> pd.DataFrame:
    """Regressão linear from-scratch: VM ~ dummies(mes), com Junho como base.

    Resultados interpretam-se como o efeito de cada mês relativo a Junho
    (mês de referência por estar próximo da média anual). Implementação
    via `fit_ols` (mínimos quadrados ordinários em NumPy).
    """
    monthly = panel.groupby("mes", observed=False)["VM"].agg(list).to_dict()
    # Construir long: (mes, vm) com todos os anos
    records = []
    for mes, vm_list in monthly.items():
        for vm in vm_list:
            records.append({"mes": str(mes), "vm": vm})
    df = pd.DataFrame(records)
    # Dummies (Junho como base)
    dummies = pd.get_dummies(df["mes"]).drop(columns="Jun")
    X = dummies.to_numpy(dtype=float)
    y = df["vm"].to_numpy(dtype=float)
    res = fit_ols(X, y)
    # res.beta[0] = intercept = média de Junho;
    # res.beta[1:] = desvio de cada mês face a Jun
    nomes = ["(intercepto = Jun)"] + dummies.columns.tolist()
    return pd.DataFrame({
        "termo": nomes,
        "coef": res.beta,
        "se": res.se,
        "t": res.t_stats(),
    })


def letalidade_meteo(panel: pd.DataFrame) -> pd.DataFrame:
    """Letalidade por condição atmosférica, agregada 2019–2024."""
    agg = (
        panel.groupby("condicao")[["VM", "FG", "FL"]]
        .sum()
        .assign(
            total=lambda d: d["VM"] + d["FG"] + d["FL"],
            letalidade=lambda d: d["VM"] / (d["VM"] + d["FG"] + d["FL"]).replace(0, np.nan),
        )
        .sort_values("letalidade", ascending=False)
    )
    return agg


def plot_meteo(meteo: pd.DataFrame, dest: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    # Foco nas categorias com peso real (>= 100 acidentes)
    sig = meteo[meteo["total"] >= 100].copy()
    sig = sig.sort_values("letalidade", ascending=True)
    y = np.arange(len(sig))
    ax.barh(y, sig["letalidade"].values * 100, color=PALETTE["primary"],
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(sig.index)
    ax.set_xlabel("Letalidade (%)")
    ax.set_title("Letalidade por condição atmosférica (2019–2024)\n"
                 "(apenas categorias com ≥ 100 vítimas no período)")
    for i, (cat, row) in enumerate(sig.iterrows()):
        ax.text(row["letalidade"] * 100 + 0.05, i,
                f"n = {int(row['total']):,}", va="center", fontsize=8,
                color=PALETTE["neutral"])
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)
    return fig


def run(verbose: bool = True) -> dict[str, pd.DataFrame]:
    apply_style()
    mensal = panel_mensal()
    meteo_panel = panel_meteo()

    plot_sazonalidade(mensal, FIGS / "q4_sazonalidade.png")
    reg = regressao_mensal(mensal)
    meteo = letalidade_meteo(meteo_panel)
    plot_meteo(meteo, FIGS / "q4_meteo.png")

    if verbose:
        print("=" * 60)
        print("Q4 — Sazonalidade + efeito meteo")
        print("=" * 60)
        print("\nMédia mensal de VM (2019–2024):")
        print(mensal.groupby("mes", observed=False)["VM"].mean()
              .round(1).to_string())
        print("\nRegressão linear from-scratch: VM ~ dummies(mês) (base = Junho)")
        print(reg.to_string(index=False, formatters={
            "coef": "{:+.2f}".format,
            "se": "{:.2f}".format,
            "t": "{:+.2f}".format,
        }))
        print("\nLetalidade por condição atmosférica:")
        print(meteo[["VM", "FG", "FL", "total", "letalidade"]]
              .assign(letalidade=lambda d: d["letalidade"].map("{:.2%}".format))
              .to_string())

    reg.to_csv(PROCESSED / "q4_regressao_mensal.csv", index=False)
    meteo.to_csv(PROCESSED / "q4_letalidade_meteo.csv")
    return {"regressao": reg, "meteo": meteo}


if __name__ == "__main__":
    run()
