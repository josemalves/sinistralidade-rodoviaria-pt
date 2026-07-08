"""Estilo unificado para os gráficos do projeto.

Importar `apply_style()` no topo de cada notebook para obter uma
identidade visual coerente em todas as figuras (paleta, tipografia,
grelha, captions).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Paleta inspirada em segurança rodoviária (sombrio + alerta)
PALETTE = {
    "primary": "#1f3a5f",
    "accent": "#c0392b",
    "neutral": "#7f8c8d",
    "good": "#2e7d32",
    "warning": "#e67e22",
    "background": "#fafafa",
}

CATEGORICAL_PALETTE = [
    "#1f3a5f", "#c0392b", "#2e7d32", "#e67e22",
    "#7f8c8d", "#8e44ad", "#16a085", "#f39c12",
]


def apply_style() -> None:
    """Define defaults de matplotlib para o projeto."""
    mpl.rcParams.update({
        "figure.figsize": (8.0, 4.5),
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def caption(ax: plt.Axes, text: str) -> None:
    """Adiciona uma caption discreta abaixo do eixo (estilo publicação)."""
    ax.figure.text(
        0.5, -0.02, text,
        ha="center", va="top",
        fontsize=8, style="italic", color="#555555",
        wrap=True,
    )
