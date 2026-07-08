"""Intervalos de confiança via bootstrap não-paramétrico (NumPy vetorizado).

Usado em Q2 (letalidade por fator) e em Q1 (declives de regressão por distrito).

Implementação vetorizada
========================

Em vez de um loop Python a re-amostrar B vezes (lento), geramos uma matriz
de índices (B, n) com `rng.integers(0, n, size=(B, n))` e indexamos o
array original em bloco. Isto é puramente operações NumPy vetoriais.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int | None = 42,
) -> tuple[float, float, float]:
    """Intervalo de confiança percentil-bootstrap para uma estatística.

    Devolve `(ponto, lo, hi)` — estimativa pontual e percentis 100α/2 e
    100(1−α/2) da distribuição bootstrap.
    """
    data = np.asarray(data).ravel()
    n = len(data)
    rng = np.random.default_rng(seed)
    # Matriz de índices vetorizada: (n_boot, n)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = data[idx]                                  # (n_boot, n)
    stats = np.apply_along_axis(statistic, 1, samples)   # (n_boot,)
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(statistic(data)), float(lo), float(hi)


def bootstrap_ratio_ci(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int | None = 42,
) -> tuple[float, float, float]:
    """IC para letalidade = Σ(mortes) / Σ(vítimas), com re-amostragem emparelhada.

    Tanto numerador como denominador são re-amostrados com os MESMOS
    índices em cada réplica — preserva a correlação entre as duas séries
    (importante quando ambas vêm do mesmo subgrupo).
    """
    num = np.asarray(numerator, dtype=float).ravel()
    den = np.asarray(denominator, dtype=float).ravel()
    if num.shape != den.shape:
        raise ValueError("numerador e denominador devem ter o mesmo shape")
    n = len(num)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    # Vetorial: soma por linha
    num_sum = num[idx].sum(axis=1)
    den_sum = den[idx].sum(axis=1)
    ratios = np.where(den_sum > 0, num_sum / den_sum, np.nan)
    lo, hi = np.nanpercentile(ratios, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    point = num.sum() / den.sum() if den.sum() > 0 else float("nan")
    return float(point), float(lo), float(hi)
