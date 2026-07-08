r"""Regressão linear from-scratch usando NumPy (sem scikit-learn).

Fundamento matemático
=====================

Modelo: y = Xβ + ε,  com  X ∈ ℝ^{n×p},  β ∈ ℝ^p,  ε ~ 𝒩(0, σ²I).

A solução de mínimos quadrados ordinários (OLS) minimiza
    L(β) = ‖y − Xβ‖² = (y − Xβ)ᵀ(y − Xβ).

Derivada: ∂L/∂β = −2 Xᵀ (y − Xβ) = 0  ⇒  XᵀX β = Xᵀy  (equações normais).

Solução fechada (quando XᵀX é invertível):
    β̂ = (XᵀX)⁻¹ Xᵀy

Em prática usamos `np.linalg.lstsq` (decomposição SVD) por estabilidade
numérica com colunas quase-colineares, mas mostramos as equações normais
para verificação.

Inferência
----------
Resíduos:  e = y − X β̂
Variância de erro:  σ̂² = ‖e‖² / (n − p)
Matriz de covariância de β̂:  Var(β̂) = σ̂² (XᵀX)⁻¹
Erros-padrão:  SE(β̂_j) = √Var(β̂)_{jj}
R²:  1 − SQE/SQT, com SQE = ‖e‖² e SQT = ‖y − ȳ‖²
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OLSResult:
    """Coeficientes, erros-padrão, R² e resíduos de uma regressão OLS."""
    beta: np.ndarray            # (p,) coeficientes estimados
    se: np.ndarray              # (p,) erros-padrão
    residuals: np.ndarray       # (n,) resíduos y − ŷ
    r_squared: float            # coeficiente de determinação
    n: int                      # nº de observações
    p: int                      # nº de coeficientes (inclui intercepto)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Previsão ŷ = Xβ̂."""
        return X @ self.beta

    def t_stats(self) -> np.ndarray:
        """Estatística t (β̂_j / SE_j) para cada coeficiente."""
        return self.beta / np.where(self.se > 0, self.se, np.nan)


def design_matrix(x: np.ndarray, *, intercept: bool = True) -> np.ndarray:
    """Constrói X. Se `intercept=True`, prepende coluna de uns.

    `x` pode ser (n,) — regressão simples — ou (n, k) — múltipla.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if intercept:
        return np.column_stack([np.ones(x.shape[0]), x])
    return x


def fit_ols(x: np.ndarray, y: np.ndarray, *, intercept: bool = True) -> OLSResult:
    """Ajusta y = Xβ + ε por mínimos quadrados ordinários.

    Implementação via `np.linalg.lstsq` (SVD); o cálculo da matriz de
    covariância usa as equações normais sobre XᵀX.
    """
    y = np.asarray(y, dtype=float).ravel()
    X = design_matrix(x, intercept=intercept)
    n, p = X.shape
    if n <= p:
        raise ValueError(f"n={n} ≤ p={p}: graus de liberdade insuficientes")

    # β̂ via SVD (estável)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    # Resíduos e estatísticas
    y_hat = X @ beta
    residuals = y - y_hat
    sse = float(residuals @ residuals)                  # SQE
    sst = float(((y - y.mean()) ** 2).sum())            # SQT
    r_squared = 1.0 - sse / sst if sst > 0 else 0.0

    # Var(β̂) = σ̂² (XᵀX)⁻¹
    sigma2 = sse / (n - p)
    xtx_inv = np.linalg.inv(X.T @ X)
    var_beta = sigma2 * xtx_inv
    se = np.sqrt(np.diag(var_beta))

    return OLSResult(
        beta=beta,
        se=se,
        residuals=residuals,
        r_squared=r_squared,
        n=n,
        p=p,
    )


def fit_per_group(
    df_long, *, group_col: str, x_col: str, y_col: str
) -> dict[str, OLSResult]:
    """Aplica `fit_ols(y ~ x)` independentemente a cada grupo.

    Usado em Q1: uma regressão por distrito (taxa_100k ~ ano).
    Devolve dicionário {grupo: OLSResult}.
    """
    results: dict[str, OLSResult] = {}
    for group_value, sub in df_long.groupby(group_col):
        if len(sub) < 3:
            continue
        results[group_value] = fit_ols(sub[x_col].values, sub[y_col].values)
    return results


def verify_normal_equations(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Verificação académica: resolve β̂ = (XᵀX)⁻¹ Xᵀy literalmente.

    Útil para o relatório: prova que `np.linalg.lstsq` dá o mesmo resultado
    que a fórmula fechada quando XᵀX é bem condicionada.
    """
    X = design_matrix(x)
    return np.linalg.inv(X.T @ X) @ X.T @ y
