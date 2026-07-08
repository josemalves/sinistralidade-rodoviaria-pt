"""Pontos de entrada do pipeline.

`ada-all`     — pipeline completo: download → consolidação → INE → análises.
`ada-analyze` — apenas as cinco análises (assume dados já preparados).
"""

from __future__ import annotations

from src import ensure_utf8_stdout
from src.analysis import (
    mapas,
    q1_evolucao,
    q2_fatores_risco,
    q3_concentracao_espacial,
    q4_sazonalidade,
    q5_perfil_vitimas,
)
from src.apis import ine
from src.etl import consolidate, download


def run_analyses(argv: list[str] | None = None) -> int:
    """Corre apenas as cinco análises Q1–Q5 (gera figuras e CSVs de resultados)."""
    ensure_utf8_stdout()
    for name, mod in [
        ("Q1 — Evolução geográfica", q1_evolucao),
        ("Q2 — Fatores de risco",   q2_fatores_risco),
        ("Q3 — Concentração espacial", q3_concentracao_espacial),
        ("Q4 — Sazonalidade",       q4_sazonalidade),
        ("Q5 — Perfil das vítimas", q5_perfil_vitimas),
        ("Mapas coropléticos (Q1/Q3)", mapas),
    ]:
        print(f"\n--- {name} ---")
        mod.run(verbose=False)
    return 0


def run_all(argv: list[str] | None = None) -> int:
    """Pipeline completo end-to-end, a partir do download."""
    ensure_utf8_stdout()
    print("[cli] === FASE 1: download dos Anexos ANSR ===")
    rc = download.main()
    if rc != 0:
        return rc

    print("\n[cli] === FASE 2: consolidação XLSX → CSV long ===")
    rc = consolidate.main()
    if rc != 0:
        return rc

    print("\n[cli] === FASE 3: população residente (INE) ===")
    rc = ine.main()
    if rc != 0:
        print("[cli] AVISO: falha ao obter população do INE; Q1/Q3 podem ficar incompletas.")

    print("\n[cli] === FASE 4: análises Q1–Q5 ===")
    run_analyses()
    print("\n[cli] Pipeline completo. Resultados em data/processed/ e figs/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
