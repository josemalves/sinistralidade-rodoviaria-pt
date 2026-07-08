# Sinistralidade Rodoviária em Portugal (2019–2024)

Análise exploratória de dados públicos da **ANSR** (Autoridade Nacional de Segurança Rodoviária), enriquecida com a população residente do **INE**, no âmbito da disciplina *Application Development Environments* (ADA) – Mestrado, 2.º semestre.

**Autores:** José Alves · Mariana Gomes
**Período coberto:** 2019–2024 (análises *per capita*: 2019–2023, limite das estimativas INE)
**Entrega:** junho de 2026

---

## Reprodutibilidade

Requisitos: Python ≥ 3.11 e [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync                       # cria ambiente e instala dependências
uv run ada-all                # pipeline completo: download → ETL → INE → Q1–Q5 + mapas
```

`ada-all` executa, em sequência:

```bash
uv run ada-download           # 1. descarrega os Anexos ANSR para data/raw/
uv run ada-build              # 2. consolida os XLSX em data/processed/sinistralidade_long.csv
uv run python -m src.apis.ine # 3. população residente por distrito (API INE)
uv run ada-analyze            # 4. corre as análises Q1–Q5 + mapas e gera as figuras
```

As figuras finais ficam em `figs/`; os resultados tabulares em `data/processed/`.

Os **notebooks** (`notebooks/Q0`…`Q5`) apresentam a narrativa da análise com tabelas e figuras inline – o Q0 faz a exploração inicial e a validação do dataset; os Q1–Q5 respondem às cinco perguntas. Regenerar/reexecutar:

```bash
uv run python build_notebooks.py          # gera os .ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

## Estrutura

```
Projeto/
├── data/
│   ├── raw/                    # Anexos XLSX da ANSR + cache INE (gitignored)
│   └── processed/              # sinistralidade_long.csv, populacao_distrito.csv, q*.csv
├── src/
│   ├── etl/
│   │   ├── download.py         # download dos Anexos ANSR (WP REST API + overrides)
│   │   ├── load.py             # leitura de folhas XLSX
│   │   ├── harmonize.py        # normalização + mapping de categorias por ano
│   │   └── consolidate.py      # parser robusto → CSV long
│   ├── apis/
│   │   └── ine.py              # população residente por distrito (município→Dicofre→distrito)
│   ├── analysis/
│   │   ├── regression.py       # regressão linear OLS from-scratch (np.linalg)
│   │   ├── bootstrap.py        # intervalos de confiança bootstrap vetorizados
│   │   ├── q1_evolucao.py      # Q1 – evolução geográfica
│   │   ├── q2_fatores_risco.py # Q2 – letalidade por fator
│   │   ├── q3_concentracao_espacial.py  # Q3 – Lorenz / Gini / sobre-risco
│   │   ├── q4_sazonalidade.py  # Q4 – sazonalidade + meteo
│   │   ├── q5_perfil_vitimas.py# Q5 – perfil das vítimas
│   │   └── mapas.py            # mapas coropléticos distritais (Q1/Q3, CAOP)
│   ├── viz/style.py            # identidade visual das figuras
│   └── cli.py                  # orquestração end-to-end
├── notebooks/                  # Q0 (exploração/validação) + um por pergunta (Q1–Q5), com outputs
├── build_notebooks.py          # gerador dos notebooks
├── config/
│   ├── anexos_urls.txt         # URLs dos Anexos ANSR
│   └── mappings.yaml           # harmonização de categorias entre anos
└── pyproject.toml
```

## Dados e robustez do ETL

Os XLSX da ANSR são heterogéneos entre anos. O `consolidate.py` trata, de forma defensiva:

- **Renumeração de quadros** (secção 3): identificação por *título* (folhas `3.x`); secção 1 por código de folha (numeração estável).
- **Posição variável do cabeçalho**: deteção dinâmica da linha de indicadores (AcV/VM/FG/FL).
- **Variantes de rótulos** entre anos: normalização (sem acentos, travessões/underscores unificados) + `config/mappings.yaml`.
- **Erro de fonte** (colunas de ano trocadas no anexo 2022): cada (ano, dimensão) é servido pelo anexo do próprio ano.

**Validação:** o total nacional de VM por ano coincide ao indivíduo em 10/11 dimensões (meteorologia difere em 1 morte/ano, vítimas sem condição registada). Total de 2024 = 618 VM, batendo com o oficial da ANSR.

## Operações vetoriais e NumPy

- **Regressão linear from-scratch** (`regression.py`): equações normais `β = (XᵀX)⁻¹Xᵀy` via `np.linalg.lstsq`; erros-padrão, R², estatísticas t.
- **Bootstrap vetorizado** (`bootstrap.py`): re-amostragem por matriz de índices `(n_boot, n)`, sem loops.
- **Lorenz/Gini** (`q3`): `np.cumsum` + produto interno.
- **Taxas por 100 mil hab.**: *broadcasting* de matrizes mortes × população.

## Fontes de dados

- **ANSR** – Anexos a 30 dias dos Relatórios Anuais de Sinistralidade. `https://observatorioansr.pt`
- **INE** – População residente, estimativas anuais (indicador 0008273), agregada de município para distrito via código Dicofre. `https://www.ine.pt`
- **CAOP/DGT** – limites administrativos dos distritos continentais (GeoJSON derivado, `github.com/nmota/caop_GeoJSON`), para os mapas coropléticos.

## Limitações

- A ANSR publica **agregados**, não microdados – sem regressão ao nível do acidente.
- Cobertura 2019–2024 (anexos anteriores descontinuados); análises *per capita* até 2023 (limite das estimativas INE).
- Cruzamento meteorológico usa o quadro 1.4 da ANSR como *proxy* agregado (não o IPMA).

## Licença

Código MIT. Dados regidos pelas licenças abertas das fontes (ANSR, INE).
