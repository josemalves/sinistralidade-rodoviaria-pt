"""Gera os 5 notebooks de análise (Q1–Q5), didáticos e com outputs inline.

Cada notebook explica, em Markdown, *o que* faz, *porquê* e *como* interpretar,
e mostra os passos-chave de cálculo de forma explícita (não apenas a chamar
funções opacas). A lógica pesada vive em `src/` e é reutilizada para evitar
divergências com o relatório.

Gerar e executar:
    uv run python build_notebooks.py
    uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parent / "notebooks"
NB_DIR.mkdir(exist_ok=True)

BOOTSTRAP = (
    "# Arranque: garantir que corremos a partir da raiz do projeto, para que\n"
    "# os imports de `src` e os caminhos de dados/figuras funcionem.\n"
    "import os, sys\n"
    "from pathlib import Path\n"
    "root = Path.cwd()\n"
    "if root.name == 'notebooks':\n"
    "    root = root.parent\n"
    "os.chdir(root)\n"
    "sys.path.insert(0, str(root))\n"
    "from IPython.display import display\n"
    "import numpy as np\n"
    "import pandas as pd"
)


def md(t: str) -> dict:
    return nbf.v4.new_markdown_cell(t)


def code(t: str) -> dict:
    return nbf.v4.new_code_cell(t)


def write(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    }
    (NB_DIR / name).write_text(nbf.writes(nb), encoding="utf-8")
    print(f"  ok {name}")


# ════════════════════════════ Q0 ════════════════════════════
write("Q0_exploracao_limpeza.ipynb", [
    md("# Q0 — Exploração inicial e validação do dataset\n\n"
       "Antes das perguntas Q1–Q5: primeiro contacto com os dados, valores em falta "
       "e validação de consistência.\n\n"
       "O dataset é o `sinistralidade_long.csv`, consolidado pelo pipeline ETL "
       "(`src/etl/`) a partir dos 5 anexos XLSX da ANSR. Formato *long*: uma linha = "
       "`(ano, dimensão, categoria, indicador, valor)`."),

    code(BOOTSTRAP),

    md("## 1. O material em bruto\n\n"
       "Para contexto, uma folha do anexo de 2024 tal como vem da ANSR:"),
    code("xl = pd.ExcelFile('data/raw/anexo_30dias_2024.xlsx')\n"
         "print(f'O anexo de 2024 tem {len(xl.sheet_names)} folhas. Primeiras: {xl.sheet_names[:8]}')\n"
         "raw = pd.read_excel('data/raw/anexo_30dias_2024.xlsx', sheet_name='1.4', header=None)\n"
         "raw.head(10)"),
    md("Título na linha 0, cabeçalho em dois níveis (indicadores na linha 2, anos "
       "na linha 3), colunas Δ(%) misturadas com contagens, `-` como valor — e a "
       "estrutura muda entre anos. Foi isto que ditou o desenho do parser "
       "(decisões de limpeza na secção 3 do relatório). Daqui para a frente "
       "trabalhamos sobre o resultado consolidado."),

    md("## 2. Primeiro contacto"),
    code("df = pd.read_csv('data/processed/sinistralidade_long.csv')\n"
         "df.head()"),
    code("df.info()"),
    md("2 286 observações, 7 colunas, sem `null`. `ano` e `valor` numéricos; o "
       "resto são categorias em texto."),

    md("## 3. Estatística descritiva\n\n"
       "Sobre a coluna `valor` inteira, o resumo mistura indicadores com escalas "
       "muito diferentes (VM e FL na mesma coluna) — por isso fazemos também o "
       "resumo por indicador."),
    code("df['valor'].describe().round(1)"),
    code("# resumo por indicador\n"
         "df.groupby('indicador')['valor'].describe().round(1)"),
    md("As VM têm mediana 23 por categoria-ano; os FL chegam às dezenas de "
       "milhares — escalas incomparáveis."),

    md("## 4. Valores em falta"),
    code("df.isnull().sum()"),
    code("com_falta = df[df.isnull().any(axis=1)]\n"
         "print(f'Linhas com valores em falta: {len(com_falta)}')\n"
         "com_falta.head()"),
    md("**Zero valores em falta** — tratados a montante pelo parser "
       "(`src/etl/consolidate.py`): células não-numéricas convertidas com "
       "`pd.to_numeric(errors='coerce')` e filtradas; linhas de 'Total' removidas "
       "com a máscara `~categoria.isin(TOTAIS)`."),
    code("# segunda fonte: população por distrito (INE)\n"
         "pop = pd.read_csv('data/processed/populacao_distrito.csv')\n"
         "print(pop.isnull().sum().to_string())\n"
         "pop.describe().round(0)"),

    md("## 5. Dimensões e cobertura"),
    code("print('Anos:', sorted(df.ano.unique()))\n"
         "print('Indicadores:', df.indicador.unique().tolist())\n"
         "df['dimensao'].value_counts()"),

    md("## 6. Validação de consistência\n\n"
       "O mesmo total nacional de vítimas mortais pode ser calculado a partir de "
       "qualquer dimensão — somar os 12 meses tem de dar o mesmo que somar os 20 "
       "distritos. Se não der, o parser corrompeu dados."),
    code("vm = df[df.indicador == 'VM']\n"
         "por_mes = vm[vm.dimensao == 'mes'].groupby('ano')['valor'].sum()\n"
         "por_distrito = vm[vm.dimensao == 'distrito'].groupby('ano')['valor'].sum()\n"
         "pd.DataFrame({'via meses': por_mes, 'via distritos': por_distrito,\n"
         "              'coincidem': por_mes == por_distrito}).astype({'via meses': int, 'via distritos': int})"),
    md("Os totais coincidem ao indivíduo em todos os anos; o de 2024 (618 VM) "
       "bate com o valor oficial da ANSR.\n\n"
       "## Conclusão\n\n"
       "Dataset carregado, sem valores em falta e validado. Os notebooks **Q1–Q5** "
       "partem daqui."),
])

# ════════════════════════════ Q1 ════════════════════════════
write("Q1_evolucao_geografica.ipynb", [
    md("# Q1 — Evolução geográfica da mortalidade rodoviária\n\n"
       "## Pergunta\n"
       "Como evoluiu a mortalidade rodoviária **por 100 000 habitantes** em cada "
       "distrito entre 2019 e 2023? Que distritos divergiram da tendência nacional?\n\n"
       "## Porque importa\n"
       "Comparar o número *absoluto* de mortes entre distritos é enganador: Lisboa tem "
       "mais mortes que Beja simplesmente por ter muito mais população. Para comparar "
       "risco, normalizamos pela população — obtendo uma **taxa por 100 000 habitantes**. "
       "Depois ajustamos uma reta a cada distrito para medir a *tendência* (a melhorar ou "
       "a piorar) ao longo do tempo.\n\n"
       "## Como\n"
       "1. Cruzamos as vítimas mortais (VM) por distrito (ANSR) com a população residente "
       "(INE).\n"
       "2. Calculamos a taxa por 100 000 hab.\n"
       "3. Ajustamos, para cada distrito, uma **regressão linear** `taxa ~ ano` por "
       "mínimos quadrados, implementada de raiz em NumPy.\n\n"
       "> *Nota de cobertura:* a parte per capita usa 2019–2023, porque as estimativas "
       "anuais de população do INE ainda não incluem 2024."),

    code(BOOTSTRAP),

    md("## 1. Carregar e cruzar os dados\n\n"
       "`load_panel()` lê o dataset consolidado da ANSR (`sinistralidade_long.csv`), "
       "filtra as vítimas mortais por distrito, junta a população do INE e calcula a "
       "taxa. Cada linha do painel é um par (distrito, ano)."),
    code("from src.analysis import q1_evolucao\n"
         "panel = q1_evolucao.load_panel()\n"
         "print('Anos:', sorted(panel.ano.unique()))\n"
         "print('Distritos:', panel.distrito.nunique())\n"
         "# Exemplo: as 5 menores taxas (distritos mais seguros) em 2023\n"
         "panel[panel.ano == 2023].nsmallest(5, 'taxa_100k')[['distrito','vm','populacao','taxa_100k']].round(2)"),
    md("A coluna `taxa_100k` resulta de uma operação **vetorial** (NumPy *broadcasting*): "
       "`vm / populacao * 100_000`, aplicada a todas as linhas de uma vez, sem ciclos."),

    md("## 2. A regressão num distrito — verificação manual\n\n"
       "O modelo é\n\n"
       "$$ taxa = \\beta_0 + \\beta_1 \\cdot ano + \\varepsilon $$\n\n"
       "Minimizar o erro quadrático leva às **equações normais** "
       "$\\hat{\\beta} = (X^\\top X)^{-1} X^\\top y$. Vamos construí-las à mão para Vila Real "
       "e confirmar que coincidem com a função do projeto."),
    code("sub = panel[panel.distrito == 'Vila Real'].sort_values('ano')\n"
         "anos = sub['ano'].to_numpy(dtype=float)\n"
         "y = sub['taxa_100k'].to_numpy()\n"
         "# Centramos o ano em 2019 para o intercepto ser a taxa estimada nesse ano\n"
         "x = anos - anos.min()\n"
         "# Matriz de desenho X: coluna de 1s (intercepto) + ano centrado\n"
         "X = np.column_stack([np.ones(len(x)), x])\n"
         "# Equações normais: beta = (XᵀX)⁻¹ Xᵀ y\n"
         "beta = np.linalg.inv(X.T @ X) @ X.T @ y\n"
         "print(f'À mão:   intercepto(2019)={beta[0]:.3f}, declive={beta[1]:+.3f} /ano')\n"
         "\n"
         "# Conferir com a função do projeto (que usa np.linalg.lstsq, mais estável)\n"
         "from src.analysis.regression import fit_ols\n"
         "res = fit_ols(x, y)\n"
         "print(f'fit_ols:  intercepto(2019)={res.beta[0]:.3f}, declive={res.beta[1]:+.3f} /ano')\n"
         "print(f'R² = {res.r_squared:.3f}  (fração da variação explicada pela reta)')"),
    md("O **declive** é o que nos interessa: mortes/100 mil **adicionais por ano**. "
       "Positivo = a piorar. Os dois métodos dão o mesmo resultado — confirmação de que a "
       "implementação de raiz está correta."),

    md("## 3. Aplicar a todos os distritos\n\n"
       "`fit_district_trends` repete o ajuste acima para cada distrito e devolve o declive, "
       "o seu erro-padrão e um intervalo de confiança a 95 % (`declive ± 1.96·SE`). Se o "
       "intervalo **não** contém zero, a tendência é estatisticamente significativa."),
    code("trends = q1_evolucao.fit_district_trends(panel)\n"
         "trends.round(3)"),
    md("**Leitura da tabela:**\n"
       "- *Setúbal* (+0,75/ano, IC `[+0,64; +0,85]`) e *Vila Real* (+1,70/ano, IC "
       "`[+0,38; +3,02]`) **pioram de forma significativa** — o IC não inclui zero.\n"
       "- *Madeira* tem a maior descida (−2,30/ano) mas o IC inclui zero, por isso não é "
       "conclusiva.\n"
       "- Com apenas 5 pontos por distrito, os ICs são largos: tratamos isto como análise "
       "**exploratória**, não como prova inferencial forte."),

    md("## 4. Visualizações\n\n"
       "Geradas a partir do `panel` e das `trends`, com as funções de "
       "`src/analysis/q1_evolucao.py` (gravadas também em `figs/` para o relatório)."),
    code("yr = f\"{panel.ano.min()}\\u2013{panel.ano.max()}\"\n"
         "# Trajetória de cada distrito + média nacional ponderada\n"
         "display(q1_evolucao.plot_spaghetti(panel, q1_evolucao.FIGS / 'q1_taxa_spaghetti.png'))\n"
         "# Declives ordenados, com IC 95 %\n"
         "display(q1_evolucao.plot_declives_ranking(trends, q1_evolucao.FIGS / 'q1_declives_ranking.png', yr))\n"
         "# Retas ajustadas em 4 distritos em destaque\n"
         "display(q1_evolucao.plot_regressao_destaques(panel, trends, q1_evolucao.FIGS / 'q1_regressao_destaques.png'))"),

    md("## 5. Conclusão\n\n"
       "Lisboa e Porto têm as taxas *per capita* mais baixas (≈ 2,5 e 3,3 /100 mil em "
       "2023) apesar do maior número absoluto de mortes — puro efeito do denominador "
       "populacional. A deterioração concentra-se em distritos do interior e em Setúbal. "
       "A heterogeneidade geográfica motiva a Q3 (concentração espacial)."),
])

# ════════════════════════════ Q2 ════════════════════════════
write("Q2_fatores_risco.ipynb", [
    md("# Q2 — Letalidade por fator de risco\n\n"
       "## Pergunta\n"
       "Qual a **letalidade** — mortos a dividir pelo total de vítimas — associada a cada "
       "fator (período horário, dia da semana, tipo de via, condições atmosféricas)? As "
       "diferenças são estatisticamente significativas?\n\n"
       "## Porque importa\n"
       "O número de acidentes diz onde há *mais* sinistros; a letalidade diz onde os "
       "sinistros são *mais mortais*. São coisas diferentes: há muitos acidentes urbanos "
       "(pouco letais) e poucos acidentes em autoestrada (muito letais).\n\n"
       "## Como\n"
       "1. **Letalidade** = VM / (VM + Feridos Graves + Feridos Leves).\n"
       "2. **Intervalo de confiança** por *bootstrap*: reamostramos os anos com reposição "
       "milhares de vezes para estimar a incerteza.\n"
       "3. **Teste $\\chi^2$** de independência: a categoria está associada à "
       "mortalidade, ou as diferenças são acaso?"),

    code(BOOTSTRAP),

    md("## 1. Letalidade por tipo de via\n\n"
       "Calculada diretamente a partir das contagens agregadas 2019–2024:"),
    code("df = pd.read_csv('data/processed/sinistralidade_long.csv')\n"
         "via = (df[df.dimensao == 'tipo_de_via']\n"
         "       .pivot_table(index='categoria', columns='indicador', values='valor', aggfunc='sum'))\n"
         "via['total_vitimas'] = via['VM'] + via['FG'] + via['FL']\n"
         "via['letalidade_%'] = via['VM'] / via['total_vitimas'] * 100\n"
         "via.sort_values('letalidade_%', ascending=False)[['VM','total_vitimas','letalidade_%']].round(2)"),
    md("Os **Itinerários Principais** (3,85 %) são mais de 4× mais letais que os "
       "**arruamentos** urbanos (0,89 %) — coerente com a velocidade praticada."),

    md("## 2. Incerteza via bootstrap\n\n"
       "Com apenas 6 valores anuais, estimamos a incerteza reamostrando-os com "
       "reposição 5 000 vezes; os percentis 2,5 e 97,5 dão o IC 95 % "
       "(implementação vetorizada em `src/analysis/bootstrap.py`)."),
    code("from src.analysis.bootstrap import bootstrap_ratio_ci\n"
         "# Exemplo: letalidade dos Itinerários Principais, com IC 95%\n"
         "ip = df[(df.dimensao=='tipo_de_via') & (df.categoria=='IP — Itinerário Principal')]\n"
         "ip = ip.pivot_table(index='ano', columns='indicador', values='valor', aggfunc='sum').fillna(0)\n"
         "ip['tot'] = ip['VM'] + ip['FG'] + ip['FL']\n"
         "pt, lo, hi = bootstrap_ratio_ci(ip['VM'].to_numpy(), ip['tot'].to_numpy())\n"
         "print(f'Letalidade IP = {pt:.2%}  (IC 95%: {lo:.2%} – {hi:.2%})')"),

    md("## 3. Todos os fatores + teste χ²\n\n"
       "`run()` calcula a letalidade e o IC de cada categoria, e aplica o teste $\\chi^2$ "
       "de independência (tabela categoria × {morte, sobrevivência}). Um *p-value* minúsculo "
       "rejeita a hipótese de que a categoria não influencia a mortalidade."),
    code("from src.analysis.q2_fatores_risco import (FATORES, FIGS, build_panel,\n"
         "    letalidade_por_categoria, teste_chi2, plot_letalidade)\n"
         "leta_ph = letalidade_por_categoria(build_panel('periodo_horario'))\n"
         "leta_ph.round(4)"),
    md("Para cada fator: painel → letalidade + IC bootstrap → teste χ² → gráfico."),
    code("for dim, label in FATORES:\n"
         "    wide = build_panel(dim)\n"
         "    leta = letalidade_por_categoria(wide)\n"
         "    chi2 = teste_chi2(wide)\n"
         "    display(plot_letalidade(label, leta, chi2, FIGS / f'q2_letalidade_{dim}.png'))"),

    md("## 4. Conclusão\n\n"
       "- **Madrugada (03–06h): 3,15 %** vs 1,11 % nas horas centrais (≈ 3×).\n"
       "- **Itinerário Principal: 3,85 %** vs arruamento 0,89 % (> 4×).\n"
       "- **Domingo** é o dia mais letal (1,87 %).\n"
       "- **Paradoxo da chuva:** letalidade com chuva (1,01 %) é *inferior* à de bom tempo "
       "(1,49 %). Hipótese: condições más induzem cautela. Confirmar exigiria microdados, "
       "que a ANSR não publica. Todos os testes $\\chi^2$ dão $p < 10^{-17}$."),
])

# ════════════════════════════ Q3 ════════════════════════════
write("Q3_concentracao_espacial.ipynb", [
    md("# Q3 — Concentração espacial e sobre-risco distrital\n\n"
       "## Pergunta\n"
       "A distribuição geográfica das mortes segue a distribuição da população, ou há "
       "distritos com **sobre-risco persistente**?\n\n"
       "## Porque importa\n"
       "Se as mortes fossem proporcionais à população, cada distrito teria uma quota de "
       "mortes igual à sua quota populacional. Desvios persistentes revelam onde o risco é "
       "estruturalmente mais alto — informação útil para política pública.\n\n"
       "## Como\n"
       "1. **Razão de sobre-risco** = quota de mortes do distrito ÷ quota da sua população. "
       "`> 1` significa mais mortes do que a população justificaria.\n"
       "2. **Curva de Lorenz** e **coeficiente de Gini** para medir a desigualdade da "
       "distribuição (0 = perfeitamente igual, 1 = tudo num só distrito)."),

    code(BOOTSTRAP),

    md("## 1. Razão de sobre-risco — a definição\n\n"
       "Para um ano, calculamos a quota de cada distrito nas mortes e na população, e "
       "dividimos. Tudo com operações vetoriais de pandas/NumPy."),
    code("from src.analysis import q3_concentracao_espacial as q3\n"
         "panel = q3.build_panel()\n"
         "sr = q3.sobre_risco(panel)\n"
         "# Exemplo: 2023, ordenado por sobre-risco\n"
         "sr[sr.ano == 2023].sort_values('ratio_sobre_risco', ascending=False)[\n"
         "    ['distrito','vm','populacao','quota_vm','quota_pop','ratio_sobre_risco']].head(6).round(3)"),

    md("## 2. Coeficiente de Gini\n\n"
       "Implementado a partir da curva de Lorenz (`np.cumsum`). Teste de sanidade "
       "com dois casos extremos:"),
    code("print('Gini de [10,10,10,10] (igual):', round(q3.gini(np.array([10,10,10,10.])), 3))\n"
         "print('Gini de [0,0,0,100] (concentrado):', round(q3.gini(np.array([0,0,0,100.])), 3))\n"
         "# Gini real das vítimas mortais por distrito, ano a ano\n"
         "panel.groupby('ano')['vm'].apply(lambda v: q3.gini(v.to_numpy())).round(3).to_frame('gini_vm')"),
    md("O Gini mantém-se ≈ 0,30 ao longo dos anos: a concentração é **estrutural**, não "
       "um acaso de um ano específico."),

    md("## 3. Resultados e figuras\n\n"
       "Resumo por distrito (razão média + nº de anos acima de 1) e figuras:"),
    code("media = sr.groupby('distrito')['ratio_sobre_risco'].mean()\n"
         "persistente = (sr.assign(acima=sr.ratio_sobre_risco > 1)\n"
         "                 .groupby('distrito')['acima'].sum().rename('anos_acima_de_1'))\n"
         "resumo = (pd.concat([media, persistente], axis=1)\n"
         "            .sort_values('ratio_sobre_risco', ascending=False))\n"
         "# Curva de Lorenz (1.º vs último ano) e razão média por distrito\n"
         "display(q3.plot_lorenz(panel, q3.FIGS / 'q3_lorenz.png'))\n"
         "display(q3.plot_sobre_risco(panel, q3.FIGS / 'q3_sobre_risco.png'))\n"
         "resumo.round(3)"),

    md("## 4. Conclusão\n\n"
       "**Beja (2,92×)** tem o sobre-risco persistente mais extremo — quase três vezes o "
       "que a sua população justificaria —, seguido de Portalegre (2,42×). Lisboa (0,57×) e "
       "Porto (0,58×) ficam sistematicamente abaixo de 1. O padrão — interior despovoado "
       "com estradas rápidas — liga-se diretamente à alta letalidade dos Itinerários "
       "Principais vista na Q2."),
])

# ════════════════════════════ Q4 ════════════════════════════
write("Q4_sazonalidade.ipynb", [
    md("# Q4 — Sazonalidade da sinistralidade grave\n\n"
       "## Pergunta\n"
       "Existe padrão sazonal (por mês) na mortalidade rodoviária? Quanto é atribuível à "
       "meteorologia?\n\n"
       "## Porque importa\n"
       "Identificar meses de pico ajuda a concentrar campanhas de prevenção e fiscalização "
       "nos períodos certos.\n\n"
       "## Como\n"
       "1. Média mensal de mortes (2019–2024) e variação entre anos.\n"
       "2. **Regressão com variáveis indicadoras (dummies):** quantificamos quanto cada mês "
       "acrescenta/retira face a um mês de referência (Junho), com a mesma regressão OLS "
       "de raiz da Q1.\n"
       "3. Cruzamento com as condições atmosféricas registadas pela ANSR (proxy meteo)."),

    code(BOOTSTRAP),

    md("## 1. Padrão mensal médio"),
    code("from src.analysis import q4_sazonalidade as q4\n"
         "mensal = q4.panel_mensal()\n"
         "mensal.groupby('mes', observed=False)['VM'].agg(['mean','std']).round(1)"),
    md("Agosto e julho destacam-se em cima; fevereiro em baixo."),

    md("## 2. Regressão com dummies de mês\n\n"
       "Mês transformado em colunas 0/1, com Junho como referência: o coeficiente de "
       "cada mês é a diferença média de mortes face a Junho (mesma `fit_ols` da Q1)."),
    code("reg = q4.regressao_mensal(mensal)\n"
         "reg.round(2)"),
    md("**Leitura:** o coeficiente de *Agosto* é +17,8 com estatística *t* = 3,16 — "
       "agosto tem, em média, ~18 mortes a mais que junho, e o efeito é significativo "
       "(|t| > 2). *Fevereiro* tem −12,0 (t = −2,12): significativamente mais seguro."),

    md("## 3. Sazonalidade e meteo"),
    code("# Média mensal ± desvio entre anos\n"
         "display(q4.plot_sazonalidade(mensal, q4.FIGS / 'q4_sazonalidade.png'))\n"
         "# Letalidade por condição atmosférica (proxy meteo da ANSR)\n"
         "meteo = q4.letalidade_meteo(q4.panel_meteo())\n"
         "display(q4.plot_meteo(meteo, q4.FIGS / 'q4_meteo.png'))\n"
         "meteo[['VM', 'total', 'letalidade']].round(4)"),

    md("## 4. Conclusão\n\n"
       "O pico de verão (julho–setembro) e o mínimo de inverno (fevereiro) sugerem que a "
       "sazonalidade é guiada pela **mobilidade** (deslocações de férias, mais condução "
       "noturna) e não pela meteorologia — reforçado pelo facto de a chuva ter letalidade "
       "*inferior* ao bom tempo (Q2)."),
])

# ════════════════════════════ Q5 ════════════════════════════
write("Q5_perfil_vitimas.ipynb", [
    md("# Q5 — Perfil sociodemográfico das vítimas mortais\n\n"
       "## Pergunta\n"
       "Como mudou o perfil das vítimas mortais entre 2019 e 2024 — por **categoria de "
       "utente** (condutor / passageiro / peão), **sexo** e **grupo etário**? Que grupos "
       "ganharam ou perderam representação?\n\n"
       "## Porque importa\n"
       "Saber *quem* morre orienta as medidas: proteger peões exige intervenções diferentes "
       "de proteger condutores jovens.\n\n"
       "## Como\n"
       "Para cada dimensão, calculamos a **composição percentual** das mortes em cada ano "
       "(normalização por linha, via *broadcasting* NumPy) e comparamos 2019 com 2024. As "
       "faixas etárias são agrupadas em intervalos de 10 anos estáveis entre anexos."),

    code(BOOTSTRAP),

    md("## 1. Composição por categoria de utente\n\n"
       "Contagens e percentagens por ano; percentagem = contagem / total do ano "
       "(*broadcasting*)."),
    code("from src.analysis import q5_perfil_vitimas as q5\n"
         "contagens, perc = q5.composicao('categoria_utente')\n"
         "print('Contagens (VM):'); display(contagens.astype(int))\n"
         "print('Percentagens (%):'); perc.round(1)"),
    md("A quota de **condutores** sobe de 58,6 % (2019) para 69,7 % (2024); a de "
       "**passageiros** cai de 21,1 % para 12,3 %."),
    code("display(q5.plot_stack(perc, 'Categoria de utente das vítimas mortais (% por ano)',\n"
         "                      q5.FIGS / 'q5_stack_categoria_utente.png'))"),

    md("## 2. Sexo e grupo etário"),
    code("_, perc_sexo = q5.composicao('sexo')\n"
         "_, perc_idade = q5.composicao('grupo_etario')\n"
         "display(perc_sexo.round(1))\n"
         "perc_idade.round(1)"),
    code("display(q5.plot_stack(perc_sexo, 'Sexo das vítimas mortais (% por ano)',\n"
         "                      q5.FIGS / 'q5_stack_sexo.png'))\n"
         "display(q5.plot_stack(perc_idade, 'Grupo etário das vítimas mortais (% por ano)',\n"
         "                      q5.FIGS / 'q5_stack_grupo_etario.png'))\n"
         "# Pirâmide 2019 vs 2024: a recomposição etária num só gráfico\n"
         "display(q5.plot_piramide_idade(perc_idade, q5.FIGS / 'q5_piramide_idade.png'))"),

    md("## 3. Conclusão\n\n"
       "O perfil desloca-se para **condutores** e para idades **mais jovens** (15–34 "
       "ganham quota; 75+ perdem). Os homens continuam a ser a larga maioria das vítimas "
       "mortais. Combinado com a Q2 (madrugada/fim de semana mais letais), o retrato é o de "
       "um condutor jovem do sexo masculino em condução noturna — o alvo natural de "
       "prevenção."),
])

print(f"\n{len(list(NB_DIR.glob('*.ipynb')))} notebooks em {NB_DIR}")
