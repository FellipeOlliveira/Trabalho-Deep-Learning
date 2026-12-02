# Previsão hidrológica em Moçambique com XGBoost, LSTM e GRU

Projeto de aprendizagem profunda (UFRGS, Instituto de Informática) que prevê o **nível d'água dos rios** das bacias do **Maputo** e do **Umbeluzi**, em Moçambique, a **1 e 3 dias à frente** (t+1 e t+3). A pergunta central é se as variáveis climáticas do **ERA5** (precipitação, temperatura, umidade, vento, radiação, ET₀ e pressão) melhoram a previsão em relação ao uso apenas do histórico do nível e do calendário.

## Resumo do experimento

| Item | Definição |
|---|---|
| Estações | 7 estações de rio: E-6, E-7, E-393 (Maputo) e E-8, E-10, E-12, E-19 (Umbeluzi). A E-629 (reservatório) fica de fora. |
| Alvo | Variação do nível, `y = H[t+h] − H[t]`, com `h ∈ {1, 3}`. A previsão do nível é `H[t] + y_previsto`, limitada a valores ≥ 0. |
| Entradas **base** | Histórico do nível e calendário (seno e cosseno do dia do ano). |
| Entradas **enriquecidas** | Base + 10 variáveis climáticas ERA5. |
| Modelos | Persistência (referência), XGBoost, LSTM e GRU. |
| Janela das redes | 30 dias, com no mínimo 70 % de dias observados. Lacunas de até 7 dias são interpoladas. |
| Divisão temporal | 70 / 15 / 15 (treino / validação / teste) por estação, mais validação cruzada com 4 dobras *rolling-origin* e expurgo de 3 dias. |
| Métrica principal | `SS_pers = 1 − MSE / MSE_persistência`, em mediana entre as estações. Valores acima de 0 indicam que o modelo supera "o nível de amanhã é o de hoje". |

Os modelos são treinados de forma conjunta (*pooled*) nas 7 estações. As redes recebem um *embedding* da estação.

## Notebooks

Os notebooks estão numerados na ordem em que o trabalho evoluiu. Cada um é documentado célula a célula.

### Preparação dos dados

| Notebook | O que faz |
|---|---|
| `consolidacao_enriquecimento.ipynb` | Junta os arquivos `*verified-flow*.csv` (África do Sul, Eswatini, Moçambique) em um conjunto diário por estação e acrescenta clima. |
| `enriquecimento_climatico.ipynb` | Repara as coordenadas das estações, consulta o clima diário por ponto e gera o dataset enriquecido em CSV e Parquet. |
| `mocambique_consolidacao_enriquecimento.ipynb` | Trata os arquivos de Moçambique (hidrométricas, pluviómetros e barragens), recorta 2000–2025 e gera `mocambique_hidrometricas_diario_clima.csv`, o dataset usado a partir daqui. |

### Modelagem

| Notebook | O que faz | Estado |
|---|---|---|
| `xgboost_vazao.ipynb` | Primeiro XGBoost de vazão a t+1, t+3 e t+5 (bacias Incomati, Maputo e Usutu). | executado |
| `previsao_vazao_xgboost_lstm.ipynb` | XGBoost × LSTM para vazão, com persistência como piso. | executado |
| `previsao_mocambique_base_vs_enriquecido.ipynb` | Dataset de Moçambique, XGBoost × LSTM, base × enriquecido, em 2 estações com vazão (E-6 e E-10). | `_executado.ipynb` |
| `previsao_mocambique_nivel_7estacoes.ipynb` | Mesmo experimento nas **7 estações**, prevendo o **nível**, com 1 semente por modelo. | `_executado.ipynb` + `relatorio_nivel_7estacoes.md` |
| `previsao_mocambique_lstm_sementes.ipynb` | Só LSTM, base × enriquecida, com **10 sementes**: variabilidade entre sementes, *ensemble*, teste de Welch, *bootstrap* duplo, importância por permutação e diagnóstico de *overfitting*/*underfitting*. | execução completa em andamento |
| `previsao_mocambique_gru_lstm_xgboost.ipynb` | **GRU × LSTM × XGBoost**, base × enriquecido, com 1 semente: ranking, testes pareados, curvas de aprendizado, diagnóstico de ajuste, regimes, cheias e custo computacional. | escrito, ainda não executado de ponta a ponta |

## Como reproduzir

### Estrutura da pasta

Os notebooks usam caminhos relativos (`dados/` e `output/`), então ficam **na raiz**, ao lado dessas pastas:

```text
Trabalho-Deep-Learning/
├── README.md
├── requirements.txt             # dependências da modelagem (torch, xgboost, pandas...)
├── requirements-opcional.txt    # extras da preparação/exploração (geopandas, plotly...)
├── verificar_estrutura.py       # confere pacotes e arquivos de entrada antes de rodar
├── *.ipynb                      # notebooks
├── dados/                       # dados brutos (Excel e CSV)
│   ├── Dados de Maputo, Umbeluzi e Incomati/   # Maput.xlsx e Umbeluz.xlsx
│   ├── Dados Goncalves/                        # (vazia: ver "O que falta" abaixo)
│   ├── inmacom - Dados/                        # inmacom-verified-flow - *.csv
│   └── SA/                                     # África do Sul
├── output/                      # entradas processadas e saídas dos notebooks
│   ├── mocambique_hidrometricas_diario_clima.csv   # entrada dos notebooks de modelagem
│   └── dataset_consolidado_clima.csv               # entrada do notebook de vazão
└── _zips_originais/             # os .zip originais (backup; já estão extraídos acima)
```

### Passo a passo

1. Crie um ambiente virtual (Python 3.10 ou superior) e instale as dependências.

   Windows (PowerShell):

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   Linux/macOS:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

   Os notebooks de preparação e exploração precisam também de `pip install -r requirements-opcional.txt`.

2. Confira se está tudo no lugar:

   ```bash
   python verificar_estrutura.py
   ```

3. Abra o Jupyter **a partir da raiz da pasta** e execute os notebooks:

   ```bash
   jupyter lab
   ```

4. Os três notebooks de modelagem rodam direto, sem etapa de preparação, porque os CSVs de entrada já estão em `output/`:

   | Notebook | Lê de `output/` | Grava em |
   |---|---|---|
   | `previsao_mocambique.ipynb` (7 estações, nível) | `mocambique_hidrometricas_diario_clima.csv` | `output/modelagem_mocambique_nivel/` |
   | `previsao_mocambique_base_vs_enriquecido_executado.ipynb` (2 estações, vazão) | `mocambique_hidrometricas_diario_clima.csv` | `output/modelagem_mocambique/` |
   | `previsao_vazao_xgboost_lstm.ipynb` | `dataset_consolidado_clima.csv` e `mocambique_hidrometricas_diario_clima.csv` | `output/modelagem/` |

5. Os dois notebooks `previsao_mocambique*` têm um **modo rápido** para testar o código em poucos minutos (não use para tirar conclusões). Ative com a variável de ambiente `NB_RAPIDO=1` antes de abrir o Jupyter ou de executar via `nbconvert`:

   ```powershell
   # Windows (PowerShell)
   $env:NB_RAPIDO = "1"
   jupyter nbconvert --to notebook --execute previsao_mocambique.ipynb --output-dir output
   ```

   ```bash
   # Linux/macOS
   NB_RAPIDO=1 jupyter nbconvert --to notebook --execute previsao_mocambique.ipynb --output-dir output
   ```

Tempo de referência medido em um computador de 2 CPUs, sem GPU: `previsao_mocambique.ipynb` em modo rápido leva cerca de 5 minutos, `previsao_mocambique_base_vs_enriquecido_executado.ipynb` em modo rápido cerca de 4 minutos e `previsao_vazao_xgboost_lstm.ipynb` (sem modo rápido) cerca de 9 minutos. Sem o modo rápido, os dois primeiros demoram bem mais.

### O que falta no repositório

- **`mocambique_consolidacao_enriquecimento.ipynb`** (regera o CSV de Moçambique): precisa de uma planilha de relação de estações (`.xlsx` com "rela" no nome), que não está em nenhum dos zips, e de internet (API de clima Open-Meteo). Sem ela não é possível refazer essa etapa; o CSV pronto já está em `output/`.
- **`analise_bacias_mocambique.ipynb`**: lê `dados/Dados Goncalves/*.xlsx` (qualidade da água), que também não está nos zips. As células de qualidade da água ficam sem dados até esses arquivos serem copiados.
- **Notebooks citados na seção "Notebooks" que não estão neste repositório:** `consolidacao_enriquecimento`, `enriquecimento_climatico`, `xgboost_vazao`, `previsao_mocambique_base_vs_enriquecido` (sem `_executado`), `previsao_mocambique_lstm_sementes` e `previsao_mocambique_gru_lstm_xgboost`. O `previsao_mocambique_nivel_7estacoes` corresponde ao arquivo `previsao_mocambique.ipynb`, que tem outro nome aqui.

## Arquitetura e hiperparâmetros

**Redes recorrentes (LSTM ou GRU, mesmos hiperparâmetros):** 2 camadas, 64 unidades, *dropout* 0,2, *embedding* da estação com 4 dimensões, cabeça densa 68→32→2 (t+1 e t+3). Perda MSE mascarada, AdamW (lr 2·10⁻³, wd 10⁻⁴), lote de 256, `ReduceLROnPlateau`, *clip* de gradiente 1,0, até 60 épocas com *early stopping* (paciência 8) e restauração dos melhores pesos.

**XGBoost:** 3000 árvores com *early stopping* (100), taxa 0,03, profundidade 5, `min_child_weight` 5, *subsample* e *colsample* 0,8, `lambda` 5. São 18 variáveis na versão base e 41 na enriquecida, com a estação como categórica.

## Principais resultados (1 semente, XGBoost e LSTM, 7 estações)

Resultados do notebook `previsao_mocambique_nivel_7estacoes.ipynb`, detalhados em `relatorio_nivel_7estacoes.md`:

- O ganho sobre a persistência é modesto: o melhor modelo reduz o erro quadrático em cerca de 15 % (1 dia) e 17 % (3 dias).
- O clima ERA5 ajuda as árvores mais do que a rede. O XGBoost enriquecido reduz o erro em mediana 8,9 %, sem piorar nenhuma estação. A LSTM com 1 semente é inconstante (1,4 % a 1 dia e 2,6 % a 3 dias).
- No XGBoost, o clima responde por 42–45 % da importância total.
- Todos os modelos subestimam as cheias, a persistência também. A chuva futura não está nas entradas.

Os resultados com 10 sementes e a comparação com a GRU serão acrescentados aqui quando as execuções terminarem.

## Limitações

- O ERA5 é uma reanálise. Em operação, a chuva futura viria de previsão meteorológica, o que tende a piorar o ganho do clima.
- Poucas estações e séries com lacunas longas (E-8, E-12 e E-7 chegam a ter buracos de mais de 1000 dias).
- Com 1 semente, diferenças pequenas entre modelos não permitem concluir. O notebook de 10 sementes existe para isso.
- Os limites do diagnóstico de *overfitting*/*underfitting* (`LIM_SUBAJUSTE = 0,10`, `LIM_SOBREAJUSTE = 0,15`) são heurísticos.
