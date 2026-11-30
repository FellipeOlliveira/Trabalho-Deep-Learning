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

1. Instale as dependências:

   ```bash
   pip install pandas numpy scipy scikit-learn xgboost torch matplotlib seaborn openpyxl pyarrow jupyter
   ```

   O `geopandas` só é necessário nos notebooks de enriquecimento.

2. Organize as pastas ao lado dos notebooks:

   ```text
   .
   ├── dados/        # arquivos de entrada brutos (Excel e CSV)
   ├── output/       # saídas dos notebooks (CSV, Parquet, figuras, caches)
   └── *.ipynb
   ```

3. Execute na ordem: preparação (os três primeiros) e depois a modelagem. Os notebooks de modelagem de Moçambique leem `output/mocambique_hidrometricas_diario_clima.csv`.

4. Os notebooks de sementes e de GRU × LSTM × XGBoost têm um **modo rápido** para testar o código em poucos minutos. Ative com a variável de ambiente `NB_RAPIDO=1`. Eles gravam *cache* por divisão (`RETOMAR=True`), então uma execução interrompida continua de onde parou.

   ```bash
   NB_RAPIDO=1 jupyter nbconvert --to notebook --execute previsao_mocambique_gru_lstm_xgboost.ipynb
   ```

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
