# f1-ml
Estudos sobre machine learning usando os dados da Fórmula 1

Pergunta da primeira versão: **"o piloto X vai terminar no pódio?"** (sim/não), com dados de 2014 em diante.

## Como rodar

```bash
sudo apt install python3.12-venv    # só na primeira vez, no Ubuntu
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab notebooks/
```

## Previsão do fim de semana

Depois da classificação (a Jolpica leva algumas horas para publicar), com os dados de `data/` já gerados pelos notebooks 01 e 02:

```bash
.venv/bin/python prever.py              # próximo GP da temporada atual
.venv/bin/python prever.py 2026 22      # um GP específico: temporada e rodada
.venv/bin/python test_prever.py         # confere que o script calcula as features igual ao notebook 02
```

O script mostra a chance de pódio de cada piloto e os dois fatores que mais pesaram (SHAP). O grid usado é a posição na
classificação, sem as punições de grid.

## Roteiro

Cada etapa vira um notebook numerado em `notebooks/`.

- [x] 1. Ambiente: venv, bibliotecas, cache do FastF1 (`00_ambiente`)
- [x] 2. Coleta: resultados de corrida e da classificação de 2014 a 2025 via Jolpica-F1 (`01_coleta`, gera `data/`)
- [x] 3. Tabela de treino: uma linha por piloto por corrida, com as features e o alvo (pódio 1/0), usando só informação disponível antes da largada (`02_tabela_treino`)
- [x] 4. Baseline sem ML: "quem larga no top 3 vai ao pódio" (`03_baseline`)
- [x] 5. Modelos: Regressão Logística e Random Forest (`04_modelos`)
- [ ] 6. Avaliação com divisão por tempo (treino 2014–2023, teste 2024–2025): acurácia, precisão e recall, comparando com a baseline (`05_avaliacao`: validação temporal e calibração feitas). No fim, um exame final com a temporada de 2026, coletada à parte e nunca usada antes
- [ ] 7. Melhorias: novas features, LightGBM/XGBoost, SHAP e um script de previsão para o fim de semana do GP
