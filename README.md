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

## Roteiro

Cada etapa vira um notebook numerado em `notebooks/`.

- [x] 1. Ambiente: venv, bibliotecas, cache do FastF1 (`00_ambiente`)
- [ ] 2. Coleta: resultados, classificação, grid, pilotos, equipes e circuitos de 2014 em diante
- [ ] 3. Tabela de treino: uma linha por piloto por corrida, com as features e o alvo (pódio 1/0), usando só informação disponível antes da largada
- [ ] 4. Baseline sem ML: "quem larga no top 3 vai ao pódio"
- [ ] 5. Modelos: Regressão Logística e Random Forest
- [ ] 6. Avaliação com divisão por tempo (treino 2014–2023, teste 2024–2025): acurácia, precisão e recall, comparando com a baseline
- [ ] 7. Melhorias: novas features, LightGBM/XGBoost, SHAP e um script de previsão para o fim de semana do GP
