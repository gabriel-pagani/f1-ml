"""Confere que prever.montar_tabela calcula as features igual ao notebook 02_tabela_treino.

Uso: .venv/bin/python test_prever.py   (precisa dos CSVs de data/, gerados pelos notebooks 01 e 02)
"""
import pandas as pd

from prever import PASTA_DADOS, montar_tabela

corridas = pd.read_csv(PASTA_DADOS / 'corridas.csv', parse_dates=['raceDate'])
classificacao = pd.read_csv(PASTA_DADOS / 'classificacao.csv')
do_notebook = pd.read_csv(PASTA_DADOS / 'tabela_treino.csv', parse_dates=['raceDate'])

do_script = montar_tabela(corridas, classificacao)[do_notebook.columns]
pd.testing.assert_frame_equal(do_script, do_notebook, check_dtype=False)
print('ok: prever.py monta a mesma tabela que o notebook 02')
