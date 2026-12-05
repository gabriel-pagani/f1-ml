"""Previsão de pódio para um GP, depois da classificação.

Uso:
    .venv/bin/python prever.py                 # próximo GP da temporada atual
    .venv/bin/python prever.py 2026 22         # um GP específico (temporada, rodada)

Num notebook (ex.: Kaggle), colando o arquivo numa célula: entre antes na pasta que tem data/
(os.chdir) e, para escolher o GP, chame main(2026, 22) numa célula seguinte.

O que ele faz:
    1. lê o histórico 2014–2025 de data/ (gerado pelo notebook 01_coleta);
    2. baixa da Jolpica a temporada escolhida até a corrida anterior e a classificação do GP;
    3. calcula as features do mesmo jeito que o notebook 02_tabela_treino (só com o passado);
    4. treina a random forest escolhida na etapa 6 com 2014–2025 e mostra a chance de pódio de
       cada piloto, com os dois motivos que mais pesaram (SHAP).

O modelo nunca treina com a temporada de 2026: ela fica reservada para o exame final.
"""
import sys
import time
from datetime import date
from pathlib import Path

import fastf1
import pandas as pd
import shap
from fastf1.ergast import Ergast
from fastf1.exceptions import ErgastInvalidRequestError
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

# Pasta do projeto: a do próprio arquivo. Colado numa célula de notebook, __file__ não existe,
# e aí vale a pasta atual (os.chdir para a pasta que tem data/).
PASTA = Path(__file__).parent if '__file__' in globals() else Path.cwd()
PASTA_DADOS = PASTA / 'data'
ULTIMA_TEMPORADA_TREINO = 2025

FEATURES = ['grid', 'quali_pos', 'media_pos_ult3', 'podios_ult5',
            'equipe_media_pos_ult5', 'circuito_media_pos', 'circuito_corridas']
NOMES = {'grid': 'grid', 'quali_pos': 'classificação', 'media_pos_ult3': 'fase recente',
         'podios_ult5': 'pódios recentes', 'equipe_media_pos_ult5': 'equipe',
         'circuito_media_pos': 'histórico na pista', 'circuito_corridas': 'experiência na pista'}


# ---------------------------------------------------------------------------
# Features: a mesma receita do notebook 02_tabela_treino, numa função só.
# test_prever.py confere que o resultado é idêntico ao data/tabela_treino.csv.
# ---------------------------------------------------------------------------
def montar_tabela(corridas, classificacao):
    """Uma linha por piloto por corrida, com as features (só passado) e o alvo.

    Linhas com position vazia (o GP a prever) recebem features normalmente: o shift(1)
    garante que cada linha só enxerga corridas anteriores.
    """
    tabela = corridas[['season', 'round', 'raceDate', 'circuitId', 'driverId', 'driverCode',
                       'constructorId', 'grid', 'position']].copy()
    tabela = tabela.sort_values(['raceDate', 'position']).reset_index(drop=True)
    tabela['podio'] = (tabela['position'] <= 3).astype(int)

    # grid 0 = largou do pit lane (ou não largou): vai para o último lugar
    pilotos_na_corrida = tabela.groupby(['season', 'round'])['grid'].transform('size')
    tabela['grid'] = tabela['grid'].mask(tabela['grid'] == 0, pilotos_na_corrida)

    tabela = tabela.merge(
        classificacao[['season', 'round', 'driverId', 'position']].rename(columns={'position': 'quali_pos'}),
        on=['season', 'round', 'driverId'], how='left')

    por_piloto = tabela.groupby('driverId')
    tabela['media_pos_ult3'] = por_piloto['position'].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    tabela['podios_ult5'] = por_piloto['podio'].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())

    # Equipe: primeiro uma linha por equipe por corrida, depois o shift (senão um carro enxerga o outro)
    equipe = (tabela.groupby(['constructorId', 'raceDate'], as_index=False)['position'].mean()
                    .sort_values('raceDate'))
    equipe['equipe_media_pos_ult5'] = (equipe.groupby('constructorId')['position']
                                             .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean()))
    tabela = tabela.merge(equipe[['constructorId', 'raceDate', 'equipe_media_pos_ult5']],
                          on=['constructorId', 'raceDate'], how='left')

    por_piloto_circuito = tabela.groupby(['driverId', 'circuitId'])
    tabela['circuito_media_pos'] = por_piloto_circuito['position'].transform(lambda s: s.shift(1).expanding().mean())
    tabela['circuito_corridas'] = por_piloto_circuito.cumcount()
    return tabela


# ---------------------------------------------------------------------------
# Coleta da temporada em andamento. Diferente do notebook 01, aqui NÃO buscamos primeiro
# no cache em modo offline: a temporada ainda muda a cada GP e precisamos do dado novo.
# ---------------------------------------------------------------------------
def pedir(metodo, **parametros):
    """Chama a API; se ela recusar por excesso de pedidos (429), espera 60 s e tenta de novo."""
    for _ in range(10):
        try:
            return metodo(**parametros)
        except ErgastInvalidRequestError as erro:
            if 'Too Many Requests' not in str(erro):
                raise
            print('API pediu calma (429). Esperando 60 s...')
            time.sleep(60)
    raise RuntimeError('A API recusou 10 vezes seguidas; tente mais tarde.')


def baixar(metodo, **filtros):
    """Todas as páginas de uma consulta, com os dados da corrida em cada linha (igual ao notebook 01)."""
    primeira = pedir(metodo, limit=100, **filtros)
    tabelas = []
    for offset in range(0, primeira.total_results, 100):
        pagina = primeira if offset == 0 else pedir(metodo, limit=100, offset=offset, **filtros)
        for (_, corrida), resultados in zip(pagina.description.iterrows(), pagina.content):
            # Colunas totalmente vazias (ex.: Q3 de quem caiu no Q1) saem antes de juntar: o pandas avisa
            # que vai mudar o tratamento delas no concat. Depois de juntar, elas voltam como vazias.
            resultados = resultados.dropna(axis=1, how='all')
            tabelas.append(resultados.assign(season=corrida['season'], round=corrida['round'],
                                             raceName=corrida['raceName'], raceDate=corrida['raceDate'],
                                             circuitId=corrida['circuitId']))
    return pd.concat(tabelas, ignore_index=True) if tabelas else pd.DataFrame()


def proximo_gp(ano):
    """Rodada do primeiro GP da temporada cuja corrida ainda não aconteceu (None se a temporada acabou)."""
    calendario = fastf1.get_event_schedule(ano, include_testing=False)
    futuros = calendario[calendario['EventDate'].dt.date >= date.today()]
    return None if futuros.empty else int(futuros.iloc[0]['RoundNumber'])


# ---------------------------------------------------------------------------
# Quando não dá para prever, main() só imprime o motivo e volta (em vez de sys.exit), para não aparecer
# como erro vermelho num notebook.
def main(ano=None, rodada=None):
    ano = ano or date.today().year
    if ano <= ULTIMA_TEMPORADA_TREINO:
        print(f'{ano} faz parte do treino; o script serve para GPs depois de {ULTIMA_TEMPORADA_TREINO}.')
        return

    (PASTA / 'cache').mkdir(exist_ok=True)   # o FastF1 exige que a pasta já exista (num clone novo, não existe)
    fastf1.Cache.configure(cache_dir=PASTA / 'cache')
    fastf1.set_log_level('ERROR')
    ergast = Ergast()

    rodada = rodada or proximo_gp(ano)
    if rodada is None:
        print(f'A temporada {ano} já terminou. Escolha a rodada: prever.py {ano} <rodada> ou main({ano}, <rodada>).')
        return

    arquivos = [PASTA_DADOS / 'corridas.csv', PASTA_DADOS / 'classificacao.csv']
    if not all(a.exists() for a in arquivos):
        print(f'Faltam os dados históricos em {PASTA_DADOS}. Rode antes o notebook 01_coleta.')
        return
    corridas = pd.read_csv(arquivos[0], parse_dates=['raceDate'])
    classificacao = pd.read_csv(arquivos[1])

    # A temporada atual até a corrida anterior + a classificação do GP a prever
    corridas_ano = baixar(ergast.get_race_results, season=ano)
    if not corridas_ano.empty:
        corridas_ano = corridas_ano[corridas_ano['round'] < rodada]
    quali_ano = baixar(ergast.get_qualifying_results, season=ano)
    quali_gp = quali_ano[quali_ano['round'] == rodada] if not quali_ano.empty else quali_ano
    if quali_gp.empty:
        print(f'A classificação de {ano}, rodada {rodada}, ainda não está na Jolpica. '
              'Ela costuma aparecer algumas horas depois da sessão.')
        return

    # O GP a prever entra como linhas sem resultado. O grid oficial só sai perto da largada, então usamos
    # a posição na classificação.
    # ponytail: ignora punições de grid (troca de motor etc.); quem for punido aparece mais à frente do que larga.
    gp = quali_gp.assign(grid=quali_gp['position'], position=float('nan'))

    tabela = montar_tabela(pd.concat([corridas, corridas_ano, gp], ignore_index=True),
                           pd.concat([classificacao, quali_ano], ignore_index=True))
    treino = tabela[tabela['season'] <= ULTIMA_TEMPORADA_TREINO]
    alvo = tabela[(tabela['season'] == ano) & (tabela['round'] == rodada)].copy()

    # A random forest escolhida pela validação na etapa 6, treinada com 2014–2025
    modelo = make_pipeline(
        SimpleImputer(strategy='median'),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=100, random_state=42, n_jobs=-1),
    ).fit(treino[FEATURES], treino['podio'])
    alvo['prob'] = modelo.predict_proba(alvo[FEATURES])[:, 1]

    # Os dois empurrões (SHAP) mais fortes de cada piloto, em pontos percentuais
    X = pd.DataFrame(modelo[0].transform(alvo[FEATURES]), columns=FEATURES, index=alvo.index)
    empurroes = pd.DataFrame(shap.TreeExplainer(modelo[-1])(X)[..., 1].values, columns=FEATURES, index=alvo.index)
    alvo['motivos'] = [
        ', '.join(f'{NOMES[f]} {linha[f] * 100:+.0f}' for f in linha.abs().nlargest(2).index)
        for _, linha in empurroes.iterrows()
    ]

    alvo = alvo.sort_values('prob', ascending=False).reset_index(drop=True)
    alvo['aposta'] = ['🏆' if i < 3 else '' for i in range(len(alvo))]

    print(f"\n{quali_gp['raceName'].iloc[0]} {ano} (rodada {rodada}): chance de pódio\n")
    print(f"{'':2} {'piloto':6} {'grid':>4}  {'chance':>6}  principais motivos")
    for _, l in alvo.iterrows():
        print(f"{l['aposta']:2} {l['driverCode']:6} {int(l['grid']):>4}  {l['prob']:>6.0%}  {l['motivos']}")
    print('\nGrid = posição na classificação (punições de grid não entram). '
          'Motivos em pontos percentuais, a partir da chance média de 15%.')


if __name__ == '__main__':
    # Números da linha de comando (prever.py 2026 22). Num notebook, sys.argv traz argumentos do
    # Jupyter (como '-f kernel.json'); como não são números, ficam de fora.
    main(*[int(a) for a in sys.argv[1:] if a.isdigit()])
