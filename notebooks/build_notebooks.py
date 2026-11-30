"""Genere (et execute) le notebook d'exploration : python notebooks/build_notebooks.py"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# 01 - Exploration du dataset CARE to Compare

**Source** : Gück, Roelofs, Faulstich (Fraunhofer IEE), *CARE to Compare: A Real-World Benchmark Dataset for Early
Fault Detection in Wind Turbine Data*, Data 2024, 9, 138. Zenodo, DOI concept 10.5281/zenodo.10958774,
**version 6** (record 15846963, juillet 2025, labels corrigés). Licence CC BY-SA 4.0.

Les CSV sont lus directement dans le zip (`python -m windcare ingest`) et convertis en parquet en ne gardant que les
**moyennes 10 min (Avg)** : les auteurs signalent des Min / Max / Std impossibles (Std supérieur au maximum possible,
Min > Avg, Max < Avg, statistiques nulles)."""),
    code("""import sys; sys.path.insert(0, '..')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from windcare.data.loader import load_events, load_event, load_catalog
from windcare.reporting import figures  # style graphique commun
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
S = figures.SERIES
ev = load_events()
ev.head()"""),
    md("## 1. Vue d'ensemble : 95 jeux de données, 36 turbines, 3 parcs"),
    code("""tab = ev.groupby(['farm', 'event_label']).agg(
    evenements=('event_id', 'size'), turbines=('asset_id', 'nunique'), capteurs_avg=('n_sensors', 'first'),
    jours_apprentissage=('train_days', 'mean'), jours_prediction=('pred_days', 'mean'),
    jours_fenetre=('n_event', lambda s: s.mean() / 144), normal_train=('normal_frac_train', 'mean'),
    normal_pred=('normal_frac_pred', 'mean'), nan=('nan_frac', 'mean')).round(2)
tab"""),
    code("""print('Total :', len(ev), 'jeux,', ev.asset_id.nunique() if False else ev.groupby('farm').asset_id.nunique().sum(), 'turbines,',
      round(ev.n_rows.sum() / 144 / 365.25, 1), "annees de mesures a 10 min")
print(ev.event_label.value_counts().to_dict())"""),
    md("""**Lecture** : chaque jeu contient environ un an d'apprentissage puis une période de prédiction de quelques jours à
plusieurs semaines. La fenêtre d'événement (anomalie avant panne, ou période normale de contrôle) est incluse dans la
prédiction. Le dataset est équilibré **en nombre d'événements** mais pas dans le temps : l'anomalie ne couvre qu'une
petite part des points, d'où une évaluation par événement (score CARE) et non ligne par ligne."""),
    code("""figures.fig_dataset()
from IPython.display import Image; Image('../reports/figures/01_dataset.png')"""),
    md("""## 2. Statuts de fonctionnement
Statuts 0 (production normale) et 2 (ralenti) = normal ; 1 bridage, 3 maintenance, 4 arrêt, 5 autre.
Pour le parc A, les statuts sont dérivés du journal de pannes EDP : ils marquent souvent la période de l'anomalie
elle-même comme anormale (note des auteurs). On les utilise pour filtrer l'apprentissage, et on les ignore pour
évaluer les événements d'anomalie du parc A."""),
    code("""rows = []
for eid in ev.event_id:
    e = load_event(int(eid), columns=['id', 'status_type_id', 'is_train'])
    vc = e.df.groupby('is_train').status_type_id.value_counts(normalize=True).rename('part').reset_index()
    vc['farm'] = e.farm; vc['label'] = e.label; rows.append(vc)
st = pd.concat(rows)
st['periode'] = np.where(st.is_train, 'apprentissage', 'prediction')
(st.groupby(['farm', 'label', 'periode', 'status_type_id']).part.mean().unstack().fillna(0) * 100).round(1)"""),
    md("## 3. Pourquoi un modèle de comportement normal : tout dépend du vent"),
    code("""e = load_event(34)  # parc B, 'high temperature in transformer cell'
cat = load_catalog('B').set_index('sensor_name')
wind, power, temp = 'wind_speed_61', 'power_62', 'sensor_47'
print(cat.loc[[wind, power, temp], ['description', 'unit', 'role', 'subsystem']])
tr = e.train[e.normal_mask()[e.df.is_train]].sample(15000, random_state=0)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].scatter(tr[wind], tr[power], s=2, alpha=.25, color=S[0]); ax[0].set_xlabel('vent (m/s)'); ax[0].set_ylabel('puissance (kW, anonymisee)')
ax[0].set_title('Courbe de puissance (apprentissage, statut normal)')
ax[1].scatter(tr[power], tr[temp], s=2, alpha=.25, color=S[0]); ax[1].set_xlabel('puissance'); ax[1].set_ylabel('degC')
ax[1].set_title('Temperature cellule transformateur vs puissance'); plt.tight_layout()"""),
    md("""La température d'un composant suit la charge (puissance) et la température extérieure. Une alerte sur la valeur
brute déclencherait à chaque coup de vent ; on prédit donc la valeur **attendue** compte tenu des conditions
d'exploitation, et on surveille l'**écart** (résidu)."""),
    code("""p = e.pred
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.axvspan(e.start, e.end, color='#ebe9e3', zorder=0, label="fenetre d'anomalie (journal)")
ax.plot(p.time_stamp, p[temp].rolling(36, min_periods=1).mean(), color=S[0], lw=1.4, label='temperature cellule transfo (moy. 6 h)')
ax.axvline(e.end, color='#0b0b0b', lw=1); ax.legend(loc='upper left'); ax.set_title('Evenement 34 : periode de prediction')"""),
    md("## 4. Capteurs : rôles, sous-systèmes, valeurs manquantes, redondance"),
    code("""cats = pd.concat([load_catalog(f).assign(farm=f) for f in 'ABC'], ignore_index=True)
pd.crosstab(cats.subsystem_label, cats.farm)"""),
    code("""pd.crosstab(cats.role, cats.farm)"""),
    code("""e = load_event(int(ev[ev.farm == 'C'].event_id.iloc[0]))
X = e.train[e.sensors]
nan = X.isna().mean().sort_values(ascending=False)
const = X.nunique() <= 1
C = X.loc[:, ~const].sample(20000, random_state=0).corr().abs().to_numpy()
iu = np.triu_indices_from(C, 1)
print(f"Parc C, evenement {e.event_id} : {len(e.sensors)} capteurs Avg, {int(const.sum())} constants,"
      f" {(nan > .2).sum()} avec >20 % de NaN, {(C[iu] > .95).sum()} paires |r| > 0.95, {(C[iu] > .995).sum()} paires |r| > 0.995")"""),
    md("""**Conséquence pour le prétraitement** : on retire les capteurs constants, trop incomplets ou cumulatifs
(compteurs), on convertit les angles en (sin, cos), on supprime les doublons quasi parfaits, puis on plafonne à
100 variables par classification hiérarchique sur la corrélation (un représentant par groupe). C'est ce qui
ramène les 238 capteurs Avg du parc C à une dimension gérable."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = HERE / "01_exploration_donnees.ipynb"
ExecutePreprocessor(timeout=1200, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, out)
print("ecrit :", out)
