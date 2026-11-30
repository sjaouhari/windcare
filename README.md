# WindCARE — Détection précoce de pannes d'éoliennes (CARE to Compare)

PFA IA & Data Science, Sujet 3. Le système apprend le comportement normal de chaque éolienne à partir de ses
données SCADA. Il lève une alerte quand l'écart au comportement attendu devient significatif et durable, puis
désigne les capteurs et sous-systèmes responsables. L'évaluation par événement utilise le score CARE des auteurs
du dataset.

## Démarrage rapide

```bash
pip install -r requirements.txt

python -m windcare download          # 5,5 Go depuis Zenodo (version 6), téléchargement parallèle et reprenable
python -m windcare ingest            # zip -> parquet (moyennes Avg uniquement), ~5 min, aucune extraction
python -m windcare run               # 4 modèles x 95 événements (CPU, ~45 min avec 4 processus)
python -m windcare tune              # choix des réglages de détection sur la moitié "dev" des événements
python -m windcare evaluate --per-model   # score CARE dev / test / tous
python -m windcare ablation          # anonymisation des capteurs, sensibilité des seuils, variables retenues
python -m windcare figures           # figures du rapport -> reports/figures
python -m windcare track             # tout le run dans MLflow (aussi fait automatiquement par chaque etape)
python -m windcare mlflow-ui         # interface MLflow : http://127.0.0.1:5000
python -m windcare load-db           # base (SQLite par défaut, PostgreSQL/TimescaleDB via DATABASE_URL)
python -m windcare serve             # API + interface : http://127.0.0.1:8000  (doc API : /docs)
python -m pytest tests               # tests unitaires (score CARE, détection, prétraitement, API, MLflow)
python notebooks/build_notebooks.py  # notebook d'exploration exécuté
```

Avec Docker (PostgreSQL 16 + TimescaleDB 2.32), une fois `data/` rempli par les étapes ci-dessus :

```bash
docker compose up -d --build db api  # interface sur http://localhost:8000 (WINDCARE_PORT pour changer de port)
docker compose run --rm loader       # ~9 min : 95 événements, 1,7 M scores, alertes, mesures de démonstration
docker compose down                  # arrêt (ajouter -v pour effacer la base)
```

Testé : `measurements` et `scores` deviennent des hypertables TimescaleDB. Le rejeu en flux lit les mesures dans
PostgreSQL et y écrit ses scores (`source = 'live'`), avec la même alerte que le calcul en lot. L'image fige les
versions de l'entraînement (`requirements-docker.txt`, torch 2.10 CPU, Python 3.13) afin que les modèles
sauvegardés se rechargent à l'identique.

## Arborescence

| Chemin | Contenu |
|---|---|
| `config.yaml` | tous les hyperparamètres (prétraitement, détection, modèles, parallélisme) |
| `scripts/download_dataset.py` | téléchargement Zenodo par requêtes HTTP Range parallèles, vérification MD5 |
| `windcare/data/` | ingestion zip → parquet, catalogue des capteurs (rôle, sous-système), chargement |
| `windcare/preprocessing.py` | sélection de variables (domain / blind), angles, compteurs, compression, standardisation |
| `windcare/models/` | NBM : Ridge, LightGBM, autoencodeur (PyTorch), LSTM (PyTorch) |
| `windcare/detection.py` | résidus standardisés → score → seuil → criticité → alerte, capteurs responsables |
| `windcare/evaluation/care.py` | score CARE (réimplémentation fidèle de la définition des auteurs, testée) |
| `windcare/evaluation/evaluate.py` | évaluation par événement, combinaison de scores, recherche de réglages, split dev/test |
| `windcare/pipeline.py` | entraînement par événement en parallèle, sauvegarde des résidus et des modèles |
| `windcare/ablation.py` | études secondaires (anonymisation, sensibilité, choix des capteurs) |
| `windcare/tracking.py` | suivi des expériences MLflow (entraînement, réglage, évaluation, ablations, synthèse) |
| `api/` | FastAPI : frises, capteurs, rejeu en flux (SSE), import CSV, export PDF, base de données |
| `web/` | interface (HTML/CSS/JS + Plotly) : frise par turbine, alertes, capteurs fautifs, résultats |
| `notebooks/` | exploration des données |
| `tests/` | tests unitaires |
| `data/` | `raw/` (zip), `interim/` (parquet), `processed/<run>/` (résidus, modèles, résultats) |

## Méthode

1. **Données** : 95 jeux (A : 22, B : 15, C : 58), 36 turbines, 10 min. Seules les moyennes sont gardées : les
   Min/Max/Std contiennent des valeurs impossibles. Les CSV sont lus dans le zip, sans extraction (≈ 20 Go).
2. **Apprentissage sur le normal** : pour chaque jeu, uniquement les points d'entraînement en statut 0 ou 2.
   Les 20 % les plus récents de l'entraînement servent de validation (séparation temporelle).
3. **Sélection de variables** : retrait des compteurs, des capteurs constants ou trop incomplets et des doublons
   (|r| > 0,995), angles en (sin, cos), plafond de 100 variables par classification hiérarchique (parc C).
4. **Modèles de comportement normal**
   - Ridge et LightGBM (baselines) : températures des composants prédites à partir du contexte (vent, puissance,
     vitesses, pitch, température extérieure) et de ses moyennes glissantes sur 1 h et 6 h.
   - Autoencodeur : reconstruction de toutes les variables retenues à travers un goulot.
   - LSTM : températures prédites à partir des 4 dernières heures de contexte. Le réseau ne voit pas l'historique
     de la cible, il ne peut donc pas « suivre » une dérive.
   - Combinaison : moyenne des scores normalisés par le seuil de chaque modèle.
5. **Détection** : résidus standardisés sur la validation, lissage des résidus signés (dérives lentes),
   agrégation (rms / max / top-k), seuil = quantile du score sur la validation, criticité CARE
   (+1 / −1 en fonctionnement normal) et alerte à 72 pas, soit 12 h d'anomalie nette.
6. **Évaluation** : score CARE par événement. Les réglages de détection sont choisis sur la moitié *dev* (stratifiée
   par parc et par type) ; la moitié *test* n'a servi à aucun choix.

## Résultats

Réglages choisis sur *dev* : lissage des résidus sur 48 h (288 pas), agrégation par le maximum, seuil au quantile
0,98 (autoencodeur : 96 h, quantile 0,95). Alerte à une criticité de 72 (définition CARE).

**Jeu test (46 événements jamais utilisés pour un choix)**

| Modèle | CARE | Couverture | Exactitude | Fiabilité | Précocité | Pannes détectées | Normaux en alerte |
|---|---|---|---|---|---|---|---|
| **Combinaison des 4 scores** | **0,577** | 0,219 | 0,975 | 0,530 | 0,186 | 7 / 22 | 4 / 24 |
| LightGBM | 0,561 | 0,206 | 0,963 | 0,473 | 0,198 | 7 / 22 | 6 / 24 |
| Autoencodeur | 0,561 | 0,358 | 0,818 | 0,539 | 0,271 | 11 / 22 | 9 / 24 |
| LSTM | 0,559 | 0,199 | 0,955 | 0,500 | 0,187 | 7 / 22 | 5 / 24 |
| Ridge (baseline) | 0,518 | 0,151 | 0,969 | 0,345 | 0,158 | 4 / 22 | 5 / 24 |

**Les 95 événements** : combinaison CARE 0,614 (dev 0,642). 21 pannes sur 45 sont détectées, avec une avance moyenne
de 14,2 jours (médiane 6,5). 8 périodes normales sur 50 déclenchent une alerte. Par parc : A 0,656, B 0,586,
C 0,596. Sur le parc B, les avaries de roulement sont signalées de 20 à 61 jours avant la panne. Sur le parc C,
seules 9 pannes sur 27 sont détectées : la plupart sont électriques, de communication ou de pitch, donc peu
visibles dans des moyennes sur 10 minutes.

**Anonymisation des capteurs** (autoencodeur, mêmes réglages) : CARE test 0,561 avec les descriptions, contre
0,575 en mode capteurs anonymes. Les descriptions n'apportent rien à l'autoencodeur, dont la sélection
statistique suffit (les compteurs sont repérés par leur monotonie). En revanche, elles sont indispensables aux
modèles de régression (choix contexte / cibles) et au diagnostic par sous-système.

**Sensibilité** (`ablation_sensitivity.csv`) : le CARE baisse de façon régulière quand le seuil se durcit
(0,614 au quantile 0,98, contre 0,556 au quantile 0,999).

Fichiers : `data/processed/main/care_summary.csv` (par modèle et par split), `care_events.csv` (par événement),
`grid_dev.csv`, `ablation_*.csv`, `feature_selection.csv`, figures dans `reports/figures/`.

### Limites

- Le seuil de criticité (72) fait partie de la définition du score CARE : les variantes de la figure de sensibilité
  ne sont pas comparables à des CARE publiés.
- L'écart dev → test (0,642 → 0,577) reflète le peu d'événements par split (≈ 23 pannes) : un événement de plus
  ou de moins détecté déplace la fiabilité de plusieurs points.
- Les fausses alertes par turbine et par an (4,5 pour la combinaison) sont calculées sur des fenêtres normales
  courtes (≈ 2 ans cumulés) : c'est un ordre de grandeur, pas une mesure d'exploitation.
- Le journal de pannes est incomplet, les capteurs et horodatages sont anonymisés, et chaque type de panne n'a
  que quelques exemples.

## Suivi des expériences (MLflow)

Chaque étape du pipeline enregistre ses résultats dans MLflow (base SQLite `data/mlflow/mlflow.db`, fichiers dans
`data/mlflow/artifacts`, expérience `windcare-main`). `python -m windcare track` enregistre un run déjà calculé
sans rien réentraîner (≈ 1 min pour le run `main`), et `python -m windcare mlflow-ui` ouvre l'interface. Dans
l'interface, choisir le mode **Model training** (en haut à gauche).

| Étape (tag `windcare.stage`) | Runs | Contenu |
|---|---|---|
| `training` | 1 par modèle + 1 enfant par événement (480) | hyperparamètres, `config.yaml`, jeu de données ; par événement : parc, split, variables retenues, durée, courbe `val_loss` par epoch (autoencodeur, LSTM) |
| `tuning` | 1 par combinaison testée sur *dev* (366) | `residual_window`, `aggregation`, `threshold_quantile` → CARE et composantes ; la combinaison retenue porte le tag `windcare.selected = true` |
| `evaluation` | 1 par modèle (6) | réglages de détection ; métriques `dev/…`, `test/…`, `all/…` (CARE, couverture, exactitude, fiabilité, précocité, délai d'alerte, fausses alertes par turbine et par an, CARE par parc) ; détail par événement en CSV |
| `ablation` | 17 | anonymisation (domain / blind), sensibilité des seuils, choix des capteurs |
| `report` | 1 | tableau comparatif sur *test*, réglages retenus, configuration, figures du rapport |

Comparer les modèles : filtrer par ``tags.`windcare.stage` = 'evaluation'``, sélectionner les runs, puis
**Compare**. Le suivi lit les sorties sauvegardées du pipeline plutôt que d'écrire pendant l'entraînement :
l'entraînement tourne dans 4 processus et des écritures simultanées dans une même base SQLite se bloquent.
Relancer une étape remplace ses runs, sans doublons. `--no-track` (ou `tracking.enabled: false` dans
`config.yaml`) désactive l'enregistrement ; `MLFLOW_TRACKING_URI` permet de viser un serveur MLflow distant.
MLflow sert au développement : il n'est pas inclus dans l'image Docker de l'API.

## Démonstration

`python -m windcare serve`, puis ouvrir http://127.0.0.1:8000. Sélectionner par exemple l'événement **#27**
(parc B, avarie de roulement principal : alerte 44 jours avant), **#34** (cellule de transformateur, capteur
fautif identifié) ou **#0** (roulement de génératrice). « Rejouer l'historique » rejoue la période surveillée en
flux : le score et la criticité sont recalculés en direct par le modèle entraîné, l'alerte est levée, et le
bandeau affiche les capteurs responsables. L'export PDF produit un rapport d'une page par événement.

Le rejeu recalcule tout en flux, à partir des mesures brutes de la base (événements de démonstration) ou des
fichiers Parquet. Il reproduit exactement les scores calculés en lot.

**Import d'un fichier (onglet « Importer »)** : choisir la turbine dont le modèle appris doit être appliqué,
déposer un CSV SCADA au format CARE (`;`, `time_stamp`, `status_type_id`, capteurs Avg), puis lancer « Analyser ».
Le fichier `data/exemples/scada_turbine_evenement_34.csv` (également téléchargeable depuis l'interface) contient
5 jours d'historique et la période surveillée de l'événement 34 : réimporté, il donne la même alerte que le calcul
en lot, et désigne la cellule du transformateur. Côté API : `POST /api/events/{id}/score` (fichier) et
`GET /api/events/{id}/sample.csv`.

## Source des données

Gück C., Roelofs C. M. A., Faulstich S. (Fraunhofer IEE), *CARE to Compare: A Real-World Benchmark Dataset for
Early Fault Detection in Wind Turbine Data*, Data 2024, 9(12), 138. Zenodo, DOI 10.5281/zenodo.10958774
(version 6). Licence CC BY-SA 4.0.
