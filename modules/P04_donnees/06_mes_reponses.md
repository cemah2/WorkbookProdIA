# P04 · Mes réponses

> Ta copie personnelle (`mon_travail/P04_donnees/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`.

## P04.1 — Lignes ou colonnes ?

a)
b)
c)
d)
e)
f)

## P04.2 — La mémoire d'un `DataFrame`

a)
b)
c) 1) … 2) … 3) … 4) …
d)

## P04.3 — Prédire le résultat d'une requête

| Requête | Ma prédiction | Résultat de DuckDB |
|---|---|---|
| a) | | |
| b) | | |
| c) | | |
| d) | | |
| e) | | |
| f) | | |

## P04.4 — Lire un plan d'exécution

a)
b)
c)
d)
e)

## P04.5 — pandas, Polars, DuckDB ou PostgreSQL ?

a) 1) … 2) … 3) … 4) … 5) …
b)
c)

## P04.6 — Valider et versionner

a)
b) 1) … 2) … 3) … 4) … 5) … 6) …
c)

## P04.7 à P04.14 — Katas

Résultat de `python -m pytest modules/P04_donnees -q` (le bilan) :

```text

```

Ce que j'ai appris en corrigeant P04.13 et P04.14 (les bugs trouvés, en une phrase chacun) :

## P04.15 — CSV ou Parquet ; DuckDB et Polars sur les fichiers

**Prédictions 🔮** (écrites avant de mesurer) : B1 1) … 2) … 3) … ; C1 …

| Mesure 📏 | Génération (2 vCPU) | Ma VM `dev` |
|---|---|---|
| `read_csv`, `ts` en texte | 1,25 s | |
| `read_csv`, `parse_dates=["ts"]` | 4,33 s | |
| `read_csv`, `engine="pyarrow"` | 0,26 s | |
| taille CSV / Parquet snappy / Parquet zstd | 105,1 / 33,0 / 26,4 Mio | |
| `read_parquet` (tout) | 0,08 s | |
| une colonne : CSV / Parquet | 0,34 s / 0,011 s | |
| DuckDB : CSV / Parquet | 0,215 s / 0,015 s | |
| Polars paresseux : CSV / Parquet | 0,140 s / 0,045 s | |

Ce qui explique les écarts (trois phrases) :

Mes requêtes de l'étape C3, et leurs résultats :

```sql

```

Le plan de l'étape D2 (la ligne des colonnes converties) :

## P04.16 — Valider, puis charger le journal dans PostgreSQL

Résumé de la validation (étape E1) :

```text

```

Réponses de l'étape E2 : 1) … 2) … 3) …

Refus de la clé primaire (F4) :

| Plan (F5) | Nœud principal | `Execution Time` |
|---|---|---|
| sans index | | |
| avec l'index `events_line_ts` | | |

Lignes de `events_clean`, et les trois refus de l'étape F6 :

## P04.17 — Versionner les données avec DVC et Garage

`data/raw.dvc` (version 1) et l'empreinte de `events.csv` :

Prédiction 🔮 de l'étape G10, sortie de `dvc push`, et explication :

`git ls-files` du projet `trivision-data` :

Ma fiche des données (ou le lien vers le `README.md` du projet) :

## P04.18 à P04.20 — Entretiens

Mes points clés, après m'être enregistré (et ce que j'ai oublié par rapport à la réponse modèle) :

- P04.18 :
- P04.19 :
- P04.20 :
