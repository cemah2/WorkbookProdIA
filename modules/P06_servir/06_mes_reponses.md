# P06 · Mes réponses

> Ta copie personnelle (`mon_travail/P06_servir/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`.

## P06.1 — Quel format, quel danger ?

a)
b)
c)
d)
e)
f)

## P06.2 — Le bon code de statut

| Situation | Code | Pourquoi |
|---|---|---|
| a) lot valide | | |
| b) 63 pixels | | |
| c) `GET /predict` | | |
| d) `/predcit` | | |
| e) JSON illisible | | |
| f) modèle pas encore chargé | | |
| g) `ZeroDivisionError` | | |
| h) 5 000 requêtes par seconde | | |

i)

## P06.3 — Ce que laisse passer un schéma

| Corps | 200 ou 422 | Valeurs reçues par l'endpoint |
|---|---|---|
| a) | | |
| b) | | |
| c) | | |
| d) | | |
| e) | | |
| f) | | |
| g) | | |

h)

```python

```

## P06.4 — Démarrage, santé et version

a)
b)
c)
d)
e)
f)

## P06.5 — Percentiles, loi de Little et workers

a) moyenne = … ms ; p50 = … ms ; p90 = … ms ;
b)
c)
d) 1 worker : … req/s ; 4 workers : … ; 8 workers : …
e)
f)

## P06.6 — En ligne ou par lots ?

a)
b)
c)
d)
e)
f)

## P06.7 à P06.12 — Katas

> Le code est dans `katas/`. Note ici ce qui t'a bloqué, et ce que tu as appris.

## P06.13 — L'API conteneurisée sur la VM `services`

Sortie de `export_model.py` :

```text

```

Réponses de l'étape B4 (`/health`, une prédiction, une erreur 422) :

```text

```

Taille de mon image (`docker images trivision-api`) :

`docker compose ps` sur `services` :

```text

```

`bench_latency.py` par le tunnel `services-api` :

```text

```

`/health` après le retour arrière, puis après le retour en avant (étape F4) :

```text

```

Pourquoi l'étiquette de l'image porte le numéro de version du modèle (deux phrases) :

## P06.14 — Latence, débit et nombre de workers

**Prédiction 🔮** (écrite avant l'étape E2) :
- de 1 à 2 workers, le débit est multiplié par : a / b / c
- de 2 à 4 workers : a / b

Latence, une requête après l'autre (étape C) :

| Mesure 📏 | p50 | p95 | p99 | débit (images/s) |
|---|---|---|---|---|
| 1 image par requête (C1) | | | | |
| 100 images par requête (C2) | | | | |

Débit selon le nombre de workers (étape E2, 2 cœurs, 16 utilisateurs) :

| Workers | Débit (req/s) | p50 | p95 | p99 | Mémoire (E3) |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 4 | | | | | |

Les quatre débits en images par seconde : C1 = … ; C2 = … ; E2 (2 workers) = … ; E4 (par lots) = …

Ce que j'en conclus (trois phrases) :

## P06.15 à P06.17 — Entretiens

> Une ou deux lignes par question : ce que tu as oublié dans ta réponse à voix haute, comparée à la réponse modèle.

- P06.15 :
- P06.16 :
- P06.17 :
