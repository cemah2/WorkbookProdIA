# P08 · Mes réponses

> Ta copie personnelle (`mon_travail/P08_boucle_entrainement/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`.

## P08.1 — Ce que fait un `DataLoader`

a)
b)
c)
d)

## P08.2 — Workers : vrai ou faux ?

| | Vrai ou faux | Justification |
|---|---|---|
| a | | |
| b | | |
| c | | |
| d | | |
| e | | |
| f | | |

## P08.3 — Une boucle qui ment

| Problème (ligne) | Conséquence | Correction |
|---|---|---|
| 1. | | |
| 2. | | |
| 3. | | |
| 4. | | |

## P08.4 — Ce qui manque au checkpoint

a)
- optimiseur :
- planning :
- générateurs :
- early stopping :

b)
c)

## P08.5 — Diagnostiquer d'après les symptômes

| Cas | Première hypothèse | Premier contrôle | Résultat qui la confirmerait |
|---|---|---|---|
| a | | | |
| b | | | |
| c | | | |
| d | | | |
| e | | | |
| f | | | |

## P08.6 — Tester, et choisir un dataset

a)
b)
c)
d)
e)

## P08.7 à P08.11 — Katas

Pour chaque kata : ce qui t'a bloqué, ce que tu as appris, et la sortie de `pytest`.

- P08.7 :
- P08.8 :
- P08.9 :
- P08.10 :
- P08.11 :

## P08.12 à P08.16 — Débogage

| Exercice | Symptôme observé | Cause | Correction |
|---|---|---|---|
| P08.12 | | | |
| P08.13 | | | |
| P08.14 | | | |
| P08.15 | | | |
| P08.16 | | | |

P08.16, le calcul du learning rate ($\lambda_{\max}$, limite, valeur choisie) :

## P08.17 — Fashion-MNIST, entraîné comme un professionnel

**Étape B** (ce que j'ai vérifié sur `batch.png`) :

**Étape C**
- 🔮 prédictions (avant) : loss initiale = … ; nombre de pas = …
- sortie de `sanity.py` :
- sortie de `pytest test_fmnist.py` :
- C3 (modèle cassé) : quel contrôle le voit, lequel non, pourquoi :

**Étape D**
- 🔮 prédiction (avant) : décennie de la suggestion = … ; meilleur des trois = …
- suggestion de mon range test :

| Learning rate | `train_loss` de l'epoch 1 | `val_acc` | Durée d'une epoch |
|---|---|---|---|
| $s/10$ = | | | |
| $s$ = | | | |
| $10\,s$ = | | | |

Conclusion :

**Étape E**

| Mesure | Ma valeur |
|---|---|
| durée d'une epoch | |
| `val_acc` de l'epoch 6 | |
| `test_acc` | |
| `threads` (MLflow) | |

Mon run dans MLflow (capture ou description) :

**Étape F**
- 🔮 prédictions (avant) : (1) … (2) …
- verdicts de `same_weights.py` :
- explication :

## P08.18 — TriVision : les données, puis l'enquête

**Étape G**
- sorties de `check` et de `split` :
- mon avis sur les six images en conflit :
- 🔮 prédictions (avant) : rapport JPEG / cache = … ; les workers aident les JPEG ? … le cache ? …

| Données | `num_workers` | Ma durée |
|---|---|---|
| JPEG | 0 | |
| JPEG | 2 | |
| JPEG | 4 | |
| JPEG | 8 | |
| cache | 0 | |
| cache | 2 | |
| cache | 4 | |
| cache | 8 | |

Conclusion :

**Ma fiche des données de TriVision**

```markdown
# TriVision — images de déchets (TrashNet)
- **Provenance** :
- **Contenu** :
- **Défauts connus** :
- **Usage** :
- **Découpage** :
- **Reproduire** :
```

**Étape H — mon journal d'enquête**

| # | Symptôme | Hypothèse | Contrôle et résultat | Conclusion, correction |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |

Sortie finale de `python mystery_train.py` (epochs 1, 5, 10, 15) :

## P08.19 à P08.21 — Entretiens

Ce que j'ai oublié de dire, par rapport à la réponse modèle :

- P08.19 :
- P08.20 :
- P08.21 :
