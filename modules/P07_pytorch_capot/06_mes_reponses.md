# P07 · Mes réponses

> Ta copie personnelle (`mon_travail/P07_pytorch_capot/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`.

## P07.1 — Vue ou copie, forme et pas

| | Expression | Forme | Pas | Décalage | Vue ou copie ? |
|---|---|---|---|---|---|
| a | `x[1]` | | | | |
| b | `x[:, 1:, ::2]` | | | | |
| c | `x.permute(2, 0, 1)` | | | | |
| d | `x.permute(2, 0, 1).reshape(4, 6)` | | | | |
| e | `x.reshape(6, 4)` | | | | |
| f | `x[..., [0, 3]]` | | | | |
| g | `x.unsqueeze(1)` | | | | |
| h | `x[0].t().contiguous()` | | | | |

i)

## P07.2 — Quel type pour quel usage ?

a)
b)
c)
d)
e)
f)

## P07.3 — Lire un graphe d'autograd

a)
b)
c)
d)
e)
f)

## P07.4 — Couper le graphe : quel outil ?

| Situation | Outil(s) | Pourquoi |
|---|---|---|
| a) validation | | |
| b) mise à jour à la main | | |
| c) API de prédiction | | |
| d) liste des losses | | |
| e) professeur gelé | | |
| f) histogramme d'activations | | |

## P07.5 — Quel hook pour quel besoin ?

a)
b)
c)
d)
e)
f)
g)

## P07.6 — Ce que contient un module

a)
b)
c)
d)
e)
f)

## P07.7 à P07.12 — Katas

> Le code va dans `katas/`. Note ici ce qui t'a bloqué, et ce que tu as appris.

## P07.13 — L'opération en place qui casse l'autograd

| Fonction | Nœud cité par le message | Ce qu'il avait gardé | Opération qui l'a écrasé | Correction |
|---|---|---|---|---|
| `softmax_rows` | | | | |
| `sparse_gate` | | | | |

## P07.14 — Le `zero_grad` oublié

Évolution des losses (bogué) :

Explication :

## P07.15 — La page « Tensor Views »

a)
b)
c)
d)
e)

## P07.16 — Sous le capot des tenseurs (lab)

### Étape B

B1 : position de `x[:, 1][2]` : … ; de `x[1:, 2:][1, 0]` : … ; le pas 0 de `expand` : …

B2 (prédictions **avant** l'exécution) :

| | Code | Prédiction (`x` changé ?) | Résultat | Règle qui m'a manqué |
|---|---|---|---|---|
| a | `y = x[0]` | | | |
| b | `y = x.t()` | | | |
| c | `y = x.reshape(3, 2)` | | | |
| d | `y = x.t().reshape(6)` | | | |
| e | `y = x[:, [0, 2]]` | | | |
| f | `y = x[x > 2]` | | | |
| g | `y = x.detach()` | | | |
| h | `y = x.clone()` | | | |
| i | `y = x.flatten()` | | | |
| j | `y = x.to(torch.float32)` | | | |
| k | `t = torch.from_numpy(a)` | | | |
| l | `t = torch.tensor(a)` | | | |

### Étape C

Prédictions : rapport `x + x.t()` / `x + x` = … ; rapport `a @ b.t()` / `a @ b` = …

| Opération | Ma mesure |
|---|---|
| `x + x` | |
| `x + x.t()` | |
| `x.clone()` | |
| `x.t().contiguous()` | |
| `x.contiguous()` | |
| `x.sum(dim=1)` | |
| `x.sum(dim=0)` | |
| `a @ b` | |
| `a @ b.t()` | |

(a)
(b)
(c)

### Étape D

Prédiction (bfloat16 et float16 contre float32, sur ma VM) :

Jeux d'instructions de mon processeur :

| Type | Durée (ms) | GFLOP/s | Erreur relative |
|---|---|---|---|
| float64 | | | |
| float32 | | | |
| bfloat16 | | | |
| float16 | | | |

Addition répétée : float32 … ; bfloat16 … ; float16 …

(a)
(b)
(c)

### Étape E

Prédictions : la plus rapide : … ; activations gardées (256 / 1024) : …

| Lot | Façon | Durée (ms) | Activations gardées |
|---|---|---|---|
| 256 | autograd actif | | |
| 256 | `no_grad` | | |
| 256 | `inference_mode` | | |
| 1024 | autograd actif | | |
| 1024 | `no_grad` | | |
| 1024 | `inference_mode` | | |

(a)
(b) le calcul des 9,0 Mio :
(c)

### Étape F

Prédiction (part de zéros après la ReLU `3`, gradients) :

Sortie de `inspect_mlp.py` avec mes katas :

```text

```

(a)
(b)
(c)
(d)

## P07.17 à P07.19 — Entretiens

> Après t'être enregistré (ou entraîné à voix haute), note ce que tu as oublié par rapport à la réponse modèle.

- P07.17 :
- P07.18 :
- P07.19 :
