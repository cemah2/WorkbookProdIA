# P13 · Mes réponses

> Ta copie personnelle (`mon_travail/P13_keras_tf_jax/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`. Note chaque 🔮 **avant** la mesure.

## P13.1 — Quel framework, pour quoi ?

a) (1) … (2) … (3) … (4) …
b) (1) vrai / faux, parce que … (2) … (3) … (4) …

## P13.2 — Lire un modèle Keras

a) et b)

| couche | forme de sortie | paramètres |
|---|---|---|
| `Conv2D(8, 3, padding="same")` | | |
| `BatchNormalization()` | | |
| `MaxPooling2D(2)` | | |
| `Conv2D(16, 3)` | | |
| `GlobalAveragePooling2D()` | | |
| `Dense(10)` | | |

Total : … ; non entraînables : … (ce sont : …)
c)
d)

## P13.3 — `compile`, `fit`, callbacks et `tf.data`

a)
b) Arrêt après l'epoch … ; poids gardés : ceux de l'epoch …
c)
d)
e)
f)

## P13.4 — JAX : pur ou pas ?

a) Affiche : … ; parce que …
b)
c)
d)
e)
f)

## P13.5 — Traduire d'un framework à l'autre

a)
```python

```
b) Forme : … ; obtenue par : …
c) Forme : … ; obtenue par : …
d)
e)
```python

```
`params` contient : …

## P13.6 à P13.9 — Katas

Résultat de `python -m pytest modules/P13_keras_tf_jax/tests -q` : …
Ce qui m'a bloqué, et comment je m'en suis sorti : …

## P13.10 — TriVision en Keras 3 : PyTorch, JAX, export LiteRT

A : versions affichées : … ; images : …
B : `conv1` : … paramètres, parce que … ; `bn1` : … dont … entraînables ; non entraînables du modèle : …
**C1. 🔮 Prédictions** (avant) : (a) … (b) …
C, mesures : meilleure epoch … ; val accuracy … ; pourquoi 94 701 paramètres et non 94 694 : …
**E1. 🔮 Prédictions** (avant) : (a) … (b) …
E, mesures : classes identiques … / 378 ; écart maximal des logits : …
**F1. 🔮 Prédictions** (avant) : (a) … fois plus petit (b) … images (c) … ms
F, mesures : SavedModel par défaut, entre deux appels : … ; avec `ExportArchive` : …

| fichier | taille (ko) | accuracy | même classe que Keras | ms par image (2 threads) | ms par image (1 thread) |
|---|---|---|---|---|---|
| `trivision_fp32.tflite` | | | | | |
| `trivision_int8_dynamic.tflite` | | | | | |
| `trivision_int8_static.tflite` | | | | | |

**G1. 🔮 Prédiction** (avant) : `jit` accélère … fois
G, mesures : sans `jit` … ms, avec … ms (premier appel … ms) ; accuracy du réseau : … ; les images en tête des gradients : …

## P13.11 — Un modèle, trois backends

**D1. 🔮 Prédictions** (avant) : (a) classement : … (b) … (c) …

| backend | 1re epoch (s) | epoch médiane (s) | meilleure val accuracy (epoch) | `model(x, training=False)` (ms) | `predict_on_batch` (ms) |
|---|---|---|---|---|---|
| PyTorch | | | | | |
| JAX | | | | | |
| TensorFlow | | | | | |

Conclusion (trois lignes) : …

## P13.12 à P13.14 — Entretiens

P13.12 — mes points clés : …
P13.13 — mes points clés : …
P13.14 — mes points clés : …
