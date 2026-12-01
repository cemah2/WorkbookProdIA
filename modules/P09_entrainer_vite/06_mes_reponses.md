# P09 · Mes réponses

> Ta copie personnelle (`mon_travail/P09_entrainer_vite/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`.

## P09.1 — Un chronomètre qui ment

a)

| Défaut | Durée affichée trop grande ou trop petite ? |
|---|---|
| 1. | |
| 2. | |
| 3. | |
| 4. | |

b)
c)
d)

```python

```

## P09.2 — Le GPU qui attend

a)
b)
1.
2.
3.

c)
d)

## P09.3 — Précision mixte : vrai ou faux ?

| | Vrai ou faux | Justification |
|---|---|---|
| a | | |
| b | | |
| c | | |
| d | | |
| e | | |
| f | | |
| g | | |
| h | | |

## P09.4 — Le budget mémoire

a)
b)
c)
d)
e)

## P09.5 — Les symptômes de `torch.compile`

a)
b)
c)
d)
e)

## P09.6 — Placer des opérations sur le roofline

a)

| Opération | FLOPs | Octets | Intensité (FLOP/octet) | Limitée par | Vitesse atteignable |
|---|---|---|---|---|---|
| b) ReLU | | | | | |
| c) linéaire, batch 1 | | | | | |
| c) linéaire, batch 512 | | | | | |
| d) linéaire, batch 512, T4 float16 | | | | | |

e)

## P09.7 à P09.10 — Katas

Pour chaque kata : ce qui t'a bloqué, ce que tu as appris, et la sortie de `pytest`.

- P09.7 :
- P09.8 :
- P09.9 :
- P09.10 :

## P09.11 — Le `DataLoader` qui fait attendre

| Images dans le fichier | Un `dataset[i]` avant correction | Après |
|---|---|---|
| 100 | | |
| 1 000 | | |

Comment grandit le coût d'une epoch :
La cause :
La correction :

## P09.12 — Profiler et accélérer un entraînement sur le homelab

**Étape A** : `nproc` = … ; instructions trouvées par `grep` : …

**Étape B**
- 🔮 prédiction (avant) : la part des données sur ma VM sera …, parce que …
- ligne `per step` du point de départ :
- les trois opérations au plus fort `Self CPU` :
- rapport passe arrière / passe avant des convolutions :
- ce que j'ai vu dans Perfetto (ou dans `trace.png`) :
- conclusion (B5) :

**Étape C**
- 🔮 prédictions (avant) : (1) … (2) … (3) …

**Journal des accélérations** (une ligne par mesure, étapes B à E) :

| Configuration (options) | Attente des données (ms) | Calcul (ms) | Total (ms) | Images/s | Val. accuracy |
|---|---|---|---|---|---|
| départ | | | | | |
| | | | | | |
| | | | | | |
| | | | | | |
| | | | | | |
| | | | | | |
| | | | | | |
| | | | | | |

Configuration retenue et justification (C3) :

**Étape F**
- 🔮 prédictions (avant, F2) : plafond de calcul … ; bande passante … ; point d'équilibre plus grand ou plus petit : …
- sortie de `roofline.py` (lignes `compute ceiling…` et tableau) :
- avec `--threads 1` :
- 🔮 prédictions (avant, F4) : activations du batch 128 = … Mo ; surcoût du checkpointing = … % ; accumulation plus lente ou plus rapide : …
- sorties de `memory_probe.py` (les deux modèles) :
- conclusions (F6) : (a) … (b) … (c) …

## P09.13 — La précision mixte float16 sur une T4

**Étape G** : sortie de `nvidia-smi` (le nom et la mémoire des GPU) ; `nproc` ; version de PyTorch de Kaggle :

**Étape H**
- 🔮 prédictions (avant) : (1) … (2) … (3) … (4) …
- première ligne de `gpu_bench.py` :

| Mode | ms/step | images/s | no-sync ms | peak MiB | zero grads | scale |
|---|---|---|---|---|---|---|
| fp32 | | | | | | |
| fp16 | | | | | | |
| fp16-noscale | | | | | | |
| bf16 | | | | | | |
| fp32, `--channels-last` | | | | | | |
| fp16, `--channels-last` | | | | | | |

- dix epochs : float32 → accuracy … en … s ; float16 → accuracy … en … s
- H3 : (a) … (b) … (c) …

## P09.14 — Ce que rapporte `torch.compile`

- 🔮 prédictions (avant) : premier pas … ; accélération … ; dernier batch …

| | Premier pas | Médiane | Pas lents | Durée totale | Val. accuracy |
|---|---|---|---|---|---|
| sans compilation, 2 epochs | | | | | |
| compilé, cache vide | | | | | |
| compilé, cache plein | | | | | |
| compilé, cache vide, `--drop-last` | | | | | |
| `--channels-last` | | | | | |
| `--channels-last --compile` | | | | | |

- temps perdu = … s ; temps gagné par pas = … ms ; rentabilisé après … pas (… epochs)
- 30 epochs : … ; 2 epochs : …

## P09.15 — bfloat16 sur trois machines

| Machine | 🔮 prédiction (avant) | float32 | bfloat16 | Explication | Type choisi pour y entraîner |
|---|---|---|---|---|---|
| VM `dev` (étape E) | | | | | |
| T4 (étape H) | | | | | |
| L4 (étape I, facultatif) | | | | | |

## P09.16 à P09.18 — Entretiens

Ce que j'ai oublié de dire, par rapport à la réponse modèle :

- P09.16 :
- P09.17 :
- P09.18 :
