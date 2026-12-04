# P11 · Mes réponses

> Ta copie personnelle (`mon_travail/P11_optimiser_inference/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`. Note chaque 🔮 **avant** la mesure.

## P11.1 — Lire un profil de latence

a)
b) Budget de 12 ms : … ; budget de 5 ms : …
c)
d)
e)

## P11.2 — Ce que contient un fichier ONNX

a)
b)
c)
d)
e) (1) … (2) … (3) …

## P11.3 — Échelle et point zéro, à la main

a) $s$ = … ; $z$ = … ; 2,0 → … ; 6,2 → … ; 7,0 → … ; −0,5 → …
b) $s$ = … ; 0,25 → … ; −0,4 → … ; 0,001 → … ; nombre de valeurs utilisées : …
c)
d)
e)

## P11.4 — Quantifier, élaguer ou distiller ?

| Cas | Technique essayée d'abord | Ce que j'en attends |
|---|---|---|
| a | | |
| b | | |
| c | | |
| d | | |
| e | | |

## P11.5 — Le bon moteur pour la cible

a)
b)
c)
d)
e)

## P11.6 — Le budget de perte d'accuracy

a) Par canal : accuracy … , accord … ; par tenseur : accuracy … , accord …
b)
c)
d) Mon budget : …

## P11.7 à P11.11 — Katas

- P11.7 : erreur moyenne d'aller-retour de `layer4.1.conv2.weight` (lab, D5) : par tenseur … , par canal …
- Ce qui m'a bloqué, et comment je m'en suis sorti :

## P11.12 — Un export que le serveur refuse

- Entrée affichée avant correction :
- Erreur 1 et la ligne qui la cause :
- Erreur 2 et la ligne qui la cause :

## P11.13 — Le modèle TriVision sur ton Xeon

**A.** Accuracy de validation de mon modèle : … ; `lscpu` (A4) : …

**B.** Sortie d'`export.py`, et l'explication de chaque ligne :

**C1. 🔮 Prédictions** (avant C2) : (a) … (b) …

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement | max abs | MB | load s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| torch-fp32 | | | | | | | | | |
| ort-fp32-noopt | | | | | | | | | |
| ort-fp32 | | | | | | | | | |

Accélération due au moteur : … ; due aux optimisations de graphe : …
**C3. 🔮** Prédiction : … ; mesure à 1 thread : … ; à 6 threads : …

**D1. 🔮 Prédictions** : (a) … (b) … (c) …

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement | max abs | MB | load s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| ort-int8-dyn | | | | | | | | | |
| ort-int8-tensor | | | | | | | | | |
| ort-int8-channel | | | | | | | | | |
| ort-int8-u8 | | | | | | | | | |

Version retenue et pourquoi : …
**D4. 🔮** Prédiction : … ; calibration sur 50 images : …

**E1. 🔮 Prédictions** : …

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement |
|---|---|---|---|---|---|
| ov-fp32 | | | | | |
| ov-int8 | | | | | |

Ce que j'en conclus sur le matériel de ma VM : …

**F1. 🔮 Prédictions** : (a) … (b) … (c) …
Sorties de F2 et F3 (extraits) : …
(1) … (2) … (3) …

**G1. 🔮 Prédictions** : (a) … (b) …
Dernières lignes des deux entraînements, et la comparaison avec le professeur : …

## P11.14 — TensorRT sur une T4

**H1.** Fichiers téléversés : …
**H2. 🔮 Prédictions** (avant d'ouvrir le notebook) : (a) … (b) … (c) …
**H3.** Version de TensorRT : … ; `CUDA Version` de `nvidia-smi` : …

| variant | b=1 p50 ms | b=1 p99 ms | b=8 p50 ms | b=32 img/s | accuracy | agreement | max abs |
|---|---|---|---|---|---|---|---|
| torch-cuda-fp32 | | | | | | | |
| torch-cuda-fp16 | | | | | | | |
| trt-fp32 | | | | | | | |
| trt-fp16 | | | | | | | |
| trt-int8 | | | | | | | |

Durées de construction des moteurs : …
**H4.** Réponses : …

## P11.15 — Le tableau latence et accuracy

**Avant mesure** : mon budget (p99 au batch de 1, accuracy minimale, accord minimal) : … ; ma prédiction de la gagnante : …

Mon tableau complet (étape I) :

Variantes éliminées, et par quel critère : …
Mon choix pour PJ3, en cinq lignes : …
Comparaison avec la machine de génération : …

## P11.16 à P11.18 — Entretiens

- P11.16 : ce que j'ai dit, ce que j'ai oublié :
- P11.17 :
- P11.18 :
