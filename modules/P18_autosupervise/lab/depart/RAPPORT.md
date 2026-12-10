# P18 · Rapport : quelle représentation pour TriVision ?

> À remplir à la fin du lab (étape I), avec **tes** mesures (`runs/results.jsonl`, les sorties de
> `zero_shot.py`, `minidino.py` et de l'étape Kaggle). Une page suffit. Ce rapport prépare PJ4.

## 1. Ce que j'avais prédit (🔮)

| Question | Ma prédiction (écrite avant) | Mesure | Écart expliqué |
|---|---|---|---|
| P18.10 : sonde sur SimCLR, 10 % des étiquettes | | | |
| P18.10 : TriNet supervisé de zéro, mêmes 10 % | | | |
| P18.10 : fine-tuning de SimCLR, mêmes 10 % | | | |
| P18.10 : la meilleure des trois, et de combien | | | |
| P18.11 : zero-shot CLIP, « a photo of {}. » | | | |
| P18.11 : zero-shot SigLIP 2, « a photo of {}. » | | | |
| P18.11 : la classe la plus mal reconnue en zero-shot | | | |
| P18.11 : sonde sur DINOv2-small, 10 % des étiquettes | | | |

## 2. Le tableau des mesures (validation, une graine)

| Représentation ou méthode | 5 % | 10 % | 25 % | 100 % | Coût (CPU) |
|---|---|---|---|---|---|
| TriNet aléatoire, sonde | | | | | |
| SimCLR (100 époques), sonde | | | | | |
| TriNet supervisé de zéro | | | | | |
| SimCLR + fine-tuning | | | | | |
| DINOv2-small, sonde | | | | | |
| CLIP ViT-B/32, sonde | | | | | |
| SigLIP 2 base, sonde | | | | | |
| 🚀 SimCLR long (Kaggle), sonde | | | | | |
| 🚀 DINOv2-base ou -large (Kaggle), sonde | | | | | |

Bruit d'une précision de validation (378 images) : ± … points à 95 % vers 60 %, ± … vers 90 % (§5).

## 3. Le mini-DINO

| Mode | Entropie par image (fin) | Prototypes utilisés (fin) | k-NN validation | Ce qui s'est effondré |
|---|---|---|---|---|
| full | | | | |
| no-center | | | | |
| no-sharpen | | | | |

## 4. Ma recommandation pour TriVision

- Le modèle que je choisirais pour la production, et pourquoi (précision, coût par image, licence, taille de l'embedding) :
- Ce que je ne peux **pas** conclure de ces mesures (une graine, un tirage, la validation seule) :
- La question que j'étudierais dans PJ4, et le protocole (P16) :
