# P18 · Mes réponses

> Ta copie personnelle (`mon_travail/P18_autosupervise/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`. Note chaque 🔮 **avant** la mesure.

## P18.1 — InfoNCE à la main : jumelle, négatives et température

1) τ = 0,5 : ℓ = … · τ = 0,1 : ℓ = …
2) Négatives par vue : … · loss de départ : …
3) Loss si cosinus 1 et 0 : … · Ce que j'en conclus :
4) Augmentation risquée : … · pour la classe : … · parce que :

## P18.2 — L'effondrement, et ce qui l'empêche

1) Le réseau trivial : … · son k plus proches voisins :
2) Professeur après k pas : … · m = 0,996 : … pas · m = 0,99 : … pas · pour 390 pas, je prendrais :
3) Sans centre : p(t1) = (… ; …), p(t2) = (… ; …) · avec centre : … · avec centre et τ = 5 : …
4) Centrage seul : … · affûtage seul : …
5) Effondrement vers un prototype → … · vers l'uniforme → …

## P18.3 — MAE : patchs, masque et calcul

1) 224 × 224, p = 16 : … patchs, … valeurs, … gardés · 48 × 64, p = 8 : … patchs, … valeurs, … gardés
2) Attention : … fois moins · MLP : … fois moins · le décodeur :
3)
4) int : … · round : …
5)

## P18.4 — CLIP, SigLIP et le zero-shot à la main

1) s = 100 : (… ; … ; …) · s = 10 : (… ; … ; …)
2) Seuil : cos > … · sigmoïdes : 0,20 → … ; 0,15 → … ; 0,10 → …
3) Termes : … · pourquoi CLIP doit tout réunir :
4) Ligne de la tête : (… ; …)
5) Pourquoi « other » est risquée : … · ma description : « … » · comment la valider sans tricher :

## P18.5 — Évaluer une représentation sans se tromper

1) Problèmes et corrections :
-
-
-
2) DINOv2-small : … · SigLIP 2 base : … · TriNet : … · comparé à 178 images :
3) 84,1 % : [… ; …] · 82,5 % : [… ; …] · conclusion :
4) (a) … · (b) … · (c) …
5)

## P18.6 — Les losses contrastives : InfoNCE, CLIP, SigLIP

Tests : … / … · Ce qui m'a bloqué :

## P18.7 — Le professeur à moyenne mobile et la loss de DINO

Tests : … / … · Ce qui m'a bloqué :

## P18.8 — Le masquage de MAE, identique à celui de transformers

Tests : … / … · Ce qui m'a bloqué :

## P18.9 — Sonde linéaire et k plus proches voisins

Tests : … / … · Ce qui m'a bloqué :

## P18.10 — SimCLR sur TriVision sans étiquettes, contre l'apprentissage supervisé

🔮 **Avant l'étape C** (date : …) :
- sonde sur SimCLR, 10 % des étiquettes : … %
- TriNet de zéro, mêmes 10 % : … %
- fine-tuning de SimCLR, mêmes 10 % : … %
- la meilleure, et de combien :

Étape B, l'augmentation qui me paraît risquée :

Mesures (validation) :

| | 5 % | 10 % | 25 % | 100 % |
|---|---|---|---|---|
| TriNet aléatoire, sonde | | | | |
| SimCLR, sonde | | | | |
| TriNet de zéro | | | | |
| SimCLR + fine-tuning | | | | |

Écarts à mes prédictions, et pourquoi (avec le bruit de mesure) :

Ce qui rendrait SimCLR plus utile ici :

## P18.11 — Zero-shot et modèles de fondation sur TriVision

🔮 **Avant l'étape G** (date : …) :
- zero-shot CLIP ViT-B/32, « a photo of {}. » : … %
- zero-shot SigLIP 2 base, « a photo of {}. » : … %
- la classe la plus mal reconnue : … · parce que :
- sonde sur DINOv2-small, 10 % des étiquettes : … %

Mesures : sondes et k-NN (5, 10, 25, 100 %) dans `RAPPORT.md` ; zero-shot :

| | nom seul | « a photo of {}. » | 8 gabarits | descriptions |
|---|---|---|---|---|
| CLIP ViT-B/32 | | | | |
| SigLIP 2 base | | | | |

Écarts à mes prédictions :

Ma recommandation pour TriVision (précision, coût par image, licence) :

## P18.12 — « 200 000 photos sans étiquettes, 2 000 avec : on pré-entraîne notre modèle ? »

## P18.13 — « Quel modèle de fondation pour notre produit ? »

## P18.14 — « Pourquoi DINO ne s'effondre-t-il pas sans paires négatives ? »
