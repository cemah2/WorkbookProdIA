# P19 · Mes réponses

> Ta copie personnelle (`mon_travail/P19_kernels_gpu/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`. Note chaque 🔮 **avant** la mesure.

## P19.1 — L'occupation d'une T4, à la main

1) Threads à la fois : … · registres par thread pour 32 warps : …
2) `bias_gelu` : … blocs, limite : …, occupation : … %
   `matmul` f16 32³ : … blocs, limite : …, occupation : … %
   `matmul` f16 64×64×32, 8 warps : … blocs, limite : …, occupation : … %
3) 48 Ko de mémoire partagée : … blocs, limite : …, occupation : … %
4)

## P19.2 — Mémoire ou calcul : des bornes avant de coder

1) (a) `x + y` : intensité …, régime …, … ms · (b) GELU : …, …, … ms · (c) softmax : …, …, … ms
2) Tensor Cores : … ms · trafic à tuiles de 128 : … ms · cœurs CUDA : … ms · ce que j'attends pour mon kernel et pour cuBLAS :
3) LoRA, `A x` : … FLOP, … octets, intensité …, … ms · `W x` : … ms · fusionner les poids :
4)

## P19.3 — Ce que rapporte une fusion

1) (a) eager … / fusionné … → gain max … · (b) … · (c) … · (d) …
2) Softmax en ligne : … passages · je le préfère quand :
3) Lectures de `x` par ligne : … · les exponentielles vont dans : … · passages en tout : …
4) 2,7 fois : … · 1,1 fois : …

## P19.4 — Lire trois kernels CUDA

1) Blocs : … · threads : … · inutiles : … · la ligne de mon kata :
2) Lectures par valeur : … · rôle du `__syncthreads()` : … · avec 384 threads :
3) Blocs : … de … threads · lectures de chaque valeur de A : … · mémoire partagée : … octets · sans la seconde barrière :
4) Copie en `__shared__` → … · barrières → … · boucle sur k → …

## P19.5 — Kernels élément par élément : l'addition, puis biais et GELU fusionnés

Tests : … / … · `inspect_kernel.py add bias_gelu` : registres … et … · Ce qui m'a bloqué :

## P19.6 — Le softmax fusionné, puis en ligne

Tests : … / … · `inspect_kernel.py softmax online_softmax` : registres … et … · Ce qui m'a bloqué :

## P19.7 — Le produit de matrices par tuiles

Tests : … / … · Ce qui m'a bloqué :

`inspect_kernel.py matmul --fp16 --count` : les instructions de calcul que je vois : … · ce que j'en prédis pour `bench_matmul.py` :

## P19.8 — Mon softmax fusionné contre PyTorch, sur une T4

🔮 **Avant `bench_softmax.py`** (date : …), float32, 4 096 lignes :
- (a) à 4 096 colonnes, `fused` contre `naive` : … fois plus rapide
- (b) à 4 096 colonnes, bande passante utile de `fused` : … % des 320 Go/s
- (c) à 4 096 colonnes, le plus rapide entre `torch` et `fused` : … , de … %
- (d) à 16 384 colonnes, `online` plus rapide ou plus lent que `fused` : …

Mesures (temps en microsecondes, float32, copiés de ta sortie Kaggle ; la bande passante va dans `RAPPORT_KAGGLE.md`) :

| colonnes | naive | compiled | torch | fused | fused_w | online |
|---|---|---|---|---|---|---|
| 256 | | | | | | |
| 1 024 | | | | | | |
| 4 096 | | | | | | |
| 16 384 | | | | | | |

Écarts à mes prédictions, et pourquoi (passages en mémoire, registres, warps) :

Ce que dit la bande passante utile de mon kernel :

## P19.9 — « Ce modèle est trop lent : allez-vous écrire un kernel ? »

## P19.10 — « Expliquez FlashAttention en deux minutes »
