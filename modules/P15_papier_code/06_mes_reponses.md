# P15 · Mes réponses

> Ta copie personnelle (`mon_travail/P15_papier_code/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`. Note chaque 🔮 **avant** la mesure.

## Modèle de fiche de lecture (à recopier pour chaque papier)

| | |
|---|---|
| Papier, version | (ex. `arXiv:1512.03385v1`, publié à …) |
| Lu le, passes faites | |
| *Category* | |
| *Context* | |
| *Correctness* | |
| *Contributions* | |
| *Clarity* | |
| Les chiffres à reproduire et leurs conditions | (données, protocole, epochs, graines) |
| Code officiel, licence, poids | |
| Ce qui n'est pas dit | |
| Vaut une reproduction ? Pourquoi ? | |

## P15.1 — Trois passes, cinq C, et les bons sites

a) Passe 1 : … ; passe 2 : … ; passe 3 : …

b) (début : …h…, fin : …h…)
- *Category* :
- *Context* :
- *Correctness* :
- *Contributions* :
- *Clarity* :

c) (1) … parce que … (2) … (3) … (4) … (5) …

d) 1. 2. 3.

## P15.2 — Lecture guidée du papier ResNet

| question | réponse | source (section, tableau, note) |
|---|---|---|
| a) `conv3_x` de ResNet-18 | | |
| a) FLOPs 18 et 34 couches, unité | | |
| b) options de raccourci ; tableau 2 ; torchvision | | |
| c) batchnorm, dropout, initialisation | | |
| c) batch, learning rate, planning, itérations, weight decay, momentum | | |
| c) protocole de test | | |
| d) architecture CIFAR | | |
| d) entraînement CIFAR | | |
| d) ResNet-110 et note 5 | | |
| e) ResNet-20 ; « 6.43 (6.61±0.16) » | | |

f) Trois manques et mes choix :
1.
2.
3.

## P15.3 — Des équations aux formes

a) Cible PyTorch : … ; cible *Bag of Tricks* : … ; losses : … et … (vérifiées : …)
b) λ : … ; $\hat{x}$ : … ; $\hat{y}$ : … ; tiré une fois par …
c) Forme : … ; couche : … ; paramètres : …
d)
e) $t = T/2$ : … ; $t = T$ : …

## P15.4 — Le bloc résiduel

Tests : … / … · Ce qui m'a bloqué :

## P15.5 — ResNet-18 et ResNet-34, interchangeables avec torchvision

Tests : … / … · Étape B du lab : paramètres … ; écart maximal … ; classes identiques … / 16

## P15.6 — Compter les paramètres et les FLOPs à la main

a) `layer2` : … + … = …
b) ResNet-20 : tige … ; étage 1 … ; étage 2 … ; étage 3 … ; couche dense … ; total …
c) Option B : + … → … ; d'où vient 272 474 :
d) Multiplications-additions : … ; FLOPs de `FlopCounterMode` : …
e) `layer1` : … ; `layer4` : … ; conclusion :

## P15.7 — Le label smoothing, comparé à PyTorch

Tests : … / … · Ce qui m'a bloqué :

## P15.8 — Mixup, comparé à torchvision

Tests : … / … · Ce qui m'a bloqué :

## P15.9 — Un planning warmup + cosinus pour PyTorch

Tests : … / … · Ce qui m'a bloqué :

## P15.10 — L'hyperparamètre caché dans l'annexe

a) Nommé dans le texte : … ; donné dans le texte : … ; manquant : …
b)

| réglage | ConvNeXt-T | source |
|---|---|---|
| mixup | | |
| cutmix | | |
| label smoothing | | |
| random erasing | | |
| stochastic depth (T, B) | | |
| layer scale | | |
| EMA | | |

c)
d)
e)

## P15.11 — Diagnostiquer une reproduction

| cas | cause la plus probable | première vérification |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |
| 5 | | |
| 6 | | |
| 7 | | |
| 8 | | |

## P15.12 — Vrai ou faux : les astuces

1. … parce que …
2.
3.
4.
5.
6.
7.

## P15.13 — Reproduire un tableau d'ablation sur CIFAR-10

Machine : … (vCPU : …)

**B1. 🔮** (a) FLOPs : … (b) images identiques : … / 16 → mesuré : …

**D2. 🔮** paramètres de la ResNet-20 : … → mesuré : …

**E1. 🔮** (a) tranche de précision : … (b) durée : … → mesuré : … % en … s

**F1. 🔮** gain de `cosine` : … ; de `smoothing` : … ; de `mixup` : … ; écart-type sur 3 graines : …

**F3. 📏**

| ligne | graine 0 | graine 1 | graine 2 | moyenne | écart-type | gain | gain du papier |
|---|---|---|---|---|---|---|---|
| baseline | | | | | | — | — |
| cosine | | | | | | | +0,75 |
| smoothing | | | | | | | +0,40 |
| mixup | | | | | | | +0,84 |

Durée moyenne d'un entraînement : …

**G. Ma conclusion** (cinq phrases au plus) :

**H. 🔮** (facultatif) gain de mixup sur 30 epochs : … → mesuré : …

## P15.14 — « Ta réimplémentation fait 2 points de moins que le papier : que fais-tu ? »

Mes notes (pas un texte à lire) :

## P15.15 — « Label smoothing et mixup : à quoi ça sert, et quand t'en passerais-tu ? »

Mes notes :

## P15.16 — « Parle-moi d'un papier que tu as lu récemment »

Le papier : … · Mes notes :
