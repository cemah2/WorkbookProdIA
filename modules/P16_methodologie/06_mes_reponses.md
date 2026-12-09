# P16 · Mes réponses

> Ta copie personnelle (`mon_travail/P16_methodologie/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`. Note chaque 🔮 et chaque hypothèse **avant** la mesure.

## P16.1 — Le protocole qui manquait

a)
1.
2.
3.
4.

b) Question : … · Hypothèses : … · Métrique principale : … · Ligne de base : … · Variables contrôlées : … · Graines : … · Validation et test : … · Règle de décision : …

c)

## P16.2 — Lire un tableau de résultats

a) Erreur type de base : … ; de A : … ; ce que dit chacune :
b) t = … ; conclusion :
c)
d)
e) Moyenne des différences : … ; écart-type : … ; intervalle : [… ; …] ; conclusion :

## P16.3 — Un intervalle bootstrap, identique à SciPy

Tests : … / … · Ce qui m'a bloqué :

## P16.4 — Un test de permutation, exact ou tiré au hasard

Tests : … / … · Ce qui m'a bloqué :

## P16.5 — Plusieurs comparaisons, et combien de graines

a) Sans correction : … ; Bonferroni : … ; Holm (p corrigées) : …
b)
c) sous 0,05 : … paires ; sous 0,01 : … paires
d) n ≥ … ; conclusion sur P15 :

## P16.6 — Budget égal, sensibilité, optimiseurs

a)
b) lr = … ; weight_decay = … parce que …
c) AdamW … ; Lion … ; SGD avec momentum … ; Muon … ; économie pour 1 milliard de paramètres : … Go
d)
e)
f)

## P16.7 — L'écrêtage du gradient, comparé à PyTorch, et les pics

Tests : … / … · Ce qui m'a bloqué :

## P16.8 — Lire des courbes d'entraînement

| cas | diagnostic | vérification ou remède |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |
| 5 | | |
| 6 | | |

## P16.9 — L'optimiseur Lion, d'après sa formule

Tests : … / … · Ce qui m'a bloqué :

## P16.10 — Que change le retrait du warmup ?

**C1. 🔮** (a) avec batch norm : … (b) sans normalisation : … ; graines mortes : … / 3

Mesuré : (a) … (b) … ; mon explication (avec les courbes de l'étape D) :

## P16.11 — Une ablation sur TriVision, cinq graines, et son rapport

Machine : … (vCPU : …) · Empreinte de `protocol_ablation.json` (étape B2, avant les calculs) : …

**B3. Mes hypothèses** (avant l'étape F) :

| configuration | j'attends (meilleure, pire, pareille ; de combien) |
|---|---|
| no_warmup | |
| no_clip | |
| layernorm | |
| lion | |

**E.** Learning rate retenu pour AdamW : … ; pour Lion : … ; au bord de la grille ? …

**F2. 📏** (la sortie d'`analyze.py`, et la durée moyenne d'un entraînement : … s)

```text

```

**G.** Recette retenue : … ; précision de test : … ± … % ; la validation est-elle identique à celle de l'étape F ? …

**H.** Mon rapport : `lab/rapport_ablation.md`

## P16.12 — « Comment sais-tu que ton amélioration est réelle ? »

Mes notes (pas un texte à lire) :

## P16.13 — « Ton entraînement diverge après quelques heures : que fais-tu ? »

Mes notes :

## P16.14 — « Présente-moi une étude que tu as menée : qu'est-ce qui pourrait être faux ? »

Mes notes :
