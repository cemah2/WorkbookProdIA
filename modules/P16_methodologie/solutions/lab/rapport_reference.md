# Rapport technique — Ce qui compte dans la recette d'entraînement de TriNet

**Auteur, date** : référence du workbook (machine de génération), 9 décembre 2026  ·  **Empreinte du protocole** : `67547fa43acc1de57c9d58caa5a9f4afa1d16ea9d4136f3cebf5291655662616  protocol_ablation.json` (calculée avant les entraînements)

## Résumé

Nous avons retiré ou changé, un à la fois, quatre éléments de la recette d'entraînement de TriNet (un CNN de 220 254 paramètres) sur TriVision (1 765 images d'entraînement, 378 de validation), avec cinq graines par configuration. Seul le remplacement de la batch norm par une layer norm a un effet démontré : −8,0 points de précision de validation (intervalle à 95 % : [−8,9 ; −7,4]). Le retrait du warmup et le passage à Lion coûtent environ 1,2 point chacun, sans passer notre seuil corrigé pour quatre comparaisons (intervalles de Student : [−2,57 ; +0,24] et [−2,31 ; −0,01]) ; le retrait de l'écrêtage ne change rien de mesurable (−0,2 point, [−0,7 ; +0,4]).

## Question et hypothèses

- **Question** : lesquels des éléments de la recette de base (warmup, écrêtage, batch norm, AdamW) comptent vraiment pour la précision de validation, après 20 epochs ?
- **Hypothèses** (écrites avant l'étape F) : sans warmup, −1 à −2 points ; sans écrêtage, pas de différence visible (les normes de gradient restent modestes) ; layer norm au lieu de batch norm, une perte nette (plusieurs points) ; Lion réglé à budget égal, ±1 point.
- **Métrique principale** : précision de validation à la dernière epoch.
- **Règle de décision** (recopiée du protocole ; l'intervalle de Student est une analyse ajoutée ensuite, voir « Écarts au protocole ») : test de permutation exact sur les deux groupes de cinq graines, bilatéral, p corrigées par Holm sur les quatre comparaisons ; « effet » si la p corrigée est sous 0,05, avec la différence moyenne appariée et son intervalle bootstrap à 95 % ; sinon « pas de preuve d'effet ».

## Dispositif

| élément | valeur |
|---|---|
| données | TriVision (TrashNet, P08), cache 64 × 48 ; 1 765 images d'entraînement, 378 de validation, 378 de test |
| modèle | TriNet, 220 254 paramètres avec batch norm |
| recette de base | AdamW (lr 3e-3, weight decay 0,05), warmup linéaire de 2 epochs puis cosinus, écrêtage à norme 1,0, batch norm, batchs de 64, retournements horizontaux, 20 epochs (540 pas) |
| configurations | `no_warmup` (warmup 0) ; `no_clip` (écrêtage 0) ; `layernorm` (`GroupNorm(1, C)`) ; `lion` (Lion, lr 1e-3, weight decay 0,15) |
| graines | 1 à 5, les mêmes pour toutes les configurations ; la graine 0 a servi au réglage des learning rates |
| budget | 20 epochs par entraînement ; réglage : 4 learning rates pour AdamW et 4 pour Lion (graine 0), le meilleur gardé (3e-3 et 1e-3, aucun au bord de la grille) ; 25 entraînements, 16 minutes de calcul |
| machine, versions | 2 vCPU (Xeon à 2,8 GHz), Python 3.13, torch 2.11.0+cpu, SciPy 1.16.3 |

## Résultats

```text
config          n    mean   std   values by seed
base            5   76.19  0.62    75.93  76.72  75.66  75.66  76.98
no_warmup       5   75.03  0.61    75.93  74.34  75.13  75.13  74.60
no_clip         5   76.03  0.69    76.72  76.72  75.66  75.13  75.93
layernorm       5   68.20  1.07    68.25  66.93  68.25  67.72  69.84
lion            5   75.03  0.52    74.87  74.87  75.93  74.60  74.87

Compared with 'base' (difference = config - base, in points of val_acc):
config           diff  bootstrap 95 % CI Student 95 % CI     p perm p paired  p Welch   p Holm  decision
no_warmup       -1.16  [ -2.01,  -0.32]  [ -2.57,  +0.24]    0.0317   0.1250   0.0173   0.0952  no proof
no_clip         -0.16  [ -0.68,  +0.37]  [ -1.01,  +0.69]    0.8095   0.7500   0.7134   0.8095  no proof
layernorm       -7.99  [ -8.94,  -7.36]  [ -9.29,  -6.69]    0.0079   0.0625  3.8e-06   0.0317  effect
lion            -1.16  [ -1.80,  -0.42]  [ -2.31,  -0.01]    0.0317   0.1250   0.0128   0.0952  no proof

Paired differences by seed (config - base), seeds [1, 2, 3, 4, 5]:
no_warmup       +0.00  -2.38  -0.53  -0.53  -2.38
no_clip         +0.79  +0.00  +0.00  -0.53  -1.05
layernorm       -7.68  -9.79  -7.41  -7.94  -7.14
lion            -1.06  -1.85  +0.27  -1.06  -2.11
```

![Les 25 entraînements (à gauche : un point par graine, le trait est la moyenne ; l'axe ne part pas de 0) et les différences appariées avec la base (à droite : un point par graine ; la moyenne et ses intervalles à 95 %, bootstrap percentile en noir, Student en gris)](../../figures/ablation.png)

## Analyse

- **Layer norm** : effet démontré, une perte de 8 points, avec chaque graine (le test apparié atteint sa plus petite valeur possible, 0,0625). Les entraînements sont aussi moins stables (4 à 12 pics de la norme du gradient par entraînement, contre 0 à 2) et la loss d'entraînement finale deux fois plus haute (0,63 contre 0,32) : ce réseau convolutif apprend moins bien sans les statistiques du batch, à ce learning rate.
- **Warmup** : −1,16 point ; intervalle bootstrap [−2,01 ; −0,32], intervalle de Student [−2,57 ; +0,24] ; p = 0,032 avant correction, 0,095 après Holm. Pas de preuve d'effet selon notre règle ; un indice d'une perte d'environ un point. L'appariement n'aide pas ici : sans effet commun de la graine, les différences auraient un écart-type d'environ 0,87 ; elles en ont 1,13. Une explication possible, non vérifiée : retirer le warmup change la trajectoire dès le premier pas.
- **Lion** : −1,16 point ; bootstrap [−1,80 ; −0,42], Student [−2,31 ; −0,01] ; même p corrigée (0,095) : pas de preuve d'effet, un indice qu'AdamW fait un peu mieux dans ce régime. Le papier de Lion écrit que son gain grandit avec la taille du batch, et qu'il ne fait sans doute pas mieux qu'AdamW sous 64 exemples ; nos batchs de 64 sont à cette limite.
- **Écrêtage** : −0,16 point, intervalle [−0,68 ; +0,37] : rien de mesurable. Pourtant il agit à chaque pas de la base (norme médiane 2,6 pour un seuil de 1) : avec AdamW, un facteur commun à tous les gradients d'un pas s'efface en grande partie.
- **Écarts au protocole** : un, dans l'analyse. Le protocole prévoyait l'intervalle bootstrap percentile ; avec cinq valeurs, il est trop étroit (environ 84 % de couverture au lieu de 95 %, d'après une simulation sur des données normales). Nous donnons en plus l'intervalle de Student des différences appariées, décidé **après** avoir vu les résultats ; la décision, elle, suit la règle du protocole (permutation et Holm), inchangée.

## Limites

1. **Cinq graines** : avec un écart-type des différences d'environ 1 point, même un test idéal au seuil de 5 % ne détecte de façon fiable que des effets d'environ 1,4 point ou plus ; avec notre règle (Holm sur quatre comparaisons), confirmer une perte de 1 point demanderait une quinzaine de graines. Et sur cinq valeurs, l'intervalle bootstrap est trop étroit : nous donnons celui de Student, qui suppose des différences à peu près normales.
2. **Un seul régime** : un petit CNN, des images 64 × 48, 20 epochs, un learning rate de 3e-3. Le warmup compte beaucoup plus sans normalisation ou à learning rate élevé (étape C : −28 points sans normalisation à 0,01) ; la layer norm peut se comporter autrement avec d'autres learning rates, et Lion avec de plus grands batchs.
3. **Le réglage sur la validation** : les learning rates ont été choisis sur la même validation (avec une autre graine) ; un léger avantage de réglage reste possible.
4. **Un jeu d'évaluation petit** : 378 images ; la précision d'un modèle y a une erreur type d'environ 2 points, et une image vaut 0,26 point.

## Conclusion et suite

Garder la recette de base : aucune modification testée ne l'améliore, et la batch norm y est essentielle. L'expérience suivante, si la question compte : la base, le warmup et Lion sur dix graines supplémentaires (30 entraînements, environ 19 minutes de calcul sur 2 vCPU), et un second régime (images 128 × 96, 40 epochs).

## Reproduire

```bash
python experiment.py protocol_lr_sweep.json && python analyze.py protocol_lr_sweep.json
python experiment.py protocol_ablation.json
python analyze.py protocol_ablation.json --figure
python final_test.py protocol_ablation.json base
```

Kit du lab de P16, protocoles d'empreintes ci-dessus. Précision de **test** de la recette retenue (calculée une fois, à la fin) : **77,94 ± 1,55 %** (moyenne ± écart-type, graines 1 à 5).
