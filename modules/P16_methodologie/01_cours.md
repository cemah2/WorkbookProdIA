# P16 · Méthodologie expérimentale et stabilité d'entraînement — fiche de cours

| | |
|---|---|
| **Durée** | 11 h 35 : lecture 2 h 30, questions 2 h 20, katas 3 h 30, lab 3 h (dont la 🔮 ; plus 30 min de calcul sur 2 vCPU, qui tourne seul), entretiens 15 min |
| **Métiers** | AI Research Engineer ; conseillé aux ML Engineers |
| **Quand** | après P15 (donc après le **CP6** de workbookIA) |
| **Prérequis** | workbookIA ch. 2 (§2.6 : le bootstrap), ch. 8 (entraînement, validation, test), ch. 19 (§19.7 : AdamW ; §19.8 : warmup et cosinus ; §19.9 : le gradient clipping), ch. 20 (§20.4.4 : la batchnorm ; §20.4.8 : la layer norm ; §20.11 : les connexions résiduelles), ch. 23 (§23.11 : la reproductibilité) ; workbookMaths **M08** (tests, p-valeur, test par permutation, puissance, Bonferroni) ; P05 (§2 : le hasard sous contrôle ; §6 : comparer honnêtement), P08 (§2 à §4 : la boucle d'entraînement, le débogage ; §6 : le dataset de TriVision et son cache `/data/trivision/cache_64x48.pt`), P15 (§5 et §6 : les écarts de reproduction, l'ablation à petite échelle) |
| **Matériel** | 🖥️ la VM `dev` seule (CPU) |

## Ce que tu sauras faire

1. **Écrire** un protocole d'expérience **avant** de lancer les calculs : question, hypothèse, métrique, ligne de base, seeds, règle de décision (§1).
2. **Mesurer** la variation d'un entraînement d'une graine à l'autre, et **calculer** un intervalle de confiance bootstrap et une p-valeur par permutation, appariés ou non (§2).
3. **Corriger** pour les comparaisons multiples (Bonferroni, Holm), et **dire** ce qu'un « pas significatif » ne veut pas dire (§2).
4. **Comparer** deux méthodes à budget égal, et **lire** une courbe de sensibilité aux hyperparamètres (§3).
5. **Diagnostiquer** un entraînement instable à ses courbes, et **appliquer** le bon remède : initialisation, normalisation, warmup, écrêtage du gradient (§4).
6. **Expliquer** AdamW, Lion et Muon, **implémenter** Lion d'après sa formule, et **situer** µP (§5).
7. **Rédiger** un rapport technique court et honnête, avec une figure qui montre toutes les graines (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Une expérience répond à une question écrite **avant** les calculs : hypothèse, métrique, ligne de base, nombre de graines, règle de décision. Écrite après, elle trouve toujours quelque chose (§1).
2. Deux entraînements identiques à la graine près diffèrent : sur TriVision, d'environ 0,5 à 1 point de précision. Un écart se juge face à cette variation (§2).
3. Un intervalle de confiance dit **de combien** une méthode fait mieux, avec son incertitude (avec cinq graines, celui de Student : le bootstrap y est trop étroit) ; la p-valeur dit si un écart **aussi grand** serait fréquent par hasard (§2).
4. Avec cinq graines appariées, un test de permutation exact ne descend jamais sous p = 0,0625 : le nombre de graines limite ce qu'on peut prouver (§2).
5. Plusieurs comparaisons multiplient les faux positifs : la correction de Holm garde la garantie de Bonferroni en étant moins stricte (§2).
6. « Pas de preuve d'effet » n'est pas « pas d'effet » (§2).
7. Une nouvelle méthode et sa ligne de base reçoivent le **même budget** : mêmes epochs, même nombre d'essais pour régler leurs hyperparamètres ; un meilleur réglage au bord de la grille veut une grille plus large (§3).
8. Un entraînement instable se lit sur trois courbes : la loss, la norme du gradient, le learning rate ; les remèdes : normalisation, warmup, écrêtage, un learning rate plus petit (§4).
9. Lion ne garde qu'un moment et fait des pas de même taille sur chaque poids ; il veut un learning rate 3 à 10 fois plus petit qu'AdamW. Muon orthogonalise la mise à jour des matrices. µP rend le bon learning rate indépendant de la largeur du modèle (§5).
10. Un rapport technique donne la question, le protocole, toutes les graines, l'incertitude, et ses limites (§6).

Le chemin de ce module :

```mermaid
flowchart LR
  Q["question<br>et hypothèse"] --> P["protocole écrit<br>(métrique, graines,<br>règle de décision)"]
  P --> B["budget égal<br>(réglage des<br>hyperparamètres)"]
  B --> R["entraînements<br>stables<br>(courbes surveillées)"]
  R --> S["statistiques<br>(bootstrap,<br>permutation, Holm)"]
  S --> W["rapport<br>(figure honnête,<br>limites)"]
  W -.->|"nouvelle question"| Q
```

---

## §1 · Une expérience qui répond à une question

*Exercices : P16.1, P16.11, P16.12.*

**Pourquoi.** Au lab de P15, le label smoothing a perdu 0,55 point avec la graine 0 et gagné 0,30 avec la graine 2. Si l'on essaie dix astuces, sur une graine chacune, et qu'on garde celles qui « marchent », on garde surtout du hasard, et l'on écrit ensuite une histoire qui l'explique. Une expérience sérieuse décide **avant** de voir les résultats ce qu'elle mesure, sur combien de graines, et ce qui comptera comme un succès.

> 💡 **Intuition** — Un pari écrit avant le match, et non un pronostic annoncé après le coup de sifflet. Celui qui écrit ses pronostics après coup a toujours raison, et ses pronostics ne valent rien. L'analogie s'arrête là : un protocole n'est pas un pari à gagner ; un résultat négatif, bien mesuré, est un bon résultat.

> 📖 **Définitions**
> - **Hypothèse** : une affirmation vérifiable et chiffrée, par exemple « le warmup améliore la précision de validation de TriNet d'au moins 1 point après 20 epochs » (TriNet : le petit réseau convolutif du lab, 220 254 paramètres, qui classe les images de déchets de TriVision ; tu le trouveras dans `lab/depart/models.py`). « Le warmup aide » n'en est pas une : aide à quoi, de combien, dans quelles conditions ?
> - **Métrique principale** : **un** nombre, choisi à l'avance, qui tranche (ici la précision de validation à la dernière epoch). Les autres mesures sont secondaires : elles éclairent, elles ne décident pas.
> - **Ligne de base** (*baseline*) : la recette de référence, aussi bien réglée que la méthode qu'on teste ; une ligne de base mal réglée fabrique de faux progrès.
> - **Ablation** (P15 §1) : retirer ou changer **un** élément de la recette, le reste fixé. **Variable contrôlée** : tout ce qui ne change pas d'une configuration à l'autre (données, epochs, augmentation, matériel…).
> - **Protocole écrit d'avance** (*pre-registration*) : le document, daté et versionné, qui fixe tout cela avant les calculs, avec la **règle de décision** : le calcul et le seuil qui feront dire « effet » ou « pas de preuve d'effet ».
> - **Validation et test** (workbookIA ch. 8) : le jeu de **validation** sert à décider (quelle recette, quel learning rate) ; le jeu de **test** est regardé **une fois**, à la fin, pour la recette retenue. S'il sert à décider, il devient un deuxième jeu de validation, et le chiffre final est optimiste.

**Les deux façons de se tromper sans tricher.** Le **jardin des sentiers qui bifurquent** (*garden of forking paths*, A. Gelman et E. Loken, 2013) : chaque choix fait **après** avoir vu les données (une graine de plus, une epoch de moins, une métrique plutôt qu'une autre) semble raisonnable, mais leur somme fabrique des résultats. Le **HARKing** (*Hypothesizing After the Results are Known*, N. Kerr, 1998) : présenter comme une hypothèse de départ ce qu'on a trouvé en fouillant les résultats. Le protocole écrit d'avance protège des deux.

**Un exemple qui tourne : un protocole et ses entraînements.** Au lab, un protocole est un fichier JSON (un format texte de paires « clé : valeur », P04) que lit `experiment.py`. Extrait de `protocol_ablation.json` :

```json
{
  "name": "ablation",
  "question": "Lesquels des éléments de la recette de base de TriNet (warmup, écrêtage, batch norm, AdamW) comptent vraiment pour la précision de validation, après 20 epochs ?",
  "metric": "val_acc",
  "baseline": "base",
  "seeds": [1, 2, 3, 4, 5],
  "common": {"optimizer": "adamw", "lr": 0.003, "weight_decay": 0.05, "warmup_epochs": 2.0, "epochs": 20, "clip": 1.0, "norm": "bn"},
  "configs": {"base": {}, "no_warmup": {"warmup_epochs": 0.0}, "no_clip": {"clip": 0.0}, "layernorm": {"norm": "ln"}, "lion": {"optimizer": "lion", "lr": 0.001, "weight_decay": 0.15}},
  "decision_rule": "… test de permutation exact … p corrigées par la méthode de Holm … « effet » si la p corrigée est sous 0,05 …"
}
```

`common` fixe les variables contrôlées ; chaque configuration ne change qu'une chose. `--dry-run` liste les entraînements sans rien lancer :

```bash
python experiment.py protocol_ablation.json --dry-run
```

**Résultat** (machine de génération, deux premières lignes) :

```text
protocol 'ablation': 5 configurations × 5 seeds, 25 runs to do → results/ablation.jsonl
  base seed 1: {'optimizer': 'adamw', 'lr': 0.003, 'weight_decay': 0.05, 'warmup_epochs': 2.0, 'epochs': 20, 'batch_size': 64, 'clip': 1.0, 'norm': 'bn', 'augment': True, 'seed': 1}
```

> ✅ **Comment vérifier** — Avant de lancer : le protocole est **commité** dans git (P02 : un commit date et fige son contenu) ; il nomme une seule métrique principale, le nombre de graines, la règle de décision ; le jeu de test n'apparaît nulle part. Après : le rapport cite le commit du protocole, et dit tout écart au protocole (« une configuration a divergé, relancée avec… »).

> ⚠️ **Pièges**
> - **Régler la méthode plus que la ligne de base** : vingt essais pour la nouvelle méthode, les valeurs par défaut pour la référence. Le gain mesure l'effort de réglage, pas la méthode (§3).
> - **Changer la règle après coup** : « le test n'est pas significatif, mais sur la loss il l'est » : c'est une nouvelle hypothèse, à tester sur une nouvelle expérience.
> - **Regarder le test pour choisir** : même une seule fois, « pour voir ». Remède : `train.py` ne calcule la précision de test qu'avec `--test`, que l'on n'utilise qu'à la fin.
> - **Une graine qui sert deux fois** : la graine 0 a servi à choisir les learning rates (§3) ; l'ablation utilise donc les graines 1 à 5. Sinon, la configuration réglée sur la graine 0 part avec un avantage.

> 🏭 **En entreprise** — Les équipes de recherche écrivent un court document d'expérience (une page : question, hypothèse, métrique, budget, critère d'arrêt) relu par un collègue avant de réserver des GPU ; les tests A/B d'un produit (P12 : deux versions servies chacune à une part des utilisateurs, comparées sur une métrique fixée d'avance) suivent la même discipline, imposée par la plateforme d'expérimentation. Un recruteur te demandera « comment sais-tu que ton amélioration est réelle ? » (P16.12) : la réponse commence par « je l'avais écrit avant ».

> 🔗 **Pont** — P05 §6 : comparer honnêtement (graines, mêmes données) ; P15 §6 : l'ablation à petite échelle, dont les écarts par graine annonçaient ce module.

---

## §2 · Le hasard d'un entraînement : graines, intervalles, tests

*Exercices : P16.2, P16.3, P16.4, P16.5, P16.11.*

**Pourquoi.** Un entraînement tire au hasard ses poids de départ, l'ordre de ses batchs, ses augmentations ; sur GPU, même l'ordre de certaines additions. Deux entraînements identiques à la graine près donnent deux précisions différentes. Avant de dire qu'une recette est meilleure, il faut savoir si l'écart dépasse ce hasard.

> 🔗 **Pont** — workbookIA ch. 2, §2.6 : le bootstrap (rééchantillonner avec remise, l'intervalle percentile) ; workbookMaths M08 : la p-valeur (§1), le test par permutation (§3), la puissance et la taille d'échantillon (§4), l'intervalle de Student d'une différence appariée (§5), Bonferroni (§6).

> 💡 **Intuition** — Peser un colis sur une balance qui tremble : une pesée ne suffit pas ; on en fait plusieurs, et l'on dit « 2,3 kg à 0,1 kg près ». Comparer deux colis, c'est comparer deux séries de pesées, pas deux pesées. L'analogie s'arrête là : en apprentissage, on peut **apparier** les pesées (la même graine pour les deux recettes), ce qui retire une partie du tremblement (le §6 de P15 l'a montré).

> 📖 **Définitions**
> - **Hypothèse nulle, p-valeur, seuil α, faux positif** (M08 §1) : l'hypothèse nulle dit « la recette ne change rien » ; la p-valeur est la probabilité, **si** elle est vraie, d'observer un écart au moins aussi grand ; on la rejette quand p passe sous un **seuil** α fixé d'avance (souvent 0,05). Un **faux positif** est un rejet à tort : conclure à un effet qui n'existe pas ; avec α = 0,05, il arrive une fois sur vingt quand l'hypothèse nulle est vraie. Un test **bilatéral** compte les écarts dans les deux sens (meilleure ou pire), un test **unilatéral** dans un seul.
> - **Variation entre graines** : la dispersion d'une métrique quand seule la graine change ; on la résume par l'**écart-type** $s$ des $n$ valeurs. L'**erreur type** de la moyenne, $s / \sqrt{n}$, dit de combien la **moyenne** varierait : elle baisse avec $n$, l'écart-type non.
> - **Mesures appariées** : $a_i$ et $b_i$ viennent de la même graine $i$ (même initialisation quand l'architecture est la même, même ordre des batchs, mêmes augmentations). On travaille alors sur les **différences** $d_i = a_i - b_i$.
> - **Intervalle de confiance bootstrap percentile** (workbookIA §2.6) d'une différence de moyennes : on rééchantillonne avec remise (chaque groupe à part, ou les différences $d_i$ si l'on apparie), on recalcule la différence $B$ fois, et l'on garde les percentiles 2,5 et 97,5. Il dit **de combien**, et avec quelle incertitude ; avec très peu de valeurs, il est trop étroit (voir plus bas).
> - **Loi de Student, degrés de liberté** (M08 §5) : une courbe en cloche aux queues plus épaisses que la loi normale, qui tient compte de ce que l'écart-type $s$ est lui-même estimé sur peu de valeurs ; son paramètre, le nombre de **degrés de liberté** (ici $n - 1$), la rapproche de la loi normale quand il grandit.
> - **Intervalle de Student d'une différence appariée** (M08 §5) : $\bar{d} \pm t_{n-1} \cdot s_d / \sqrt{n}$, où $s_d$ est l'écart-type des $n$ différences et $t_{n-1}$ le quantile à 97,5 % de la loi de Student à $n - 1$ degrés de liberté (2,78 pour $n = 5$, contre 1,96 pour la loi normale). Il suppose des différences à peu près normales ; `scipy.stats.t.interval`.
> - **Test de permutation** (M08 §3) : sous l'hypothèse nulle « la recette ne change rien », les étiquettes « a » et « b » sont interchangeables. On recalcule la différence pour toutes les répartitions possibles (test **exact**) ou pour $B$ répartitions tirées au hasard (p-valeur $(C + 1)/(B + 1)$) ; la **p-valeur** est la part de répartitions au moins aussi extrêmes que celle observée. Apparié, une « répartition » échange ou non $a_i$ et $b_i$ : elle change le signe de $d_i$. **Bilatéral**, au sens de M08 et de tes katas : la part des répartitions dont la différence $T$ est au moins aussi grande **en valeur absolue** ($|T| \ge |t|$, $t$ la différence observée). SciPy, par défaut, double la plus petite des deux p unilatérales : les deux conventions coïncident quand la distribution de $T$ sous l'hypothèse nulle est symétrique (des paires, ou deux groupes de même taille), pas toujours sinon.
> - **Test t de Welch** : un test paramétrique (qui suppose des moyennes à peu près normales) pour deux groupes de variances différentes : $t = \dfrac{\bar{a} - \bar{b}}{\sqrt{s_a^2/n_a + s_b^2/n_b}}$, comparé à une loi de Student dont le nombre de degrés de liberté se calcule à partir des données (formule de Welch-Satterthwaite) ; `scipy.stats.ttest_ind(a, b, equal_var=False)`.
> - **Taux d'erreur de la famille** (*family-wise error rate*, FWER) : quand on fait plusieurs tests, la probabilité d'au moins un faux positif parmi eux. Les corrections de Bonferroni et de Holm (plus bas) le gardent sous α, quelle que soit la dépendance entre les tests.

**Combien de répartitions, et la plus petite p-valeur possible.** Avec 5 graines par recette :

| test | répartitions | plus petite p-valeur bilatérale |
|---|---|---|
| permutation, deux groupes de 5 | $\binom{10}{5} = 252$ | 2/252 ≈ 0,0079 |
| permutation **appariée**, 5 paires | $2^5 = 32$ | 2/32 = **0,0625** |
| permutation appariée, 10 paires | $2^{10} = 1\,024$ | 2/1 024 ≈ 0,002 |

En Python, `itertools.combinations(range(10), 5)` énumère les 252 façons de choisir les cinq positions du groupe « a » parmi dix, et `itertools.product((1.0, -1.0), repeat=5)` les 32 façons de choisir les signes de cinq différences.

Avec cinq paires, même si une recette gagne avec **chaque** graine, le test apparié exact donne p = 0,0625 : il ne peut pas passer sous 0,05. Ce n'est pas un défaut du test : cinq résultats ne contiennent pas assez d'information pour cela. D'où la règle du lab : le test principal compare les **deux groupes** (252 répartitions), et l'intervalle bootstrap, lui, utilise l'appariement.

**Un exemple qui tourne.** Au lab (étape F), la base et la base sans warmup, sur les graines 1 à 5. À lancer dans `python`, depuis le dossier `katas/` de ton espace (`mon_travail/P16_methodologie/katas/`), une fois les katas P16.3 et P16.4 réussis :

```python
import numpy as np
from scipy import stats
from stats import bootstrap_ci, permutation_test  # your katas P16.3 and P16.4

base = [75.93, 76.72, 75.66, 75.66, 76.98]  # validation accuracy (%), seeds 1 to 5
no_warmup = [75.93, 74.34, 75.13, 75.13, 74.60]  # the same seeds
print(bootstrap_ci(no_warmup, base, paired=True, rng=np.random.default_rng(0)))
d = np.array(no_warmup) - np.array(base)  # paired differences
low, high = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
print(f"Student: [{low:.2f}, {high:.2f}]")
print(permutation_test(no_warmup, base))  # two groups: 252 rearrangements
print(permutation_test(no_warmup, base, paired=True))  # pairs: 32 sign flips
print(stats.ttest_ind(no_warmup, base, equal_var=False).pvalue)  # Welch
```

**Résultat** (machine de génération) :

```text
(-1.1640000000000157, -2.0100000000000025, -0.31800000000000067)
Student: [-2.57, 0.24]
0.031746031746031744
0.125
0.017263307694330803
```

Sans warmup, la précision baisse de 1,16 point en moyenne. L'intervalle bootstrap apparié à 95 % va de −2,01 à −0,32 et exclut 0 ; l'intervalle de Student, de −2,57 à +0,24, le contient (le paragraphe suivant dit lequel croire). Le test de permutation sur les deux groupes donne p = 8/252 ≈ 0,032 ; le test apparié, 4/32 = 0,125 (avec cinq paires, il ne peut pas faire mieux que 0,0625) ; Welch, 0,017. Trois tests, trois réponses : c'est pourquoi le protocole nomme **un** test principal à l'avance.

Et ici, l'appariement n'aide pas. Si la graine ne jouait aucun rôle commun aux deux recettes, l'écart-type des différences vaudrait $\sqrt{s_a^2 + s_b^2} = \sqrt{0{,}62^2 + 0{,}61^2} \approx 0{,}87$ ; l'appariement aide quand il est plus petit. Les différences par graine (0, −2,38, −0,53, −0,53, −2,38) ont un écart-type de **1,13**, plus grand : les deux recettes sont même corrélées négativement d'une graine à l'autre (−0,69, sur cinq valeurs seulement, ce qui peut être le hasard). Une explication possible, à vérifier : retirer le warmup change la trajectoire dès le premier pas, et la « chance » d'une graine n'est plus partagée. Ce n'est qu'une hypothèse : au P15, la ligne du cosinus, qui ajoutait pourtant un warmup, donnait des différences très stables (+4,69, +4,45, +4,02).

**Un intervalle trop étroit avec peu de valeurs.** workbookIA le signalait au §2.6 : le bootstrap marche mal sous une vingtaine de valeurs. Le rééchantillonnage ne voit que la dispersion des $n$ valeurs observées, qui sous-estime en moyenne celle de la population, et il ignore que cette dispersion est elle-même incertaine ; avec trois valeurs, ses bornes ne peuvent même pas sortir de la plus petite et de la plus grande. On le mesure : on tire 2 000 petits échantillons d'une loi normale de moyenne 0, et l'on compte combien de fois chaque intervalle « à 95 % » contient 0.

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
for n in (3, 5, 10, 20):
    hits_boot = hits_t = 0
    for _ in range(2000):  # 2000 small experiments; the true mean is 0
        x = rng.normal(size=n)
        means = x[rng.integers(0, n, (2000, n))].mean(axis=1)  # 2000 resamples
        low, high = np.quantile(means, [0.025, 0.975])  # percentile bootstrap
        hits_boot += low <= 0 <= high
        low, high = stats.t.interval(0.95, n - 1, loc=x.mean(), scale=stats.sem(x))
        hits_t += low <= 0 <= high
    print(f"n = {n:2d}: bootstrap {hits_boot / 2000:.1%}, Student {hits_t / 2000:.1%}")
```

**Résultat** (machine de génération, 4 s) :

```text
n =  3: bootstrap 75.6%, Student 95.2%
n =  5: bootstrap 83.5%, Student 94.4%
n = 10: bootstrap 90.0%, Student 94.0%
n = 20: bootstrap 94.0%, Student 96.1%
```

Avec cinq graines, l'intervalle bootstrap « à 95 % » ne contient la vraie valeur qu'environ 84 fois sur 100 ; celui de Student tient ses 95 % (à l'erreur de simulation près, environ un point), **si** les différences sont à peu près normales. D'où la pratique du lab : `analyze.py` donne les deux, et avec cinq graines on lit d'abord celui de Student ; le bootstrap reprend l'avantage avec beaucoup de valeurs, ou pour une statistique qui n'a pas de formule (une médiane, une précision calculée sur 378 images, image par image).

La validation de TriVision compte **378** images : une image vaut 0,26 point de précision, d'où les valeurs qui se répètent d'une graine à l'autre (75,66, 75,13…).

**Combien de graines ?** La taille d'échantillon de M08 §4, appliquée aux différences appariées : pour détecter un écart $\delta$ avec un écart-type des différences $s_d$, au seuil bilatéral de 5 % et une puissance de 80 % (une chance sur cinq de rater un vrai effet), $n \ge \left(\dfrac{(1{,}96 + 0{,}84)\, s_d}{\delta}\right)^2$. Cette formule suppose un test **idéal** (l'approximation normale d'un test apparié) au seuil 0,05. Pour le warmup, avec $s_d = 1{,}13$, détecter un écart de 1 point demande $(2{,}8 \times 1{,}13 / 1)^2 \approx 10$ graines ; un écart de 0,5 point, environ 40. Avec cinq graines, la même formule, retournée ($\delta = 2{,}8 \times s_d / \sqrt{5} \approx 1{,}25\, s_d$), dit que même ce test idéal ne détecte de façon fiable que des effets d'environ 1,4 point ou plus. Notre règle est plus exigeante : quatre comparaisons corrigées par Holm, donc la plus petite p comparée à 0,05/4 = 0,0125, dont le quantile normal vaut 2,50 au lieu de 1,96 : $((2{,}50 + 0{,}84) \times 1{,}13 / 1)^2 \approx 14$, soit une **quinzaine** de graines pour un effet de 1 point. Un effet plus petit peut exister sans être prouvé.

**Plusieurs comparaisons.** Quatre configurations comparées à la base, quatre tests au seuil de 5 % : sans correction, si les quatre tests étaient indépendants, la probabilité d'au moins un faux positif (le FWER) vaudrait $1 - 0{,}95^4 \approx 19\,\%$ (M08 §6). Ils ne le sont pas (ils partagent la même base), mais dans tous les cas elle ne dépasse pas $4 \times 0{,}05 = 20\,\%$ : c'est la borne qu'utilise **Bonferroni**, qui teste chacune au seuil 0,05/4 et garde ainsi le FWER sous 5 %. **Holm** (S. Holm, 1979 ; « hors programme » en M08, le voici) garde la même garantie et rejette au moins aussi souvent, souvent plus : on trie les $m$ p-valeurs, on multiplie la plus petite par $m$, la suivante par $m - 1$, … et l'on rend chaque valeur au moins égale à la précédente ; on compare ensuite à 0,05. Exemple : p = (0,004 ; 0,020 ; 0,030 ; 0,40) donne, corrigées par Holm, (0,016 ; 0,060 ; 0,060 ; 0,40) : seule la première passe. Bonferroni aurait donné (0,016 ; 0,080 ; 0,12 ; 1).

> ✅ **Comment vérifier** — Ta fonction `bootstrap_ci` (P16.3) rend les mêmes bornes que `scipy.stats.bootstrap(method="percentile")` avec le même générateur ; ta `permutation_test` (P16.4), les mêmes p-valeurs que `scipy.stats.permutation_test` en unilatéral, et en bilatéral avec la statistique $|T|$ et l'option `alternative="greater"` (la convention du bilatéral expliquée plus haut). `analyze.py` les applique aux entraînements du lab et affiche, pour chaque configuration, la différence, ses deux intervalles (bootstrap et Student), trois p-valeurs et la décision.

> ⚠️ **Pièges**
> - **« Pas significatif » lu comme « pas d'effet »** : un test qui ne rejette pas dit « ces données ne prouvent rien », souvent parce qu'il y a trop peu de graines. Écris « pas de preuve d'effet », et donne l'intervalle : il montre la taille des effets encore possibles.
> - **La p-valeur lue comme une probabilité que l'hypothèse soit vraie** (M08 §1) : c'est la probabilité, **si** l'hypothèse nulle est vraie, d'un écart au moins aussi grand.
> - **Garder le meilleur de N graines** : le tableau 6 de ResNet le fait pour la ResNet-110 (P15 §5), et le dit. Le maximum de cinq tirages est biaisé vers le haut : compare des moyennes.
> - **Un intervalle bootstrap sur cinq valeurs pris pour un intervalle à 95 %** : il est trop étroit (environ 84 %) ; donne celui de Student à côté, et dis-le.
> - **Des barres d'erreur sans légende** : écart-type, erreur type, intervalle à 95 % ? Elles ne disent pas la même chose (§6).
> - **Apparier ce qui ne l'est pas** : avec une autre architecture (`layernorm`), la même graine ne donne plus les mêmes poids de départ ; l'appariement ne garde alors que l'ordre des batchs et les augmentations. Il reste valide, mais il aide moins.

> 🏭 **En entreprise** — Un tableau de résultats sérieux donne la moyenne et l'écart-type sur n graines (« 76,1 ± 0,8, n = 5 ») ou un intervalle de confiance, et dit lequel. Dans une équipe, on lance les graines en parallèle (un job par graine) dès qu'une décision en dépend ; une seule graine suffit pour déboguer, jamais pour conclure.

---

## §3 · Comparer à budget égal ; la sensibilité aux hyperparamètres

*Exercices : P16.6, P16.11.*

**Pourquoi.** Une nouvelle méthode réglée avec vingt essais bat presque toujours une ligne de base réglée avec un seul. Et une méthode dont la précision s'effondre dès qu'on s'écarte de son learning rate idéal coûtera cher à chaque nouveau projet. Comparer honnêtement, c'est donner le même **budget** aux deux, et regarder toute la courbe, pas seulement son sommet.

> 💡 **Intuition** — Deux cuisiniers jugés sur leur meilleur plat : l'un a eu dix essais, l'autre un. Le concours ne dit rien sur les cuisiniers. L'analogie s'arrête là : en apprentissage, on peut aussi tracer la qualité en fonction du nombre d'essais, et voir lequel progresse le plus vite.

> 📖 **Définitions**
> - **Budget** : ce que coûte une comparaison, en **calcul** (epochs, heures de GPU) et en **réglage** (nombre d'essais d'hyperparamètres, aussi appelés *trials*). « À budget égal » : les mêmes epochs et le même nombre d'essais, sur la même grille de valeurs (à l'échelle près).
> - **Courbe de sensibilité** : la métrique en fonction d'un hyperparamètre, presque toujours le learning rate, en échelle logarithmique (1e-3, 3e-3, 1e-2…). Une méthode **robuste** a un sommet large ; une méthode fragile, un pic étroit.
> - **Performance attendue en fonction du budget** (*expected validation performance*, J. Dodge et coll., *Show Your Work*, 2019) : la meilleure précision de validation qu'on peut espérer avec k essais tirés au hasard, pour k = 1, 2, … ; deux méthodes se comparent sur toute cette courbe.

**Un exemple qui tourne : AdamW contre Lion, quatre learning rates chacun.** Au lab (étape E), chaque optimiseur reçoit quatre learning rates, sur la seule graine 0, 20 epochs ; pour Lion, le weight decay garde le produit $\eta\lambda = 1{,}5 \times 10^{-4}$ de la base (3e-3 × 0,05), où $\eta$ est le learning rate et $\lambda$ le weight decay (la part dont les poids rétrécissent à chaque pas, multipliée par $\eta$ dans AdamW et Lion). Précision de validation (%), machine de génération :

| learning rate | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 |
|---|---|---|---|---|---|---|
| AdamW | — | — | 74,60 | **76,46** | 74,34 | 74,60 |
| Lion | 67,46 | 73,02 | **75,40** | 75,13 | — | — |

AdamW varie peu : de 74,3 à 76,5 % sur une plage de 30 en learning rate ; trois valeurs sont à 0,3 point l'une de l'autre, et la meilleure, 3e-3, les dépasse d'environ 2 points, **sur une seule graine** : on la retient sans la dire démontrée meilleure, et l'on ne classe pas 1e-3, 1e-2 et 3e-2 entre eux. Lion s'effondre avec un learning rate trop petit (67,46 % à 1e-4 : des pas trop courts pour 20 epochs) et culmine à 1e-3, **trois fois** plus petit que celui d'AdamW, comme le papier l'annonce. Aucun des deux meilleurs n'est au bord de sa grille. Chacun a eu quatre essais : la comparaison finale (§2, lab étape F) utilise ces deux réglages, sur d'autres graines.

> ✅ **Comment vérifier** — Le rapport donne la grille de chaque méthode, le nombre d'essais, la graine de réglage, et la règle de choix ; si le meilleur réglage est au **bord** de la grille, la grille est élargie avant la comparaison finale.

> ⚠️ **Pièges**
> - **Garder les réglages de l'ancienne méthode pour la nouvelle sans les vérifier** : le papier de Lion conseille un learning rate 3 à 10 fois plus petit qu'avec AdamW (§5). Ici, Lion au learning rate d'AdamW (3e-3) ne perdait que 0,3 point sur une graine, mais 8 points à 1e-4 : seule une grille le dit.
> - **Le sommet au bord de la grille** : le vrai meilleur est peut-être plus loin ; élargis la grille.
> - **Régler et comparer sur les mêmes graines et la même validation** : la configuration réglée part avec un petit avantage (un « sur-apprentissage du réglage ») ; utilise d'autres graines pour la comparaison finale (§1), et un jeu de test pour le chiffre final.
> - **Comparer à des durées différentes** : une méthode plus lente par pas mais meilleure par epoch n'est pas meilleure à temps égal. Dis toujours si tu compares à epochs égaux ou à temps égal.

> 🏭 **En entreprise** — Un rapport sérieux donne l'espace de recherche (les valeurs essayées), le nombre d'essais et le budget de calcul de chaque méthode ; les grands laboratoires publient des courbes de sensibilité pour montrer qu'une méthode n'a pas été réglée à la main. Pour régler en vrai, on utilise Optuna (P05 §6) avec le même nombre d'essais pour chaque concurrent.

---

## §4 · Un entraînement stable : initialisation, normalisation, warmup, écrêtage

*Exercices : P16.7, P16.8, P16.10.*

**Pourquoi.** Un entraînement qui diverge à l'epoch 15 fait perdre tout ce qui précède ; un entraînement qui « marche moins bien » sans raison claire fait perdre des jours. PaLM, un modèle de langue de Google (2022), a connu une vingtaine de **pics de loss** pendant son entraînement, malgré l'écrêtage du gradient : l'équipe repartait d'un checkpoint (une sauvegarde de l'état, P08 §3) pris une centaine de pas avant le pic, en sautant 200 à 500 batchs. Savoir lire les courbes, et connaître les quatre leviers de la stabilité, fait gagner ce temps.

> 💡 **Intuition** — Descendre une montagne de nuit (workbookIA ch. 19 : la loss vue comme un paysage). Une bonne **initialisation** te pose sur un terrain praticable ; la **normalisation** aplanit le terrain ; le **warmup** te fait marcher à petits pas tant que tes yeux ne sont pas habitués ; l'**écrêtage** t'empêche de sauter quand tu glisses. L'analogie s'arrête là : en apprentissage, le terrain change pendant qu'on marche (les autres poids bougent aussi).

> 📖 **Définitions**
> - **Initialisation** : les poids de départ. Celle de He (ou de Kaiming, P15 §3) garde la variance des activations à peu près constante d'une couche ReLU à l'autre ; trop grande, les activations et les gradients explosent ; trop petite, ils s'éteignent. Le *zero γ* (une astuce de *Bag of Tricks*, citée au P15 §6) initialise à 0 l'échelle apprise $\gamma$ (définie juste après) de la dernière normalisation de chaque bloc résiduel : le bloc démarre comme l'identité.
> - **Normalisations** (pour un vecteur $\mathbf{x}$ de $C$ valeurs, puis une échelle $\gamma$ et un décalage $\beta$ appris) :
>   - **BatchNorm** (workbookIA §20.4.4) : chaque canal centré et réduit **sur le batch** ; elle dépend des autres exemples, et se comporte différemment en mode entraînement (`model.train()` : les statistiques du batch) et en mode évaluation (`model.eval()` : des moyennes mobiles gardées pendant l'entraînement) ;
>   - **LayerNorm** (workbookIA §20.4.8) : chaque **exemple** centré et réduit sur ses propres valeurs, $\hat{x}_i = (x_i - \mu)/\sqrt{\sigma^2 + \epsilon}$, où $\mu$ et $\sigma^2$ sont la moyenne et la variance de ses $C$ valeurs et $\epsilon$ (10⁻⁵ par défaut) une petite constante qui évite de diviser par 0 ; la norme des Transformers ;
>   - **RMSNorm** (B. Zhang et R. Sennrich, 2019) : la LayerNorm sans le centrage, $\hat{x}_i = x_i / \sqrt{\frac{1}{C}\sum_j x_j^2 + \epsilon}$ ; moins de calcul, et aussi bonne en pratique ; celle de LLaMA (la famille de modèles de langue ouverts de Meta) et de la plupart des grands modèles de langue (`nn.RMSNorm`).
> - **Warmup** (P15 §4) : le learning rate monte de presque 0 à sa valeur de pic pendant les premiers pas.
> - **Écrêtage du gradient** (*gradient clipping*, workbookIA §19.9) : si la norme globale du gradient dépasse un seuil, tous les gradients sont réduits du même facteur ; la direction ne change pas.
> - **Pic de loss** (*loss spike*) : un pas où la loss (ou la norme du gradient) bondit loin au-dessus de son niveau récent ; ton `find_spikes` (P16.7) les cherche au-delà de 3 fois la médiane des 50 pas précédents.

**Les trois normalisations sur deux exemples.** Pour deux vecteurs de quatre valeurs, sans $\gamma$ ni $\beta$ (`elementwise_affine=False`) :

```python
import torch
from torch import nn

torch.manual_seed(0)
x = torch.randn(2, 4) * 3 + 1  # 2 examples, 4 features
print(nn.LayerNorm(4, elementwise_affine=False)(x))  # each row: mean 0, variance 1
print(nn.RMSNorm(4, elementwise_affine=False)(x))  # each row: root mean square 1
print(nn.BatchNorm1d(4, affine=False)(x))  # each column, over the batch
```

**Résultat** (machine de génération) :

```text
tensor([[ 1.1918, -0.1481, -1.5251,  0.4814],
        [-0.8146, -1.1452,  0.7512,  1.2086]])
tensor([[ 1.3480,  0.0287, -1.3272,  0.6485],
        [-0.7903, -1.1207,  0.7750,  1.2324]])
tensor([[ 1.0000,  1.0000, -1.0000, -1.0000],
        [-1.0000, -1.0000,  1.0000,  1.0000]])
```

La LayerNorm et la RMSNorm traitent chaque ligne seule, et diffèrent peu ici (la moyenne de chaque ligne est petite devant sa dispersion). La BatchNorm, avec deux exemples seulement, ne peut produire que +1 et −1 dans chaque colonne : elle dépend des autres exemples du batch, d'où ses difficultés avec de très petits batchs. Dans un réseau convolutif, la « layer norm » d'une image se calcule sur tous ses canaux et pixels : `nn.GroupNorm(1, C)` (le `"ln"` du lab).

**Lire les courbes.** Trois courbes par entraînement : la loss d'entraînement, la norme du gradient **avant** écrêtage, le learning rate (le lab les écrit à chaque pas, `curves.py` les dessine). Les formes à reconnaître :

| ce que tu vois | ce que c'est, le plus souvent | quoi faire |
|---|---|---|
| la loss devient `nan` | un débordement : learning rate trop grand, une division par 0, un log de 0 | `find_spikes` sur la norme du gradient pour trouver le début ; learning rate plus petit, warmup, écrêtage ; vérifier les données de ce batch |
| la loss se bloque à l'entropie des classes (pour TriVision, 1,72 environ) et la précision à 23,5 % | le réseau ignore l'image : il donne à chaque classe sa fréquence dans l'entraînement, la meilleure réponse possible sans regarder ; sa cross-entropy moyenne vaut alors l'entropie des classes, $-\sum_k p_k \ln p_k$ ($p_k$ la part de la classe $k$ ; $\ln 6 = 1{,}79$ si les six classes étaient aussi fréquentes), et sa classe prédite est toujours la plus fréquente. Il est « mort » (des ReLU qui ne s'activent plus) après un pas trop grand | warmup, learning rate plus petit, normalisation |
| des pics isolés de la norme du gradient, la loss qui suit | des batchs difficiles combinés à un état fragile (PaLM) | écrêtage ; repartir d'un checkpoint en sautant des batchs |
| la loss baisse puis remonte lentement | learning rate trop grand en fin d'entraînement, ou sur-apprentissage (regarder la loss de validation) | décroissance du learning rate ; régularisation |
| la loss stagne dès le début | learning rate trop petit, gradients éteints, bug (P08 §4) | balayage du learning rate ; tester sur un tout petit batch |

**Un exemple qui tourne : le warmup, dans deux régimes.** Au lab (étape C), TriNet est entraîné 15 epochs à un learning rate élevé (0,01), sans écrêtage, avec et sans batch norm, avec et sans warmup, sur trois graines. Précision de validation moyenne (machine de génération) :

| | avec warmup | sans warmup | écart |
|---|---|---|---|
| avec batch norm | 72,66 % | 70,72 % | −1,9 point (perdu par chaque graine) |
| sans normalisation | 64,37 % | 36,42 % | −28 points ; la graine 1 meurt (23,54 %) |

![Les courbes de la graine 1 : loss, norme du gradient (échelle logarithmique) et learning rate des quatre configurations](figures/curves_warmup_seed1.png)

Le réseau sans normalisation ni warmup (en vert) meurt au **deuxième pas** : loss à 6,74, norme du gradient à 30,6, puis une loss bloquée à 1,72 (l'entropie des classes) et une norme du gradient qui s'éteint. Avec warmup (en rouge), le même réseau apprend. Avec batch norm (bleu et orange), le warmup ne gagne que deux points : la normalisation absorbe une partie du choc des premiers pas. L'effet d'un même élément de recette dépend donc du **régime** : un résultat d'ablation vaut pour les conditions où il a été mesuré.

> ✅ **Comment vérifier** — Pour chaque entraînement : la norme maximale du gradient, le nombre de pics (loss et norme), le pas d'une éventuelle divergence ; `train.py` les enregistre tous, et `curves.py` les dessine. Un entraînement stable a une norme de gradient qui reste dans le même ordre de grandeur après le warmup.

> ⚠️ **Pièges**
> - **Un écrêtage actif à chaque pas** : avec SGD, il fixe en fait la taille de chaque pas, et cache souvent un learning rate trop grand ou une loss mal mise à l'échelle ; regarde la norme avant écrêtage. Avec Adam ou AdamW, il change beaucoup moins de choses : ces optimiseurs divisent déjà chaque gradient par l'échelle de ses valeurs récentes, et un facteur commun à tous les gradients d'un pas s'y efface en grande partie. Au lab, la recette de base écrête à 1,0 alors que la norme médiane du gradient vaut 2,6 : l'écrêtage agit à **chacun** des 540 pas (mesuré sur la graine 1), et le retirer ne change la précision que de −0,16 point (intervalle [−0,68 ; +0,37]).
> - **Mesurer la norme après l'écrêtage** : elle vaut alors au plus le seuil, et l'on ne voit plus rien. `clip_grad_norm` rend la norme **avant**.
> - **BatchNorm avec de minuscules batchs** : statistiques bruitées, entraînement instable ; LayerNorm ou GroupNorm ne dépendent pas du batch.
> - **Conclure d'un seul entraînement « mort »** : à learning rate élevé, une graine peut mourir et une autre survivre ; le régime instable est justement celui où la variance entre graines explose.

> 🏭 **En entreprise** — Les grands entraînements tracent en direct la loss, la norme du gradient (globale et par couche), le learning rate, et alertent sur les pics ; ils gardent des checkpoints fréquents pour repartir en arrière. La recette de stabilité d'un Transformer moderne : RMSNorm avant chaque bloc, warmup de quelques milliers de pas, écrêtage à 1,0, AdamW avec un ε un peu plus grand ; P17 y revient.

---

## §5 · Les optimiseurs récents : AdamW, Lion, Muon ; et µP

*Exercices : P16.6, P16.9, P16.11.*

**Pourquoi.** AdamW est l'optimiseur par défaut depuis 2019 ; des concurrents promettent mieux, ou moins de mémoire. Un ingénieur de recherche doit savoir les lire, en implémenter un d'après sa formule, et les comparer honnêtement (§3).

> 🔗 **Pont** — workbookIA ch. 19 : momentum (§19.5.1), Adam (§19.5.5), AdamW et le weight decay découplé (§19.7) ; l'encadré 🕰️ « des optimiseurs après Adam » cite Lion et Muon.

> 💡 **Intuition** — AdamW règle la taille du pas de chaque poids selon l'historique de son gradient ; Lion ne garde que la **direction** (le signe) et fait le même pas partout, comme un marcheur qui avance toujours d'un mètre et ne choisit que le cap. L'analogie s'arrête là : le cap de Lion mélange le gradient du moment et une mémoire des précédents.

> 📖 **Définitions**
> - **AdamW** (Loshchilov et Hutter, 2019) : deux moyennes mobiles par poids (le gradient et son carré, `exp_avg` et `exp_avg_sq`), un pas normalisé par la racine de la seconde, et un weight decay **découplé** (appliqué directement aux poids, pas ajouté au gradient).
> - **Lion** (*EvoLved Sign Momentum*, X. Chen et coll., 2023, trouvé par une recherche automatique de programmes) : avec $\mathbf{m}$ le moment, $\mathbf{c} = \beta_1 \mathbf{m} + (1 - \beta_1)\mathbf{g}$, puis $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\,(\operatorname{sign}(\mathbf{c}) + \lambda \boldsymbol{\theta})$, puis $\mathbf{m} \leftarrow \beta_2 \mathbf{m} + (1 - \beta_2)\mathbf{g}$ ; $\beta_1 = 0{,}9$, $\beta_2 = 0{,}99$. Une seule moyenne mobile : moitié moins de mémoire qu'AdamW. Chaque poids bouge exactement de $\eta$ (hors weight decay) : la mise à jour a une norme plus grande, d'où un learning rate **3 à 10 fois plus petit** et un weight decay $\lambda$ **3 à 10 fois plus grand** qu'avec AdamW (§5 du papier), pour garder le même produit $\eta\lambda$.
> - **Muon** (K. Jordan, 2024) : pour chaque **matrice** de poids, le momentum est « orthogonalisé » (quelques itérations de Newton-Schulz, une suite de produits de matrices, le rendent proche d'une matrice dont toutes les directions ont la même force) avant d'être appliqué ; les autres paramètres (biais, normalisations, plongements, c'est-à-dire les tables de vecteurs qui représentent les mots d'un modèle de langue) restent confiés à AdamW. Dans PyTorch depuis la version 2.9 : `torch.optim.Muon`.
> - **µP** (*Maximal Update Parametrization*, G. Yang et coll., 2022) : une façon de mettre à l'échelle l'initialisation et les learning rates **selon la largeur** du réseau, telle que les meilleurs hyperparamètres d'un petit modèle restent les meilleurs pour un grand (*µTransfer*) : on règle sur un modèle de quelques millions de paramètres, et l'on transfère sans réglage au modèle de plusieurs milliards.

**Ce que garde chaque optimiseur.** L'état d'un optimiseur se lit dans `optimizer.state[p]` après un pas, pour une matrice de poids 100 × 100 :

```python
import torch
from torch import nn


def state_shapes(opt, p):  # what the optimizer keeps for parameter p
    return {key: tuple(value.shape) for key, value in opt.state[p].items()}


w = nn.Parameter(torch.randn(100, 100))
for name, opt in [
    ("AdamW", torch.optim.AdamW([w])),
    ("SGD momentum", torch.optim.SGD([w], lr=0.1, momentum=0.9)),
    ("Muon", torch.optim.Muon([w])),
]:
    (w**2).sum().backward()  # any loss: we only look at the state
    opt.step()
    opt.zero_grad()
    print(name, state_shapes(opt, w))
```

**Résultat** (machine de génération, torch 2.11) :

```text
AdamW {'step': (), 'exp_avg': (100, 100), 'exp_avg_sq': (100, 100)}
SGD momentum {'momentum_buffer': (100, 100)}
Muon {'momentum_buffer': (100, 100)}
```

AdamW garde deux tenseurs de la taille des poids (plus un compteur), SGD avec momentum et Lion un seul (ton `Lion` l'appelle `exp_avg`), Muon un seul. Pour un modèle de 7 milliards de paramètres en float32, la différence vaut 28 Go. Muon refuse ce qui n'est pas une matrice : `torch.optim.Muon([nn.Parameter(torch.ones(5))])` lève `ValueError: Muon only supports 2D parameters whereas we found a parameter with size: torch.Size([5])`.

**Un exemple qui tourne : ton Lion sur TriNet.** Au lab, `train.py --optimizer lion` utilise ton kata P16.9. Au balayage (étape E, graine 0), Lion atteint 75,40 % à son meilleur learning rate, 1e-3 ; AdamW, 76,46 % à 3e-3. Sur les graines 1 à 5 (étape F) : Lion **75,03 %** contre **76,19 %** pour AdamW, une différence de −1,16 point, intervalle bootstrap [−1,80 ; −0,42], p corrigée de Holm 0,095 : pas de preuve d'effet selon la règle du protocole, mais un indice qu'AdamW fait un peu mieux **ici**. Ce régime (un petit CNN, 20 epochs, 1 765 images, des batchs de 64) est loin de ceux où le papier mesure ses gains (des batchs de milliers d'exemples) : il écrit que le gain de Lion grandit avec la taille du batch, et qu'il ne fait sans doute pas mieux qu'AdamW sous 64 exemples par batch. Son gain de mémoire, lui, ne dépend pas du régime.

> 🧩 **Le minimum à savoir — un optimiseur PyTorch de l'intérieur** — Un optimiseur hérite de `torch.optim.Optimizer`. Son `__init__` appelle `super().__init__(params, defaults)`, où `defaults` est un dictionnaire de ses hyperparamètres (`{"lr": lr, "betas": betas, "weight_decay": weight_decay}`). PyTorch range alors les paramètres dans `self.param_groups`, une liste de **groupes** : chaque groupe est un dictionnaire, avec la clé `"params"` (la liste de ses tenseurs) et ses hyperparamètres (un groupe peut avoir son propre learning rate). `self.state` est un dictionnaire indexé par les paramètres eux-mêmes, vide au départ : on y range l'état de chaque poids (`self.state[p]["exp_avg"]`), que `state_dict()` sauvegarde avec le reste. La méthode `step()` parcourt les groupes et leurs paramètres, saute ceux dont `p.grad` vaut `None`, et modifie les poids **en place** (`p.mul_(…)`, `p.add_(…)`) sous `torch.no_grad()`, pour que l'autograd n'enregistre pas la mise à jour.

> ✅ **Comment vérifier** — Un optimiseur écrit d'après sa formule se vérifie contre la formule elle-même, pas à pas (le test P16.9 suit l'algorithme 2 du papier sur six pas), et par ses propriétés : avec Lion sans weight decay, chaque poids dont la direction n'est pas nulle bouge **exactement** de $\eta$.

> ⚠️ **Pièges**
> - **Lion avec le learning rate d'AdamW sans le vérifier** : le papier conseille un learning rate 3 à 10 fois plus petit, et un weight decay 3 à 10 fois plus grand ; règle les deux ensemble, sur une grille (§3). Dans notre petit régime, le learning rate d'AdamW ne coûtait que 0,3 point : la règle vient de grands modèles, mesure-la.
> - **Lion avec de petits batchs** : son avantage diminue avec de petits batchs (le papier : sans doute pas mieux qu'AdamW sous 64 exemples) et avec de fortes augmentations ; à petite échelle, ne t'attends pas à ses gains publiés.
> - **Muon sur tous les paramètres** : il ne s'applique qu'aux matrices des couches cachées ; le reste va à AdamW, avec son propre learning rate.
> - **Comparer des optimiseurs à une seule graine et un seul learning rate** : leur classement change souvent avec le learning rate ; compare les courbes de sensibilité (§3).

> 🏭 **En entreprise** — AdamW reste le choix par défaut ; on essaie un autre optimiseur quand la mémoire manque (Lion, ou Adafactor, qui ne garde pour une matrice que des moyennes par ligne et par colonne) ou quand un gain a été démontré sur un problème proche (Muon pour certains grands modèles de langue), toujours à budget de réglage égal. µP est utilisé par des laboratoires qui entraînent de très grands modèles, pour régler une fois, sur un petit modèle, ce qui coûterait une fortune à régler sur le grand.

---

## §6 · Écrire un rapport technique

*Exercices : P16.11, P16.14.*

**Pourquoi.** Une expérience qui n'est pas écrite n'existe pas pour l'équipe ; une expérience mal écrite la trompe. Le rapport technique est le livrable d'un ingénieur de recherche : il dit ce qu'on a cherché, comment, ce qu'on a trouvé, avec quelle incertitude, et ce qu'on ne sait pas.

> 💡 **Intuition** — Un compte rendu d'analyse médicale : le résultat, l'unité, l'intervalle de référence, la méthode, la date. Sans l'intervalle de référence, « 4,2 » ne veut rien dire. L'analogie s'arrête là : le rapport technique doit aussi dire ce qui a raté.

> 📖 **Définitions**
> - **Rapport technique** : un document de une à quatre pages, structuré : **résumé** (trois phrases, avec les chiffres), **question et hypothèses**, **protocole** (lien vers le commit qui le fige), **dispositif** (données, modèle, budget, matériel, versions), **résultats** (un tableau et une figure), **analyse** (statistiques, décisions), **limites** (ce que l'expérience ne permet pas de conclure, et pourquoi), **conclusion et suite**, **reproduire** (commande, commit, graines).
> - **Figure honnête** : elle montre **toutes** les mesures (un point par graine), dit ce que représentent les barres (écart-type ? intervalle à 95 % ?), ne coupe pas l'axe pour grossir un écart sans le signaler, et met côte à côte ce qui se compare (N. Rougier et coll., *Ten Simple Rules for Better Figures*, 2014).
> - **Menaces à la validité** (*threats to validity*) : ce qui pourrait rendre la conclusion fausse malgré des calculs justes : un seul dataset, une seule architecture, une validation qui a servi au réglage, une échelle réduite (P15 §6).

**Un exemple qui tourne : la figure du lab.** `analyze.py --figure` dessine, à gauche, **chaque** entraînement (un point par graine) et la moyenne de chaque configuration ; à droite, les différences appariées avec la base (un point par graine, légèrement décalés pour que les valeurs égales restent visibles), leur moyenne et ses deux intervalles à 95 %, bootstrap en noir et Student en gris (la légende du rapport doit le dire), autour d'une ligne à 0 :

![Les 25 entraînements de l'ablation (à gauche ; l'axe ne part pas de 0) et les différences appariées avec la base, avec leurs intervalles à 95 %, bootstrap en noir et Student en gris (à droite)](figures/ablation.png)

On y lit d'un coup d'œil ce que le tableau dit en chiffres : la layer norm perd environ 8 points, nettement ; l'écrêtage ne change rien de visible ; le warmup et Lion perdent environ un point chacun : leurs intervalles bootstrap (trop étroits avec cinq valeurs, §2) excluent 0, leurs intervalles de Student, plus larges, le touchent ou le contiennent, et leurs p-valeurs, corrigées pour quatre comparaisons, ne passent pas le seuil du protocole. Le rapport honnête dit tout cela : « pas de preuve d'effet selon notre règle ; un indice d'une perte d'environ un point, à confirmer avec une quinzaine de graines ». Certaines précisions sont égales : avec 378 images, la précision avance par pas de 0,26 point. L'axe de gauche ne part pas de 0 : on l'écrit dans la légende.

> ✅ **Comment vérifier** — Fais relire ton rapport par quelqu'un qui n'a pas vu l'expérience : peut-il dire, en une phrase, ce qui est démontré, ce qui ne l'est pas, et refaire l'expérience avec la section « reproduire » ?

> ⚠️ **Pièges**
> - **Les seules moyennes** : une moyenne sans dispersion cache le bruit ; une barre d'erreur sans légende ne dit rien.
> - **L'axe coupé** : un axe des ordonnées qui commence à 74 % transforme 0,5 point en falaise ; si tu le coupes, écris-le.
> - **Des limites oubliées** : une étude sur un petit CNN, 1 765 images et 20 epochs ne dit rien d'un Transformer entraîné sur des millions d'images ; dis-le.
> - **« Pas d'effet »** au lieu de « pas de preuve d'effet, intervalle [−0,9 ; +0,7] ».

> 🏭 **En entreprise** — Beaucoup d'équipes ont un modèle de rapport (souvent un document partagé ou un fichier Markdown dans le dépôt) relu avant toute décision ; le rapport de PJ4 suivra cette structure, et c'est une très bonne pièce de portfolio.

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| « la méthode gagne 1,3 point » sur une seule graine | la variation entre graines (0,5 à 1 point sur TriNet) | plusieurs graines, comparer à leur variation (§2) |
| le test a servi à choisir | un second jeu de validation, un chiffre final optimiste | décider sur la validation, regarder le test une fois (§1) |
| la règle de décision change après les résultats | jardin des sentiers qui bifurquent, HARKing | protocole écrit et figé avant (empreinte, commit) (§1) |
| cinq comparaisons, une « significative » | faux positifs multipliés | Holm ou Bonferroni (§2) |
| « pas significatif, donc inutile » | trop peu de graines pour l'effet cherché | « pas de preuve d'effet » + l'intervalle ; dimensionner le nombre de graines (§2) |
| un test apparié de cinq paires ne passe jamais 0,05 | 2⁵ = 32 répartitions, p minimale 0,0625 | test sur les deux groupes, ou plus de graines (§2) |
| la nouvelle méthode gagne, réglée avec plus d'essais | budget de réglage inégal | même grille et même nombre d'essais (§3) |
| le meilleur learning rate est au bord de la grille | grille trop étroite | élargir avant de comparer (§3) |
| loss bloquée à l'entropie des classes, précision de la classe majoritaire | réseau mort après un pas trop grand | warmup, learning rate plus petit, normalisation (§4) |
| `nan` après un pic de la norme du gradient | un pas énorme (batch difficile, état fragile) | checkpoint avant le pic, écrêtage, sauter des batchs (§4) |
| écrêtage actif à chaque pas | avec SGD : learning rate trop grand ; avec AdamW : peu d'effet | regarder la norme avant écrêtage, régler le seuil (§4) |
| Lion moins bon qu'AdamW « à réglage égal » | learning rate et weight decay d'AdamW | lr 3 à 10 fois plus petit, λ 3 à 10 fois plus grand (§5) |
| `ValueError: Muon only supports 2D parameters…` | Muon sur des biais ou des normalisations | deux groupes : Muon pour les matrices, AdamW pour le reste (§5) |
| une figure sans légende des barres, ou une seule moyenne | rapport qui cache le bruit | un point par graine, barres définies, limites écrites (§6) |

## Auto-évaluation

- [ ] Je sais écrire un protocole d'expérience avant les calculs : question, hypothèse chiffrée, métrique principale, ligne de base, graines, règle de décision (§1).
- [ ] Je sais dire pourquoi le test ne doit servir qu'une fois, et reconnaître un jardin des sentiers qui bifurquent (§1).
- [ ] Je sais calculer un intervalle bootstrap et une p-valeur par permutation, appariés ou non, dire ce que chacun mesure, et pourquoi, avec cinq graines, je donne aussi l'intervalle de Student (§2).
- [ ] Je sais corriger des p-valeurs par Holm, et estimer le nombre de graines nécessaire pour un effet donné (§2).
- [ ] Je sais organiser une comparaison à budget égal et lire une courbe de sensibilité (§3).
- [ ] Je sais diagnostiquer un entraînement instable à ses trois courbes et choisir le remède (§4).
- [ ] Je sais expliquer AdamW, Lion, Muon et µP en une phrase chacun, et j'ai écrit Lion d'après sa formule (§5).
- [ ] Je sais écrire un rapport technique d'une page avec une figure honnête et ses limites (§6).

## Pour aller plus loin

- **Le hasard des entraînements** : X. Bouthillier et coll., [« Accounting for Variance in Machine Learning Benchmarks »](https://arxiv.org/abs/2103.03098) (MLSys 2021), sur les sources de variance et leur poids ; J. Dodge et coll., [« Show Your Work »](https://arxiv.org/abs/1909.03004) (EMNLP 2019), sur la comparaison à budget de réglage.
- **Les sentiers qui bifurquent** : A. Gelman et E. Loken, [« The garden of forking paths »](https://sites.stat.columbia.edu/gelman/research/unpublished/p_hacking.pdf), un texte court et très clair.
- **Les outils** : la documentation de SciPy pour [`permutation_test`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) et [`bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) (et sa méthode BCa).
- **Les optimiseurs** : le papier de [Lion](https://arxiv.org/abs/2302.06675) (§5 sur le réglage) ; le billet de K. Jordan sur [Muon](https://kellerjordan.github.io/posts/muon/) ; [Tensor Programs V](https://arxiv.org/abs/2203.03466) pour µP.
- **La stabilité en vrai** : le §5.1 du papier de [PaLM](https://arxiv.org/abs/2204.02311) (les pics de loss et leur parade) ; [`nn.RMSNorm`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.RMSNorm.html) dans PyTorch.
- **Les figures** : N. Rougier et coll., [« Ten Simple Rules for Better Figures »](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833) (PLOS Computational Biology, 2014).
