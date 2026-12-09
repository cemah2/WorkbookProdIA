# P16 · Exercices

> Règle d'étude : **bloqué 15 minutes → indice 1 (`04_indices.md`) ; encore 5 minutes → indice 2, puis indice 3.** Les corrigés sont dans `05_solutions.md` : ouvre-les après avoir écrit ta réponse dans ta feuille (`mon_travail/P16_methodologie/06_mes_reponses.md`).
>
> Comme en P15, **un énoncé donne l'objectif et les critères de réussite, pas la méthode** (BIBLE §8).
>
> Les katas (🔨) se font dans `mon_travail/P16_methodologie/katas/` (copiés par `python tools/start_module.py P16`). Les tests les comparent à SciPy, à PyTorch et à l'algorithme du papier de Lion :
>
> ```bash
> python -m pytest modules/P16_methodologie/tests/test_stats.py -q        # P16.3, P16.4
> python -m pytest modules/P16_methodologie/tests/test_stability.py -q    # P16.7
> python -m pytest modules/P16_methodologie/tests/test_lion.py -q         # P16.9
> ```
>
> Tant qu'une fonction lève `NotImplementedError`, ses tests s'affichent ⏳. Le lab utilise tes quatre katas : fais-les avant les étapes qui les importent : P16.7, P16.3 et P16.4 avant l'étape C (les entraînements et leur analyse), P16.9 avant l'étape E (Lion).

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P16.1 | Le protocole qui manquait | 🧠 | ★ | 25 min |
| P16.2 | Lire un tableau de résultats | 🧠 | ★★ | 35 min |
| P16.3 | Un intervalle bootstrap, identique à SciPy | 🔨 | ★★ | 45 min |
| P16.4 | Un test de permutation, exact ou tiré au hasard | 🔨 | ★★ | 1 h 10 |
| P16.5 | Plusieurs comparaisons, et combien de graines | 🧠 | ★★ | 25 min |
| P16.6 | Budget égal, sensibilité, optimiseurs | 🧠 | ★★ | 30 min |
| P16.7 | L'écrêtage du gradient, comparé à PyTorch, et les pics | 🔨 | ★★ | 40 min |
| P16.8 | Lire des courbes d'entraînement | 🧠 | ★★ | 25 min |
| P16.9 | L'optimiseur Lion, d'après sa formule | 🔨 | ★★ | 55 min |
| P16.10 | Que change le retrait du warmup ? | 🔮 | ★ | 15 min |
| P16.11 | Une ablation sur TriVision, cinq graines, et son rapport | 🧪 📏 | ★★★ | 2 h 45 |
| P16.12 | « Comment sais-tu que ton amélioration est réelle ? » | 💼 | ★★ | 5 min |
| P16.13 | « Ton entraînement diverge après quelques heures : que fais-tu ? » | 💼 | ★★ | 5 min |
| P16.14 | « Présente-moi une étude que tu as menée : qu'est-ce qui pourrait être faux ? » | 💼 | ★★ | 5 min |

---

### P16.1 — Le protocole qui manquait 🧠 ★ ⏱️ 25 min
*P16 §1*

**Objectif** : reconnaître une expérience sans protocole, et en écrire un.

Une collègue t'envoie ce message : « J'ai essayé cinq astuces sur TriNet (mixup, label smoothing, dropout, un autre learning rate, EMA des poids), une graine chacune. Le dropout donne 77,8 % sur le test contre 76,5 % pour la base : on l'ajoute ? J'ai aussi regardé la précision à chaque epoch, et à l'epoch 17 l'EMA fait 78,1 % sur le test, mieux que le dropout. »

(Rappels : le **mixup** et le **label smoothing** sont deux astuces d'entraînement du P15 §4, qui mélangent des paires d'images ou adoucissent les étiquettes ; le **dropout** éteint au hasard des neurones pendant l'entraînement, workbookIA ch. 20 ; l'**EMA des poids** évalue une moyenne mobile exponentielle des poids des derniers pas au lieu des poids du dernier pas.)

a) Relève au moins **quatre** problèmes de méthode, chacun en une phrase.

b) Écris le protocole (en français, pas en JSON) qu'elle aurait dû écrire avant : question, hypothèses chiffrées, métrique principale, ligne de base, variables contrôlées, graines, usage de la validation et du test, règle de décision.

c) Elle répond : « Mais si je fixe tout à l'avance, je ne peux plus rien découvrir. » Que lui réponds-tu, en deux phrases ?

**Critères de réussite** : en a), quatre problèmes différents (pas quatre fois « une seule graine ») ; en b), une règle de décision qu'un tiers pourrait appliquer sans toi.

### P16.2 — Lire un tableau de résultats 🧠 ★★ ⏱️ 35 min
*P16 §2*

**Objectif** : lire des résultats bruités sans se faire piéger.

Un papier publie ce tableau (précision de validation, %) :

| méthode | moyenne ± écart-type | graines |
|---|---|---|
| base | 76,0 ± 1,0 | 5 |
| A | 77,0 ± 1,2 | 5 |
| B | 78,3 | 1 (« meilleur run ») |

a) Calcule l'erreur type de la moyenne de base et de A. Laquelle des deux grandeurs (écart-type ou erreur type) dit de combien varie un entraînement ? de combien varie la moyenne de cinq ?

b) Calcule la statistique t de Welch pour A contre base, $t = (\bar{a} - \bar{b})/\sqrt{s_a^2/n_a + s_b^2/n_b}$. Sachant que pour environ 8 degrés de liberté, |t| doit dépasser 2,31 pour un test bilatéral au seuil de 5 %, que conclus-tu ?

c) Que peux-tu dire de B ? Que faudrait-il demander aux auteurs ?

d) Les auteurs écrivent « A n'apporte pas d'amélioration significative, donc A ne sert à rien ». Corrige la phrase.

e) Les cinq graines de A et de base sont les mêmes (graines 0 à 4), et les différences par graine valent +0,8, +1,1, +0,9, +1,2, +1,0. Qu'est-ce que cela change ? Calcule l'intervalle de Student de la différence appariée (M08 §5 ; pour 4 degrés de liberté, $t_{0,975} = 2{,}776$).

**Critères de réussite** : des valeurs numériques en a), b) et e) ; en e), une conclusion différente de celle de b), expliquée.

### P16.3 — Un intervalle bootstrap, identique à SciPy 🔨 ★★ ⏱️ 45 min
*P16 §2 · kata `katas/stats.py` (`bootstrap_ci`) · tests `tests/test_stats.py`*

**Objectif** : écrire l'intervalle de confiance bootstrap percentile d'une différence de moyennes, indépendant ou apparié, de façon reproductible.

**Critères de réussite** : les tests du bootstrap passent (`-k bootstrap`) : mêmes bornes que `scipy.stats.bootstrap(…, method="percentile")` avec le même générateur, en apparié et en indépendant, pour deux niveaux de confiance et des tailles différentes ; un intervalle apparié nettement plus étroit quand les graines sont corrélées ; les erreurs. Tu n'as pas le droit d'appeler SciPy dans ton kata.

### P16.4 — Un test de permutation, exact ou tiré au hasard 🔨 ★★ ⏱️ 1 h 10
*P16 §2 · kata `katas/stats.py` (`permutation_test`) · tests `tests/test_stats.py`*

**Objectif** : écrire le test de permutation de M08, pour deux groupes ou pour des paires, exact quand c'est possible, et robuste aux ex aequo.

**Critères de réussite** : les tests de la permutation passent (`-k permutation`) : mêmes p-valeurs que `scipy.stats.permutation_test` pour les tests exacts (`greater`, `less` et bilatéral au sens de M08, |T| ≥ |t|, apparié ou non, y compris pour deux groupes de tailles différentes), les ex aequo comptés malgré les erreurs d'arrondi, p = 2/32 pour cinq paires qui donnent toutes raison à a, la formule (C + 1)/(B + 1) en tirage aléatoire, la reproductibilité, les erreurs. Tu n'as pas le droit d'appeler SciPy dans ton kata.

### P16.5 — Plusieurs comparaisons, et combien de graines 🧠 ★★ ⏱️ 25 min
*P16 §2*

**Objectif** : corriger pour les comparaisons multiples et dimensionner une expérience.

a) Une ablation compare cinq configurations à la base ; les p-valeurs brutes sont 0,003 ; 0,011 ; 0,020 ; 0,30 ; 0,72. Lesquelles sont « significatives » au seuil de 5 % sans correction, avec Bonferroni, avec Holm ? Donne les p corrigées.

b) Sans correction, et si aucune des cinq configurations n'avait d'effet, quelle serait la probabilité d'au moins un faux positif si les cinq tests étaient indépendants ? Quelle borne reste vraie quelle que soit la dépendance entre les tests, et pourquoi ces cinq tests sont-ils probablement dépendants ?

c) Avec un test de permutation **apparié** exact, combien faut-il de graines au minimum pour qu'une p-valeur bilatérale puisse passer sous 0,05 ? sous 0,01 ?

d) Dans le lab de P15, les différences appariées du label smoothing avaient un écart-type d'environ 0,4 point. Combien de graines faudrait-il pour détecter un effet de 0,3 point avec une puissance de 80 % au seuil bilatéral de 5 % (formule de la fiche §2) ? Qu'en conclus-tu sur l'expérience de P15 ?

**Critères de réussite** : des nombres exacts en a) et c), un ordre de grandeur en d) et une phrase de conclusion.

### P16.6 — Budget égal, sensibilité, optimiseurs 🧠 ★★ ⏱️ 30 min
*P16 §3 et §5*

**Objectif** : juger une comparaison d'optimiseurs et connaître leurs principes.

a) Un billet de blog compare AdamW (lr = 3e-3, la valeur qui marche depuis des mois sur ce problème) et Lion (cinq learning rates essayés, le meilleur gardé) : « Lion gagne 1 point ». Qu'est-ce qui cloche ? Comment refaire la comparaison ?

b) Tu essaies Lion avec le learning rate et le weight decay d'AdamW (3e-3 et 0,05). Que prévoit le papier de Lion, que proposes-tu à la place (deux valeurs, justifiées par la règle du papier), et comment le vérifier ? (Le lab, étape E, mesure ce qu'il en est dans notre petit régime.)

c) Combien de tenseurs de la taille des poids gardent AdamW, Lion, SGD avec momentum, Muon ? Pour un modèle de 1 milliard de paramètres en float32, quelle mémoire économise Lion par rapport à AdamW ?

d) Pourquoi `torch.optim.Muon` refuse-t-il les biais, et que fait-on de ces paramètres ?

e) En une phrase : quel problème µP résout-il, et pourquoi intéresse-t-il les laboratoires qui entraînent de très grands modèles ?

f) Ta courbe de sensibilité pour AdamW, sur une seule graine, va de 74,3 à 76,5 % entre 1e-3 et 3e-2 : trois valeurs à 0,3 point l'une de l'autre, et 3e-3 environ 2 points au-dessus. Qu'en conclus-tu, et qu'est-ce que tu n'en conclus pas ?

**Critères de réussite** : en b), deux valeurs numériques ; en c), un nombre de gigaoctets.

### P16.7 — L'écrêtage du gradient, comparé à PyTorch, et les pics 🔨 ★★ ⏱️ 40 min
*P16 §4 · kata `katas/stability.py` (`clip_grad_norm`, `find_spikes`) · tests `tests/test_stability.py`*

**Objectif** : écrire l'écrêtage par la norme globale sur les gradients d'un modèle PyTorch, et un détecteur de pics pour les courbes d'entraînement.

**Critères de réussite** : tous les tests de `test_stability.py` passent : même norme rendue et mêmes gradients que `torch.nn.utils.clip_grad_norm_` pour trois normes et trois seuils, les gradients manquants, aucun gradient, les valeurs non finies (avec et sans erreur) ; les pics d'exemples construits à la main (la médiane, les premiers pas, les NaN). Tu n'as pas le droit d'appeler `clip_grad_norm_` dans ton kata.

### P16.8 — Lire des courbes d'entraînement 🧠 ★★ ⏱️ 25 min
*P16 §4 · lab, étape D*

**Objectif** : diagnostiquer un entraînement à ses courbes.

Pour chaque description, donne le diagnostic le plus probable et le premier remède :

1. La loss d'entraînement descend jusqu'à 1,3, puis remonte d'un coup à 1,72 et ne bouge plus ; la précision de validation vaut 23,5 % ; la norme du gradient a atteint plusieurs centaines juste avant.
2. La loss devient `nan` au pas 412 ; la norme du gradient était stable vers 3, puis vaut 2 800 au pas 411.
3. La norme du gradient avant écrêtage vaut entre 8 et 15 à **chaque** pas, pour un seuil d'écrêtage de 1.
4. La loss d'entraînement baisse régulièrement ; celle de validation baisse jusqu'à l'epoch 8, puis remonte.
5. Avec une batch norm et des batchs de 2 images (la mémoire manquait), la loss oscille fortement et la précision de validation est bien plus basse qu'en entraînement.
6. Trois pics isolés de la loss, aux pas 1 200, 3 400 et 5 100, chacun résorbé en une centaine de pas.

**Critères de réussite** : six diagnostics différents, chacun avec une vérification ou un remède concret.

### P16.9 — L'optimiseur Lion, d'après sa formule 🔨 ★★ ⏱️ 55 min
*P16 §5 · kata `katas/lion.py` (`Lion`) · tests `tests/test_lion.py`*

**Objectif** : écrire un optimiseur PyTorch d'après l'algorithme 2 du papier de Lion (Chen et coll., 2023, `arXiv:2302.06675`).

**Critères de réussite** : tous les tests de `test_lion.py` passent : le premier pas calculé à la main, l'égalité avec l'algorithme du papier sur six pas (avec et sans weight decay), les groupes de paramètres, les gradients manquants, la reprise par `state_dict`, la closure, les erreurs. Au lab, `--optimizer lion` entraîne TriNet avec ton optimiseur.

### P16.10 — Que change le retrait du warmup ? 🔮 ★ ⏱️ 15 min
*P16 §4 · `03_lab.md`, étape C*

**Objectif** : prédire, puis mesurer, l'effet du retrait du warmup dans deux régimes.

Avant de lancer l'étape C du lab, écris dans ta feuille tes prédictions pour TriNet à learning rate élevé (0,01), sans écrêtage, 15 epochs, trois graines : (a) **avec** batch norm, le retrait du warmup change la précision de validation moyenne de plus de 3 points, de 1 à 3 points, ou de moins de 1 point ? (b) **sans** normalisation, même question ; et combien des trois graines finissent avec un réseau « mort » (23,5 %) ? Puis lance, et compare.

**Critères de réussite** : les prédictions écrites avant ; l'écart mesuré, expliqué en deux phrases avec les courbes de l'étape D.

### P16.11 — Une ablation sur TriVision, cinq graines, et son rapport 🧪 📏 ★★★ ⏱️ 2 h 45
*P16 §1 à §6 · `03_lab.md`, étapes A à H*

**Objectif** : mener de bout en bout une étude d'ablation honnête sur TriNet : protocole écrit d'avance, réglage à budget égal, cinq graines, statistiques, test regardé une fois, rapport.

**Critères de réussite** :
- tes quatre katas passent leurs tests (le lab les utilise) ;
- l'empreinte SHA-256 du protocole d'ablation est notée **avant** le lancement, et le protocole n'est pas modifié ensuite (ou l'écart est écrit) ;
- le tableau 📏 de l'étape F est rempli (5 configurations × 5 graines) avec la sortie d'`analyze.py`, et la figure `results/ablation.png` est produite ;
- la précision de test n'est calculée qu'une fois, pour la recette retenue (étape G) ;
- le rapport (`RAPPORT.md`, étape H) suit la structure de la fiche §6, donne pour chaque configuration une décision, une différence et son intervalle, et au moins trois limites.

### P16.12 — « Comment sais-tu que ton amélioration est réelle ? » 💼 ★★ ⏱️ 5 min
*P16 §1 et §2*

Réponds en 60 secondes, à voix haute, avec un exemple chiffré tiré de ton lab. Puis réponds aux relances du corrigé.

### P16.13 — « Ton entraînement diverge après quelques heures : que fais-tu ? » 💼 ★★ ⏱️ 5 min
*P16 §4*

Réponds en 60 secondes, à voix haute : ce que tu regardes, dans quel ordre, et les remèdes. Puis réponds aux relances du corrigé.

### P16.14 — « Présente-moi une étude que tu as menée : qu'est-ce qui pourrait être faux ? » 💼 ★★ ⏱️ 5 min
*P16 §6*

Présente ton ablation du lab en 60 secondes : la question, le dispositif, le résultat avec son incertitude, et deux limites. Puis réponds aux relances du corrigé.
