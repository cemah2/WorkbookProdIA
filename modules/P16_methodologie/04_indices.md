# P16 · Indices

> **Bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3.** Les 💼 n'ont pas d'indices : leur corrigé donne une réponse modèle.

### P16.1 — Le protocole qui manquait

1. Fiche §1 : les définitions (hypothèse, métrique principale, ligne de base, validation et test), le jardin des sentiers qui bifurquent, les pièges.
2. a) Passe en revue : combien de graines ? sur quel jeu les décisions sont-elles prises ? combien de comparaisons ? quand la métrique a-t-elle été choisie (l'epoch 17) ? les astuces ont-elles eu le même réglage que la base ? c) Pense à la différence entre une étude **exploratoire** et une étude **confirmatoire**.
3. b) Reprends les clés de `protocol_ablation.json` (question, metric, baseline, seeds, common, configs, decision_rule) et écris chacune en une phrase pour son expérience.

### P16.2 — Lire un tableau de résultats

1. Fiche §2 : définitions (écart-type, erreur type, test de Welch) et pièges (meilleur de N, « pas significatif ») ; M08 §5 pour l'intervalle apparié.
2. a) Erreur type = $s / \sqrt{n}$. b) Le dénominateur de Welch est $\sqrt{s_a^2/n_a + s_b^2/n_b}$. e) Les différences par graine ont leur propre moyenne et leur propre écart-type : l'intervalle est $\bar{d} \pm t \cdot s_d / \sqrt{n}$.
3. b) Calcule d'abord $1{,}2^2$ et $1{,}0^2$, divise chacun par 5, additionne, prends la racine : c'est le dénominateur. e) Calcule l'écart-type des cinq différences (environ 0,16) : il est bien plus petit que celui de chaque méthode. Pourquoi ?

### P16.3 — Un intervalle bootstrap, identique à SciPy

1. Fiche §2 (l'intervalle bootstrap percentile) ; workbookIA §2.6 ; la docstring, qui fixe l'ordre des tirages.
2. Convertis `a` et `b` en tableaux NumPy de flottants et vérifie-les ; tire les indices avec `rng.integers(0, n, size=(n_resamples, n))` ; `x[indices]` donne un tableau `(n_resamples, n)` dont tu prends la moyenne par ligne (`axis=1`) ; `np.quantile` donne les deux bornes d'un coup.
3. Les lignes clés de la version indépendante :
   ```python
   ia = rng.integers(0, len(a), size=(n_resamples, len(a)))
   ib = rng.integers(0, len(b), size=(n_resamples, len(b)))
   values = a[ia].mean(axis=1) - b[ib].mean(axis=1)
   ```
   Si l'intervalle diffère de celui de SciPy, vérifie l'ordre des tirages (a, puis b) et les quantiles `(1 - confidence) / 2` et `(1 + confidence) / 2`.

### P16.4 — Un test de permutation, exact ou tiré au hasard

1. Fiche §2 (test de permutation, le tableau des répartitions) ; M08 §3 ; la docstring, qui définit « au moins aussi extrême » et la tolérance g.
2. Commence par le cas exact non apparié : `itertools.combinations(range(n), len(a))` énumère les groupes « a » possibles ; calcule la différence des moyennes de chacun, puis la part de celles qui sont au moins aussi extrêmes. Le cas apparié : `itertools.product((1, -1), repeat=n)` énumère les signes. `math.comb` dit combien il y a de répartitions, donc si le test peut être exact.
3. Pour le tirage aléatoire non apparié, une permutation par ligne : `orders = np.argsort(rng.random((n_resamples, n)), axis=1)` puis `pooled[orders]` ; les `len(a)` premières colonnes forment le groupe a. N'oublie ni le `+ 1` de la formule (C + 1)/(B + 1), ni la tolérance g = 1e-10 × le plus grand |x| (le test des ex aequo échoue sans elle).

### P16.5 — Plusieurs comparaisons, et combien de graines

1. Fiche §2 : « Plusieurs comparaisons » (Bonferroni, Holm, l'exemple), le tableau des répartitions, « Combien de graines ? » ; M08 §4 et §6.
2. a) Holm : trie, multiplie la k-ième plus petite par (m − k + 1), puis rends la suite croissante. b) $1 - (1 - \alpha)^m$ si les tests sont indépendants ; et une borne qui vaut toujours : $m\alpha$. c) La plus petite p bilatérale exacte est $2 / 2^n$.
3. d) $n \ge ((1{,}96 + 0{,}84) \times 0{,}4 / 0{,}3)^2$.

### P16.6 — Budget égal, sensibilité, optimiseurs

1. Fiche §3 (budget, courbe de sensibilité) et §5 (Lion, Muon, µP, le tableau des états).
2. a) Compte les essais de réglage de chaque méthode. b) Le papier de Lion : un learning rate 3 à 10 fois plus petit, un weight decay 3 à 10 fois plus grand, pour garder le produit $\eta\lambda$. c) Un float32 occupe 4 octets.
3. f) Une seule graine : quelle est la variation d'une graine à l'autre mesurée au lab (étape F) ? Un écart de 2 points entre deux learning rates est-il plus grand ?

### P16.7 — L'écrêtage du gradient, comparé à PyTorch, et les pics

1. Fiche §4 (l'écrêtage, les pics) ; workbookIA §19.9 (ta version NumPy) ; la docstring, qui donne les trois étapes de `clip_grad_norm` et la règle de `find_spikes`.
2. `clip_grad_norm` : rassemble les gradients non `None`, calcule la norme de chacun avec `torch.linalg.vector_norm(g, norm_type)`, puis la norme de ces normes (`torch.stack`), le coefficient, et multiplie chaque gradient **en place** (`g.mul_(…)`). `find_spikes` : une boucle sur `i` à partir de `window`, et `statistics.median`.
3. Le coefficient : `coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)` ; la multiplication en place se fait sous `torch.no_grad()`. Pour `find_spikes`, traite d'abord les valeurs non finies (`math.isfinite`), puis compare à `factor * median(history)`.

### P16.8 — Lire des courbes d'entraînement

1. Fiche §4 : le tableau « Lire les courbes » et les pièges ; lab, étape D (les courbes du réseau sans normalisation).
2. Pour chaque cas, regarde d'abord la norme du gradient (avant écrêtage) et le moment où le problème commence ; puis demande-toi si c'est l'optimisation (learning rate, normalisation), les données (un batch) ou la généralisation (validation contre entraînement).
3. 1) 1,72, c'est l'entropie des classes de TriVision : que prédit un réseau qui donne toujours la même réponse ? 3) Un écrêtage qui s'active à chaque pas cache quoi ? 5) Sur combien d'images la batch norm calcule-t-elle ses statistiques ?

### P16.9 — L'optimiseur Lion, d'après sa formule

1. Fiche §5 (la définition de Lion) ; l'algorithme 2 du papier ; la docstring (l'ordre des trois lignes, le nom `exp_avg`) ; la documentation de `torch.optim.Optimizer` (les groupes de paramètres, `self.state`).
2. Le constructeur vérifie les hyperparamètres puis appelle `super().__init__(params, defaults)` avec un dictionnaire de valeurs par défaut ; `step` parcourt `self.param_groups`, puis `group["params"]`, crée le moment au premier passage, et applique les trois lignes.
3. L'ordre, pour chaque paramètre : (1) la direction `c`, un mélange du moment et du gradient avec β1 ; (2) le weight decay, un rétrécissement du poids par le facteur `1 - lr * wd` ; (3) le pas de taille `lr`, à l'opposé de `torch.sign(c)` ; (4) **seulement ensuite**, la mise à jour du moment avec β2. Les opérations en place utiles : `p.mul_(…)`, `p.add_(…, alpha=…)`, `m.mul_(…).add_(…)`. Si la closure n'est pas appelée sous `torch.enable_grad()`, son `backward` échoue dans un `step` décoré par `@torch.no_grad()`.

### P16.10 — Que change le retrait du warmup ?

1. Fiche §4 (le warmup, la normalisation, le tableau des courbes) ; P15 §4 (le warmup).
2. Pense à ce que la batch norm fait à l'échelle des activations, quel que soit le learning rate ; et à ce qui arrive à un réseau sans normalisation qui fait un très grand pas dès le premier batch.
3. Regarde la colonne « max grad norm » des sorties de l'étape C, puis les courbes de l'étape D : où la norme du gradient explose-t-elle ?

### P16.11 — Une ablation sur TriVision, cinq graines, et son rapport

1. `03_lab.md`, étape par étape ; fiche §1 (protocole), §2 (statistiques), §3 (budget), §6 (rapport) ; le modèle `RAPPORT.md`.
2. Si un script échoue à l'import (`ModuleNotFoundError: No module named 'stats'`), c'est qu'il ne trouve pas tes katas : il les cherche dans le dossier `katas` voisin du sien. Si `/data/trivision/cache_64x48.pt` manque, refais l'étape G du lab de P08.
3. Pour le rapport : chaque configuration reçoit une phrase de la forme « effet / pas de preuve d'effet (différence +x,xx point, intervalle [a ; b], p corrigée = …) » ; les limites portent sur ce que l'expérience ne couvre pas (un dataset, une architecture, 20 epochs, 5 graines, des learning rates choisis sur la validation).
