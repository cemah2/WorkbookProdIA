# P16 · Solutions

> À ouvrir **après** avoir écrit ta réponse. Les sorties citées sont réelles (machine de génération : 2 vCPU, Xeon à 2,8 GHz, Python 3.13, torch 2.11.0+cpu, SciPy 1.16.3 ; `solutions/lab/references_generation.txt`).

### P16.1 — Le protocole qui manquait

a) Les problèmes :
1. **Une graine par astuce** : la variation d'une graine à l'autre (environ un point sur TriNet, lab étape F) est de l'ordre des écarts annoncés (1,3 point) ; rien n'est démontré.
2. **Le test sert à décider** : il devient un jeu de validation, et le chiffre final est optimiste.
3. **La métrique choisie après coup** : « à l'epoch 17 » est un sentier qui bifurque ; parmi 20 epochs et 5 astuces, le maximum est biaisé vers le haut.
4. **Cinq comparaisons sans correction** : même sans aucun effet, la probabilité d'un faux positif au seuil de 5 % peut atteindre 23 % ($1 - 0{,}95^5$).
5. **Un réglage inégal** : un « autre learning rate » est une astuce de réglage ; la base a-t-elle eu le même essai ? Les astuces ont-elles chacune leur meilleur réglage ?
6. **Pas d'hypothèse ni de règle de décision** : « on l'ajoute ? » n'a pas de critère.

b) Un protocole possible : *Question* : lesquelles de ces cinq astuces améliorent la précision de validation de TriNet après 20 epochs ? *Hypothèses* : chacune améliore la précision d'au moins 1 point. *Métrique principale* : précision de validation à la dernière epoch (pas la meilleure epoch). *Ligne de base* : la recette actuelle, avec son learning rate réglé comme celui des astuces (même grille, même graine de réglage). *Variables contrôlées* : données, epochs, augmentation, batch, matériel. *Graines* : 1 à 5, les mêmes pour toutes les configurations (la graine 0 sert au réglage). *Validation et test* : décisions sur la validation ; le test une fois, pour la recette finale. *Règle* : test de permutation exact sur les deux groupes, bilatéral, Holm sur les cinq comparaisons, « effet » si la p corrigée est sous 0,05 ; on rapporte toujours la différence et son intervalle bootstrap.

c) « Fixer le protocole n'interdit pas d'explorer : on peut fouiller librement une première expérience, à condition de l'appeler exploratoire. Ce qu'elle trouve devient une hypothèse, que l'on confirme ensuite avec un protocole écrit d'avance et de nouvelles graines. »

**Erreurs fréquentes** : ne voir que le problème des graines ; proposer de « regarder le test une dernière fois pour choisir ». **Variante** : écris le protocole en JSON, au format du lab, et lance `experiment.py --dry-run` dessus.

### P16.2 — Lire un tableau de résultats

a) Erreur type de la base : 1,0/√5 ≈ **0,45** ; de A : 1,2/√5 ≈ **0,54**. L'**écart-type** dit de combien varie **un** entraînement ; l'**erreur type**, de combien varierait la **moyenne** de cinq.

b) $t = (77{,}0 - 76{,}0)/\sqrt{1{,}44/5 + 1/5} = 1{,}0/0{,}70 \approx$ **1,43**, sous 2,31 : le test de Welch ne rejette pas l'hypothèse nulle au seuil de 5 % (les degrés de liberté de Welch valent ici 7,8). Pas de preuve d'effet.

c) B n'a qu'un « meilleur run » : un maximum, biaisé vers le haut, sans dispersion. Il faut demander la moyenne et l'écart-type de B sur les mêmes cinq graines, et combien de runs ont été faits pour trouver ce meilleur.

d) « Avec cinq graines, A n'apporte pas d'amélioration **démontrée** (+1,0 point, non significatif) ; un effet de l'ordre du point reste possible. »

e) L'appariement retire la variation commune aux deux méthodes (une graine favorable l'est pour les deux). Les différences ont une moyenne de **1,0** et un écart-type de **0,16** ; l'intervalle de Student vaut $1{,}0 \pm 2{,}776 \times 0{,}16/\sqrt{5} = 1{,}0 \pm 0{,}20$, soit **[0,80 ; 1,20]** : il exclut 0 nettement. Les mêmes données, analysées en paires, indiquent nettement un gain d'environ un point, **si** les différences sont à peu près normales (ce que cinq valeurs ne permettent pas de vérifier : d'où la préférence pour la permutation en P16.12). (Un test de permutation apparié exact donnerait p = 2/32 = 0,0625 : avec cinq paires, il ne peut pas descendre plus bas, d'où l'intérêt de l'intervalle.)

**Erreurs fréquentes** : confondre écart-type et erreur type ; comparer B (un maximum) aux moyennes ; écrire « A ne sert à rien ».

### P16.3 — Un intervalle bootstrap, identique à SciPy

```python
def bootstrap_ci(a, b, *, paired=False, n_resamples=10_000, confidence=0.95, rng=None):
    a = _as_sample(a, "a")  # 1-D float array, non-empty, finite (else ValueError)
    b = _as_sample(b, "b")
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"each sample needs at least 2 values, got {len(a)} and {len(b)}")
    if paired and len(a) != len(b):
        raise ValueError(f"paired samples must have the same length, got {len(a)} and {len(b)}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    rng = np.random.default_rng() if rng is None else rng
    estimate = float(a.mean() - b.mean())
    if paired:
        d = a - b
        i = rng.integers(0, len(d), size=(n_resamples, len(d)))
        values = d[i].mean(axis=1)
    else:
        ia = rng.integers(0, len(a), size=(n_resamples, len(a)))
        ib = rng.integers(0, len(b), size=(n_resamples, len(b)))
        values = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    low, high = np.quantile(values, [(1 - confidence) / 2, (1 + confidence) / 2])
    return estimate, float(low), float(high)
```

`x[i]`, avec `i` un tableau d'indices de forme `(n_resamples, n)`, construit d'un coup tous les rééchantillons (l'**indexation avancée** de NumPy) ; la moyenne par ligne donne les `n_resamples` valeurs bootstrap. Le code complet est dans `solutions/katas/stats.py`. **Erreurs fréquentes** : tirer `b` avant `a` (les bornes diffèrent de SciPy) ; rééchantillonner `a` et `b` avec les **mêmes** indices en mode indépendant ; `np.percentile(values, 0.025)` (un percentile s'exprime en %, un quantile entre 0 et 1). **Variante** : la méthode BCa (*bias-corrected and accelerated*), la valeur par défaut de SciPy, corrige l'intervalle percentile quand la distribution bootstrap est asymétrique ; compare les deux sur les résultats du lab.

### P16.4 — Un test de permutation, exact ou tiré au hasard

```python
def _null_statistics(a, b, paired, n_resamples, rng):
    if paired:
        d = a - b
        n = len(d)
        if 2**n <= n_resamples:  # exact: every sign pattern
            signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
            return (signs * d).mean(axis=1), True
        signs = rng.choice((1.0, -1.0), size=(n_resamples, n))
        return (signs * d).mean(axis=1), False
    pooled = np.concatenate([a, b])
    n, n_a = len(pooled), len(a)
    if math.comb(n, n_a) <= n_resamples:  # exact: every possible group a
        total = pooled.sum()
        sums_a = np.array([pooled[list(c)].sum() for c in itertools.combinations(range(n), n_a)])
        return sums_a / n_a - (total - sums_a) / (n - n_a), True
    orders = np.argsort(rng.random((n_resamples, n)), axis=1)  # random permutations
    shuffled = pooled[orders]
    return shuffled[:, :n_a].mean(axis=1) - shuffled[:, n_a:].mean(axis=1), False


def permutation_test(a, b, *, paired=False, alternative="two-sided", n_resamples=9_999, rng=None):
    ...  # the checks of the docstring
    observed = float(a.mean() - b.mean())
    null, exact = _null_statistics(a, b, paired, n_resamples, rng)
    gamma = 1e-10 * float(max(np.abs(a).max(), np.abs(b).max()))  # rounding errors
    if alternative == "greater":
        extreme = null >= observed - gamma
    elif alternative == "less":
        extreme = null <= observed + gamma
    else:
        extreme = np.abs(null) >= abs(observed) - gamma
    if exact:
        return float(extreme.mean())
    return float((extreme.sum() + 1) / (len(null) + 1))
```

La somme du groupe « a » suffit pour chaque répartition (celle de b s'en déduit), ce qui évite de recalculer deux moyennes. **Pourquoi la tolérance** : avec des précisions comme 0,7619, deux répartitions de même différence exacte peuvent donner des flottants qui diffèrent au 16e chiffre ; sans tolérance, le test des ex aequo donne p = 0,284 au lieu de 1/3 (valeur vérifiée en arithmétique entière). **Erreurs fréquentes** : oublier la répartition observée dans le compte exact ; `C / B` au lieu de `(C + 1)/(B + 1)` en tirage aléatoire (p = 0 est impossible : la répartition observée est l'une des possibles) ; doubler la plus petite p unilatérale au lieu de comparer |T| à |t| : c'est la convention par défaut de SciPy, pas celle du contrat (M08) ; les deux coïncident quand la distribution de T est symétrique (des paires, deux groupes de même taille), pas sinon (les groupes de 7 et 4 du test : 12/330 ≈ 0,036 selon M08, 6/330 ≈ 0,018 en doublant). **Variante** : remplace la différence des moyennes par celle des médianes, moins sensible à une graine aberrante.

### P16.5 — Plusieurs comparaisons, et combien de graines

a) Sans correction : **0,003 ; 0,011 ; 0,020** (trois sous 0,05). Bonferroni (× 5) : 0,015 ; 0,055 ; 0,10 ; 1 ; 1 → **une seule**. Holm : triées, × 5, × 4, × 3, × 2, × 1 : 0,015 ; 0,044 ; 0,060 ; 0,60 ; 0,72 → **deux** (0,015 et 0,044) ; la troisième (0,060) ne passe pas.

b) Si les cinq tests étaient indépendants : $1 - 0{,}95^5 \approx$ **23 %**. Quelle que soit la dépendance : au plus $5 \times 0{,}05 =$ **25 %** (la borne qu'utilise Bonferroni). Ces cinq tests partagent la même base (les mêmes cinq valeurs de référence) : une base malchanceuse rend toutes les configurations meilleures à la fois, ce qui les rend dépendants.

c) La plus petite p bilatérale exacte vaut $2/2^n$ : sous 0,05 il faut $2^n > 40$, soit **n = 6** paires (2/64 ≈ 0,031) ; sous 0,01, $2^n > 200$, soit **n = 8** (2/256 ≈ 0,0078).

d) $n \ge ((1{,}96 + 0{,}84) \times 0{,}4 / 0{,}3)^2 = (3{,}73)^2 \approx$ **14** graines. L'expérience de P15 (trois graines) ne pouvait donc pas détecter un effet de 0,3 point du label smoothing : son « dans le bruit » veut dire « pas de preuve d'effet », pas « aucun effet ».

### P16.6 — Budget égal, sensibilité, optimiseurs

a) **Budget inégal** : un essai pour AdamW, cinq pour Lion ; le meilleur de cinq bat souvent un seul tirage, même à méthodes égales. Il faut donner la même grille (à l'échelle près : Lion autour de valeurs 3 à 10 fois plus petites) et le même nombre d'essais aux deux, choisir sur une graine de réglage, puis comparer sur d'autres graines (au moins cinq).

b) **Ce que prévoit le papier** : chaque poids de Lion bouge de η à chaque pas, quel que soit son gradient ; la mise à jour a donc une norme plus grande qu'avec AdamW, et le learning rate d'AdamW donnerait des pas 3 à 10 fois trop grands (risque de loss instable ou de modèle moins bon). Et le rétrécissement des poids est le produit ηλ : si l'on réduit η, il faut augmenter λ d'autant pour le garder. **Proposition** : **lr = 1e-3** (3 fois plus petit) et **weight_decay = 0,15** (3 fois plus grand : ηλ = 1,5e-4, comme pour AdamW) ; c'est le réglage retenu au lab. **Vérifier** : un balayage à budget égal (étape E). **Ce que dit la mesure** : dans notre petit régime, Lion avec 3e-3 et 0,05 n'a perdu que 0,3 point (75,13 contre 75,40 %, une graine), et 1e-4 en a perdu 8 : la règle du papier place la grille, elle ne remplace pas la mesure.

c) AdamW : **2** (plus un compteur), Lion : **1**, SGD avec momentum : **1**, Muon : **1** (pour les matrices ; les autres paramètres ont l'état d'AdamW). Un tenseur de 10⁹ float32 occupe 4 Go : Lion économise **4 Go** par rapport à AdamW sur un modèle d'un milliard de paramètres.

d) Muon orthogonalise une **matrice** (sa mise à jour devient proche d'une matrice orthogonale par itérations de Newton-Schulz) : cela n'a pas de sens pour un vecteur. Les biais, les normalisations, les plongements et la tête de sortie sont confiés à un autre optimiseur, en général AdamW (deux groupes de paramètres).

e) Avec la paramétrisation habituelle, le meilleur learning rate change quand le modèle s'élargit ; µP met à l'échelle l'initialisation et les learning rates de façon qu'il reste le même, ce qui permet de régler sur un petit modèle et de transférer au grand sans le régler (le réglage direct d'un très grand modèle coûterait des millions).

f) On retient 3e-3, le meilleur sur la graine de réglage, sans le dire démontré : sur une seule graine, une partie des 2 points peut venir de la chance de cette graine (l'écart-type entre graines de la base est 0,6 ; l'écart entre deux runs a un écart-type d'environ 0,9). On ne classe pas 1e-3, 1e-2 et 3e-2 entre eux (0,3 point). La courbe dit surtout qu'aucun ne s'effondre sur un intervalle de 30 : AdamW est **peu sensible** au learning rate dans ce régime, au sens où aucun choix raisonnable ne coûte plus de 2 points. Pour choisir finement, il faudrait plusieurs graines par point.

### P16.7 — L'écrêtage du gradient, comparé à PyTorch, et les pics

```python
def clip_grad_norm(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False):
    if max_norm <= 0:
        raise ValueError(f"max_norm must be > 0, got {max_norm}")
    if norm_type <= 0:
        raise ValueError(f"norm_type must be > 0, got {norm_type}")
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    norms = torch.stack([torch.linalg.vector_norm(g, norm_type) for g in grads])
    total = torch.linalg.vector_norm(norms, norm_type)
    if error_if_nonfinite and not torch.isfinite(total):
        raise RuntimeError(f"The total norm of order {norm_type} of the gradients is non-finite")
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    with torch.no_grad():
        for g in grads:
            g.mul_(coef.to(g.dtype))
    return total


def find_spikes(values, window=50, factor=3.0):
    ...  # the checks of the docstring
    values = [float(v) for v in values]
    spikes = []
    for i in range(window, len(values)):
        if not math.isfinite(values[i]):
            spikes.append(i)
            continue
        history = [v for v in values[i - window : i] if math.isfinite(v)]
        if history and values[i] > factor * statistics.median(history):
            spikes.append(i)
    return spikes
```

La norme de la liste des normes est bien la norme de tous les gradients mis bout à bout : pour la norme 2, $\sqrt{\sum_k \lVert g_k \rVert^2} = \sqrt{\sum_k \sum_j g_{kj}^2}$ ; pour la norme infinie, le maximum des maximums. Le `+ 1e-6` évite de diviser par zéro quand tous les gradients sont nuls. **Erreurs fréquentes** : une norme par paramètre et un écrêtage paramètre par paramètre (la direction globale change) ; rendre la norme **après** écrêtage ; `g = g * coef` (une nouvelle variable, le gradient du paramètre n'est pas modifié) ; dans `find_spikes`, une moyenne au lieu de la médiane (un pic récent masque le suivant). **Variante** : écris l'écrêtage par valeur (`clip_grad_value_` : chaque composante bornée à [−c, c]) et montre sur le gradient (3, 4) qu'il change la direction.

### P16.8 — Lire des courbes d'entraînement

1. **Réseau mort** : la loss bloquée à 1,72, l'entropie des classes de TriVision, et 23,5 % de précision (toujours « paper ») : après un pas trop grand (norme de plusieurs centaines), les ReLU ne s'activent plus et le réseau prédit les fréquences des classes. Remède : warmup, learning rate plus petit, normalisation ; l'écrêtage aurait limité ce pas (le lab, étapes C et D, le montre).
2. **Divergence soudaine** : un gradient énorme au pas 411 (un batch difficile, un état fragile) ; repars du dernier checkpoint avant le pas 411, avec écrêtage, ou en sautant ce batch (la méthode de PaLM) ; regarde aussi ce batch (une image corrompue ? une étiquette absurde ?).
3. **Écrêtage permanent** : il agit à chaque pas. Avec SGD, il fixe alors la taille de chaque pas : le learning rate est probablement trop grand, ou la loss mal mise à l'échelle (une somme au lieu d'une moyenne, P15.3) ; diminue le learning rate jusqu'à ce que la norme passe le plus souvent sous le seuil. Avec AdamW, c'est moins grave (l'optimiseur divise déjà par l'échelle récente des gradients) : la recette de base du lab écrête à chaque pas, et le retirer ne change la précision que de −0,16 point ; un seuil adapté (au-dessus de la norme habituelle, 3 à 5 ici) garde l'écrêtage pour les vrais pics.
4. **Sur-apprentissage** (workbookIA ch. 9) : pas un problème de stabilité ; régularisation, augmentation, arrêt plus tôt (*early stopping*, P08 §3), ou plus de données.
5. **Batch norm sur des batchs de 2** : des statistiques très bruitées en entraînement, et des moyennes mobiles mal estimées pour l'évaluation (fiche §4 : avec deux exemples, la sortie ne vaut que ±1). Remède : GroupNorm ou LayerNorm (qui ne dépendent pas du batch), des statistiques de batch norm figées (celles d'un modèle pré-entraîné, la normalisation laissée en mode `eval`), ou des batchs plus grands si la mémoire le permet. L'accumulation de gradients n'aide pas : la batch norm normalise chaque micro-batch séparément (P09 §4).
6. **Pics isolés et résorbés** : fréquents et souvent bénins ; à surveiller (`find_spikes`, la norme du gradient), à traiter s'ils deviennent fréquents ou ne se résorbent plus : écrêtage, learning rate un peu plus petit, ε d'Adam plus grand.

### P16.9 — L'optimiseur Lion, d'après sa formule

```python
class Lion(Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if lr < 0:
            raise ValueError(f"lr must be >= 0, got {lr}")
        if not all(0.0 <= beta < 1.0 for beta in betas):
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (beta1, beta2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p)
                m = state["exp_avg"]
                c = beta1 * m + (1 - beta1) * grad
                p.mul_(1 - lr * wd)
                p.add_(torch.sign(c), alpha=-lr)
                m.mul_(beta2).add_(grad, alpha=1 - beta2)
        return loss
```

`super().__init__(params, defaults)` range les paramètres en groupes (`self.param_groups`) et complète chaque groupe avec les valeurs par défaut qu'il ne donne pas ; `self.state` est un dictionnaire indexé par les paramètres, que `state_dict()` sauvegarde. **Erreurs fréquentes** : mettre à jour le moment **avant** de calculer la direction (la direction utilise alors β2 : le test sur six pas échoue) ; appliquer le weight decay avec le **nouveau** paramètre ; `p = p - lr * …` (une nouvelle variable : le paramètre ne change pas) ; un moment rangé ailleurs que dans `self.state` (la reprise par `state_dict` échoue). **Variante** : ajoute `maximize=False` (monter le gradient au lieu de le descendre), comme dans les optimiseurs de PyTorch.

### P16.10 — Que change le retrait du warmup ?

**Les mesures** (lab, étape C ; 15 epochs, learning rate 0,01, sans écrêtage, graines 0 à 2) :

| | avec warmup | sans warmup | écart |
|---|---|---|---|
| batch norm | 72,75 ; 72,75 ; 72,49 (72,66) | 71,69 ; 70,90 ; 69,58 (70,72) | −1,94 |
| sans normalisation | 61,90 ; 66,93 ; 64,29 (64,37) | 41,01 ; **23,54** ; 44,71 (36,42) | −27,95 |

(a) **De 1 à 3 points** : −1,94, perdus par chacune des trois graines. (b) **Plus de 3 points** : −28 ; **une** graine sur trois meurt (la graine 1, 23,54 %, la classe « paper »), les deux autres restent loin derrière. Les courbes de l'étape D l'expliquent : sans normalisation ni warmup, le **deuxième pas** fait bondir la loss à 6,74 et la norme du gradient à 30,6 ; ensuite la loss reste à l'entropie des classes (1,72) et la norme du gradient s'éteint. La batch norm remet chaque couche à l'échelle à chaque pas, ce qui absorbe le choc d'un premier pas trop grand ; sans elle, c'est le warmup qui l'évite. Leçon : l'effet d'un élément de recette dépend du régime.

**Erreurs fréquentes** : prédire le même effet dans les deux régimes ; conclure à un effet démontré à partir de ce protocole exploratoire (3 graines : la plus petite p de permutation possible est 0,1, ce que la sortie d'`analyze.py` montre).

### P16.11 — Une ablation sur TriVision, cinq graines, et son rapport

**Le tableau de référence** (étape F, 2 vCPU, graines 1 à 5) :

| configuration | moyenne (écart-type) | différence avec base | intervalle bootstrap 95 % | intervalle de Student 95 % | p perm. | p Holm | décision |
|---|---|---|---|---|---|---|---|
| base | 76,19 (0,62) | — | — | — | — | — | — |
| no_warmup | 75,03 (0,61) | −1,16 | [−2,01 ; −0,32] | [−2,57 ; +0,24] | 0,032 | 0,095 | pas de preuve d'effet |
| no_clip | 76,03 (0,69) | −0,16 | [−0,68 ; +0,37] | [−1,01 ; +0,69] | 0,81 | 0,81 | pas de preuve d'effet |
| layernorm | 68,20 (1,07) | −7,99 | [−8,94 ; −7,36] | [−9,29 ; −6,69] | 0,0079 | 0,032 | **effet** |
| lion | 75,03 (0,52) | −1,16 | [−1,80 ; −0,42] | [−2,31 ; −0,01] | 0,032 | 0,095 | pas de preuve d'effet |

Réglage (étape E, graine 0) : AdamW 3e-3 (76,46 %), Lion 1e-3 (75,40 %), aucun au bord de la grille. Test de la recette retenue (étape G, une fois) : **77,94 ± 1,55 %**, avec des précisions de validation identiques à l'étape F.

**Ce qu'on attend du rapport** : un résumé chiffré ; pour chaque configuration, la décision **de la règle** (« effet » ou « pas de preuve d'effet »), la différence et l'intervalle ; l'honnêteté sur le warmup et Lion (des intervalles bootstrap qui excluent 0 mais sont trop étroits avec cinq valeurs, des intervalles de Student qui contiennent 0 ou l'excluent de justesse, des p qui ne passent pas après Holm : un indice, pas une preuve ; l'intervalle de Student signalé comme une analyse ajoutée après le protocole) ; l'observation sur l'écrêtage (actif à chaque pas, sans effet mesurable avec AdamW) ; au moins trois limites (cinq graines, un seul régime, un réglage sur la validation, un petit jeu d'évaluation, un intervalle bootstrap trop étroit sur cinq valeurs). Un exemple complet : `solutions/lab/rapport_reference.md`.

**Erreurs fréquentes** : écrire « le warmup améliore la précision » (la règle ne le permet pas) ou « le warmup ne sert à rien » (des pertes jusqu'à 2,6 points restent possibles) ; présenter l'intervalle bootstrap de cinq valeurs comme un intervalle à 95 % ; changer de test principal après avoir vu les p-valeurs (Welch passerait sous 0,05 pour le warmup) ; oublier la correction de Holm ; une figure sans légende des barres ; regarder le test pour choisir entre `base` et `no_clip`.

**Variante** : relance `base`, `no_warmup` et `lion` avec dix graines de plus (`"seeds": [1, …, 15]` dans une copie du protocole réduite à ces trois configurations, nouvelle empreinte ; environ 19 min sur 2 vCPU) et vois si l'indice devient une preuve.

### P16.12 — « Comment sais-tu que ton amélioration est réelle ? »

**Réponse modèle (60 s)** : « Je l'écris avant de la mesurer : la question, la métrique, la ligne de base réglée comme la méthode, le nombre de graines et la règle de décision, dans un protocole versionné. Ensuite, plusieurs graines par configuration, les mêmes pour toutes, et je compare l'écart à la variation entre graines : sur mon ablation de TriNet, retirer le warmup coûtait 1,2 point en moyenne, avec un intervalle de Student de −2,6 à +0,2 et une p de permutation corrigée pour quatre comparaisons de 0,095 : j'ai écrit « pas de preuve d'effet selon notre règle, indice d'une perte d'environ un point, à confirmer avec une quinzaine de graines ». Je donne toujours la différence avec un intervalle de confiance (celui de Student avec peu de graines, le bootstrap quand j'ai beaucoup de valeurs), et une p-valeur de permutation corrigée par Holm quand je fais plusieurs comparaisons. Les décisions se prennent sur la validation ; le test sert une fois, à la fin. Et si le gain n'est pas démontré, je l'écris : pas de preuve d'effet, avec l'intervalle des effets encore possibles. »

**Relances probables** :
- *Combien de graines ?* Assez pour que la plus petite différence qui m'intéresse dépasse le bruit : je l'estime avec l'écart-type des différences appariées (n ≥ ((1,96 + 0,84) s_d / δ)²) ; et au moins six paires si je veux un test apparié exact sous 0,05.
- *Pourquoi pas un test t ?* Il suppose des moyennes à peu près normales ; avec cinq valeurs, je préfère la permutation, sans hypothèse de loi ; je donne Welch en complément.
- *Et en production ?* Un test A/B (P12), avec la même discipline : métrique et durée fixées avant.

**Erreurs qui coûtent cher** : « j'ai vu que c'était mieux » ; une seule graine ; le test utilisé pour choisir ; « pas significatif, donc ça ne sert à rien ».

### P16.13 — « Ton entraînement diverge après quelques heures : que fais-tu ? »

**Réponse modèle (60 s)** : « D'abord je regarde trois courbes autour du moment de la divergence : la loss, la norme du gradient avant écrêtage, le learning rate. Si la norme explose d'un coup, je cherche le batch en cause (données corrompues, étiquettes absurdes) et je repars du dernier checkpoint avant le pic, avec écrêtage, ou en sautant quelques centaines de batchs, comme l'équipe de PaLM. Si la norme monte doucement, le learning rate est trop grand pour cette phase : je le baisse ou j'allonge le warmup. Je vérifie la normalisation (une batch norm sur de petits batchs), les opérations qui débordent en précision mixte (P09), et l'ε d'Adam. Dans mon lab, un réseau sans normalisation mourait dès les premiers pas sans warmup ; avec warmup, il apprenait. Et je garde des checkpoints fréquents pour ne perdre que quelques minutes. »

**Relances probables** :
- *Comment repères-tu un pic automatiquement ?* Une valeur au-delà de trois fois la médiane des 50 pas précédents, sur la loss et la norme du gradient (`find_spikes`), avec une alerte.
- *L'écrêtage ne suffit-il pas ?* Non : PaLM avait de l'écrêtage, et une vingtaine de pics ; et avec SGD, un écrêtage actif à chaque pas cache un learning rate trop grand.
- *Et si ça diverge toujours au même pas ?* Un batch précis ou un état : rejouer ce batch depuis un checkpoint antérieur (PaLM : pas de pic, donc c'est la combinaison des deux).

**Erreurs qui coûtent cher** : relancer depuis le début sans rien changer ; baisser le learning rate de tout l'entraînement sans regarder les courbes ; ne pas garder de checkpoints.

### P16.14 — « Présente-moi une étude que tu as menée : qu'est-ce qui pourrait être faux ? »

**Réponse modèle (60 s)** : « J'ai mené une ablation de la recette d'entraînement d'un petit CNN de tri de déchets : retirer le warmup, retirer l'écrêtage, remplacer la batch norm par une layer norm, remplacer AdamW par Lion réglé à budget égal ; cinq graines par configuration, un protocole et une règle de décision écrits avant, un test de permutation corrigé par Holm. Seule la layer norm a un effet démontré : −8 points, intervalle de −8,9 à −7,4. Le warmup et Lion coûtent environ 1,2 point, mais ne passent pas le seuil corrigé, et l'intervalle de Student du warmup contient 0 : je les ai rapportés comme des indices. Ce qui pourrait être faux : avec cinq graines, je ne détecte de façon fiable que des effets d'environ 1,4 point, et mon intervalle bootstrap, sur cinq valeurs, était trop étroit, ce que j'ai corrigé en ajoutant celui de Student ; tout vient d'un seul régime, un petit modèle sur 1 765 images et 20 epochs, et le warmup compte bien plus dans d'autres régimes ; et les learning rates ont été réglés sur la même validation. La précision de test, regardée une fois, vaut 77,9 ± 1,6 %. »

**Relances probables** :
- *Pourquoi cinq graines ?* Un compromis de calcul ; je sais que cela ne permet de détecter de façon fiable que des effets d'environ 1,25 fois l'écart-type des différences (2,8/√5), même avec un test idéal au seuil de 5 %, et qu'un test apparié exact ne descend pas sous 0,0625.
- *Que ferais-tu avec dix fois plus de calcul ?* Plus de graines, un second dataset, et l'échelle réelle (plus d'epochs, des images plus grandes) pour voir si les effets tiennent.
- *Ta figure ?* Un point par graine, la moyenne, et les différences appariées avec leurs intervalles à 95 %, bootstrap et Student ; la légende dit ce que sont les barres.

**Erreurs qui coûtent cher** : présenter un seul chiffre ; ne citer aucune limite ; confondre « pas de preuve d'effet » et « pas d'effet ».
