# P19 · Solutions

> À lire **après** avoir écrit ta réponse. Le code complet des katas est dans `solutions/katas/` ; ici, l'essentiel, la démarche, les erreurs fréquentes et une variante. Les valeurs mesurées viennent de la machine de génération (2 vCPU Xeon à 2,8 GHz, sans GPU, PyTorch 2.11.0 sur CPU, Triton 3.6.0) ; toutes les sorties sont rassemblées dans `solutions/lab/references_generation.txt`. La machine de génération n'a pas de GPU : les mesures sur T4 (P19.8) n'ont pas de référence, et les ordres de grandeur donnés pour elles sont des **attentes raisonnées**, à confronter à ta mesure.

### P19.1 — L'occupation d'une T4, à la main

1) Au plus $40 \times 1\,024 = 40\,960$ threads à la fois (1 280 warps). Pour 32 warps par SM, soit 1 024 threads, chacun dispose de $65\,536 / 1\,024 = 64$ registres au plus.

2) et 3) Les plafonds de blocs par SM (registres, warps, mémoire partagée, 16 blocs), le plus petit l'emporte :

| kernel | registres | warps | partagée | blocs | limite | occupation |
|---|---|---|---|---|---|---|
| `bias_gelu` (4 warps, 28 reg.) | $65\,536 / 3\,584 = 18$ | $32 / 4 = 8$ | — | **8** | warps | 32 warps : **100 %** |
| `matmul` f16 32³ (4 warps, 166 reg., 4 Ko) | $65\,536 / 21\,248 = 3$ | 8 | 16 | **3** | registres | 12 warps : **37,5 %** |
| `matmul` f16 64×64×32 (8 warps, 190 reg., 8 Ko) | $65\,536 / 48\,640 = 1$ | 4 | 8 | **1** | registres | 8 warps : **25 %** |
| question 3 (4 warps, 32 reg., 48 Ko) | 16 | 8 | $64 / 48 = 1$ | **1** | mémoire partagée | 4 warps : **12,5 %** |

4) Le produit de matrices par tuiles fait beaucoup de calcul sur chaque valeur chargée (256 FMA par thread et par tuile, fiche §5) : les instructions indépendantes d'un même warp occupent les cœurs pendant que d'autres chargements arrivent, et quelques warps suffisent. Une occupation faible est un vrai problème pour un kernel **limité par la mémoire** qui fait peu de travail par valeur (élément par élément, softmax) : il ne cache l'attente de la mémoire qu'en ayant beaucoup de warps en vol, donc beaucoup de requêtes en cours.

**Erreurs fréquentes** : diviser les registres du SM par les registres d'**un** thread (on trouve des milliers de « blocs ») ; oublier le plafond de 32 warps (`bias_gelu` donnerait 18 blocs) ; arrondir au-dessus ; croire qu'une occupation de 100 % est toujours le but.

**Variante** : le vrai calcul alloue les registres par paquets (par warp, en multiples de 256 registres sur Turing) ; refais le calcul de `matmul` f16 32³ avec 166 registres arrondis à 168 par thread : $168 \times 32 = 5\,376$ registres par warp, arrondis à 5 376 (déjà un multiple de 256) ; $65\,536 / (4 \times 5\,376) = 3{,}05$ : toujours 3 blocs. Le calculateur d'occupation de NVIDIA (dans Nsight Compute) fait ce calcul exactement.

### P19.2 — Mémoire ou calcul : des bornes avant de coder

1) Avec $N = 4\,096 \times 16\,384 = 67\,108\,864$ valeurs float32 :

| opération | intensité | régime (point d'équilibre 25) | trafic | temps minimal à 320 Go/s |
|---|---|---|---|---|
| `x + y` | $1/12 = 0{,}08$ | mémoire | $12N$ = 805 Mo | **2,52 ms** |
| GELU de `x + bias`, fusionnée | ≈ 19 FLOP pour 8 octets ≈ 2,4 | mémoire | $8N$ = 537 Mo | **1,68 ms** |
| softmax des lignes, fusionné | ≈ 5/8 ≈ 0,6 | mémoire | $8N$ = 537 Mo | **1,68 ms** |

Le compte de la GELU vient du SASS de `bias_gelu` (étape D, `--count`) : pour 8 valeurs par thread, 24 `FADD`, 24 `FFMA` (2 opérations chacune), 80 `FMUL`, 17 instructions de l'unité spéciale (`MUFU`). Même en comptant large, on reste loin de 25.

2) $2 \times 4\,096^3 = 137{,}4$ milliards d'opérations : **2,1 ms** au plus vite sur les Tensor Cores (65 TFLOPS) ; le trafic à tuiles de 128 × 128 en float16 (2,18 Go) demande **6,8 ms** à 320 Go/s sans aucune réutilisation par le cache L2 ; sur les cœurs CUDA (8,1 TFLOPS), **17 ms**. Le choix : pour ton kernel Triton, le plus proche est **17 ms** (il tourne sur les cœurs CUDA, FFMA à l'étape D) ; attends-toi à un temps d'au moins 17 ms, et plutôt au-dessus. Pour cuBLAS, c'est **2,1 ms**, le plancher du calcul sur les Tensor Cores : il profite du L2 (les tuiles relues par des blocs voisins) et peut descendre bien sous les 6,8 ms du trafic sans cache, vers quelques millisecondes ; c'est ce que `bench_matmul.py` mesure.

3) $\mathbf{A}\mathbf{x}$ : $2ndr = 1{,}07$ milliard d'opérations ; $2(nd + dr + nr) = 67{,}5$ Mo ; intensité **15,9** FLOP/octet (environ $r$), bien sous les 200 de la T4 en float16 : limité par la mémoire, au moins **0,21 ms** (contre 0,017 ms pour le calcul). $\mathbf{W}\mathbf{x}$ : $2nd^2 = 275$ milliards d'opérations, intensité 1 638 : limité par le calcul, au moins **4,2 ms**. Calculée à part, la branche relit $\mathbf{x}$, puis $\mathbf{B}(\mathbf{A}\mathbf{x})$ écrit encore un tenseur $n \times d$ (67 Mo) que l'addition relit : de l'ordre d'une milliseconde de trafic en plus, environ 25 % du temps de $\mathbf{W}\mathbf{x}$. Fusionner les poids ($\mathbf{W}' = \mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$, une fois avant de servir) ramène la couche à un seul produit : coût supplémentaire nul, au prix de ne plus pouvoir changer d'adaptateur sans refusionner.

4) Un coût par valeur identique en cache et hors cache : la GELU est **limitée par le calcul** sur ce CPU. Le point d'équilibre de la T4 (25 FLOP/octet en float32) est 3,5 fois celui du CPU mesuré en P09 (7,2) : la T4 a beaucoup plus de calcul par octet de bande passante, et sa tangente hyperbolique passe par une unité spéciale rapide (`MUFU.EX2`, `MUFU.RCP`). Sur la T4, la GELU redevient limitée par la mémoire.

**Erreurs fréquentes** : compter 8 octets par valeur pour l'addition (deux entrées : 12) ; confondre Go et Gio, ms et µs ; oublier que le temps minimal est le **maximum** des deux bornes, pas la somme ; prendre le plafond des Tensor Cores pour un kernel qui ne les emploie pas.

**Variante** : refais la question 1 en float16 (2 octets par valeur) : tous les temps sont divisés par deux, les intensités multipliées par deux, et tout reste limité par la mémoire.

### P19.3 — Ce que rapporte une fusion

1) Passages en mémoire de grands tenseurs :

| opération | eager | fusionnée | gain maximal |
|---|---|---|---|
| (a) `F.gelu(x + bias)` | addition : lire, écrire ; GELU : lire, écrire → **4** | lire, écrire → **2** | **2** |
| (b) `x * torch.sigmoid(x)` | sigmoïde : lire, écrire ; produit : lire `x`, lire la sigmoïde, écrire → **5** | **2** | **2,5** |
| (c) softmax en cinq opérations | **8** (fiche §2) | **2** | **4** |
| (d) RMSNorm | `pow` : lire, écrire ; `mean` : lire ; produit par la racine : lire, écrire ; produit par `w` : lire, écrire → **7** (`+ eps` et `rsqrt` portent sur un petit tenseur, une valeur par ligne) | **2** si la ligne tient dans un programme | **3,5** |

2) Le softmax en ligne fait **3** passages (lire deux fois, écrire une fois). On le paie quand la ligne ne tient plus dans les registres d'un programme (au-delà de `MAX_FUSED_COLS`, ou dès que le softmax fusionné déverse ou n'a plus assez de warps, fiche §4), et toujours dans l'attention, où la « ligne » des scores n'est jamais écrite (FlashAttention).

3) Dans le C++ de `softmax_naive`, pour chaque ligne `x0` : une boucle lit `x` (`loadu(in_ptr0 …`) et calcule le maximum ; une deuxième relit `x`, calcule les exponentielles, les range dans **`local_buffer_data_0`** (un tableau de 4 096 float32, une ligne, 16 Ko, qui reste dans le cache) et les additionne ; une troisième lit ce tampon, divise et écrit le résultat. Soit `x` lu deux fois et le résultat écrit une fois : **3 passages**, plus deux petits tenseurs (le maximum et la somme de chaque ligne).

4) `softmax_naive` : 2,7 fois, contre un maximum de 4. Le code généré relit `x` une fois de plus que l'idéal (question 3) : 3 passages, donc un maximum de $8/3 = 2{,}67$, atteint. `bias_gelu` : 1,1 fois, parce que la GELU est limitée par le calcul sur ce CPU (`fusion.py --bound`) : retirer deux passages en mémoire n'accélère pas un kernel qui attend ses unités de calcul.

**Erreurs fréquentes** : compter les petits tenseurs comme des passages ; oublier qu'une multiplication de deux grands tenseurs lit **deux** entrées ; supposer que la fusion d'une réduction peut toujours se faire en un passage (il faut la ligne entière avant la normalisation).

**Variante** : la LayerNorm (moyenne **et** variance) en eager : `mean`, soustraction, `pow`, `mean`, division, produit, addition ; compte les passages, puis ce que ferait un kernel fusionné (c'est le cinquième tutoriel de Triton).

### P19.4 — Lire trois kernels CUDA

1) $\lceil 1\,000\,000 / 256 \rceil = 3\,907$ blocs, soit $1\,000\,192$ threads, dont **192** ne font rien (leur `i` dépasse $n$). Dans ton kata, c'est `mask = offsets < n_elements`, passé à `tl.load` et à `tl.store`.

2) Chaque valeur est lue **trois fois** en mémoire globale (la boucle du maximum, celle de la somme, celle de l'écriture) ; ton `softmax_kernel` la lit une fois. Le `__syncthreads()` après `float row_max = scratch[0];` garantit que tous les threads ont lu le maximum avant que l'un d'eux réécrive `scratch` avec sa somme partielle (le thread 0 écrit justement `scratch[0]`). Avec 384 threads, les pas valent 192, 96, 48, 24, 12, 6, 3, puis 1 : au pas 3, les threads 0 à 2 rangent leurs résultats dans `scratch[0..2]` ; au pas 1, seul `scratch[1]` rejoint `scratch[0]`, et **`scratch[2]` est perdu** : le maximum et la somme sont faux. La réduction en arbre suppose une puissance de 2.

3) $(2\,048/16)^2 = 16\,384$ blocs de $16 \times 16 = 256$ threads. Chaque valeur de $\mathbf{A}$ est copiée par chacun des $2\,048/16 = 128$ blocs de sa ligne de tuiles : **128 lectures**, comme le dit `tiled_traffic(2048, 2048, 2048, 16, 16)` (4,31 Go en tout, 4,0 FLOP/octet). Mémoire partagée : $2 \times 16 \times 16 \times 4 = $ **2 048 octets** par bloc. Sans le second `__syncthreads()`, un thread rapide revient en haut de la boucle et écrase `As` ou `Bs` avec la tuile suivante pendant que d'autres multiplient encore l'ancienne : une **course**, des résultats faux de temps en temps.

4) Dans ton kata : les deux `tl.load` de blocs 2D remplacent la copie en `__shared__` (le compilateur décide lui-même de passer par la mémoire partagée : les 8 192 octets et les `LDS` de l'étape D) ; il insère lui-même les barrières ; `tl.dot` remplace la boucle `for (int k = 0; k < TILE; ++k)`, et la boucle `for k0 in range(0, K, BLOCK_K)` celle sur `k0`.

**Erreurs fréquentes** : compter 3 906 blocs (oublier d'arrondir au-dessus) ; dire que `__syncthreads()` synchronise **tout** le GPU (seulement le bloc) ; oublier les 4 octets d'un float dans la mémoire partagée.

**Variante** : dans `softmax_rows.cu`, garde les exponentielles en mémoire partagée. Un tableau `__shared__` de taille fixe (déclaré dans le kernel, comme `scratch`) est limité à 48 Ko par bloc ; au-delà, jusqu'aux 64 Ko d'un SM de T4, il faut de la mémoire partagée **dynamique**, demandée au lancement (`<<<blocs, threads, octets>>>`) et autorisée par `cudaFuncSetAttribute`. Avec 48 Ko, une ligne de $n$ float32 tient si $4n \le 49\,152$, soit $n \le 12\,288$ pour ne lire la ligne que deux fois ; c'est ce que fait le code généré par `torch.compile` sur CPU (P19.3, question 3).

### P19.5 — Kernels élément par élément : l'addition, puis biais et GELU fusionnés

L'essentiel du kernel fusionné (le reste dans `solutions/katas/elementwise.py`) :

```python
pid = tl.program_id(axis=0)
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offsets < n_elements
x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
b = tl.load(bias_ptr + offsets % n_cols, mask=mask).to(tl.float32)
z = x + b
inner = SQRT_2_OVER_PI * (z + 0.044715 * z * z * z)
tanh = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
out = 0.5 * z * (1.0 + tanh)
tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)
```

**Démarche** : un tenseur contigu de forme quelconque est une suite de $n$ valeurs ; le kernel travaille à plat, et la colonne de l'élément $i$ est $i \bmod N$. Le lanceur vérifie tout ce que le kernel suppose (même forme, même type, même appareil, mémoire contiguë, bloc en puissance de 2) et lève `ValueError` sinon, rend directement la sortie vide quand le tenseur est vide (Triton accepte une grille de zéro programme, mais le lancement ne sert à rien), puis lance `ceil(n / block_size)` programmes. `SQRT_2_OVER_PI` est une constante globale : elle doit être déclarée `tl.constexpr(0.7978845608028654)`, sinon la compilation échoue (fiche §3).

**Erreurs fréquentes** : oublier le masque d'un `tl.store` (le test `*_stays_inside` le signale ; sur GPU, `illegal memory access`) ; une grille `n // block_size` (il manque le dernier bloc incomplet) ; le biais indexé par `offsets` au lieu de `offsets % n_cols` ; la GELU exacte (avec `erf`) au lieu de l'approximation tanh, à $10^{-3}$ près seulement ; calculer en float16 (à la compilation : `Expected dtype ['fp32', 'fp64'] but got fp16` pour `tl.sigmoid`). La conversion finale `.to(out_ptr.dtype.element_ty)` est une bonne pratique plus qu'une obligation : `tl.store` convertit seul vers le type de la sortie, mais l'écrire rend le type visible à la lecture.

**Variante** : ajoute un troisième kernel `bias_gelu_dropout` qui applique aussi un dropout (le quatrième tutoriel de Triton, *Low-Memory Dropout*, tire les nombres aléatoires dans le kernel avec `tl.rand(seed, offsets)` : aucun masque de dropout n'est écrit en mémoire).

### P19.6 — Le softmax fusionné, puis en ligne

L'essentiel des deux kernels (le reste dans `solutions/katas/softmax.py`) :

```python
# softmax_kernel: the whole row in one block
row = tl.program_id(axis=0)
cols = tl.arange(0, BLOCK_SIZE)
mask = cols < n_cols
x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=-float("inf"))
x = x.to(tl.float32)
x = x - tl.max(x, axis=0)
numerator = tl.exp(x)
out = numerator / tl.sum(numerator, axis=0)

# online_softmax_kernel, first pass: running maximum m and running sum d
for start in range(0, n_cols, BLOCK_SIZE):
    cols = start + tl.arange(0, BLOCK_SIZE)
    x = tl.load(row_in + cols, mask=cols < n_cols, other=-float("inf")).to(tl.float32)
    m_new = tl.maximum(m, tl.max(x, axis=0))
    d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
    m = m_new
```

**Démarche** : un programme par ligne ; la ligne $r$ commence à `in_ptr + r * in_row_stride` (le pas de la ligne, pas `n_cols`) ; les places de remplissage valent $-\infty$, qui ne compte ni dans le maximum ni dans la somme. Pour le softmax en ligne, `m` et `d` sont deux scalaires float32 gardés d'une tuile à l'autre ; le second passage recalcule `tl.exp(x - m) / d` tuile par tuile. Le lanceur choisit `BLOCK_SIZE = triton.next_power_of_2(n_cols)` pour le softmax fusionné, et refuse plus de `MAX_FUSED_COLS` colonnes.

**Erreurs fréquentes** : `other=0.0` (le remplissage compte dans la somme) ; oublier de soustraire le maximum (`inf` et `nan` pour les valeurs de ±600) ; `row * n_cols` au lieu du pas (faux pour `y[:, :300]`) ; oublier le facteur `tl.exp(m - m_new)` (faux dès que le maximum grandit, le test de la ligne croissante) ; dans le second passage, recalculer un maximum local au lieu de prendre `m` ; initialiser `m` à 0 (juste tant que les valeurs restent modérées, mais une ligne de valeurs toutes très négatives, sous −104 en float32, donne des $e^{x}$ nuls, $d = 0$ et des `nan`).

**Variante** : un `log_softmax` fusionné, $x_i - m - \ln d$ (la base de la cross-entropy, workbookMaths M05a, §8) ; puis un softmax en ligne en **un** passage de lecture, en gardant les tuiles dans la mémoire partagée quand la ligne y tient : c'est l'arbitrage du P19.3.

### P19.7 — Le produit de matrices par tuiles

L'essentiel du kernel (le reste dans `solutions/katas/matmul.py`) :

```python
pid_m = tl.program_id(axis=0)
pid_n = tl.program_id(axis=1)
rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
ks = tl.arange(0, BLOCK_K)
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k0 in range(0, K, BLOCK_K):
    k = k0 + ks
    a = tl.load(
        a_ptr + rows[:, None] * stride_am + k[None, :] * stride_ak,
        mask=(rows[:, None] < M) & (k[None, :] < K),
        other=0.0,
    )
    b = tl.load(
        b_ptr + k[:, None] * stride_bk + cols[None, :] * stride_bn,
        mask=(k[:, None] < K) & (cols[None, :] < N),
        other=0.0,
    )
    acc += tl.dot(a, b)
tl.store(
    c_ptr + rows[:, None] * stride_cm + cols[None, :] * stride_cn,
    acc.to(c_ptr.dtype.element_ty),
    mask=(rows[:, None] < M) & (cols[None, :] < N),
)
```

Et `tiled_traffic` : `tiles_m = -(-m // block_m)`, `tiles_n = -(-n // block_n)`, puis `bytes_per_element * (tiles_n * m * k + tiles_m * k * n + m * n)` et `2 * m * n * k / traffic`.

**Démarche** : écrire d'abord les indices d'une tuile de $\mathbf{C}$, puis les adresses 2D d'une tuile de $\mathbf{A}$ et de $\mathbf{B}$ avec les **pas** reçus (une transposée a ses pas inversés : aucune copie), les masques des trois bords (lignes, colonnes, $K$), un accumulateur float32 converti à la fin. Le lanceur vérifie les formes, types et tailles de tuiles (puissances de 2, au moins 16 pour `tl.dot`), et rend des zéros pour $K = 0$.

**Erreurs fréquentes** : oublier le masque sur $K$ (le test des NaN) ; supposer les matrices contiguës (`rows * K + k`) ; des tuiles de 8 (`tl.dot` exige au moins 16) ; un accumulateur dans le type de $\mathbf{C}$ (les tests ne le voient pas : dans l'interpréteur, le premier `tl.dot` le repasse en float32 ; l'étape D le refuse : `Loop-carried variable acc has initial type … fp16 but is re-assigned to … fp32`) ; échanger `tiles_m` et `tiles_n` dans le trafic (A est relue autant de fois qu'il y a de colonnes de tuiles) ; arrondir les nombres de tuiles au-dessous.

**Variante** : l'**ordre des programmes**. Le tutoriel de Triton regroupe les programmes par groupes de `GROUP_M` lignes de tuiles, pour que des programmes voisins dans le temps relisent les mêmes tuiles de $\mathbf{B}$ depuis le cache L2 ; ajoute ce regroupement à ton kernel et mesure-le sur Kaggle avec `bench_matmul.py`.

### P19.8 — Mon softmax fusionné contre PyTorch, sur une T4

**Référence** : aucune mesure à la génération (pas de GPU) ; **à valider sur Kaggle**. Voici ce qu'une bonne réponse raisonne, et les ordres de grandeur attendus, à confronter à ta mesure :

- (a) `naive` fait 8 passages en mémoire, `fused` 2 : un gain de 3 à 4 fois si chacun des cinq kernels de `naive` tourne près de la bande passante maximale. Sur de petites lignes (256 colonnes), le temps de lancement de cinq kernels (quelques microsecondes chacun) s'ajoute.
- (b) Un kernel limité par la mémoire et bien écrit atteint souvent 70 à 90 % des 320 Go/s ; sur une T4 de Kaggle, la fréquence réelle de la mémoire (ECC activé, refroidissement) peut abaisser le maximum atteignable. Ta mesure dit à quelle distance tu en es.
- (c) `torch.softmax` est un kernel CUDA fusionné de PyTorch : attends-toi à un écart de quelques dizaines de % au plus avec `fused`, dans un sens ou dans l'autre, plus grand pour les lignes très courtes ou très longues.
- (d) À 16 384 colonnes, `fused` (4 warps) garde 128 valeurs par thread (168 registres, 3 blocs par SM, 12 warps) : moins de warps pour cacher la mémoire. `online` lit chaque ligne deux fois, mais avec des tuiles de 1 024 et peu de registres. `fused_w` (16 warps, 53 registres) doit faire mieux que `fused` ; la place d'`online` dépend de ce que coûte la seconde lecture face à l'occupation gagnée : c'est le but de la mesure.

**Démarche** : lire les deux tableaux par colonnes (une méthode, des longueurs croissantes) puis par lignes ; expliquer chaque écart par les passages en mémoire (§2), les registres et les warps (§1, §4), et le temps de lancement pour les petites tailles. En float16, le trafic est divisé par deux, le calcul reste en float32.

**Erreurs fréquentes** : comparer des temps mesurés avec et sans vidage du L2 (`do_bench` vide le L2) ; conclure à partir d'une seule taille ; oublier que `compiled` est un kernel Triton généré, donc un concurrent sérieux ; écrire ses prédictions après la mesure.

**Variante** : ajoute une méthode `torch.compile(torch.softmax)` et une ligne de 65 536 colonnes : à quel moment `fused` cesse-t-il d'être le plus rapide ?

### P19.9 — « Ce modèle est trop lent : allez-vous écrire un kernel ? »

**Réponse modèle (60 secondes)** : « Pas d'abord. Je **mesure** : un profil (le profileur de PyTorch ou Nsight Systems) pour savoir quelle part du temps prennent vraiment ces opérations, et si le GPU attend la mémoire ou le CPU. Une suite normalisation, activation, résiduel est limitée par la mémoire : chaque opération relit et réécrit le tenseur, donc le gain possible se calcule en comptant les passages. Ensuite, j'essaie `torch.compile`, qui fusionne justement ce genre de chaîne en un kernel Triton ; je vérifie qu'il n'y a pas de rupture de graphe. Si la chaîne reste lente ou n'est pas fusionnée, j'écris un kernel **Triton** pour cette chaîne, testé contre PyTorch en avant et en arrière, et je mesure sa bande passante utile contre le maximum du GPU : à 80 %, il n'y a plus rien à gagner. CUDA seulement si Triton n'atteint pas la cible, parce que c'est plus long à écrire et à maintenir. »

**Relances probables** :
- « Et la passe arrière ? » — Un kernel maison demande sa passe arrière (une `torch.autograd.Function`, P07 §4), elle aussi limitée par la mémoire ; on la teste avec `gradcheck` sur de petits tenseurs en float64, ou on laisse `torch.compile` la générer.
- « Comment savez-vous que vous avez fini ? » — Quand la bande passante utile approche le maximum (ou le calcul le plafond, pour un kernel limité par le calcul), et que le profil montre que le temps est passé ailleurs.
- « Pourquoi pas CUDA directement ? » — Triton donne souvent l'essentiel du gain pour une fraction du code, tourne aussi sur des GPU AMD, et se teste sur CPU avec son interpréteur ; CUDA se justifie pour ce que Triton ne sait pas exprimer ou pour les derniers pourcents d'un kernel critique.

**Erreurs qui coûtent cher** : réécrire avant de profiler ; annoncer un gain sans l'avoir mesuré, ou mesuré sans `synchronize` ; oublier la passe arrière ou les tests en float16 ; ignorer le coût de maintenance d'un kernel maison.

### P19.10 — « Expliquez FlashAttention en deux minutes »

**Réponse modèle (60 secondes à deux minutes)** : « L'attention écrite à la main calcule la matrice des scores $\mathbf{Q}\mathbf{K}^\top$, de taille $T \times T$ par tête, l'écrit en mémoire globale, la relit pour le softmax, réécrit les probabilités, les relit pour le produit par $\mathbf{V}$. Pour de longues séquences, ce trafic en $T^2$ domine : l'attention est **limitée par la mémoire**, pas par le calcul. FlashAttention découpe $\mathbf{Q}$, $\mathbf{K}$ et $\mathbf{V}$ en tuiles qui tiennent dans la mémoire rapide d'un multiprocesseur. Pour une tuile de requêtes, il parcourt les tuiles de clés et de valeurs, calcule les scores sur la puce, et tient à jour un **softmax en ligne** : un maximum courant, une somme courante, et la sortie accumulée, rééchelonnés quand le maximum grandit. La matrice $T \times T$ n'est jamais écrite : la mémoire devient linéaire en $T$, le trafic baisse fortement, et le résultat est **exact**, pas approché. Les opérations restent en $T^2$ ; à la passe arrière, les scores sont recalculés par tuiles plutôt que relus. »

**Relances probables** :
- « Pourquoi est-ce exact ? » — Le rééchelonnement $d \leftarrow d\,e^{m - m'} + \dots$ est une identité algébrique : à la fin, maximum et somme sont ceux de la ligne entière (P19.6).
- « Ça réduit le nombre d'opérations ? » — Non : il en ajoute même un peu (le recalcul à la passe arrière). Il réduit le trafic, ce qui compte pour une opération limitée par la mémoire.
- « Et sur une T4 ? » — Le noyau FlashAttention 2 de PyTorch exige un GPU Ampere ou plus (sm80) ; sur une T4, `scaled_dot_product_attention` prend un autre noyau par tuiles, économe en mémoire (P17 §4). FlashAttention 3 vise les H100.

**Erreurs qui coûtent cher** : dire que c'est une approximation ou une attention creuse ; dire qu'il rend le calcul linéaire en $T$ ; oublier le softmax en ligne, qui est toute l'astuce ; ne pas savoir dire **pourquoi** l'attention était lente (le trafic, pas les FLOP).
