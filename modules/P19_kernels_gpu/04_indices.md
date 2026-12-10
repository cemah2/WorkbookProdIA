# P19 · Indices

> Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3.** Les exercices d'entretien (💼) n'ont pas d'indice : leur réponse modèle est dans `05_solutions.md`.

### P19.1 — L'occupation d'une T4, à la main

1. Fiche §1 : le tableau des chiffres de la T4 et le paragraphe « L'occupation, à la main ».
2. Pour chaque kernel, calcule trois plafonds de blocs par SM : registres (65 536 / (registres × threads par bloc)), warps (32 / warps par bloc), mémoire partagée (64 Ko / octets par bloc) ; ajoute le plafond de 16 blocs. Le plus petit gagne, arrondi à l'entier inférieur.
3. Occupation = blocs × warps par bloc / 32. Question 4 : un warp qui attend la mémoire laisse le SM inactif s'il n'y a pas d'autre warp prêt : quel genre de kernel attend surtout la mémoire, et quel genre fait beaucoup de calcul sur des valeurs déjà dans ses registres ?

### P19.2 — Mémoire ou calcul : des bornes avant de coder

1. Fiche §2 : l'intensité arithmétique, les points d'équilibre de la T4, le tableau des intensités ; fiche §5 : le trafic par tuiles.
2. Temps minimal = max(FLOP / plafond de calcul, octets / bande passante). Pour un kernel élément par élément, compte les octets : chaque grand tenseur lu ou écrit une fois, 4 octets par valeur ; ici $N = 4\,096 \times 16\,384 = 67\,108\,864$.
3. Question 2 : $2 \times 4\,096^3$ FLOP ; le trafic à tuiles de 128 en float16 est dans le tableau de la fiche §5 ; sur les cœurs CUDA, le plafond est celui du float32. Question 3 : FLOP de $\mathbf{A}\mathbf{x}$ : $2ndr$ ; octets : $2(nd + dr + nr)$ ; pour $\mathbf{W}\mathbf{x}$ : $2nd^2$ FLOP. Question 4 : le point d'équilibre du CPU mesuré en P09 §6 vaut 7,2 FLOP/octet.

### P19.3 — Ce que rapporte une fusion

1. Fiche §2 : « Compter ce que rapporte une fusion ». Une opération élément par élément lit chacune de ses entrées et écrit sa sortie ; une réduction (`mean`, `sum`, `amax`) lit son entrée et écrit un petit tenseur.
2. Écris chaque opération eager sur une ligne avec ses lectures et écritures de grands tenseurs, puis additionne. Fusionné : la plus petite version possible, en gardant en tête qu'une réduction sur une ligne entière demande soit toute la ligne dans les registres, soit une seconde lecture.
3. Question 3 : dans le C++ de l'étape C, compte les `loadu(in_ptr0` (des lectures de `x`) et cherche ce que lit la troisième boucle. Question 4 : un gain mesuré proche du gain maximal veut dire « limité par la mémoire » ; un gain proche de 1 veut dire autre chose (fiche §2, `--bound`) ; et le gain maximal du code généré se calcule avec ses propres passages.

### P19.4 — Lire trois kernels CUDA

1. Fiche §6 : le tableau Triton ↔ CUDA et le paragraphe qui décrit les trois fichiers ; les commentaires des fichiers eux-mêmes.
2. Question 1 : blocs = $\lceil n / 256 \rceil$. Question 2 : compte les boucles `for (int c = t; c < n_cols; ...)` qui lisent `row_in`. Pour 384 threads, déroule les valeurs de `stride` : 192, 96, 48… jusqu'où la division par 2 reste-t-elle exacte ? Question 3 : un bloc calcule une tuile de 16 × 16 de C ; une valeur de A est copiée par chaque bloc de la même ligne de tuiles.
3. Question 3 : sans la seconde barrière : un thread rapide revient en haut de la boucle et écrase `As` ou `Bs` pendant qu'un thread lent multiplie encore les anciennes tuiles. Question 4 : dans ton kata : la boucle `for k0 in range(0, K, BLOCK_K)`, les deux `tl.load` de tuiles et `tl.dot`.

### P19.5 — Kernels élément par élément : l'addition, puis biais et GELU fusionnés

1. Fiche §3 : l'exemple `scale_kernel` (kernel et lanceur) ; la docstring de chaque fonction du kata. La formule de la GELU est dans la docstring de `bias_gelu_kernel`.
2. Lanceur : vérifications (`ValueError`), sortie par `torch.empty_like`, cas vide, grille `(triton.cdiv(n, block_size),)`, lancement `kernel[grid](..., BLOCK_SIZE=block_size)`. Puissance de 2 : `n & (n - 1) == 0` pour `n ≥ 1`. Kernel : indices, masque, `tl.load` avec le masque, `tl.store` avec le masque.
3. Pour `bias_gelu_kernel`, la colonne de l'élément `i` (à plat) est `i % n_cols` : `b = tl.load(bias_ptr + offsets % n_cols, mask=mask)`. Calcule en float32 (`.to(tl.float32)` après chaque chargement), avec `tanh(u) = 2 * tl.sigmoid(2 * u) - 1`, et écris dans le type de la sortie : `out.to(out_ptr.dtype.element_ty)`.

### P19.6 — Le softmax fusionné, puis en ligne

1. Fiche §4 : les définitions (softmax stable, réductions, softmax fusionné, softmax en ligne) et l'exemple à la main.
2. `softmax_kernel` : `row = tl.program_id(0)`, `cols = tl.arange(0, BLOCK_SIZE)`, une ligne chargée depuis `in_ptr + row * in_row_stride + cols` avec `other=-float("inf")`, puis `tl.max`, `tl.exp`, `tl.sum` sur `axis=0`. Lanceur : `BLOCK_SIZE = triton.next_power_of_2(n_cols)`, une grille `(n_rows,)`, les pas `x.stride(0)` et `out.stride(0)`.
3. `online_softmax_kernel` : deux boucles `for start in range(0, n_cols, BLOCK_SIZE):` ; avant la première, `m = -float("inf")` et `d = 0.0` ; dans la première, `m_new = tl.maximum(m, tl.max(x, axis=0))` puis la mise à jour de `d` de la fiche ; dans la seconde, `tl.exp(x - m) / d` écrit avec le masque.

### P19.7 — Le produit de matrices par tuiles

1. Fiche §5 : les définitions (tuile, accumulateur, `tl.dot`, grille 2D, indices 2D) et l'exemple de trafic ; la docstring de `tiled_traffic`.
2. Dans le kernel : `rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)`, de même `cols` ; `acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)` ; une boucle sur `k0` ; deux `tl.load` de blocs 2D avec masques et `other=0.0` ; `acc += tl.dot(a, b)` ; à la fin, conversion et `tl.store` masqué.
3. Les adresses d'une tuile de A : `a_ptr + rows[:, None] * stride_am + k[None, :] * stride_ak`, masque `(rows[:, None] < M) & (k[None, :] < K)` ; de même pour B avec `k[:, None]` et `cols[None, :]`. `tiled_traffic` : les nombres de tuiles sont des divisions arrondies au-dessus, `-(-m // block_m)`.

### P19.8 — Mon softmax fusionné contre PyTorch, sur une T4

1. Fiche §2 (passages en mémoire, bande passante utile) et §4 (registres selon la longueur des lignes) ; P19.3 pour les comptes.
2. Pour (a), pars du gain maximal (8 passages contre 2) et demande-toi si `naive` atteint la bande passante maximale à chacun de ses cinq kernels. Pour (b), un kernel limité par la mémoire et bien écrit atteint souvent 70 à 90 % du maximum.
3. Pour (c), `torch.softmax` est déjà un kernel fusionné écrit à la main. Pour (d), `online` lit chaque ligne deux fois ; `fused`, à 16 384 colonnes et 4 warps, garde 128 valeurs par thread (168 registres) : combien de warps par SM, et est-ce assez pour cacher l'attente de la mémoire ?
