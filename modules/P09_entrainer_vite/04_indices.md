# P09 · Indices

> Un niveau à la fois : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**. Les entretiens (💼) n'ont pas d'indices : leur réponse modèle est dans `05_solutions.md`.

### P09.1 — Un chronomètre qui ment

1. Fiche §1 : les quatre règles du chronomètre correct, la définition d'un GPU **asynchrone**, et les pièges.
2. Pour chaque ligne entre `start` et `times.append`, demande-toi : quand l'appel Python rend-il la main, avant ou après la fin du calcul sur le GPU ? Puis : qu'est-ce qui se passe **avant** `start` dans chaque tour de boucle ?
3. `loss.item()` doit rendre un nombre Python : il attend donc que le GPU ait fini **tout** ce qui est en file. Il est placé **après** `times.append` : la durée notée ne contient presque que l'envoi des kernels. Pour c) : regarde ce que fait `for … in enumerate(loader)` avant chaque tour.

### P09.2 — Le GPU qui attend

1. Fiche §2 : « Ce qui coûte », les trois remèdes mesurés, « Le format », et les pièges.
2. Pour a) : la durée d'un pas est la somme des deux morceaux ; un GPU deux fois plus rapide ne change qu'un des deux. Pour b) : quelle étape du `__getitem__` coûte le plus pour une image de 1 024 × 768 réduite à 224 × 224 ?
3. Pour c) : 256 × 3 × 224 × 224 valeurs, 4 octets en float32, 1 en `uint8` ; temps = octets / débit dans un sens (16 Go/s). Pour d) : 8 workers et le processus principal sur 8 cœurs ; qui calcule la boucle Python et lance les kernels ?

### P09.3 — Précision mixte : vrai ou faux ?

1. Fiche §3 : les définitions (poids maîtres, `autocast`, `GradScaler`), le tableau des machines, les pièges.
2. Distingue ce qui est **stocké** (les paramètres) de ce qui est **calculé** (les opérations d'`autocast`) ; et ce qui est **représentable** (le type existe) de ce qui est **rapide** (le matériel le calcule).
3. Pour c) : relis l'exemple « Le pas sauté, en vrai » et quand l'échelle diminue. Pour e) : la documentation de `torch.amp` dit de ne mettre dans le bloc que la passe avant et la loss. Pour f) : quelle est l'échelle des gradients juste après `scaler.scale(loss).backward()` ?

### P09.4 — Le budget mémoire

1. Fiche §4 : les quatre parts, les 16 octets par paramètre, la formule de l'accumulation.
2. Pour a) : 4 octets par valeur ; combien de valeurs par paramètre pour chaque part, selon l'optimiseur ? Pour b) : la place libre pour les activations, divisée par ce que prend **un** exemple.
3. Pour c) : coupe 40 « dans l'ordre » en morceaux d'au plus 24 ; chaque poids est la taille du morceau divisée par 40. Pour d) : sur quels exemples la BatchNorm calcule-t-elle sa moyenne et sa variance pendant l'entraînement ?

### P09.5 — Les symptômes de `torch.compile`

1. Fiche §5 : les définitions (gardes, recompilation, coupure du graphe), le tableau mesuré et les pièges.
2. Pour a) : calcule le temps total des 20 pas dans les deux cas, puis le nombre de pas au bout duquel la compilation est rentabilisée. Pour b) : combien d'images reste-t-il pour le dernier batch d'une epoch ?
3. Pour c) : pour capturer un `if`, TorchDynamo devrait connaître la **valeur** de `x` au moment de la capture ; une alternative sans `if` existe (`torch.where`, ou `torch.clamp`). Pour e) : P05 §2 et le point 4 de la fiche.

### P09.6 — Placer des opérations sur le roofline

1. Fiche §6 : les définitions (FLOP, intensité arithmétique, plafonds, point d'équilibre) et la lecture du tableau mesuré.
2. Pour chaque opération : FLOPs (kata P09.8), octets lus et écrits **une fois** (entrées, poids, sorties), puis $I$ = FLOPs / octets ; vitesse atteignable = $\min(P, I \times B)$.
3. Pour c) au batch 1 : $2 \times 4\,096^2$ FLOPs pour environ $4\,096^2 \times 4$ octets de poids. Pour d) : le point d'équilibre de la T4 en float16 est $65 \times 10^{12} / 320 \times 10^{9}$. Pour e) : l'intensité d'une opération élément par élément ne dépend pas de la taille du tenseur.

### P09.7 — Un chronomètre correct

1. Lis la docstring de `benchmark` : l'ordre exact des appels d'une mesure y est écrit. Les tests vérifient cet ordre avec une horloge et une synchronisation factices qui notent chaque appel.
2. `sync_for` rend une **fonction**, sans l'appeler : `torch.device(device).type` vaut `"cuda"` ou `"cpu"`, que `device` soit une chaîne ou un `torch.device`.
3. Le module `statistics` fournit `median`, `fmean` et `pstdev` ; vérifie les arguments (`ValueError`) **avant** tout appel de `fn`.

### P09.8 — Compter les FLOPs

1. Les docstrings donnent les formules ; la fiche §6 dit d'où elles viennent. Les tests comparent tes comptes à `FlopCounterMode` sur de vraies couches.
2. La passe arrière d'une couche linéaire fait deux produits de la taille de la passe avant (gradient des poids, gradient de l'entrée) ; la première couche n'a pas besoin du second.
3. `mlp_training_flops` : parcours les paires de largeurs voisines (`itertools.pairwise(sizes)`), avec `input_requires_grad=False` pour la première paire seulement.

### P09.9 — La mémoire d'un entraînement

1. Fiche §4 et docstrings. `t.numel()` et `t.element_size()` pour un tenseur ; `optimizer.state` est un dictionnaire paramètre → dictionnaire d'états.
2. `optimizer_state_bytes` : parcours toutes les valeurs de tous les dictionnaires d'états et ne garde que les tenseurs (`isinstance(v, torch.Tensor)`). `estimate_training_bytes` : `STATES_PER_PARAMETER` donne le nombre de valeurs d'état par paramètre.
3. `saved_activation_bytes` : dans `pack`, range `t.untyped_storage().nbytes()` dans un dictionnaire indexé par `t.untyped_storage().data_ptr()` (un stockage partagé n'est compté qu'une fois), sauf si ce `data_ptr` est celui d'un paramètre ; fais tourner `forward()` **dans** le bloc `with saved_tensors_hooks(pack, unpack)`.

### P09.10 — L'accumulation de gradient

1. Fiche §4, « L'accumulation de gradient » : la formule et l'exemple 4, 4, 2.
2. `model.zero_grad()` **une** fois au début ; puis une boucle `for start in range(0, N, micro_batch_size)` avec des tranches `inputs[start:start + micro_batch_size]`. Ne remets pas les gradients à zéro dans la boucle : ils s'additionnent.
3. La loss d'un micro-batch de `n` exemples se multiplie par `n / N` avant `backward()` ; pour la valeur rendue, additionne les losses pondérées **détachées** (`loss.detach()`) et appelle `.item()` une seule fois à la fin (sur GPU, chaque `.item()` est une synchronisation, fiche §1). Le test « SpyMLP » vérifie qu'aucun appel du modèle ne voit plus de `micro_batch_size` exemples.

### P09.11 — Le `DataLoader` qui fait attendre

1. Mesure avec le code de l'énoncé : si la durée d'**un** `dataset[i]` grandit avec le nombre d'images du fichier, `__getitem__` fait un travail proportionnel au fichier entier.
2. Que fait `np.load` sur un `.npz`, et que fait `data["images"]` à chaque accès ? Le test compte les appels de `np.load`.
3. Lis les tableaux **une fois**, dans `__init__`, et garde-les en attributs (en tenseurs PyTorch, avec `torch.from_numpy`) ; `__getitem__` ne fait plus qu'indexer et normaliser. Garder seulement l'objet rendu par `np.load` ne suffit pas : un test compte les tableaux relus dans l'archive.

### P09.12 — Profiler et accélérer un entraînement sur le homelab

1. Étape B : fiche §1 (lire le tableau du profileur) ; étape C : fiche §2 ; étape F : fiche §4 et §6.
2. Étape C : un seul changement par mesure ; quand les workers ralentissent le calcul, compte les cœurs occupés (workers + threads du calcul) et compare-les à `nproc`.
3. Étape F : le plafond de calcul grandit avec le nombre de cœurs, la bande passante est partagée par tous les cœurs ; un point d'équilibre est un rapport des deux.

### P09.13 — La précision mixte float16 sur une T4

1. Étape G : `00_setup/README.md` pour le compte et les réglages ; étape H : fiche §3 et §6.
2. Si `gpu_bench.py` affiche `device cpu`, l'accélérateur n'est pas activé : **Settings → Accelerator**, puis redémarre la session. Si le téléchargement échoue : **Internet → On** (compte vérifié par téléphone).
3. Pour H3 (a) : compare la part des convolutions dans le profil (fiche §6) à ce que float16 accélère ; pour (b) : fiche §1, la définition d'un GPU asynchrone ; pour (c) : l'écart type de la fiche §3.

### P09.14 — Ce que rapporte `torch.compile`

1. Fiche §5 et étape D du lab.
2. Le temps perdu par la compilation est la différence des **durées totales** ; le temps gagné par pas, la différence des **médianes**.
3. Nombre de pas pour rentabiliser = temps perdu / temps gagné par pas ; une epoch de TriVision fait 28 pas de 64 images.

### P09.15 — bfloat16 sur trois machines

1. Fiche §3 : le tableau « Ce que tes machines savent calculer » et celui des GPU ; étape A4 du lab.
2. Pour chaque machine, la question est la même : a-t-elle des unités qui calculent bfloat16 (instructions `amx_bf16` ou `avx512_bf16`, Tensor Cores bfloat16) ? Pour ta VM, souviens-toi que la fiche ne donne qu'une **simulation**.
3. La capacité de calcul d'un GPU (7.5 pour Turing, 8.0 et plus pour Ampere et ses successeurs) dit s'il a des Tensor Cores bfloat16 ; `gpu_bench.py` l'affiche en première ligne.
