# P19 · Exercices

> Règle d'étude : **bloqué 15 minutes → indice 1 (`04_indices.md`) ; encore 5 minutes → indice 2, puis indice 3.** Les corrigés sont dans `05_solutions.md` : ouvre-les après avoir écrit ta réponse dans ta feuille (`mon_travail/P19_kernels_gpu/06_mes_reponses.md`).
>
> Comme depuis P15, **un énoncé donne l'objectif et les critères de réussite, pas la méthode** (BIBLE §8).
>
> Les katas (🔨) se font dans `mon_travail/P19_kernels_gpu/katas/` (copiés par `python tools/start_module.py P19`). Sans GPU, tes kernels tournent dans l'**interpréteur** de Triton (fiche §3) : les tests prennent quelques secondes. Ils comparent tes kernels à PyTorch (`x + y`, `F.gelu`, `torch.softmax`, `a @ b`) :
>
> ```bash
> python -m pytest modules/P19_kernels_gpu/tests/test_elementwise.py -q   # P19.5
> python -m pytest modules/P19_kernels_gpu/tests/test_softmax.py -q       # P19.6
> python -m pytest modules/P19_kernels_gpu/tests/test_matmul.py -q        # P19.7
> ```
>
> Tant qu'une fonction ou un kernel lève `NotImplementedError`, ses tests s'affichent ⏳. Le lab utilise tes katas : P19.5 dès l'étape B, les trois à l'étape D (compilation pour une T4) et sur Kaggle (étape F).

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P19.1 | L'occupation d'une T4, à la main | 🧠 | ★★ | 15 min |
| P19.2 | Mémoire ou calcul : des bornes avant de coder | 🧠 | ★★ | 20 min |
| P19.3 | Ce que rapporte une fusion | 🧠 | ★★ | 15 min |
| P19.4 | Lire trois kernels CUDA | 🧠 | ★★ | 20 min |
| P19.5 | Kernels élément par élément : l'addition, puis biais et GELU fusionnés | 🔨 | ★★ | 25 min |
| P19.6 | Le softmax fusionné, puis en ligne | 🔨 | ★★★ | 35 min |
| P19.7 | Le produit de matrices par tuiles | 🔨 | ★★★ | 30 min |
| P19.8 | Mon softmax fusionné contre PyTorch, sur une T4 | 📏 🔮 | ★★ | 45 min |
| P19.9 | « Ce modèle est trop lent : allez-vous écrire un kernel ? » | 💼 | ★★ | 5 min |
| P19.10 | « Expliquez FlashAttention en deux minutes » | 💼 | ★★★ | 5 min |

---

### P19.1 — L'occupation d'une T4, à la main 🧠 ★★ ⏱️ 15 min
*P19 §1*

**Objectif** : savoir dire, à partir des ressources d'un kernel, combien de ses blocs tournent à la fois sur un SM, et ce que cela change.

Limites d'un SM de T4 (fiche §1) : 65 536 registres, 32 warps, 16 blocs, 64 Ko de mémoire partagée. Ignore l'arrondi des registres par paquets.

1. Combien de threads une T4 peut-elle faire tourner à la fois, au plus ? Combien de registres un thread peut-il utiliser au plus si l'on veut 32 warps sur chaque SM ?
2. Pour chacun de ces kernels (sorties de `inspect_kernel.py`, fiche §1), calcule le nombre de blocs par SM, la ressource qui limite, et l'occupation :
   - `bias_gelu` : 4 warps, 28 registres, pas de mémoire partagée ;
   - `matmul` float16, tuiles 32 × 32 × 32 : 4 warps, 166 registres, 4 096 octets de mémoire partagée ;
   - `matmul` float16, tuiles 64 × 64 × 32 : 8 warps, 190 registres, 8 192 octets.
3. Un kernel utilise 4 warps, 32 registres par thread et 48 Ko de mémoire partagée par bloc. Même question.
4. En deux phrases : pourquoi le troisième kernel de la question 2 peut-il être rapide malgré son occupation, et pour quel genre de kernel une occupation faible est-elle un vrai problème ?

**Critères de réussite** : deux nombres justifiés à la question 1 ; pour chacun des quatre kernels, le nombre de blocs, la limite qui joue et l'occupation en % ; deux phrases qui relient occupation et attente de la mémoire.

---

### P19.2 — Mémoire ou calcul : des bornes avant de coder 🧠 ★★ ⏱️ 20 min
*P19 §2, §5*

**Objectif** : borner le temps d'une opération sur une T4 avant de l'écrire, et dire ce qui la limite.

Sur une T4 : 320 Go/s, 8,1 TFLOPS en float32 sur les cœurs CUDA, 65 TFLOPS en float16 sur les Tensor Cores.

1. Pour un tenseur float32 de 4 096 × 16 384 valeurs, donne l'intensité arithmétique, le régime (mémoire ou calcul) et le temps minimal de : (a) `x + y` ; (b) `F.gelu(x + bias)` fusionné ; (c) le softmax de chaque ligne, fusionné.
2. Le produit de deux matrices float16 de 4 096 × 4 096 : temps minimal dû au calcul sur les Tensor Cores ; dû au trafic avec des tuiles de 128 × 128 (fiche §5) ; puis dû au calcul si le produit tourne sur les cœurs CUDA, comme avec Triton 3.6 sur une T4. Lequel de ces trois temps attends-tu le plus près de la mesure de ton kernel, et de celle de cuBLAS ?
3. Une couche LoRA (workbookIA B4, §204.8) : $n = 8\,192$ tokens de dimension $d = 4\,096$, rang $r = 16$, float16. Calcule les FLOP, les octets (lire $\mathbf{x}$ et $\mathbf{A}$, écrire $\mathbf{A}\mathbf{x}$) et l'intensité de $\mathbf{A}\mathbf{x}$ ; son temps minimal ; compare au temps minimal de $\mathbf{W}\mathbf{x}$ (poids $d \times d$, limité par le calcul). Que gagne-t-on à fusionner les poids avant de servir le modèle ?
4. Sur le CPU de la machine de génération, la GELU coûte 0,9 ns par valeur sur un petit tenseur comme sur un grand (fiche §2). Qu'en conclus-tu ? Pourquoi la même GELU peut-elle être limitée par la mémoire sur une T4 ? (Compare les deux points d'équilibre.)

**Critères de réussite** : trois intensités, trois régimes et trois temps en ms (à 10 % près) ; trois temps pour le produit de matrices et un choix argumenté ; pour LoRA, les trois nombres, les deux temps et une phrase ; une conclusion sur le CPU et une comparaison chiffrée des points d'équilibre.

---

### P19.3 — Ce que rapporte une fusion 🧠 ★★ ⏱️ 15 min
*P19 §2, §4, §6*

**Objectif** : prévoir le gain d'une fusion en comptant les passages en mémoire, et le vérifier dans du code généré.

1. Compte les passages en mémoire (lectures et écritures complètes d'un grand tenseur ; ignore les petits, comme un biais ou un vecteur d'une valeur par ligne) en mode eager, puis fusionné en un kernel, et déduis le gain maximal si tout est limité par la mémoire :
   - (a) `F.gelu(x + bias)` ;
   - (b) `x * torch.sigmoid(x)` (SiLU écrite en deux opérations) ;
   - (c) le softmax en cinq opérations (`amax`, soustraction, `exp`, `sum`, division) ;
   - (d) la RMSNorm écrite `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w`.
2. Combien de passages fait le softmax **en ligne** ? Quand préfères-tu payer ce passage de plus ?
3. Lance `python fusion.py --show-code softmax_naive` (lab, étape C) et lis le C++ généré : combien de fois chaque ligne de `x` est-elle lue en mémoire, et où vont les exponentielles entre deux boucles ? Combien de passages au total ?
4. Sur le CPU, `torch.compile` accélère le softmax en cinq opérations de 2,7 fois et `bias_gelu` de 1,1 fois (fiche §2). Explique chacun des deux nombres par rapport à ton gain maximal, avec ta réponse à la question 3.

**Critères de réussite** : quatre paires de comptes et quatre gains maximaux ; le compte du softmax en ligne et une condition ; le compte de passages du code généré, avec le nom de la variable qui garde les exponentielles ; deux explications chiffrées.

---

### P19.4 — Lire trois kernels CUDA 🧠 ★★ ⏱️ 20 min
*P19 §6 · fichiers `lab/cuda/*.cu` (dans ton espace : `mon_travail/P19_kernels_gpu/lab/cuda/`)*

**Objectif** : lire un kernel CUDA, compter ce qu'il lit en mémoire, et le relier à Triton.

1. `vector_add.cu`, avec $n = 1\,000\,000$ : combien de blocs, combien de threads au total, combien ne font rien ? Quelle ligne de ton kata P19.5 joue le rôle du `if (i < n)` ?
2. `softmax_rows.cu` : combien de fois chaque valeur d'une ligne est-elle lue en mémoire globale ? À quoi sert le `__syncthreads()` placé juste après `float row_max = scratch[0];` ? Que deviendrait la réduction en arbre avec `THREADS = 384` ?
3. `matmul_tiled.cu`, pour $M = N = K = 2\,048$ : combien de blocs et de threads par bloc ? Combien de fois chaque valeur de $\mathbf{A}$ est-elle lue en mémoire globale ? Combien d'octets de mémoire partagée par bloc ? Que se passerait-il sans le second `__syncthreads()` ?
4. Dans ton kata P19.7, quelles lignes remplacent la copie en `__shared__`, les deux `__syncthreads()` et la boucle `for (int k = 0; k < TILE; ++k)` ?

**Critères de réussite** : trois nombres à la question 1 et la ligne correspondante ; un compte, un rôle et une conséquence à la question 2 ; quatre réponses chiffrées ou expliquées à la question 3, dont le lien avec la formule de `tiled_traffic` ; trois correspondances avec Triton.

---

### P19.5 — Kernels élément par élément : l'addition, puis biais et GELU fusionnés 🔨 ★★ ⏱️ 25 min
*P19 §2, §3 · fichier `katas/elementwise.py`*

**Objectif** : écrire tes premiers kernels Triton et leurs lanceurs, masques compris, puis une fusion.

Quatre fonctions, dont les docstrings fixent le contrat : les kernels `add_kernel` et `bias_gelu_kernel` (un programme par bloc de `BLOCK_SIZE` valeurs), et leurs lanceurs `add` et `bias_gelu` (vérifications, sortie, grille). La GELU est celle de `F.gelu(..., approximate="tanh")`, calculée en float32.

**Critères de réussite** : `test_elementwise.py` au vert ; en particulier, `add` exactement égale à `x + y` quand `n` n'est pas un multiple du bloc, `bias_gelu` égale à `F.gelu(x + bias, approximate="tanh")` à $10^{-5}$ près en float32 (et en float16), et des kernels qui n'écrivent jamais au-delà de leur sortie (les tests `*_stays_inside`). Puis `python inspect_kernel.py add bias_gelu` (lab, étape D) compile tes deux kernels pour une T4 sans erreur.

---

### P19.6 — Le softmax fusionné, puis en ligne 🔨 ★★★ ⏱️ 35 min
*P19 §4 · fichier `katas/softmax.py`*

**Objectif** : écrire le softmax d'une ligne en un seul passage, puis pour des lignes de n'importe quelle longueur, par tuiles.

Quatre fonctions : les kernels `softmax_kernel` (un programme par ligne, toute la ligne dans un bloc) et `online_softmax_kernel` (la ligne par tuiles, deux passages), et leurs lanceurs `softmax` et `online_softmax`.

**Critères de réussite** : `test_softmax.py` au vert ; en particulier, l'égalité avec `torch.softmax` pour des valeurs jusqu'à ±600, des lignes qui ne remplissent pas le bloc, des lignes espacées en mémoire, une ligne de 70 000 colonnes par tuiles de 8 192, et une ligne dont le maximum grandit de tuile en tuile. Puis `inspect_kernel.py softmax online_softmax` sans erreur.

---

### P19.7 — Le produit de matrices par tuiles 🔨 ★★★ ⏱️ 30 min
*P19 §5 · fichier `katas/matmul.py`*

**Objectif** : écrire le produit de matrices par tuiles avec un accumulateur float32, et calculer son trafic.

Trois fonctions : le kernel `matmul_kernel` (un programme par tuile de $\mathbf{C}$, une grille 2D), son lanceur `matmul`, et `tiled_traffic`, qui rend le trafic en octets et l'intensité arithmétique.

**Critères de réussite** : `test_matmul.py` au vert ; en particulier, l'égalité avec `a @ b` (écart relatif $\le 10^{-4}$ en float32) pour des tailles qui ne sont pas des multiples des tuiles, des vues transposées ou découpées, des matrices suivies de NaN en mémoire, et le trafic exact sur quatre cas calculés à la main. Puis `inspect_kernel.py matmul --fp16 --count` : note dans ta feuille les instructions de calcul que tu vois.

---

### P19.8 — Mon softmax fusionné contre PyTorch, sur une T4 📏 🔮 ★★ ⏱️ 45 min
*P19 §2, §4 · lab, étape F (Kaggle)*

**Objectif** : mesurer ton softmax sur un vrai GPU, contre PyTorch, et confronter ta prédiction à la mesure.

🔮 **Avant de lancer `bench_softmax.py`**, écris dans ta feuille et dans `RAPPORT_KAGGLE.md`, en float32, pour 4 096 lignes :
- (a) à 4 096 colonnes, ton `fused` est combien de fois plus rapide que `naive` (cinq opérations PyTorch) ? (un nombre) ;
- (b) à 4 096 colonnes, la bande passante utile de ton `fused`, en % des 320 Go/s (un nombre) ;
- (c) à 4 096 colonnes, `torch` (`torch.softmax`) contre ton `fused` : lequel est le plus rapide, et de combien (un choix et un nombre) ;
- (d) à 16 384 colonnes : `online` plus rapide ou plus lent que `fused` ? (un choix).

Puis fais l'étape F du lab : tes tests sur le GPU, puis `bench_softmax.py` en float32 et en float16.

**Critères de réussite** : les quatre prédictions écrites avant ; les deux tableaux (temps et bande passante utile) collés dans `RAPPORT_KAGGLE.md` ; chaque écart à ta prédiction expliqué avec les passages en mémoire (§2), les registres (§4) et le nombre de warps (`fused` contre `fused_w`) ; une phrase sur ce que dit la bande passante utile de ton kernel.

---

### P19.9 — « Ce modèle est trop lent : allez-vous écrire un kernel ? » 💼 ★★ ⏱️ 5 min
*P19 §1, §2, §3*

En entretien pour un poste R&D : « Notre modèle de vision passe trop de temps dans une suite de normalisation, d'activation et d'addition résiduelle sur GPU. Un collègue propose de tout réécrire en CUDA. Que faites-vous, dans l'ordre ? » Réponds en 60 secondes, puis prépare-toi aux relances.

---

### P19.10 — « Expliquez FlashAttention en deux minutes » 💼 ★★★ ⏱️ 5 min
*P19 §2, §4, §5*

En entretien pour un poste de recherche : « Pourquoi l'attention écrite à la main est-elle lente sur GPU, et comment FlashAttention l'accélère-t-elle sans approximation ? » Réponds en 60 secondes à deux minutes, avec le trafic en mémoire et le softmax en ligne, puis prépare-toi aux relances.
