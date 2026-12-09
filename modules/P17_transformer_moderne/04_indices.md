# P17 · Indices

> Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3.** Les exercices d'entretien (💼) n'ont pas d'indice : leur réponse modèle est dans `05_solutions.md`.

### P17.1 — Du GPT-2 au LLM de 2026 : lire trois `config.json`

1. Fiche §1, le tableau des trois modèles et les définitions ; §2 pour `rope_theta`, §3 pour `num_key_value_heads`, §5 pour les experts.
2. b) Trois blocs de paramètres : la table des tokens ($V \times d$, comptée une fois car liée) ; par couche, l'attention ($\mathbf W_Q$ et $\mathbf W_O$ de $d \times d$, $\mathbf W_K$ et $\mathbf W_V$ de $d \times (H_{kv} \cdot d_h)$ avec $d_h = d / H_q$), le MLP ($3 \times d \times h$) et deux normalisations ($2d$) ; la normalisation finale ($d$).
3. b) $d_h = 576 / 9 = 64$, donc $\mathbf W_K$ fait $576 \times 192$. c) Calcule $\frac{2}{3} \times 4 \times 576$.

### P17.2 — RMSNorm, comparé à `torch.nn.RMSNorm`

1. Fiche §1 (définition de RMSNorm et pièges) ; la docstring du kata (l'ordre des conversions de type).
2. Un `nn.Parameter` initialisé à `torch.ones(dim)` ; dans `forward`, la moyenne des carrés sur le dernier axe, avec `keepdim=True` pour pouvoir diviser.
3. `torch.rsqrt(t)` vaut `1 / sqrt(t)` ; pour le bfloat16, travaille sur `x.float()`, reviens avec `.to(x.dtype)` avant de multiplier par `weight`, puis une seconde fois après (un `weight` float32 promouvrait le résultat en float32).

### P17.3 — SwiGLU, et la largeur qui garde le budget

1. Fiche §1 (GLU, SwiGLU, la largeur des deux tiers) ; la docstring de `swiglu_hidden_dim`.
2. « Le plus petit multiple de m supérieur ou égal à h » s'écrit avec une division entière arrondie vers le haut ; trois `nn.Linear(…, bias=False)` dans le constructeur.
3. Arrondir $h$ au multiple supérieur de $m$ : ajoute $m - 1$ avant la division entière, puis remultiplie par $m$. Dans `forward`, la porte est `w1` : c'est elle qui passe dans `F.silu`.

### P17.4 — RoPE : angles, conventions et contextes longs

1. Fiche §2 (définitions et exemple) ; workbookIA B3, §203.5 ; MB3 §2 pour la composition des rotations.
2. a) $\theta_i = 10\,000^{-2i/8}$ pour $i = 0, 1, 2, 3$, puis l'angle $3\,\theta_i$. c) Écris le score avec $R_{m}$ et $R_{n}$, et utilise $R_m^\top R_n = R_{n-m}$.
3. a) $\theta = (1 ; 0{,}1 ; 0{,}01 ; 0{,}001)$. d) Une permutation des coordonnées de sortie de $\mathbf W_Q$ et $\mathbf W_K$ (les lignes de `weight` d'un `nn.Linear`) suffit : laquelle envoie la coordonnée $2i+1$ en $i + d_h/2$ ?

### P17.5 — RoPE et sa propriété de position relative

1. Fiche §2 ; la docstring du kata (l'ordre exact des calculs, la disposition des deux moitiés) ; la fonction fournie `rotate_half`.
2. Les fréquences inverses viennent de `torch.arange(0, head_dim, 2)` ; les angles, d'un produit extérieur positions × fréquences ; chaque angle est recopié dans les deux moitiés avec `torch.cat`.
3. `inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)` ; `angles = positions.float()[:, None] * inv_freq[None, :]` ; dans `apply_rope`, calcule en float32 puis reviens au type de `x`.

### P17.6 — La mémoire du KV cache, et ce que gagne la GQA

1. Fiche §3, la formule et l'exemple ; workbookIA B3, §203.9 ; P09 §6 (intensité arithmétique).
2. a) $2 \times 30 \times 3 \times 64 \times 2$ octets par token. b) Le cache par token de Llama 3.1 8B est dans l'exemple de la fiche ; divise la mémoire libre par lui.
3. c) Compte, pour un seul token, les FLOP faits (environ 2 par paramètre) et les octets lus (2 par paramètre en bfloat16) ; compare leur rapport au point d'équilibre de la roofline d'un GPU (P09 §6).

### P17.7 — L'attention groupée, comparée à l'attention de référence

1. Fiche §3 (définitions, pièges) ; workbookIA B3, §203.3 (le masque quand il y a moins de requêtes que de clés) et §203.4 (`repeat_interleave`) ; la docstring.
2. Répète les têtes de clés et de valeurs pour qu'il y en ait autant que de requêtes, puis la formule de B3 : scores, masque à `-inf`, softmax, produit par les valeurs.
3. Le masque : la requête $i$ (sur $T_q$) voit la clé $j$ si $j \le i + (T_k - T_q)$ ; construis-le avec `torch.arange(tq)[:, None]` et `torch.arange(tk)[None, :]`, puis `masked_fill`.

### P17.8 — Générer avec un cache KV, identique au recalcul

1. Fiche §3 (le contrat du cache) ; la docstring du fichier, qui décrit ce que le modèle attend ; la fonction fournie `next_token`.
2. Le cache garde deux listes (une entrée par couche), vides au départ ; `update` concatène sur `dim=2`. `generate` avec cache : un appel sur tout le prompt, puis, à chaque pas, le seul nouveau token.
3. Pour éviter l'appel inutile à la fin : ne rappelle le modèle que s'il reste des tokens à générer (`if step < max_new_tokens - 1`). Le même `generator` doit être passé à `next_token` à chaque pas.

### P17.9 — Ce que rapporte le cache KV

1. Fiche §3 ; workbookIA B3, §203.9 (« pourquoi c'est lent sans cache »).
2. Compare ce que traverse le modèle à chaque appel, dans les deux cas : combien de tokens, et combien d'appels en tout.
3. Compte les tokens que le modèle traite en tout pour $n$ nouveaux tokens : sans cache, $\sum_{t=0}^{n-1} (16 + t)$ ; avec, $16 + (n - 1)$. Fais le rapport pour $n = 32$ et $n = 240$ : c'est l'accélération que tu aurais si seul le nombre de tokens comptait.

### P17.10 — FlashAttention : des tuiles et des accès mémoire

1. Fiche §4 (définitions, exemple, la T4) ; workbookIA B3, §203.10 ; MB3 §8.
2. a) têtes × $T^2$ × 2 octets. b) Le plus grand score vu, la somme des exponentielles, la somme pondérée des valeurs ; relis la ligne `correction` de l'exemple. d) Regarde les gammes sm de chaque backend dans la fiche.
3. e) La mémoire de la version à la main suit la taille d'une matrice $(H, T, T)$ ; celle de SDPA, la taille des entrées $(H, T, d_h)$.

### P17.11 — Mélange d'experts : paramètres totaux et actifs, équilibrage

1. Fiche §5 (définitions, exemple) ; P17.1 pour le `config.json`.
2. a) Par couche : l'attention, puis $128$ experts de $3 \times 2\,048 \times 768$ poids (totaux) ou 8 (actifs), plus le routeur ; deux tables de $151\,936 \times 2\,048$. c) $f_e$ et $P_e$ par expert, puis $E \sum_e f_e P_e$.
3. a) Un expert : $3 \times 2\,048 \times 768$ poids ; additionne par couche, multiplie par 48, ajoute les deux tables. c) Les quatre tokens vont tous au même expert : que vaut alors $f$ ? Et $P$, la moyenne des quatre vecteurs de probabilités ?

### P17.12 — Un routeur MoE top-k et sa loss d'équilibrage

1. Fiche §5 ; les docstrings des trois fonctions (l'ordre des opérations, les types).
2. `torch.topk` rend les valeurs et les indices dans l'ordre décroissant ; `torch.bincount(indices.reshape(-1), minlength=E)` compte les choix ; dans `moe_forward`, pour chaque expert, trouve les tokens qui l'ont choisi.
3. `token_idx, slot = torch.nonzero(indices == e, as_tuple=True)` donne, pour l'expert `e`, les tokens et le rang du choix ; `y.index_add_(0, token_idx, out * weights[token_idx, slot, None])` ajoute leurs sorties pondérées.

### P17.13 — Entraîner le nano-LLM, et le prouver Llama

1. Le lab, étapes A à D ; fiche §6.
2. Si la loss de départ n'est pas proche de 8,3, ou si `check_llama.py` donne un grand écart, reviens aux tests de tes katas : ils passent tous ?
3. Un écart de `check_llama.py` avec ta GQA mais pas avec SDPA désigne P17.7 ; avec les deux, regarde RMSNorm (ε), RoPE (convention, base) ou SwiGLU (`w1` et `w3`).

### P17.14 — Lois d'échelle : 6ND, Chinchilla et le sur-entraînement

1. Fiche §7 (le 🧩, les définitions) ; workbookIA B3, §203.10 (6ND).
2. a) $6 \times N \times D$ ; la durée est dans la dernière ligne `RESULT` de `train.py`. b) 20 tokens par paramètre.
3. b) Écris tout en puissances de 10 : $N = 10^9$, $D = 2 \times 10^{10}$ ; une T4 à 20 TFLOP/s fait $2 \times 10^{13}$ FLOP par seconde, et un jour compte 86 400 s.

### P17.15 — Une mini loi d'échelle sur quatre tailles

1. Fiche §7 (le 🧩, les pièges) ; la sortie de `scaling.py`.
2. Demande-toi ce que suppose une droite en log-log (que la loss baisse au même rythme quelle que soit la taille), et ce que le lab garde fixe pour les quatre tailles.
3. Après la mesure, pour expliquer l'écart : compare-le à la variation entre graines (P16 §2 : un écart de quelques centièmes est-il un effet ?), et regarde la figure de droite : à calcul égal, quelle taille donne la plus petite loss ?
