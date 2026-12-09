# P17 · Solutions

> À lire **après** avoir écrit ta réponse. Le code complet des katas est dans `solutions/katas/` ; ici, l'essentiel, la démarche, les erreurs fréquentes et une variante. Les valeurs mesurées viennent de la machine de génération (2 vCPU Xeon à 2,8 GHz, torch 2.11.0, transformers 5.21.0) ; toutes ses sorties sont dans `solutions/lab/references_generation.txt`.

### P17.1 — Du GPT-2 au LLM de 2026 : lire trois `config.json`

a) Huit différences entre GPT-2 et SmolLM2-135M :

| GPT-2 | SmolLM2-135M | fiche |
|---|---|---|
| layer norm (`layer_norm_epsilon`) | RMSNorm (`rms_norm_eps` 1e-5) | §1 |
| MLP GELU (`gelu_new`, l'approximation par tanh) de largeur $4d$ | SwiGLU (`hidden_act "silu"`, 3 matrices) de largeur 1 536 | §1 |
| biais partout | aucun biais (`attention_bias false`) | §1 |
| positions apprises, 1 024 (`n_positions`) | RoPE, base 100 000, 8 192 positions | §2 |
| 12 têtes de requêtes et 12 de clés | 9 et 3 (GQA) | §3 |
| 12 blocs de largeur 768 | 30 blocs de largeur 576 : plus profond et plus étroit | — |
| vocabulaire de 50 257 | 49 152 | — |
| poids liés | poids liés aussi (`tie_word_embeddings true`) : un point commun, fréquent pour les petits modèles, rare pour les grands (Qwen3-30B-A3B : non) | §1 |

b) $d = 576$, $d_h = 576 / 9 = 64$, têtes de clés : $3 \times 64 = 192$ :
- table des tokens : $49\,152 \times 576 = 28\,311\,552$ (comptée une fois, liée à la sortie) ;
- par couche : attention $2 \times 576^2 + 2 \times 576 \times 192 = 884\,736$ ; MLP $3 \times 576 \times 1\,536 = 2\,654\,208$ ; deux RMSNorm $1\,152$ ; total $3\,540\,096$ ;
- 30 couches : $106\,202\,880$ ; RMSNorm finale : 576.

Total : **134 515 008**, les « 135M » du nom. Les embeddings font 21 % du modèle : c'est la marque des petits modèles à grand vocabulaire.

c) $\frac{2}{3} \times 4 \times 576 = 1\,536$ exactement : oui, sans arrondi.

d) SmolLM2-135M : $9 / 3 = 3$ têtes de requêtes par tête de clés ; Qwen3-30B-A3B : $32 / 4 = 8$.

e) Chaque token passe par 8 experts sur 128 (le top-8 du routeur) ; `router_aux_loss_coef` est le coefficient de la loss d'équilibrage ajoutée à la loss du modèle (0,001 : une petite contrainte).

**Erreurs fréquentes** : compter deux fois la table liée ; oublier que $\mathbf W_K$ et $\mathbf W_V$ sont plus petites que $\mathbf W_Q$ ; prendre `intermediate_size` pour la largeur d'un MLP GELU (il y a trois matrices). **Variante** : fais le même compte pour un `config.json` de ton choix sur le Hub, et compare au nombre annoncé dans sa fiche.

### P17.2 — RMSNorm, comparé à `torch.nn.RMSNorm`

```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be at least 1, got {dim}")
        if eps < 0:
            raise ValueError(f"eps must be >= 0, got {eps}")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compute = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        normed = compute * torch.rsqrt(compute.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed.to(x.dtype) * self.weight).to(x.dtype)
```

`keepdim=True` garde l'axe réduit (forme `(..., 1)`) pour que la division se diffuse sur les $d$ valeurs. Le dernier `.to(x.dtype)` compte quand `weight` est en float32 et `x` en bfloat16 (entraînement en précision mixte) : sans lui, la promotion de types rendrait du float32. **Erreurs fréquentes** : la moyenne sur le mauvais axe (sur le batch : c'est une autre normalisation) ; `x.pow(2).sum()` au lieu de `mean` (une sortie $\sqrt{d}$ fois trop petite) ; ε ajouté après la racine (petite différence, que le test à ε = 0,01 voit) ; l'ε à `1e-5` par défaut. **Variante** : ajoute un booléen `centered` qui retire la moyenne d'abord, et vérifie que tu retrouves `nn.LayerNorm(d, bias=False)`.

### P17.3 — SwiGLU, et la largeur qui garde le budget

```python
def swiglu_hidden_dim(dim, multiple_of=256, ffn_dim_multiplier=None):
    if dim < 1 or multiple_of < 1:
        raise ValueError(f"dim and multiple_of must be at least 1, got {dim} and {multiple_of}")
    hidden = int(2 * (4 * dim) / 3)
    if ffn_dim_multiplier is not None:
        hidden = int(ffn_dim_multiplier * hidden)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        ...  # the checks of the docstring
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # gate
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)  # up
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

Le multiple supérieur : `(h + m - 1) // m` est la division entière arrondie vers le haut. Pour Llama 3 8B, $\lfloor 2 \times 16\,384 / 3 \rfloor = 10\,922$, puis $\lfloor 1{,}3 \times 10\,922 \rfloor = 14\,198$, arrondi au multiple de 1 024 : 14 336. **Erreurs fréquentes** : arrondir au multiple **inférieur** (10 752 au lieu de 11 008) ; appliquer `ffn_dim_multiplier` à $4d$ au lieu des deux tiers ; passer `w3` dans SiLU. **Variante** : écris GeGLU (la même chose avec GELU) et compare les deux sur le nano-LLM du lab, avec le protocole de P16.

### P17.4 — RoPE : angles, conventions et contextes longs

a) $\theta_i = 10\,000^{-2i/8}$ : $(1 ; 0{,}1 ; 0{,}01 ; 0{,}001)$ radian par position ; à la position 3 : $(3 ; 0{,}3 ; 0{,}03 ; 0{,}003)$ radians. La paire 0 a déjà presque fait un demi-tour ; la paire 3 a à peine bougé.

b) « Rotate half » : la paire 1 est (coordonnée 1, coordonnée 5) ; paires voisines : (2, 3).

c) Les scores ne dépendent que de $R_m^\top R_n = R_{n-m}$ (MB3 §2) : décaler $m$ et $n$ de 1 000 ne change pas $n - m$. Avec des positions apprises **ajoutées** aux embeddings, $(\mathbf x + \mathbf p_m)$ et $(\mathbf x + \mathbf p_{m+1000})$ sont deux vecteurs différents : tous les produits changent.

d) Aucun message d'erreur : les formes sont les mêmes. Le symptôme est une perplexité très mauvaise (et des textes incohérents). Remède : permuter les lignes de $\mathbf W_Q$ et $\mathbf W_K$ (pour chaque tête, envoyer les coordonnées paires $0, 2, 4, \dots$ dans la première moitié et les impaires dans la seconde), comme le fait le script de conversion de transformers pour les poids de Meta ; on ne touche ni à $\mathbf W_V$, ni à $\mathbf W_O$.

e) $4\,096 \times 32 = 131\,072$ positions. Aucun paramètre ajouté : YaRN change seulement les fréquences utilisées pour calculer les angles (elle ralentit les paires lentes, garde presque intactes les rapides) et ajoute un petit facteur sur les scores. Le modèle a ensuite été entraîné un peu sur de longs contextes, pour s'y habituer.

**Erreurs fréquentes** : croire que RoPE ajoute des poids ; croire qu'une base plus grande suffit sans aucun entraînement sur de longs textes.

### P17.5 — RoPE et sa propriété de position relative

```python
def rope_cos_sin(head_dim, positions, base=10000.0):
    ...  # the checks of the docstring
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    angles = positions.to(torch.float32)[:, None] * inv_freq[None, :]  # (T, head_dim/2)
    angles = torch.cat([angles, angles], dim=-1)  # (T, head_dim)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    ...  # the shape check
    xf = x.float()
    return (xf * cos + rotate_half(xf) * sin).to(x.dtype)
```

Pourquoi recopier les angles dans les deux moitiés : la coordonnée $i$ et la coordonnée $i + d_h/2$ forment une paire et tournent du même angle ; `x * cos + rotate_half(x) * sin` donne alors, pour la première, $x_i \cos - x_{i+d/2} \sin$, et pour la seconde, $x_{i+d/2} \cos + x_i \sin$ : la rotation de MB3 §2. **Erreurs fréquentes** : `torch.arange(head_dim // 2)` sans le facteur 2 dans l'exposant (des fréquences fausses : le test des tables le voit) ; `cat([cos, sin])` au lieu de `cat([angles, angles])` ; calculer les angles en bfloat16. **Variante** : écris la version « paires voisines » avec `torch.view_as_complex` (comme le code de Meta), et vérifie qu'elle donne le même score qu'ici après permutation des coordonnées.

### P17.6 — La mémoire du KV cache, et ce que gagne la GQA

a) $2 \times 30 \times 3 \times 64 \times 2 = 23\,040$ octets = **22,5 Kio par token** ; pour 8 192 tokens, **180 Mio**. Les poids font $134{,}5 \times 10^6 \times 2 \approx 269$ Mo : une seule conversation pleine occupe les deux tiers de la mémoire des poids.

b) 128 Kio, soit 131 072 octets, par token (fiche §3) : $8 \times 10^9 / 131\,072 \approx$ **61 000 tokens**, soit **7 conversations** de 8 192 tokens. En MHA (512 Kio par token) : 15 260 tokens, **une seule** conversation. (Avec 8 Gio, $2^{33}$ octets : 65 536 tokens, 8 conversations, 2 en MHA ; l'ordre de grandeur est le même.)

c) Pour un token, un modèle de 8 milliards de paramètres fait environ $2 \times 8 \times 10^9$ FLOP et lit ses 16 Go de poids : environ **1 FLOP par octet**. Une T4 fait 65 TFLOP/s en float16 pour 320 Go/s, soit un point d'équilibre vers 200 FLOP par octet : le décodage d'un seul utilisateur utilise moins de 1 % du calcul, il attend la mémoire. Grouper plusieurs utilisateurs dans un batch partage la lecture des poids (pas celle des caches, propres à chacun).

d) Un peu de qualité : moins de têtes de clés, donc moins de façons de « chercher ». Ainslie et coll. convertissent un modèle MHA en moyennant les têtes de clés (et de valeurs) de chaque groupe, puis le réentraînent avec 5 % du calcul de son pré-entraînement (*uptraining*) ; leur GQA à 8 groupes est presque aussi bonne que la MHA, presque aussi rapide que la MQA.

### P17.7 — L'attention groupée, comparée à l'attention de référence

```python
def grouped_query_attention(q, k, v, *, causal=True):
    ...  # the checks of the docstring
    b, hq, tq, d = q.shape
    hkv, tk = k.shape[1], k.shape[2]
    group = hq // hkv
    k = k.repeat_interleave(group, dim=1)  # head h gets key head h // group
    v = v.repeat_interleave(group, dim=1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)  # (B, Hq, Tq, Tk)
    if causal:
        offset = tk - tq  # the queries are the last Tq positions
        rows = torch.arange(tq, device=q.device)[:, None]
        cols = torch.arange(tk, device=q.device)[None, :]
        scores = scores.masked_fill(cols > rows + offset, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v
```

Le décalage `tk - tq` aligne le masque en bas à droite : avec $T_q = T_k$, c'est le masque causal habituel ; avec une seule requête, elle voit toutes les clés. Répéter les têtes (`repeat_interleave`) recopie les clés en mémoire ; les noyaux de production (SDPA avec `enable_gqa=True`) évitent cette copie en indexant la tête de clés du groupe. **Erreurs fréquentes** : `repeat` (le test des groupes le voit) ; le masque aligné en haut à gauche (`cols > rows`, le test de 3 requêtes pour 7 clés le voit) ; diviser par $\sqrt{T}$ au lieu de $\sqrt{d_h}$. **Variante** : réécris-la sans `repeat_interleave`, en remodelant les requêtes en `(B, Hkv, groupe, Tq, D)` et en diffusant les clés sur l'axe du groupe : même résultat, sans copie.

### P17.8 — Générer avec un cache KV, identique au recalcul

```python
class KVCache:
    def __init__(self, n_layers):
        ...  # the check
        self.keys = [None] * n_layers
        self.values = [None] * n_layers

    @property
    def seq_len(self):
        return 0 if self.keys[0] is None else self.keys[0].shape[2]

    def update(self, layer, k, v):
        ...  # the checks
        if self.keys[layer] is None:
            self.keys[layer], self.values[layer] = k, v
        else:
            self.keys[layer] = torch.cat([self.keys[layer], k], dim=2)
            self.values[layer] = torch.cat([self.values[layer], v], dim=2)
        return self.keys[layer], self.values[layer]


@torch.no_grad()
def generate(
    model, prompt, max_new_tokens, *, use_cache=True, temperature=0.0, top_k=None, generator=None
):
    ...  # the checks
    ids = prompt
    if max_new_tokens == 0:
        return ids
    if use_cache:
        cache = KVCache(model.n_layers)
        logits = model(ids, cache=cache)  # prefill
        for step in range(max_new_tokens):
            new = next_token(logits[:, -1], temperature, top_k, generator)
            ids = torch.cat([ids, new], dim=1)
            if step < max_new_tokens - 1:
                logits = model(new, cache=cache)  # one token
    else:
        for _ in range(max_new_tokens):
            new = next_token(model(ids)[:, -1], temperature, top_k, generator)
            ids = torch.cat([ids, new], dim=1)
    return ids
```

`seq_len` est lu **avant** les `update` de l'appel : c'est la position du premier nouveau token. `torch.cat` à chaque pas recopie tout le cache (un coût en $T$ par pas) ; les serveurs réservent une taille fixe à l'avance (`StaticCache` de transformers) ou rangent le cache par pages (vLLM). **Erreurs fréquentes** : un nouveau cache à chaque pas ; passer au modèle toute la séquence **et** le cache (les clés du prompt sont alors ajoutées deux fois) ; rappeler le modèle après le dernier token (un appel inutile, que le test d'espion compte) ; oublier `@torch.no_grad()` (le graphe de calcul grossit à chaque pas). **Variante** : ajoute un arrêt au token `<|endoftext|>`, en gardant les mêmes tokens avec et sans cache.

### P17.9 — Ce que rapporte le cache KV

**Les mesures** (étape F, machine de génération, 2 vCPU) :

```text
model: 5,278,976 parameters, 6 layers, 8 query heads, 2 kv heads; prompt 16 tokens; 2 threads; median of 3
  new  no cache (s)  cache (s)  tok/s no cache  tok/s cache  speed-up  same tokens
   32         0.173      0.084           185.1        381.0      2.1x  True
   64         0.477      0.182           134.2        351.2      2.6x  True
  128         1.310      0.333            97.7        384.6      3.9x  True
  240         3.709      0.552            64.7        434.8      6.7x  True
cache for 256 tokens: 786,432 bytes = 2 x 6 layers x 2 kv heads x 32 x 256 tokens x 4 bytes; with 8 kv heads (MHA): 3,145,728 bytes
```

(a) **De 2 à 10 fois** : 6,7 fois à 240 nouveaux tokens. (b) **Elle grandit sans doubler** (×1,2 à ×1,8) : de 32 à 64 tokens, de 2,1 à 2,6 (×1,2) ; de 64 à 128, de 2,6 à 3,9 (×1,5) ; de 128 à 240 (×1,9 en longueur), de 3,9 à 6,7 (×1,7). Elle croît avec la longueur, moins vite qu'elle.

**L'explication.** Sans cache, le pas $t$ traite $16 + t$ tokens : en tout, $\sum_{t=0}^{239} (16 + t) = 32\,520$ tokens pour 240 nouveaux, contre 255 avec le cache. Si le coût suivait le nombre de tokens, l'accélération vaudrait 127. Elle ne vaut que 6,7, pour deux raisons : un appel a un coût fixe (lancer les six couches, RoPE, des dizaines de petites opérations PyTorch), qui domine quand on ne traite qu'un token ; et traiter $T$ tokens en un appel coûte bien moins que $T$ appels d'un token (des multiplications de matrices au lieu de produits matrice-vecteur). D'où le débit presque constant avec cache (350 à 430 tokens par seconde) et l'accélération qui grandit à mesure que les appels sans cache s'alourdissent. Avec un plus grand modèle ou un plus long contexte, la part fixe pèse moins et l'accélération grandit (des dizaines de fois en production). Sur ta VM `dev` (12 vCPU), les gros appels sans cache profitent plus des cœurs supplémentaires : l'accélération sera probablement plus faible (à mesurer).

**Erreurs fréquentes** : prédire le rapport des nombres de tokens (127) ; mesurer une seule fois (la médiane de trois appels lisse les à-coups) ; oublier de vérifier que les tokens sont les mêmes (`same tokens True`). **Variante** : `--new 32 240` avec un modèle plus large (`train.py --dim 512 --tokens 1e5`, sans viser une bonne loss) : l'accélération grandit-elle ?

### P17.10 — FlashAttention : des tuiles et des accès mémoire

a) $32 \times 32\,768^2 \times 2$ octets = **64 Gio** pour une couche et une séquence : presque toute la mémoire d'une H100 (80 Go). FlashAttention n'écrit que la sortie (de la taille des requêtes : $32 \times 32\,768 \times 128 \times 2$ octets = 256 Mio) et, pour la passe arrière, un nombre par requête (le logarithme de la somme des exponentielles, 4 Mio en float32).

b) Le plus grand score vu ($m$), la somme des $e^{s - m}$ ($l$), la somme pondérée des valeurs ($\mathbf a$). Quand un bloc apporte un score plus grand $m'$, les sommes déjà faites l'ont été avec $e^{s-m}$ ; on les multiplie par $e^{m - m'}$ pour qu'elles soient exprimées avec le nouveau maximum. C'est une réécriture algébrique de la même somme (MB3 §8, l'invariant) : à la fin, $\mathbf a / l$ est exactement la softmax pondérée, aux arrondis près.

c) **Faux.** Les FLOPs de la passe avant sont les mêmes ($O(T^2 d)$) ; la passe arrière en fait même un peu plus (elle recalcule les scores). FlashAttention réduit la **mémoire** (linéaire en $T$) et les **accès** à la mémoire principale, qui étaient le vrai goulot.

d) T4 (sm75), float16, causal : le noyau **économe en mémoire** (`EFFICIENT_ATTENTION`), FlashAttention 2 exigeant sm80 ou plus. En bfloat16 sur T4 : ce noyau refuse le bfloat16 sous sm80, SDPA retombe sur **`MATH`** (la formule, qui stocke les scores), en bfloat16 émulé : lent et gourmand. Sur une L4 (sm89) : **`FLASH_ATTENTION`**, en float16 comme en bfloat16 (PyTorch 2.11 ne préfère cuDNN que sur les GPU Hopper et Blackwell).

e) Ta GQA : 41, 140, 276, 1 065 Mio de 512 à 4 096 tokens, environ ×4 quand T double, avec du bruit aux petites tailles (un surcoût fixe du processus) : la matrice $(H, T, T)$, présente deux fois (scores et softmax), en $O(H T^2)$. SDPA : 4, 5, 7, 12 Mio : à peu près la taille des entrées et de la sortie $(H, T, d_h)$, en $O(H T d_h)$, linéaire en T, plus un petit coût fixe.

### P17.11 — Mélange d'experts : paramètres totaux et actifs, équilibrage

a) Par couche : attention $2 \times 2\,048 \times 4\,096 + 2 \times 2\,048 \times 512 = 18\,874\,368$ ; un expert $3 \times 2\,048 \times 768 = 4\,718\,592$ ; routeur $2\,048 \times 128 = 262\,144$.
- totaux : $48 \times (18\,874\,368 + 128 \times 4\,718\,592 + 262\,144) + 2 \times 151\,936 \times 2\,048 \approx 29{,}91 + 0{,}62 =$ **30,5 milliards** ;
- actifs : $48 \times (18\,874\,368 + 8 \times 4\,718\,592 + 262\,144) + 0{,}62 \approx 2{,}73 + 0{,}62 =$ **3,35 milliards** (le « A3B »).

Le calcul exact avec les normalisations (dont la QK-Norm, 256 poids par couche) donne 30 532 122 624 et 3 353 032 704.

b) $30{,}5 \times 10^9 \times 2$ octets $\approx$ **61 Go** de poids, plus le cache. Pour le calcul par token, il ressemble à un modèle dense de 3 milliards de paramètres.

c) Tous les tokens à l'expert 0 : $f = (1, 0, 0, 0)$, $P = (0{,}7 ; 0{,}1 ; 0{,}1 ; 0{,}1)$, $L_{\text{aux}} = 4 \times 0{,}7 =$ **2,8**. Uniforme : $f_e = P_e = 0{,}25$, $L_{\text{aux}} = 4 \times 4 \times 0{,}0625 =$ **1** (= k). Ce n'est pas un minimum absolu : la loss peut descendre sous k quand les experts les plus choisis sont ceux que le routeur favorise le moins en moyenne ; elle monte quand choix et probabilités se concentrent sur les mêmes experts, ce qui est le cas de l'effondrement.

d) Les $f_e$ comptent des choix discrets (un top-k) : changer un peu les logits ne change pas les comptes, leur dérivée est nulle presque partout. La loss agit par $P_e$, dérivable : elle baisse la probabilité des experts dont $f_e$ est grand. DeepSeek-V3 équilibre surtout autrement : il ajoute à chaque expert un biais qui sert **seulement au choix** du top-k (pas aux poids du mélange), et l'ajuste après chaque pas d'entraînement selon la charge observée ; il ne garde qu'une loss auxiliaire minuscule, calculée par séquence.

e) Avec beaucoup de tokens en même temps, chaque expert reçoit un vrai batch : ses poids, lus une fois, servent à de nombreux tokens. Avec un seul utilisateur, chaque token fait lire 8 experts différents pour une seule multiplication chacun : le décodage reste limité par la mémoire, et les 128 experts doivent quand même résider en mémoire.

### P17.12 — Un routeur MoE top-k et sa loss d'équilibrage

```python
def route_top_k(router_logits, k):
    ...  # the checks
    probs = torch.softmax(router_logits.float(), dim=-1)
    top_probs, indices = torch.topk(probs, k, dim=-1)
    return top_probs / top_probs.sum(dim=-1, keepdim=True), indices


def load_balancing_loss(router_logits, indices, n_experts):
    ...  # the checks
    probs = torch.softmax(router_logits.float(), dim=-1)
    p = probs.mean(dim=0)  # mean router probability of every expert
    f = torch.bincount(indices.reshape(-1), minlength=n_experts).float() / router_logits.shape[0]
    return n_experts * (f * p).sum()


def moe_forward(x, router, experts, k):
    router_logits = router(x)
    weights, indices = route_top_k(router_logits, k)
    weights = weights.to(x.dtype)
    y = torch.zeros_like(x)
    for e, expert in enumerate(experts):
        token_idx, slot = torch.nonzero(indices == e, as_tuple=True)
        if token_idx.numel() == 0:
            continue
        out = expert(x[token_idx])  # one call, on its tokens only
        y.index_add_(0, token_idx, out * weights[token_idx, slot, None])
    return y, router_logits
```

`index_add_` additionne au bon token la contribution de chaque expert (un token reçoit ainsi ses $k$ contributions, d'experts différents). **Erreurs fréquentes** : le softmax **après** le top-k sur les logits (même poids normalisés, mais des $P_e$ de la loss faux si on les en tire) ; `bincount` sans `minlength` (un expert jamais choisi en fin de liste disparaît, et les formes ne collent plus) ; boucler sur les tokens au lieu des experts (correct, mais N appels au lieu de E). **Variante** : ajoute un facteur de capacité : chaque expert ne traite au plus que $c \cdot N k / E$ tokens, les autres sont « abandonnés » (ils passent par le chemin résiduel seul), et mesure la part de tokens abandonnés sur l'exemple de la fiche.

### P17.13 — Entraîner le nano-LLM, et le prouver Llama

**Les valeurs de référence** (machine de génération, 2 vCPU) : loss de départ 8,357 ($\ln 4\,096 = 8{,}318$) ; après 3,3 millions de tokens, loss de validation **2,623**, perplexité **13,78**, en 978 s (3 373 tokens par seconde) ; `check_llama.py` : écart 9,5e-6 avec ta GQA, 0 avec SDPA ; des histoires grammaticales mais incohérentes (fiche §6). Sur ta VM `dev`, la loss doit être à quelques centièmes près ; la durée, plus courte.

**Ce qu'on attend dans ta feuille** : le tableau loss et perplexité par tranche (une ligne toutes les 100 étapes du log), la vitesse, deux histoires, l'écart de `check_llama.py`, et deux phrases : ce que le modèle sait faire (la grammaire, les noms, les guillemets des dialogues) et ce qu'il ne sait pas encore (garder un personnage, une intrigue).

**Erreurs fréquentes** : un écart de `check_llama.py` de l'ordre de 1 (une convention de RoPE, `w1` et `w3` inversés, ou l'ε de RMSNorm) ; une loss de départ de 10 ou plus (initialisation modifiée) ; lancer l'entraînement sans `nohup` et le perdre en fermant la session SSH. **Variante** : relance avec `--attention kata` (ta GQA) : même loss à l'arrondi près ? quel débit ?

### P17.14 — Lois d'échelle : 6ND, Chinchilla et le sur-entraînement

a) $6 \times 4\,230\,400 \times 3\,297\,280 \approx 8{,}37 \times 10^{13}$ FLOP (84 TFLOP, la valeur `flops` de la ligne `RESULT`). En 977,6 s : environ **86 GFLOP/s** sur les 2 vCPU de la machine de génération (une borne basse : la durée inclut les évaluations, et $6ND$ néglige l'attention et la couche de sortie, ici 2 × 256 × 4 096 FLOP par token en passe avant, une part notable pour un si petit modèle).

b) **20 milliards** de tokens ; $6 \times 10^9 \times 2 \times 10^{10} = 1{,}2 \times 10^{20}$ FLOP ; à $2 \times 10^{13}$ FLOP/s, $6 \times 10^6$ s, soit **69 jours** d'une T4, si elle tenait ce débit (en pratique, moins). C'est pourquoi on entraîne sur des centaines de GPU plus rapides.

c) $15 \times 10^{12} / 8 \times 10^9 \approx$ **1 900 tokens par paramètre**, près de 100 fois Chinchilla. Chinchilla minimise la loss pour un calcul d'**entraînement** donné ; Meta veut un modèle petit (donc bon marché à **servir**, des milliards de fois) et le meilleur possible à cette taille : il paie plus de calcul d'entraînement pour un modèle plus petit à qualité égale.

d) Leurs lois sont plus nettes sans les embeddings : la table des tokens est une recherche (une ligne lue par token), elle ne fait presque pas de calcul, et sa taille dépend du vocabulaire, pas de la « capacité » du modèle. Pour S1 : $4\,096 \times 64 = 262\,144$ paramètres d'embeddings contre 94 528 hors embeddings, **2,8 fois plus** : les compter déplacerait surtout les petits modèles, et tordrait la droite.

### P17.15 — Une mini loi d'échelle sur quatre tailles

**Les mesures** (étape G, machine de génération, 2 vCPU, 22 min) :

```text
fit on S1, S2, S3: L = 8.561 * N^(-0.0767); S4 has 4,230,400 parameters: predicted loss 2.655. Write it down, then wait for S4.

size  N (no emb.)     tokens  val loss     ppl  seconds
  S1       94,528  1,998,848    3.5602   35.17      115
  S2      529,280  1,998,848    3.0994   22.19      226
  S3    1,574,592  1,998,848    2.8720   17.67      397
  S4    4,230,400  1,998,848    2.8608   17.48      596
S4: predicted 2.655, measured 2.861 (gap +0.206); fit on the four sizes: α = 0.0606
```

🔮 La loss mesurée de S4 est **au-dessus** de la prédiction, de 0,21 (bien plus que 0,05).

**Pourquoi.** Les trois petites tailles s'alignent presque sur une droite en log-log, d'exposant α = 0,077 (le même ordre que les 0,076 de Kaplan et coll., en partie par chance : leur exposant valait pour des modèles entraînés jusqu'à convergence). La droite prédisait **2,655** pour S4 ; la mesure donne **2,861**, 0,21 au-dessus, à peine mieux que S3 (2,872). La figure de droite dit pourquoi : avec 2 millions de tokens, moins d'un demi-token par paramètre, la courbe de S4 descend encore à pic quand l'entraînement s'arrête. À tokens fixes, le grand modèle est sous-entraîné : le terme $B/D^{\beta}$ de Chinchilla, le même pour toutes les tailles, finit par dominer. Le même S4 entraîné sur 3,3 millions de tokens (§6) atteint 2,623, sous la droite. Deux autres lectures. À calcul égal (une même abscisse), la plus petite taille, qui a vu plus de tokens, l'emporte : vers $10^{13}$ FLOPs, S3 est à 3,21 quand S4 est encore à 3,88. Et à tokens égaux, S4 n'apprend pas plus vite que S3 (3,25 contre 3,21 à un million de tokens), alors que les grands modèles sont d'ordinaire plus économes en données : le réglage unique (learning rate 2e-3, warmup de 24 pas) est un suspect, que seule une petite grille par taille trancherait (P16 §3).

**Ce qu'on attend** : le tableau, α, l'écart, et au moins deux raisons : un nombre de tokens fixe qui sous-entraîne le grand modèle (la figure de droite le montre) ; une loi de puissance pure qui ignore les termes $E$ et $B/D^{\beta}$ ; un réglage unique pour toutes les tailles ; une graine par taille (P16 §2 : sur TriVision, la variation entre graines valait environ 0,6 point de précision ; ici, refaire S3 avec une autre graine dirait si 0,01 d'écart entre S3 et S4 compte) ; une extrapolation tirée de trois points sur une décade et demie.

**Erreurs fréquentes** : conclure que « les grands modèles ne servent à rien » (à tokens fixes et réglage unique, l'expérience ne le permet pas) ; ajuster la droite sur les quatre points et annoncer α = 0,061 comme l'exposant du problème. **Variante** : relance `scaling.py --tokens 6e6 --out runs/scaling6` (trois fois plus de tokens, environ une heure sur 2 vCPU) et vois si S4 rejoint la droite.

### P17.16 — « Qu'est-ce qui a changé entre le Transformer de 2017 et un LLM de 2026 ? »

**Réponse modèle (60 s)** : « Le squelette est le même : des blocs d'attention et de MLP avec des connexions résiduelles. Mais presque chaque pièce a changé. La normalisation est passée au début de chaque branche, pour la stabilité des modèles profonds, et c'est une RMSNorm, sans recentrage, moins chère. Le MLP est un SwiGLU, à porte, plus efficace à paramètres égaux. Les positions sont données par RoPE, qui rend les scores relatifs et se laisse étirer pour les longs contextes. Les têtes de clés sont groupées, la GQA, ce qui divise le KV cache par 4 à 8 et rend le service moins cher. Plus de biais. L'attention tourne avec FlashAttention, exacte mais sans matrice T × T en mémoire. Et beaucoup de grands modèles sont des mélanges d'experts : 30 milliards de paramètres, 3 actifs par token. J'ai réimplémenté ces pièces et prouvé mon petit modèle identique à un Llama de transformers. »

**Relances probables** :
- *Pourquoi pré-norm ?* Le chemin résiduel ne traverse aucune normalisation : les gradients restent bien conditionnés à l'initialisation, et le warmup peut être court (B3, §203.6).
- *Et après 2026 ?* Des couches hybrides (attention linéaire et attention complète), des fenêtres glissantes alternées avec des couches globales, la QK-Norm.

**Erreurs qui coûtent cher** : énumérer sans dire ce que chaque changement résout ; confondre MQA et MoE ; dire que FlashAttention approxime l'attention.

### P17.17 — « Combien de mémoire pour servir ce modèle à 100 utilisateurs ? »

**Réponse modèle (60 s)** : « Deux postes : les poids et le KV cache. Les poids : 8 milliards en bfloat16, 16 Go. Le cache : 2 pour les clés et les valeurs, fois 32 couches, fois 8 têtes de clés, fois 128, fois 2 octets : 128 Kio par token. Pour 8 000 tokens, 1 Gio par utilisateur ; pour 100 utilisateurs à pleine longueur, 100 Gio. Le cache pèse donc six fois les poids : il faut deux GPU de 80 Go, ou moins d'utilisateurs à pleine longueur en même temps. En pratique, les conversations ne sont pas toutes pleines, et vLLM range le cache par pages pour ne réserver que ce qui sert ; on peut aussi le quantifier en 8 bits pour le diviser par deux. Sans la GQA, avec 32 têtes de clés, ce serait 400 Gio. »

**Relances probables** :
- *Et les activations ?* Petites au décodage (un token à la fois), plus grandes au prefill d'un long prompt ; on garde une marge.
- *Comment réduire encore ?* Cache en 8 bits, fenêtre glissante sur certaines couches, partage des débuts de prompt communs.

**Erreurs qui coûtent cher** : oublier le cache ; oublier le facteur 2 (clés et valeurs) ; compter les têtes de requêtes au lieu des têtes de clés.

### P17.18 — « Pourquoi les grands modèles ouverts sont-ils des mélanges d'experts ? »

**Réponse modèle (60 s)** : « Parce qu'ils découplent les paramètres du calcul. Un MoE remplace le MLP par beaucoup d'experts et un routeur qui en choisit quelques-uns par token : Qwen3-30B-A3B a 30 milliards de paramètres mais n'en calcule que 3 par token. À calcul égal, il apprend plus, puisque la qualité suit surtout le nombre de paramètres. Ce que ça coûte : toute la mémoire des 30 milliards, des experts à répartir sur plusieurs GPU, un décodage limité par la mémoire pour un seul utilisateur, et un entraînement à surveiller : sans loss d'équilibrage, le routeur s'effondre sur quelques experts. Je l'ai écrit : un routeur top-k comme Mixtral, la loss du Switch Transformer, et une couche qui n'appelle chaque expert que sur ses tokens. »

**Relances probables** :
- *Comment DeepSeek équilibre-t-il ?* Un biais par expert, ajusté selon la charge, qui ne sert qu'au choix, sans loss auxiliaire.
- *Pourquoi des experts petits et nombreux ?* Plus de combinaisons possibles à calcul égal (8 sur 128 plutôt que 2 sur 8), une spécialisation plus fine.

**Erreurs qui coûtent cher** : « un MoE consomme moins de mémoire » ; ignorer l'équilibrage ; ne pas savoir compter les paramètres actifs.
