# P17 · Le Transformer moderne — fiche de cours

| | |
|---|---|
| **Durée** | 13 h 15 : lecture 3 h, questions 2 h 30, katas 4 h 30, lab 3 h (dont les deux 🔮 et l'étape Kaggle ; plus environ 40 min de calcul sur 2 vCPU, qui tourne seul), entretiens 15 min |
| **Métiers** | AI Research Engineer, ML Engineer |
| **Quand** | après le chapitre **B3** de workbookIA (attention et Transformers, le mini-GPT) et après P16 |
| **Prérequis** | workbookIA B3 (tout le chapitre, en particulier §203.4 : MQA et GQA ; §203.5 : RoPE ; §203.6 : le bloc pré-LN ; §203.8 : le mini-GPT et la perplexité ; §203.9 : le KV cache ; §203.10 : FlashAttention et 6ND), B2 (§202.4 : le BPE au niveau octet ; §202.7 : les poids liés), ch. 17 (§17.6 : SiLU), ch. 19 (§19.7 et §19.8 : AdamW, warmup et cosinus) ; workbookMaths **MB3** (§2 et §3 : rotations du plan et matrices diagonales par blocs ; §8 : la softmax en ligne) ; P07 (tenseurs, autograd), P09 (précision mixte, roofline), P16 (graines, protocole) |
| **Matériel** | 🖥️ la VM `dev` (CPU) ; 🚀 un notebook Kaggle (GPU T4) pour l'entraînement long ; 🚀⁺ facultatif : une L4 (Colab Pro) pour FlashAttention 2 |

## Ce que tu sauras faire

1. **Lire** le `config.json` (le fichier qui décrit l'architecture d'un modèle publié) d'un LLM de 2026 et **expliquer** chacune de ses différences avec GPT-2 (§1).
2. **Implémenter** RMSNorm, SwiGLU, RoPE et l'attention groupée (GQA), et les **prouver** identiques aux références de PyTorch et de transformers (la bibliothèque de modèles de Hugging Face) (§1 à §3).
3. **Calculer** la mémoire d'un KV cache, **écrire** une génération avec cache identique au recalcul complet, et **mesurer** ce qu'elle rapporte (§3).
4. **Expliquer** le principe de FlashAttention (des tuiles, la softmax en ligne, moins d'accès à la mémoire) et **dire** quel backend de `scaled_dot_product_attention` tourne selon le GPU et le type (§4).
5. **Écrire** un routeur de mélange d'experts top-k avec sa loss d'équilibrage, et **compter** les paramètres totaux et actifs d'un MoE (§5).
6. **Entraîner** un petit LLM sur ton homelab, **lire** sa perplexité, et le prouver identique à un Llama de transformers (§6).
7. **Mesurer** une mini loi d'échelle sur quatre tailles, et **dire** ce qu'une extrapolation peut et ne peut pas prédire (§7).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Le bloc d'un LLM de 2026 est le bloc pré-LN de GPT-2 avec quelques retouches : RMSNorm, MLP SwiGLU, RoPE, attention groupée, pas de biais ; beaucoup de modèles sont des mélanges d'experts (§1).
2. RMSNorm divise chaque token par la racine de la moyenne de ses carrés : la layer norm sans le centrage, aussi bonne et moins chère (§1).
3. SwiGLU multiplie deux projections du token, l'une passée dans SiLU ; sa largeur est réduite aux deux tiers pour garder le nombre de paramètres (§1).
4. RoPE tourne chaque paire de coordonnées des requêtes et des clés d'un angle proportionnel à la position : le score ne dépend plus que de l'écart. La base et l'étirement des fréquences règlent la longueur de contexte (§2).
5. Le KV cache garde les clés et les valeurs déjà calculées ; sa taille, 2 × couches × têtes de clés × taille de tête × tokens × octets, limite le service. La GQA la divise par le nombre de requêtes par groupe (§3).
6. FlashAttention calcule l'attention exacte par tuiles, sans jamais écrire la matrice T × T : la mémoire devient linéaire en T, et les accès à la mémoire lente baissent. Sur GPU, le noyau FlashAttention 2 de PyTorch exige une architecture sm80 ou plus récente : pas la T4 (§4).
7. Un mélange d'experts envoie chaque token vers k experts sur E : beaucoup de paramètres, peu de calcul par token, et une loss d'équilibrage pour que le routeur n'oublie pas d'experts (§5).
8. Un LLM de 5 millions de paramètres apprend en un quart d'heure sur 2 vCPU à écrire des phrases d'histoires simples ; sa loss de départ vaut ln V, sa perplexité est e^loss (§6).
9. La loss baisse comme une loi de puissance de la taille et des tokens ; le calcul vaut environ 6 × paramètres × tokens ; Chinchilla : environ 20 tokens par paramètre pour un budget de calcul donné (§7).
10. Chaque composant se prouve : contre la référence (PyTorch, transformers), par ses propriétés (position relative, cache identique au recalcul), puis par la mesure (§1 à §7).

Le chemin de ce module :

```mermaid
flowchart LR
  B["bloc pré-norm<br>RMSNorm + SwiGLU<br>(§1)"] --> R["positions<br>RoPE<br>(§2)"]
  R --> G["attention groupée<br>et KV cache<br>(§3)"]
  G --> F["attention efficace<br>SDPA, FlashAttention<br>(§4)"]
  F --> M["mélange<br>d'experts<br>(§5)"]
  M --> T["nano-LLM<br>entraîné<br>(§6)"]
  T --> S["lois<br>d'échelle<br>(§7)"]
```

---

## §1 · Du mini-GPT au bloc de 2026 : pré-normalisation, RMSNorm, SwiGLU

*Exercices : P17.1, P17.2, P17.3.*

**Pourquoi.** Ton mini-GPT de B3 est un GPT-2 en miniature. Les LLM ouverts de 2026 gardent son squelette (des blocs pré-normalisés, chacun une attention puis un MLP, avec leurs connexions résiduelles), mais en ont changé presque toutes les pièces. Un ingénieur doit savoir lesquelles, pourquoi, et les réimplémenter sans se tromper d'un détail : un ε, un ordre de coordonnées ou une largeur faux donnent un modèle qui tourne, et qui est faux.

> 🔗 **Pont** — workbookIA B3 : le bloc pré-LN et le compte de ses paramètres (§203.6) ; l'encadré 🕰️ « l'architecture des LLM », qui annonce les cinq retouches de cette section et des deux suivantes ; ch. 17, §17.6 : SiLU, $z \cdot \sigma(z)$ ; ch. 20, §20.4.8 : la layer norm.

Les différences se lisent dans le `config.json` de chaque modèle : le fichier JSON (un format texte de clés et de valeurs) qui accompagne ses poids sur le **Hub** de Hugging Face (le site qui héberge les modèles ouverts, P08) et décrit son architecture. Trois modèles (lus le 9 décembre 2026 ; leurs extraits sont dans P17.1) :

| | GPT-2 small (2019) | SmolLM2-135M (2024) | Qwen3-30B-A3B (2025 ; « A3B » : 3 milliards de paramètres actifs, §5) |
|---|---|---|---|
| Normalisation | layer norm, pré-LN | RMSNorm, ε = 1e-5 | RMSNorm, ε = 1e-6, et QK-Norm (une RMSNorm sur les requêtes et les clés) |
| MLP | GELU (tanh), largeur 3 072 = 4d | SwiGLU (`silu`), 1 536 | 128 experts SwiGLU de 768, 8 par token |
| Positions | apprises, 1 024 | RoPE, base 100 000, 8 192 | RoPE, base 1 000 000, 40 960 |
| Têtes de requêtes / de clés | 12 / 12 | 9 / 3 | 32 / 4 |
| Biais | oui | non | non |
| Poids liés (entrée = sortie) | oui | oui | non |
| Vocabulaire | 50 257 | 49 152 | 151 936 |

Les modèles de 2026 ajoutent d'autres retouches, que cette fiche cite sans les pratiquer : la QK-Norm, l'alternance de couches à **fenêtre glissante** (chaque token ne voit que ses $w$ prédécesseurs) et de couches globales, et des couches **hybrides** où une attention « linéaire » (une récurrence à état fixe) remplace trois couches d'attention sur quatre.

> 💡 **Intuition** — Une voiture de 2026 et une voiture de 1990 ont la même architecture (un moteur, quatre roues, un volant) et presque aucune pièce en commun. L'analogie s'arrête là : chaque pièce d'un LLM se remplace par une autre de même forme (entrée et sortie de dimension $d$), et l'on peut mesurer ce qu'elle change, une à la fois.

> 📖 **Définitions**
> - **Pré-normalisation** (*pre-norm*) : la normalisation au **début** de chaque branche, $\mathbf h = \mathbf x + \operatorname{Attn}(\operatorname{Norm}(\mathbf x))$, puis $\mathbf y = \mathbf h + \operatorname{MLP}(\operatorname{Norm}(\mathbf h))$ ; le chemin résiduel n'en traverse aucune (B3, §203.6).
> - **RMSNorm** (B. Zhang et R. Sennrich, 2019) : pour un token $\mathbf x$ de $d$ valeurs, $\operatorname{RMSNorm}(\mathbf x) = \dfrac{\mathbf x}{\sqrt{\frac{1}{d}\sum_j x_j^2 + \epsilon}} \odot \boldsymbol\gamma$, où $\boldsymbol\gamma$ (`weight`) est une échelle apprise initialisée à 1, $\odot$ le produit terme à terme, et $\epsilon$ une petite constante qui évite de diviser par 0. C'est la layer norm **sans** le centrage (on ne retire pas la moyenne) et **sans** le décalage $\boldsymbol\beta$.
> - **GLU, SwiGLU** (N. Shazeer, 2020) : une unité à porte (*gated linear unit*) multiplie terme à terme deux projections du token, dont l'une passe dans une activation qui sert de **porte** ; avec SiLU, c'est SwiGLU : $\operatorname{SwiGLU}(\mathbf x) = \mathbf W_2\big(\operatorname{SiLU}(\mathbf W_1\mathbf x) \odot \mathbf W_3\mathbf x\big)$, trois matrices sans biais ($\mathbf W_1$ et $\mathbf W_3$ de $d$ vers la largeur cachée $h$, $\mathbf W_2$ de $h$ vers $d$).
> - **Largeur des deux tiers** : un MLP GELU de largeur $4d$ a $8d^2$ poids ; SwiGLU en a $3dh$ ; avec $h = \frac{2}{3} \cdot 4d$, le compte est le même. Le code de Llama arrondit $h$ au multiple supérieur de 256 (ou d'un autre nombre, `multiple_of`).

**Un exemple qui tourne.** Les deux normalisations sur le même token, puis les paramètres des deux MLP pour $d = 256$ (tes katas P17.2 et P17.3 ; à lancer dans `python`, depuis le dossier `katas/` de ton espace, une fois les katas réussis) :

```python
import torch
from torch import nn

from layers import RMSNorm, SwiGLU, swiglu_hidden_dim  # your katas P17.2 and P17.3

torch.set_grad_enabled(False)  # no training here: no gradient to track
x = torch.tensor([[1.0, 2.0, 3.0, 6.0]])
print(nn.LayerNorm(4, elementwise_affine=False)(x))  # centered, divided by the std; no learned γ, β
print(RMSNorm(4)(x))  # divided by the root mean square, not centered
print(nn.RMSNorm(4, eps=1e-6)(x))  # PyTorch's own, since version 2.4

d = 256
gelu_mlp = nn.Sequential(
    nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False)
)
swiglu = SwiGLU(d, swiglu_hidden_dim(d, multiple_of=32))
for name, m in [("GELU MLP, width 4d", gelu_mlp), ("SwiGLU, width 704", swiglu)]:
    print(name, sum(p.numel() for p in m.parameters()))
```

**Résultat** (machine de génération) :

```text
tensor([[-1.0690, -0.5345,  0.0000,  1.6036]])
tensor([[0.2828, 0.5657, 0.8485, 1.6971]])
tensor([[0.2828, 0.5657, 0.8485, 1.6971]])
GELU MLP, width 4d 524288
SwiGLU, width 704 540672
```

La moyenne des carrés de (1, 2, 3, 6) vaut 12,5 ; RMSNorm divise donc par $\sqrt{12{,}5} \approx 3{,}54$ et garde le signe et les proportions de chaque valeur, là où la layer norm recentre (la moyenne, 3, devient 0). SwiGLU de largeur 704 ($\frac{2}{3} \times 1\,024 \approx 683$, arrondi au multiple de 32 supérieur) a 3 % de poids de plus que le MLP GELU de largeur $4d$.

**Pourquoi ces deux choix ?** RMSNorm : ses auteurs font l'hypothèse que le recentrage est inutile, et mesurent une qualité comparable à la layer norm pour 7 à 64 % de temps de calcul en moins selon les modèles ; T5 (2019) l'utilisait déjà, LLaMA (Meta, 2023) l'a généralisée. SwiGLU : à paramètres égaux, ces MLP à porte donnent une perplexité un peu meilleure dans les expériences de Shazeer, qui admet ne pas savoir pourquoi, et attribue leur succès, écrit-il, « *to divine benevolence* ». C'est un résultat empirique, reproduit depuis par PaLM (le grand modèle de Google, 2022), LLaMA et la plupart des modèles ouverts.

> ✅ **Comment vérifier** — RMSNorm contre `torch.nn.RMSNorm` et `LlamaRMSNorm` de transformers, sur des entrées float32 et bfloat16, gradients compris ; SwiGLU contre la formule et `LlamaMLP` (en copiant `w1` dans `gate_proj`, `w3` dans `up_proj`, `w2` dans `down_proj`) ; `swiglu_hidden_dim(4096)` doit donner 11 008 (Llama 2 7B) et `swiglu_hidden_dim(4096, multiple_of=1024, ffn_dim_multiplier=1.3)` 14 336 (Llama 3 8B).

> ⚠️ **Pièges**
> - **L'ε par défaut** : `torch.nn.RMSNorm(d)` sans `eps` prend l'écart entre 1 et le flottant suivant (`torch.finfo(x.dtype).eps`, environ 1,2e-7 en float32), pas le 1e-5 ou le 1e-6 du `config.json` : des sorties qui diffèrent au quatrième chiffre, sans erreur. Passe toujours l'ε du modèle.
> - **La normalisation en bfloat16** : la moyenne de carrés calculée avec 7 bits de mantisse (les chiffres significatifs d'un flottant) perd les petites valeurs ; Llama calcule en float32 puis revient au type d'entrée (ton kata P17.2 fait de même).
> - **Oublier les deux tiers** : SwiGLU de largeur $4d$ a 50 % de poids de plus que le MLP GELU, et la comparaison des deux n'est plus à budget égal (P16 §3).
> - **Inverser $\mathbf W_1$ et $\mathbf W_3$** en portant des poids : la porte (celle qui passe dans SiLU) est `w1` chez Meta, `gate_proj` chez transformers ; l'inversion ne lève aucune erreur et donne un modèle faux.
> - **Des biais oubliés** : `nn.Linear` a un biais par défaut ; les modèles de 2026 n'en ont pas (`bias=False`).

> 🏭 **En entreprise** — On ne réécrit pas ces couches pour la production : des bibliothèques les fournissent (transformers ; vLLM, un serveur de LLM sur GPU ; llama.cpp, un moteur d'inférence en C++ pour CPU et petits GPU, P20), souvent fusionnées en un seul **noyau** GPU (*kernel* : une fonction compilée qui tourne sur le GPU, P19) (RMSNorm et l'addition résiduelle ensemble, SwiGLU en une passe). On les réécrit pour la recherche (une variante, une ablation, PJ4) et pour lire du code ; un recruteur R&D attend que tu saches écrire RMSNorm en trois lignes et dire pourquoi la largeur fait $\frac{8}{3}d$.

---

## §2 · RoPE, et les contextes longs

*Exercices : P17.4, P17.5.*

**Pourquoi.** L'attention ne voit pas l'ordre des tokens ; il faut lui donner les positions. Les positions apprises de GPT-2 s'arrêtent à 1 024 et ne disent rien de l'écart entre deux tokens. RoPE encode la position **dans** les requêtes et les clés, de façon que leur produit scalaire ne dépende que de l'écart : c'est ce qui permet ensuite d'étirer le contexte jusqu'à 128 000 tokens et plus.

> 🔗 **Pont** — workbookIA B3, §203.5 : RoPE, ses deux conventions (paires voisines ou moitiés, « rotate half ») et ta `apply_rope` en NumPy, la démonstration de la position relative (∂ B3.7), YaRN et `rope_scaling` ; workbookMaths MB3, §2 (composer deux rotations du plan : $R_\beta R_\alpha = R_{\alpha+\beta}$, et $R_\theta^\top = R_{-\theta}$) et §3 (les matrices diagonales par blocs, et la renumérotation des coordonnées qui passe d'une convention à l'autre).

> 💡 **Intuition** — Chaque paire de coordonnées est une aiguille d'horloge ; à la position $p$, l'aiguille de la paire $i$ a tourné de $p\,\theta_i$. Deux tokens se comparent par l'angle **entre** leurs aiguilles, qui ne dépend que de leur écart : décaler toute la phrase de 1 000 positions tourne toutes les aiguilles d'autant, et ne change aucun score. L'analogie s'arrête là : les $d/2$ horloges tournent à des vitesses très différentes, de la trotteuse (quelques positions par tour) au calendrier (des dizaines de milliers).

> 📖 **Définitions**
> - **RoPE** (*rotary position embedding*, J. Su et coll., 2021) : la paire $i$ du vecteur en position $p$ est tournée de l'angle $p\,\theta_i$, avec $\theta_i = \text{base}^{-2i/d_h}$ ($d_h$ la taille d'une tête, $i = 0, \dots, d_h/2 - 1$). Matriciellement, $R_p$ est diagonale par blocs (MB3 §3), et $\langle R_m \mathbf q, R_n \mathbf k\rangle = \langle \mathbf q, R_{n-m} \mathbf k\rangle$.
> - **Convention « rotate half »** (transformers, ton kata P17.5) : la paire $i$ est formée des coordonnées $i$ et $i + d_h/2$, et la rotation s'écrit `x * cos + rotate_half(x) * sin`, avec `rotate_half(x) = cat(-x2, x1)`. La convention de l'article et du code de Meta forme les paires voisines $(2i, 2i+1)$ ; les deux diffèrent par une permutation des coordonnées de sortie de $\mathbf W_Q$ et $\mathbf W_K$ (les lignes de `weight` d'un `nn.Linear`).
> - **Base** (`rope_theta`) : 10 000 dans l'article et Llama 2, 500 000 dans Llama 3, 1 000 000 dans Qwen3. Plus elle est grande, plus les paires lentes tournent lentement.
> - **Étirement des positions** (*RoPE scaling*) : pour servir un contexte plus long que celui de l'entraînement, on ralentit les fréquences au lieu de tout réentraîner : l'interpolation de positions (S. Chen et coll., 2023 : comprimer toutes les positions d'un même facteur), « NTK » (augmenter la base plutôt que comprimer), **YaRN** (B. Peng et coll., 2023 : comprimer surtout les paires lentes) ; `rope_scaling` dans le `config.json`.

**Un exemple qui tourne.** Les vitesses des horloges, puis la propriété de position relative avec ton kata (depuis `katas/`) :

```python
import math

import torch

from rope import apply_rope, rope_cos_sin  # your kata P17.5

for base in (10_000, 500_000):  # Llama 2, Llama 3
    inv_freq = 1.0 / base ** (torch.arange(0, 128, 2) / 128)  # head_dim 128: 64 pairs
    turns = 2 * math.pi / inv_freq  # positions for one full turn of each pair
    print(
        f"base {base:>7,}: fastest pair turns every {turns[0]:.1f} positions, "
        f"slowest every {turns[-1]:,.0f}"
    )

torch.manual_seed(0)
q, k = torch.randn(1, 64), torch.randn(1, 64)
cos, sin = rope_cos_sin(64, torch.arange(4096))
for m, n in [(3, 10), (1003, 1010), (4000, 4007), (10, 3)]:
    qm = apply_rope(q, cos[m : m + 1], sin[m : m + 1])
    kn = apply_rope(k, cos[n : n + 1], sin[n : n + 1])
    print(f"q at {m:4d}, k at {n:4d}: score {float((qm * kn).sum()):+.4f}")
```

**Résultat** (machine de génération) :

```text
base  10,000: fastest pair turns every 6.3 positions, slowest every 54,410
base 500,000: fastest pair turns every 6.3 positions, slowest every 2,559,196
q at    3, k at   10: score -0.7609
q at 1003, k at 1010: score -0.7610
q at 4000, k at 4007: score -0.7609
q at   10, k at    3: score -12.7767
```

Les trois premières paires de positions ont le même écart (7) : même score, aux arrondis du float32 près. Inverser l'ordre (écart −7) donne un autre score : RoPE distingue « avant » et « après ». Avec la base 10 000, la paire la plus lente fait un tour en 54 410 positions ; un modèle entraîné sur 8 192 tokens n'a vu que 15 % de ce tour, et voit au-delà des angles qu'il n'a jamais rencontrés. Monter la base à 500 000 ralentit les paires lentes, pour que les longs contextes restent dans le domaine vu à l'entraînement ; YaRN fait de même **après** l'entraînement, en ralentissant surtout les paires lentes et en laissant presque intactes les rapides, qui codent l'ordre local.

**Les contextes longs en 2026.** Le `config.json` de gpt-oss-20b (le mélange d'experts ouvert d'OpenAI, 2025, 21 milliards de paramètres ; lu le 9 décembre 2026) déclare `rope_theta` 150 000 et un étirement YaRN d'un facteur 32 depuis 4 096 positions (`"original_max_position_embeddings": 4096`), soit 131 072 ; SmolLM2-135M, entraîné sur 8 192, ne déclare aucun étirement. Plusieurs modèles de 2026 n'appliquent RoPE qu'à une partie des coordonnées (*partial RoPE*) ou à une partie des couches seulement, les autres n'ayant **aucun** encodage de position (*NoPE*) : l'ordre y passe par le masque causal.

> ✅ **Comment vérifier** — Trois propriétés, que les tests de P17.5 contrôlent : à la position 0, le vecteur ne change pas ; chaque paire garde sa longueur ; le score ne dépend que de l'écart. Et une référence : `apply_rotary_pos_emb` et `LlamaRotaryEmbedding` de transformers donnent les mêmes requêtes et clés tournées, à 1e-5 près.

> ⚠️ **Pièges**
> - **Mélanger les conventions** : un modèle entraîné avec des paires voisines, servi avec « rotate half », donne des scores faux sans aucune erreur ; la perplexité seule le trahit (P17.4).
> - **Les angles en basse précision** : en bfloat16, la position 100 000 devient 99 840 ; l'angle de la paire rapide est alors faux de 160 radians (sur la machine de génération, `torch.sin` donne 0,036 en float32 et 0,185 en bfloat16). Calcule les angles en float32, comme `rope_cos_sin`.
> - **Tourner les valeurs** : RoPE ne s'applique qu'aux requêtes et aux clés ; les valeurs ne participent pas au score.
> - **Les positions des nouveaux tokens avec un cache** : le premier token généré après un prompt de 16 tokens est en position 16, pas 0 ; une erreur ici dégrade la génération sans erreur visible (§3).

> 🏭 **En entreprise** — Allonger le contexte d'un modèle se fait par un court entraînement de prolongement (*long-context extension*), quelques milliards de tokens de documents longs, avec un étirement des positions déjà choisi ; puis des tests de récupération (« l'aiguille dans une botte de foin » : retrouver une phrase cachée à une profondeur donnée). Un `config.json` dont le `rope_scaling` est oublié au chargement donne un modèle qui marche jusqu'à la longueur d'origine, et se dégrade au-delà.

---

## §3 · L'attention groupée et le KV cache

*Exercices : P17.6, P17.7, P17.8, P17.9.*

**Pourquoi.** Générer un token relit **tous** les poids et **tout** le cache de clés et de valeurs : le décodage est limité par la mémoire, pas par le calcul (P09 §6, la roofline). Réduire le cache, c'est servir plus d'utilisateurs à la fois et plus vite. L'attention groupée le divise sans presque rien coûter en qualité.

> 🔗 **Pont** — workbookIA B3 : MQA et GQA, `repeat_interleave` contre `repeat` (§203.4) ; le KV cache, le prefill et le décodage, la formule de sa taille, l'exemple de Llama 3.1 8B (16 Gio à 131 072 tokens) et le masque aligné en bas à droite (§203.3, §203.9).

> 💡 **Intuition** — Un open space de 32 personnes (les têtes de requêtes) : au lieu d'un classeur (clés et valeurs) par personne, un classeur par îlot de 4. Chacun pose ses propres questions, mais consulte le classeur de son îlot : 8 classeurs au lieu de 32. L'analogie s'arrête là : les classeurs ne sont pas des copies réduites, ce sont d'autres matrices, apprises pour servir 4 personnes.

> 📖 **Définitions**
> - **MHA, GQA, MQA** : avec $H_q$ têtes de requêtes et $H_{kv}$ têtes de clés et de valeurs, l'attention multi-têtes a $H_{kv} = H_q$ ; l'attention **groupée** (*grouped-query attention*, J. Ainslie et coll., 2023) $1 < H_{kv} < H_q$, chaque tête de clés servant un groupe de $H_q/H_{kv}$ têtes de requêtes ; l'attention **multi-requêtes** (*multi-query attention*, N. Shazeer, 2019) $H_{kv} = 1$.
> - **Taille du KV cache** : $2 \times L \times H_{kv} \times d_h \times T \times \text{octets}$ par séquence ($L$ couches, $T$ tokens, $d_h$ la taille d'une tête).
> - **Prefill et décodage** : le prefill traite tout le prompt en un appel et remplit le cache ; le décodage fait ensuite un appel par nouveau token, avec ce seul token.
> - **Contrat du cache** (ton kata P17.8) : le modèle lit `cache.seq_len` pour donner aux nouveaux tokens leurs positions, puis, dans chaque couche, appelle `cache.update(couche, k, v)`, qui ajoute ses clés et valeurs et rend tout le cache de la couche.

**Un exemple qui tourne : la mémoire du cache.** La formule, appliquée à trois modèles (tailles lues dans leurs `config.json`, bfloat16 de 2 octets) :

```python
def kv_cache_bytes(layers, kv_heads, head_dim, tokens, bytes_per_value=2):
    """Keys and values (2) of every layer, kv head, position and coordinate."""
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per_value


models = {  # name: (layers, query heads, kv heads, head_dim, context), from their config.json
    "SmolLM2-135M": (30, 9, 3, 64, 8_192),
    "Llama 3.1 8B": (32, 32, 8, 128, 131_072),
    "Qwen3-30B-A3B": (48, 32, 4, 128, 40_960),
}
for name, (layers, heads, kv, hd, ctx) in models.items():
    per_token = kv_cache_bytes(layers, kv, hd, 1)
    full = kv_cache_bytes(layers, kv, hd, ctx) / 2**30
    mha = kv_cache_bytes(layers, heads, hd, ctx) / 2**30
    print(
        f"{name:14s} {per_token / 1024:6.1f} KiB/token, {ctx:>7,} tokens: {full:6.2f} GiB (MHA: {mha:7.2f} GiB)"
    )
```

**Résultat** :

```text
SmolLM2-135M     22.5 KiB/token,   8,192 tokens:   0.18 GiB (MHA:    0.53 GiB)
Llama 3.1 8B    128.0 KiB/token, 131,072 tokens:  16.00 GiB (MHA:   64.00 GiB)
Qwen3-30B-A3B    96.0 KiB/token,  40,960 tokens:   3.75 GiB (MHA:   30.00 GiB)
```

Qwen3-30B-A3B partage chaque tête de clés entre 8 têtes de requêtes : son cache est 8 fois plus petit qu'en MHA. Le prix : un peu de qualité. Ainslie et ses coauteurs mesurent une GQA à 8 groupes presque aussi bonne que la MHA et presque aussi rapide que la MQA, et convertissent un modèle MHA déjà entraîné en GQA en moyennant ses têtes de clés par groupe, puis en le réentraînant avec 5 % de son calcul initial.

**Un exemple qui tourne : le cache sur ton nano-LLM.** Au lab (étape F), `bench_cache.py` génère avec ton `generate` (P17.8), avec et sans cache, les mêmes tokens, et chronomètre. Fais d'abord ta prédiction (P17.9), puis la mesure ; ensuite seulement, ouvre la référence.

<details>
<summary>Les mesures de référence (machine de génération, 2 vCPU) : à ouvrir après P17.9</summary>

```text
model: 5,278,976 parameters, 6 layers, 8 query heads, 2 kv heads; prompt 16 tokens; 2 threads; median of 3
  new  no cache (s)  cache (s)  tok/s no cache  tok/s cache  speed-up  same tokens
   32         0.173      0.084           185.1        381.0      2.1x  True
   64         0.477      0.182           134.2        351.2      2.6x  True
  128         1.310      0.333            97.7        384.6      3.9x  True
  240         3.709      0.552            64.7        434.8      6.7x  True
cache for 256 tokens: 786,432 bytes = 2 x 6 layers x 2 kv heads x 32 x 256 tokens x 4 bytes; with 8 kv heads (MHA): 3,145,728 bytes
```

Les mêmes tokens dans les quatre cas. Avec le cache, le débit reste à peu près constant, 350 à 430 tokens par seconde : chaque appel traite un seul token, et son coût est surtout fixe (lancer six couches de petites opérations). Sans cache, le pas $t$ fait traverser au modèle $16 + t$ tokens : le débit baisse avec la longueur, et l'accélération grandit (2,1 fois à 32 nouveaux tokens, 6,7 fois à 240). Compter les tokens traités prédirait bien plus : à 240, 32 520 contre 255, un facteur 127 ; mais traiter 200 tokens en un seul appel coûte bien moins que 200 appels d'un token, parce que les multiplications de matrices sont plus efficaces sur des blocs. Le cache de 256 tokens pèse 768 Kio en float32 ; sans la GQA (8 têtes de clés), il pèserait 3 Mio.

</details>

> ✅ **Comment vérifier** — La génération avec cache doit donner **exactement** les tokens de la génération sans cache (en glouton, et en tirage avec le même générateur) ; un **espion** (un faux objet, ou un objet instrumenté, qui enregistre comment on l'appelle) vérifie que le modèle reçoit le prompt une fois, puis un token par appel, avec la bonne longueur de cache (tests de P17.8). Pour l'attention groupée : la sortie de `F.scaled_dot_product_attention` sur les têtes de clés répétées par `repeat_interleave` (tests de P17.7).

> ⚠️ **Pièges**
> - **`repeat` au lieu de `repeat_interleave`** : les têtes de requêtes 0 à 3 doivent partager la tête de clés 0 ; `repeat` les envoie vers 0, 1, 0, 1. Aucun message d'erreur ; le test de P17.7 le voit.
> - **`is_causal=True` avec moins de requêtes que de clés** : `F.scaled_dot_product_attention` aligne alors le masque en haut à gauche (la requête 0 ne voit que la clé 0), alors que le décodage veut l'aligner en bas à droite (la nouvelle requête voit tout le cache). Le kit passe un masque explicite (`nanollm.py`), ou aucun masque quand il n'y a qu'une requête.
> - **Les positions du nouveau token** : RoPE doit le tourner de sa position réelle, `cache.seq_len`, pas de 0.
> - **Un cache qui déborde** : au-delà de `max_seq_len`, le modèle n'a jamais vu ces positions ; le kit lève `ValueError: … positions exceed max_seq_len = 256`.

> 🏭 **En entreprise** — Le nombre de têtes de clés (`num_key_value_heads`) et la longueur de contexte fixent la mémoire par utilisateur : c'est la première ligne d'un dimensionnement de service (💼 P17.17). Les serveurs (vLLM, B4 et P20) rangent le cache par pages et le partagent entre requêtes qui ont le même début de prompt ; on le quantifie parfois en 8 bits. Certains modèles vont plus loin que la GQA : DeepSeek compresse clés et valeurs dans un petit vecteur latent par token (*multi-head latent attention*, MLA).

---

## §4 · L'attention efficace : `scaled_dot_product_attention` et le principe de FlashAttention

*Exercice : P17.10.*

**Pourquoi.** Écrite à la main, l'attention range une matrice de scores $T \times T$ par tête : 8 têtes et 4 096 tokens, c'est 512 Mio en float32 pour **une** couche et **une** séquence, écrits puis relus en mémoire. Sur GPU, ces allers-retours avec la mémoire principale coûtent plus que le calcul lui-même. FlashAttention donne exactement le même résultat sans jamais écrire cette matrice.

> 🔗 **Pont** — workbookIA B3, §203.10 : la mémoire en $T^2$, FlashAttention et la softmax en ligne en NumPy ; workbookMaths MB3, §8 (l'état $(m, l, a)$ de la softmax en ligne, son invariant, la fusion de deux états) et §9 (calculer par blocs) ; P09 §6 : la roofline, calcul ou bande passante.

> 💡 **Intuition** — Faire la moyenne pondérée d'une pile de 4 096 fiches sans pouvoir toutes les étaler sur ton bureau : tu les lis par paquets de 64, en gardant trois nombres de côté (le plus grand score vu, la somme des poids, la somme pondérée), et tu corriges ces trois nombres quand un paquet apporte un score plus grand. L'analogie s'arrête là : sur GPU, le « bureau » (la mémoire partagée d'un multiprocesseur, une centaine de Kio) est bien plus rapide que l'armoire (la mémoire HBM de plusieurs dizaines de Go), et c'est ce rapport de vitesse qui rend l'astuce payante.

> 📖 **Définitions**
> - **HBM et SRAM** : la mémoire principale d'un GPU (HBM, *high-bandwidth memory*, sur les A100 et H100 : 40 à 80 Go, 1,5 à 3,35 To/s ; sur la T4 et la L4, de la GDDR6, une mémoire graphique moins rapide : 16 et 24 Go, environ 300 Go/s) et sa mémoire rapide intégrée à chaque **multiprocesseur** (*streaming multiprocessor*, l'une des dizaines d'unités de calcul d'un GPU : 40 sur une T4) : la SRAM, une centaine de Kio par multiprocesseur, au moins dix fois plus rapide. Un calcul qui relit sans cesse la mémoire principale est limité par elle (*memory-bound*, P09 §6).
> - **FlashAttention** (T. Dao et coll., 2022) : l'attention exacte par **tuiles** (des blocs de requêtes, de clés et de valeurs qui tiennent en SRAM), avec la softmax en ligne ; la matrice $T \times T$ n'est jamais écrite en HBM, la mémoire devient linéaire en $T$ ; à la passe arrière, les scores sont **recalculés** par tuiles plutôt que relus. Les FLOPs restent en $T^2$.
> - **`F.scaled_dot_product_attention`** (SDPA) : la fonction de PyTorch qui choisit un **backend** (une implémentation parmi plusieurs) selon le matériel, les types et les options : `FLASH_ATTENTION` (FlashAttention 2 sur GPU sm80 et plus ; un noyau par blocs du même esprit sur CPU), `EFFICIENT_ATTENTION` (le noyau économe en mémoire de xFormers, la bibliothèque de Meta, GPU sm50 et plus), `CUDNN_ATTENTION` (celui de cuDNN, la bibliothèque de noyaux de deep learning de NVIDIA, sm80 et plus), `MATH` (la formule en opérations PyTorch, qui stocke les scores). Sur GPU, PyTorch 2.11 les essaie dans cet ordre : FlashAttention, économe en mémoire, `MATH`, puis cuDNN ; cuDNN passe en premier sur les GPU Hopper et Blackwell (sm90, sm100). `torch.nn.attention.sdpa_kernel(...)` en impose un.
> - **sm75, sm80…** : la notation de la capacité de calcul (*compute capability*, P09) d'un GPU NVIDIA, 7.5, 8.0… : sm75 pour la T4 (Turing, 2018), sm80 pour l'A100, sm86 pour l'A10, sm89 pour la L4 (Ada), sm90 pour la H100.

**Un exemple qui tourne : l'attention par tuiles, exacte.** La softmax en ligne de B3, appliquée à toutes les requêtes à la fois, par blocs de 64 clés :

```python
import torch
import torch.nn.functional as F


def tiled_attention(q, k, v, block=64):
    """Non-causal attention, key block by key block, never the full (T, T) matrix."""
    scale = q.shape[-1] ** -0.5
    m = torch.full(q.shape[:-1] + (1,), float("-inf"), dtype=q.dtype)  # running max of the scores
    l = torch.zeros(q.shape[:-1] + (1,), dtype=q.dtype)  # running sum of exp(score - m)
    acc = torch.zeros_like(q)  # running sum of exp(score - m) * v
    for start in range(0, k.shape[-2], block):
        s = q @ k[..., start : start + block, :].transpose(-2, -1) * scale  # (…, T, block)
        m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
        p = torch.exp(s - m_new)
        correction = torch.exp(m - m_new)  # rescale what was accumulated
        l = l * correction + p.sum(dim=-1, keepdim=True)
        acc = acc * correction + p @ v[..., start : start + block, :]
        m = m_new
    return acc / l


torch.manual_seed(0)
q, k, v = (torch.randn(1, 4, 1024, 64, dtype=torch.float64) for _ in range(3))
ref = F.scaled_dot_product_attention(q, k, v)
print((tiled_attention(q, k, v) - ref).abs().max().item())
print(
    f"largest block of scores: {4 * 1024 * 64 * 8 / 2**20:.0f} MiB; the full matrix: {4 * 1024 * 1024 * 8 / 2**20:.0f} MiB"
)
```

**Résultat** :

```text
3.3306690738754696e-16
largest block of scores: 2 MiB; the full matrix: 32 MiB
```

Même résultat à l'arrondi du float64 près, avec des blocs de scores 16 fois plus petits que la matrice entière ; FlashAttention découpe aussi les requêtes, et fait tout cela dans un seul noyau GPU, en SRAM.

**La mesure sur CPU.** Au lab (étape E), `attention_cost.py` compare ta GQA écrite à la main (P17.7) et SDPA, pour une attention causale de 8 têtes de requêtes et 2 de clés, de taille 64, en float32 (machine de génération, 2 vCPU) :

```text
causal attention, 8 query heads, 2 kv heads, head size 64, float32
     T  one (8,T,T) matrix  kata: time  kata: memory  SDPA: time  SDPA: memory
   512               8 MiB     0.006 s        41 MiB     0.005 s         4 MiB
  1024              32 MiB     0.031 s       140 MiB     0.010 s         5 MiB
  2048             128 MiB     0.254 s       276 MiB     0.037 s         7 MiB
  4096             512 MiB     1.073 s      1065 MiB     0.129 s        12 MiB
```

La mémoire de ta version grandit comme $T^2$ : de 2 048 à 4 096 tokens, de 276 à 1 065 Mio, environ deux fois la taille d'une matrice de scores (les scores et leur softmax existent en même temps ; aux petites tailles, un surcoût fixe du processus pèse sur la mesure : compare plutôt 2 048 et 4 096). SDPA reste sous 12 Mio, de l'ordre de la taille des entrées : il calcule par blocs. Et il est 8 fois plus rapide à 4 096 tokens, pour les mêmes FLOPs : il n'écrit ni ne relit en mémoire des matrices de 512 Mio.

**Sur GPU, et la T4.** Le noyau FlashAttention 2 de PyTorch exige une architecture sm80 ou plus récente ; sur une T4 (sm75), le forcer échoue avec l'avertissement `Flash attention only supports gpu architectures in the range [sm80, sm121]. Attempting to run on a sm 7.5 gpu.` (texte du code source de PyTorch 2.11), suivi de `RuntimeError: No available kernel. Aborting execution.` Sans contrainte, SDPA y choisit le noyau économe en mémoire, qui accepte float16 et float32 (pas bfloat16 sous sm80). L'extension 🚀⁺ du lab (étape I) mesure les quatre backends sur une L4 de Colab Pro, où FlashAttention 2 tourne.

> 🕰️ **Mise à jour (2026) — les générations de FlashAttention** — **En 2022 :** FlashAttention (T. Dao et coll.), pour les GPU Turing (la T4) et Ampere (l'A100). · **Aujourd'hui :** FlashAttention 2 (2023, mieux parallélisée, le noyau de SDPA sur sm80 et plus) ; FlashAttention 3 (2024, pour les H100, avec le FP8, des flottants de 8 bits) ; FlashAttention 4 (mars 2026, pour les GPU Blackwell, écrite en CuTe-DSL, un langage en Python de NVIDIA), aussi disponible comme backend de FlexAttention, l'API de PyTorch pour les variantes d'attention. · **Faut-il quand même l'apprendre ?** Le principe (tuiles, softmax en ligne, moins d'accès mémoire) n'a pas changé depuis 2022 : c'est lui qu'on te demandera. · *Sources :* [Dao et coll., arXiv:2205.14135](https://arxiv.org/abs/2205.14135) ; [Zadouri et coll., « FlashAttention-4 », arXiv:2603.05451](https://arxiv.org/abs/2603.05451) ; [PyTorch, « FlexAttention + FlashAttention-4 »](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/).

> ✅ **Comment vérifier** — Une attention efficace se compare à la formule (`sdpa_kernel(SDPBackend.MATH)`, ou ta GQA) sur de petites tailles en float64 ; puis on mesure sa mémoire et son temps quand T grandit (étape E). `torch._fused_sdp_choice(q, k, v)` dit quel backend SDPA choisirait (sur la machine de génération, en CPU : `FLASH_ATTENTION`).

> ⚠️ **Pièges**
> - **Un masque arbitraire** : un `attn_mask` quelconque peut faire perdre le noyau FlashAttention (sur GPU, il exige `is_causal` ou aucun masque) et retomber sur un noyau qui stocke les scores ; mesure la mémoire avant de supposer.
> - **Forcer un backend** absent : `RuntimeError: No available kernel. Aborting execution.` ; laisse SDPA choisir, ou vérifie l'architecture.
> - **bfloat16 sur une T4** : émulé et lent (P09 §3), et refusé par le noyau économe en mémoire ; sur T4, entraîne en float16 avec `GradScaler`.
> - **Croire que FlashAttention réduit les FLOPs** : elle réduit la mémoire et les accès à la HBM ; le calcul reste en $T^2$ (B3, §203.10).

> 🏭 **En entreprise** — Personne n'appelle sa propre attention en production : SDPA, FlashAttention ou les noyaux de vLLM. Ce qu'on attend d'un ingénieur : savoir quel noyau tourne (le profileur de P09 l'affiche : `aten::_scaled_dot_product_flash_attention`), pourquoi un modèle sort de la mémoire à 32 000 tokens, et quel GPU louer pour un entraînement long (sm80 au minimum pour FlashAttention 2). Écrire un tel noyau soi-même, c'est P19.

---

## §5 · Le mélange d'experts : routage et équilibrage

*Exercices : P17.11, P17.12.*

**Pourquoi.** Un modèle plus grand est meilleur (§7), mais chaque paramètre coûte du calcul à chaque token. Un mélange d'experts découple les deux : beaucoup de paramètres au total, peu utilisés par chaque token. Qwen3-30B-A3B a 30 milliards de paramètres, mais n'en active qu'environ 3 milliards par token.

> 🧩 **Le minimum à savoir — le mélange d'experts** — workbookIA n'en a parlé qu'en passant (B3, l'encadré 🕰️ de §203.6). Dans un bloc **MoE** (*mixture of experts*), le MLP est remplacé par $E$ MLP indépendants, les **experts**, et un **routeur** : une couche linéaire $d \to E$ qui donne à chaque token un score par expert. Chaque token passe par ses $k$ experts les mieux notés seulement (le **top-k**), et leurs sorties sont mélangées avec des poids tirés des scores. L'attention, elle, reste commune. L'idée date de 1991 (R. Jacobs et coll.) ; sa version clairsemée pour les réseaux profonds, de N. Shazeer et coll. (2017) ; le Switch Transformer (W. Fedus et coll., 2021) l'a simplifiée (un seul expert par token) et rendue stable à grande échelle.

> 💡 **Intuition** — Un hôpital : à l'accueil, une infirmière (le routeur) envoie chaque patient (un token) vers deux spécialistes sur huit, et les avis sont pondérés par sa confiance. L'hôpital a beaucoup de médecins, mais chaque patient n'en voit que deux. L'analogie s'arrête là : personne n'a dit aux experts de se spécialiser ; ils le font (ou pas) pendant l'entraînement, et leurs « spécialités » ne ressemblent guère à des sujets humains.

> 📖 **Définitions**
> - **Routage top-k** (celui de Mixtral 8x7B, de Mistral AI, 2024 : un MoE de 8 experts dont 2 par token) : probabilités $\mathbf p = \operatorname{softmax}(\mathbf W_r \mathbf x)$ sur les $E$ experts ; on garde les $k$ plus grandes, renormalisées pour sommer à 1 ; sortie $\mathbf y = \sum_{j=1}^{k} w_j \, \operatorname{Expert}_{e_j}(\mathbf x)$.
> - **Paramètres totaux et actifs** : tous les experts sont en mémoire (paramètres **totaux**) ; chaque token n'en utilise que $k$ (paramètres **actifs**, qui fixent le calcul par token). Le « A3B » de Qwen3-30B-A3B : environ 3 milliards de paramètres actifs.
> - **Loss d'équilibrage** (Switch Transformer ; étendue au top-k par GShard en 2020, dans la version de Mixtral que code transformers) : avec $f_e$ la part des choix (token, rang) qui vont à l'expert $e$ et $P_e$ la probabilité moyenne que le routeur lui donne, $L_{\text{aux}} = E \sum_e f_e P_e$ ; elle vaut $k$ quand choix et probabilités sont uniformes, et grandit quand les experts les plus choisis sont aussi ceux que le routeur favorise (l'effondrement, plus bas). On l'ajoute à la loss du modèle avec un petit coefficient (`router_aux_loss_coef` : 0,001 dans Qwen3-30B-A3B). Les comptes $f$ n'ont pas de gradient ; $P$ en a : la loss baisse la probabilité des experts trop chargés.
> - **Envoyer chaque token à ses experts** (*dispatch*) : pour l'expert $e$, `torch.nonzero(indices == e, as_tuple=True)` donne les tokens qui l'ont choisi et le rang de ce choix ; l'expert traite ces tokens en un seul appel, et `y.index_add_(0, tokens, sorties)` ajoute ses sorties pondérées aux bonnes lignes de la sortie.
> - **Effondrement du routeur** (*routing collapse*) : sans équilibrage, quelques experts reçoivent presque tous les tokens, s'améliorent donc plus vite, et en reçoivent encore plus ; les autres ne servent à rien.

**Un exemple qui tourne.** Un MoE de 8 experts SwiGLU, top-2, sur 512 tokens qui ont une composante commune (comme les états cachés d'un vrai modèle), avec tes katas P17.3 et P17.12 ; puis le même routeur, poussé vers l'expert 3 :

```python
import torch
from torch import nn

from layers import SwiGLU  # your kata P17.3
from moe import load_balancing_loss, moe_forward, route_top_k  # your kata P17.12

torch.manual_seed(0)
d, n_experts, k = 64, 8, 2
router = nn.Linear(d, n_experts, bias=False)
experts = nn.ModuleList(SwiGLU(d, 128) for _ in range(n_experts))
x = torch.randn(512, d) + 0.5  # 512 tokens, with a shared component (as real hidden states)
with torch.no_grad():
    y, logits = moe_forward(x, router, experts, k)
    _, idx = route_top_k(logits, k)
    print("tokens per expert:", torch.bincount(idx.flatten(), minlength=n_experts).tolist())
    print(
        f"balancing loss: {load_balancing_loss(logits, idx, n_experts).item():.3f} (k = {k} if balanced)"
    )
    router.weight[3] += 0.05  # a router that now prefers expert 3
    _, logits = moe_forward(x, router, experts, k)
    _, idx = route_top_k(logits, k)
    print("tokens per expert:", torch.bincount(idx.flatten(), minlength=n_experts).tolist())
    print(f"balancing loss: {load_balancing_loss(logits, idx, n_experts).item():.3f}")
total = sum(p.numel() for p in experts.parameters()) + router.weight.numel()
active = k * sum(p.numel() for p in experts[0].parameters()) + router.weight.numel()
print(f"parameters: {total:,} in the layer, {active:,} used by each token")
```

**Résultat** (machine de génération) :

```text
tokens per expert: [74, 96, 88, 53, 66, 309, 145, 193]
balancing loss: 2.373 (k = 2 if balanced)
tokens per expert: [35, 55, 52, 461, 27, 230, 69, 95]
balancing loss: 3.390
parameters: 197,120 in the layer, 49,664 used by each token
```

Équilibrés, les 1 024 choix (512 tokens × 2) feraient 128 par expert. Même un routeur tiré au hasard est déséquilibré par la composante commune des tokens (309 pour l'expert 5), et la loss le dit (2,37 au lieu de 2) ; poussé vers l'expert 3, il lui envoie 461 tokens sur 512, et la loss monte à 3,39. Pendant l'entraînement, son gradient ramène le routeur vers l'équilibre. La couche a 4 fois plus de paramètres que ceux qu'un token utilise : c'est le rapport $E/k$.

**Les MoE de 2025-2026.** Mixtral 8x7B (Mistral AI, 2024) avait 8 gros experts, dont 2 par token. La tendance va vers des experts **plus nombreux et plus petits** (*fine-grained experts*) : Qwen3-30B-A3B en a 128 de largeur 768, dont 8 par token ; plusieurs modèles ajoutent un **expert partagé**, par lequel passent tous les tokens. DeepSeek-V3 (2024) équilibre surtout par un biais ajouté aux scores de chaque expert pour le choix seulement, augmenté quand l'expert est sous-chargé et baissé sinon (*auxiliary-loss-free balancing*), pour ne pas gêner l'apprentissage par une seconde loss ; il ne garde qu'une loss auxiliaire minuscule, calculée par séquence.

> ✅ **Comment vérifier** — La sortie du MoE se compare à une boucle dense sur les tokens ; un espion vérifie que chaque expert n'est appelé qu'une fois, sur ses seuls tokens (tests de P17.12) ; la loss d'équilibrage se compare à celle de Mixtral dans transformers (`load_balancing_loss_func`). Pendant un entraînement, on trace le nombre de tokens par expert.

> ⚠️ **Pièges**
> - **« Actif » ne veut pas dire « en mémoire »** : un MoE de 30 milliards de paramètres demande la mémoire de 30 milliards (60 Go en bfloat16), même s'il calcule comme un modèle de 3 milliards.
> - **Renormaliser ou pas** : Mixtral renormalise les $k$ poids ; d'autres modèles gardent les probabilités brutes (`norm_topk_prob` dans les `config.json` de Qwen). Porter des poids sans vérifier ce détail change les sorties sans erreur.
> - **Appeler chaque expert sur tous les tokens** : le résultat est juste (en mettant à 0 les poids des non-choisis), mais le calcul est $E/k$ fois trop grand ; l'intérêt du MoE disparaît.
> - **Les petits batchs** : à l'inférence avec un seul utilisateur, chaque token active d'autres experts, et il faut relire beaucoup de poids différents ; le MoE brille surtout avec de gros batchs.

> 🏭 **En entreprise** — Les grands modèles ouverts de 2025-2026 sont presque tous des MoE. Servir un MoE demande de la mémoire pour tous ses experts, et souvent de les répartir sur plusieurs GPU (*expert parallelism*) ; l'entraîner demande de surveiller l'équilibrage (une alerte quand un expert ne reçoit plus de tokens). En entretien : savoir compter les paramètres totaux et actifs d'un `config.json` (💼 P17.18).

---

## §6 · Entraîner un nano-LLM sur le homelab

*Exercice : P17.13.*

**Pourquoi.** Toutes les pièces assemblées, il reste à prouver que le tout apprend. Un LLM de quelques millions de paramètres s'entraîne en minutes sur CPU, et se lit avec les mêmes outils qu'un grand : la loss de départ, la courbe de validation, la perplexité, des textes générés.

> 🔗 **Pont** — workbookIA B3, §203.8 : le mini-GPT, ses données en fenêtres, la loss et la perplexité, la recette (initialisation, AdamW, warmup et cosinus, écrêtage) et les trois contrôles de cinq minutes ; B2, §202.4 et §202.5 : le BPE au niveau octet et la bibliothèque `tokenizers` ; P09 §3 : la précision mixte float16 sur T4.

> 💡 **Intuition** — Un enfant apprend à raconter des histoires avec quelques centaines de mots avant de lire des romans. TinyStories fait de même pour un modèle : des histoires écrites avec le vocabulaire d'un enfant de trois ou quatre ans, sur lesquelles un très petit modèle apprend vite à écrire des phrases correctes. L'analogie s'arrête là : le modèle n'apprend que la surface statistique de ces textes, pas leur sens.

> 📖 **Définitions**
> - **TinyStories** (R. Eldan et Y. Li, 2023) : environ 2 millions d'histoires courtes générées par GPT-3.5 et GPT-4 ; ses auteurs montrent que des modèles de moins de 10 millions de paramètres y produisent des histoires fluides et cohérentes. Licence CDLA-Sharing-1.0 (*Community Data License Agreement*, une licence de données qui permet l'usage, et demande le partage aux mêmes conditions en cas de redistribution des données).
> - **NanoLLM** (le kit du lab, `nanollm.py`) : un décodeur au format de Llama construit avec **tes** katas : RMSNorm (P17.2), SwiGLU (P17.3), RoPE (P17.5), GQA (P17.7), le contrat du cache (P17.8), sans biais, la sortie liée aux embeddings ; 6 blocs, $d = 256$, 8 têtes de requêtes et 2 de clés, SwiGLU de 704, un vocabulaire de 4 096 tokens.
> - **Perplexité** : $e^{L}$, avec $L$ la cross-entropy moyenne par token en nats ; « le modèle hésite en moyenne comme entre $e^L$ tokens équiprobables ». Elle ne se compare qu'entre modèles de **même** tokenizer.

**Un exemple qui tourne : le mode rapide du lab.** Données préparées par `tinystories.py` (le premier fichier d'entraînement et la validation, à une révision figée, vérifiés par SHA-256 ; un BPE de 4 096 tokens appris sur 50 000 histoires), puis `train.py` (machine de génération, 2 vCPU) :

```text
tinystories-train.parquet: 248,731,111 bytes, SHA-256 OK
tinystories-val.parquet: 9,989,127 bytes, SHA-256 OK
stories: 529,930 in the training shard, 21,990 for validation
tokenizer: 4096 tokens, trained in 5.3 s
example: ['Once', 'Ġupon', 'Ġa', 'Ġtime', ',', 'Ġthere', 'Ġwas', 'Ġa', 'Ġlittle', 'Ġgirl', 'Ġnamed', 'ĠLily', '.']
encoded in 28.1 s: {"revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64", "vocab_size": 4096, "train_stories": 150000, "train_tokens": 34240209, "val_stories": 21990, "val_tokens": 4885461, "chars_per_token": 3.933}
```

```text
NanoLLM: 4,230,400 parameters without the embeddings (5,278,976 in all), dim 256, 6 layers, 8 heads, 2 kv heads, SwiGLU 704
training: 805 steps of 4,096 tokens = 3,297,280 tokens, 2 threads, device cpu
step 0: val loss 8.357 (ln 4096 = 8.318)
step   100  tokens    409,600  lr 1.97e-03  train 4.025  val 3.850  ppl  46.98  3,025 tokens/s
step   200  tokens    819,200  lr 1.81e-03  train 3.494  val 3.408  ppl  30.22  3,175 tokens/s
step   300  tokens  1,228,800  lr 1.54e-03  train 3.307  val 3.151  ppl  23.36  3,227 tokens/s
step   400  tokens  1,638,400  lr 1.19e-03  train 3.061  val 2.970  ppl  19.49  3,258 tokens/s
step   500  tokens  2,048,000  lr 8.22e-04  train 2.899  val 2.835  ppl  17.03  3,335 tokens/s
step   600  tokens  2,457,600  lr 5.03e-04  train 2.829  val 2.739  ppl  15.47  3,347 tokens/s
step   700  tokens  2,867,200  lr 2.84e-04  train 2.755  val 2.666  ppl  14.39  3,378 tokens/s
step   800  tokens  3,276,800  lr 2.00e-04  train 2.754  val 2.624  ppl  13.79  3,408 tokens/s
step   805  tokens  3,297,280  lr 2.00e-04  train 2.721  val 2.623  ppl  13.78  3,373 tokens/s
RESULT {"params": 4230400, "params_all": 5278976, "tokens": 3297280, "val_loss": 2.6229, "val_ppl": 13.78, "seconds": 977.6, "flops": 83692879872000}
```

Dans le premier bloc, `Ġ` marque l'espace qui précède un mot (l'alphabet du BPE au niveau octet, B2 §202.4) ; chaque histoire est suivie du token spécial `<|endoftext|>`, « fin du texte ». La loss de départ, 8,357, est bien $\ln 4\,096 = 8{,}318$ à 0,04 près : le modèle ne sait rien. Après 400 000 tokens, elle tombe à 3,85 (il a appris les mots fréquents et la ponctuation) ; après 3,3 millions de tokens (16 minutes sur 2 vCPU), à **2,62**, une perplexité de **13,8** : il hésite en moyenne comme entre 14 tokens sur 4 096. La descente ralentit sans s'arrêter : le mode rapide s'arrête bien avant la convergence. La loss d'entraînement (une moyenne mobile des derniers pas, sur des fenêtres tirées au hasard) reste un peu au-dessus de celle de validation : elle retarde de quelques dizaines de pas, et le modèle ne voit qu'une fois chaque token, il n'a pas le temps de sur-apprendre. Débit : 3 373 tokens par seconde, soit environ 86 GFLOP/s ($6 \times 4\,230\,400 \times 3\,373$, P17.14).

Ce qu'il écrit (`sample.py`, température 0,8, top-k 50, ton `generate` avec cache) :

```text
--- sample 1
Once upon a time, there was a little girl named Lily. She loved to play with her toys. One day, she went to the park to play with her friends. Lily saw a big tree near her house and said, "Hi, I am a little boy named Max. You are a little boy. The little boy was very excited and played with his ball.

One day, Max saw a big snowman with a big box of bread. He saw a big, scary dog and came to him. The dog fell on the ground and tried to climb up the ball. Max didn't like the ball

--- sample 2
Once upon a time, there was a little girl named Lily. She loved to play outside with her friends. One day, she saw a big rock on the ground. It was a big, black flower!

"Look, I don't know," she said. "It's so pretty!"

"Yes, I like the sound. I like my bucket!" she said.

"You must be an umbrella, Lily. That is dangerous," her mom said.

"Maybe it is a gift," said her mom. "It's a good idea. They can make something fun from

$ python sample.py runs/nano --prompt "Tom and his dog" --temperature 0 --samples 1
--- sample 1
Tom and his dog are friends. They are very happy. They are friends.
```

Les phrases sont grammaticales, le vocabulaire est celui de TinyStories, les dialogues ont leurs guillemets ; mais l'histoire ne tient pas : Lily devient « a little boy named Max », un rocher devient une fleur. En glouton (température 0), le modèle choisit toujours le token le plus probable, se répète (« They are friends ») et finit vite par `<|endoftext|>`. Eldan et Li obtiennent des histoires cohérentes avec quelques millions de paramètres, mais après des centaines de millions de tokens : c'est l'objet de l'étape H.

**Le prouver.** `check_llama.py` copie les poids du NanoLLM dans `LlamaForCausalLM` de transformers, configuré aux mêmes tailles, et compare les logits sur les mêmes tokens :

```text
attention=kata: logits (2, 64, 4096), largest gap with LlamaForCausalLM 9.54e-06 (logits between -12.73 and 12.24)
attention=sdpa: logits (2, 64, 4096), largest gap with LlamaForCausalLM 0.00e+00 (logits between -12.73 and 12.24)
LlamaForCausalLM: 5,278,976 parameters (tied), NanoLLM: 5,278,976
```

Avec SDPA, l'écart est nul : transformers appelle la même fonction, avec les mêmes opérations dans le même ordre. Avec ta GQA écrite à la main, 1e-5 : l'arrondi du float32 sur des logits de ±12. Et le même nombre de paramètres. Ton NanoLLM **est** un Llama : RMSNorm, SwiGLU, RoPE « rotate half », GQA, sortie liée, tout concorde ; ses poids pourraient être chargés par n'importe quel outil qui lit un Llama de transformers.

**🚀 Sur Kaggle.** Le même `train.py` tourne sur une T4 (`--device cuda --amp`, float16 et `GradScaler`, P09 §3) : un modèle plus large sur toute la première partie de TinyStories (environ 120 millions de tokens). L'étape H du lab donne la commande ; durée et résultats sont **à valider sur Kaggle**.

> ✅ **Comment vérifier** — Les contrôles de B3 : loss de départ $\approx \ln V$ (ici $\ln 4\,096 = 8{,}32$) ; une courbe de validation qui descend sans remonter ; des textes générés lisibles ; et la preuve d'architecture contre transformers.

> ⚠️ **Pièges**
> - **Comparer des perplexités de tokenizers différents** : un tokenizer qui coupe plus finement donne des tokens plus faciles à prédire et une perplexité par token plus basse, sans meilleur modèle. Ramène au caractère (B3, §203.8) : ici, 3,93 caractères par token en moyenne.
> - **Apprendre le tokenizer sur la validation** : il « connaît » alors ses mots ; le kit l'apprend sur 50 000 histoires d'entraînement seulement.
> - **Une loss de départ loin de $\ln V$** : une initialisation trop forte (des logits trop grands) ; le kit initialise à 0,02 et réduit les projections qui écrivent dans le chemin résiduel de $1/\sqrt{2L}$ (B3, §203.8).
> - **Évaluer sur des fenêtres tirées au hasard** : deux évaluations ne se comparent plus ; le kit évalue toujours les mêmes 131 072 premiers tokens de la validation.

> 🏭 **En entreprise** — Un petit modèle entraîné en minutes sert de banc d'essai : on y teste une idée (une variante d'attention, un réglage) avant de réserver des GPU, avec le protocole de P16. C'est exactement l'idée de PJ4 (une composante du Transformer étudiée par ablation sur ce nano-LLM).

---

## §7 · Les lois d'échelle : paramètres, tokens et calcul

*Exercices : P17.14, P17.15.*

**Pourquoi.** Entraîner un grand modèle coûte des millions ; il faut savoir **avant** quelle taille et combien de données donneront la meilleure loss pour un budget. Les lois d'échelle le prédisent à partir de petits modèles, ceux qu'on peut se permettre d'entraîner nombreux.

> 🔗 **Pont** — workbookIA B3, §203.10 : le calcul d'entraînement $\approx 6ND$ ($N$ paramètres, $D$ tokens) et l'exemple de Llama 3 405B ; son encadré « Lien avec B4 » annonce les lois d'échelle, que B4 reprendra avec les grands modèles.

> 🧩 **Le minimum à savoir — les lois d'échelle** — J. Kaplan et coll. (OpenAI, 2020) mesurent que la loss de test d'un modèle de langue suit une **loi de puissance** de chacune des trois quantités, quand les deux autres ne la limitent pas : $L(N) \approx (N_c/N)^{\alpha_N}$ avec $\alpha_N \approx 0{,}076$ (paramètres hors embeddings), et de même pour les tokens et le calcul, certaines tendances sur plus de sept ordres de grandeur. Une loi de puissance est une **droite** en échelles log-log : $\log L = \log a - \alpha \log N$. J. Hoffmann et coll. (DeepMind, 2022, « Chinchilla ») ajustent $L(N, D) = E + A/N^{\alpha} + B/D^{\beta}$ (avec $E \approx 1{,}69$, la loss irréductible du texte, $\alpha \approx 0{,}34$, $\beta \approx 0{,}28$) et en tirent la répartition optimale d'un budget de calcul : $N$ et $D$ doivent grandir **ensemble**, soit environ **20 tokens par paramètre**.

> 💡 **Intuition** — Une recette de cuisine pour 4, 8 et 16 personnes, dont on lit sur un graphique comment le goût évolue, pour prévoir celle de 1 000 sans l'essayer. L'analogie s'arrête là : rien ne garantit que la droite continue ; on ne peut que vérifier qu'elle a tenu jusqu'ici, sur plusieurs ordres de grandeur.

> 📖 **Définitions**
> - **Paramètres hors embeddings** : $N$ sans la table des tokens (et la sortie liée) ; Kaplan et coll. montrent que les lois sont plus nettes ainsi (le kit : `num_params()`).
> - **Calcul optimal** (*compute-optimal*) : pour un budget $C \approx 6ND$, le couple $(N, D)$ de plus petite loss. Chinchilla, 70 milliards de paramètres sur 1 400 milliards de tokens, bat Gopher (le modèle précédent de DeepMind, 2021), 280 milliards de paramètres, avec le même calcul.
> - **Sur-entraînement** (*over-training*) : entraîner bien au-delà de 20 tokens par paramètre, pour un modèle plus petit, donc moins cher à **servir** ; Llama 3 8B a vu 15 000 milliards de tokens, environ 1 900 par paramètre.

**Un exemple qui tourne : quatre tailles, les mêmes tokens.** Au lab (étape G), `scaling.py` entraîne quatre NanoLLM de 0,09 à 4,2 millions de paramètres sur les mêmes 2 millions de tokens, ajuste une droite log-log sur les trois plus petits et prédit le quatrième **avant** de l'entraîner. Écris ta prédiction (P17.15) pendant que S4 s'entraîne ; ensuite seulement, ouvre la référence.

<details>
<summary>Les mesures de référence (machine de génération, 2 vCPU) : à ouvrir après P17.15</summary>

```text
fit on S1, S2, S3: L = 8.561 * N^(-0.0767); S4 has 4,230,400 parameters: predicted loss 2.655. Write it down, then wait for S4.

size  N (no emb.)     tokens  val loss     ppl  seconds
  S1       94,528  1,998,848    3.5602   35.17      115
  S2      529,280  1,998,848    3.0994   22.19      226
  S3    1,574,592  1,998,848    2.8720   17.67      397
  S4    4,230,400  1,998,848    2.8608   17.48      596
S4: predicted 2.655, measured 2.861 (gap +0.206); fit on the four sizes: α = 0.0606
```

![À gauche, la loss finale des quatre tailles en log-log, la droite ajustée sur S1 à S3 (α = 0,077) et sa prédiction pour S4, bien sous la mesure ; à droite, chaque point de validation contre le calcul 6ND, une courbe par taille](figures/scaling.png)

Les trois petites tailles s'alignent presque sur une droite en log-log, d'exposant α = 0,077 (le même ordre que les 0,076 de Kaplan et coll., en partie par chance : leur exposant valait pour des modèles entraînés jusqu'à convergence). La droite prédisait **2,655** pour S4 ; la mesure donne **2,861**, 0,21 au-dessus, à peine mieux que S3 (2,872). La figure de droite dit pourquoi : avec 2 millions de tokens, moins d'un demi-token par paramètre, la courbe de S4 descend encore à pic quand l'entraînement s'arrête. À tokens fixes, le grand modèle est sous-entraîné : le terme $B/D^{\beta}$ de Chinchilla, le même pour toutes les tailles, finit par dominer. Le même S4 entraîné sur 3,3 millions de tokens (§6) atteint 2,623, sous la droite. Deux autres lectures. À calcul égal (une même abscisse), la plus petite taille, qui a vu plus de tokens, l'emporte : vers $10^{13}$ FLOPs, S3 est à 3,21 quand S4 est encore à 3,88. Et à tokens égaux, S4 n'apprend pas plus vite que S3 (3,25 contre 3,21 à un million de tokens), alors que les grands modèles sont d'ordinaire plus économes en données : le réglage unique (learning rate 2e-3, warmup de 24 pas) est un suspect, que seule une petite grille par taille trancherait (P16 §3).

</details>

> ✅ **Comment vérifier** — Une loi d'échelle se juge à ses points : sont-ils alignés en log-log ? L'extrapolation se vérifie en gardant un point de côté (ici S4), et en annonçant la prédiction **avant** la mesure (P16 §1).

> ⚠️ **Pièges**
> - **Compter les embeddings** : avec 4 096 tokens et $d = 64$, la table pèse 262 144 paramètres, presque trois fois les 94 528 du reste de S1 ; les inclure tord la droite.
> - **Un nombre de tokens fixe** : les grands modèles y sont sous-entraînés (Chinchilla voudrait 20 tokens par paramètre, soit 85 millions pour S4) ; ce qu'une droite tirée des seuls petits modèles ne voit pas.
> - **Un seul réglage pour toutes les tailles** : le bon learning rate change avec la taille (P16 §5, µP) ; un mauvais réglage pour l'une des tailles déplace son point.
> - **Une graine par taille** : les écarts entre tailles voisines peuvent être du même ordre que la variation entre graines (P16 §2).
> - **Extrapoler de deux ordres de grandeur** à partir d'une décade : même les grands laboratoires vérifient sur plusieurs ordres de grandeur avant de faire confiance.

> 🏭 **En entreprise** — Avant un grand entraînement, une équipe entraîne une série de petits modèles (souvent avec µP, pour garder le même réglage), ajuste ses lois d'échelle, et choisit taille et données pour le budget ; elle tient compte aussi du coût de service, ce qui pousse au sur-entraînement des petits modèles. Le rapport technique d'un modèle ouvert donne souvent ses lois d'échelle : sais-tu les lire (P17.14) ?

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| des sorties qui diffèrent de la référence au quatrième chiffre | l'ε de RMSNorm (`nn.RMSNorm(d)` sans `eps`) | passer l'ε du `config.json` (§1) |
| SwiGLU avec 50 % de poids en trop | largeur $4d$ au lieu de $\frac{8}{3}d$ | `swiglu_hidden_dim` (§1) |
| perplexité très mauvaise d'un modèle porté, sans erreur | convention de RoPE mélangée, ou `w1` et `w3` inversés | comparer couche par couche à la référence (§1, §2) |
| génération qui se dégrade après le prompt | le nouveau token tourné à la position 0 | positions à partir de `cache.seq_len` (§2, §3) |
| têtes de requêtes mal groupées | `repeat` au lieu de `repeat_interleave` | test contre SDPA avec `enable_gqa=True` (§3) |
| la nouvelle requête ne voit que la première clé | `is_causal=True` avec moins de requêtes que de clés | masque aligné en bas à droite, ou aucun masque pour une requête (§3) |
| `RuntimeError: No available kernel. Aborting execution.` | backend forcé absent (FlashAttention sur une T4, sm75) | laisser SDPA choisir ; GPU sm80 ou plus (§4) |
| mémoire qui explose à 8 000 tokens | attention écrite à la main ou masque quelconque (scores $T \times T$) | SDPA sans masque arbitraire (§4) |
| quelques experts reçoivent tous les tokens | effondrement du routeur | loss d'équilibrage, ou biais de DeepSeek (§5) |
| loss de départ très au-dessus de $\ln V$ | initialisation trop forte | écart-type 0,02, projections résiduelles réduites (§6) |
| la droite log-log se trompe pour le grand modèle | tokens fixes (sous-entraînement), réglage unique, une graine | plus de tokens, un réglage par taille, plusieurs graines (§7) |

## Auto-évaluation

- [ ] Je sais lire un `config.json` et dire, ligne par ligne, ce qui distingue un LLM de 2026 de GPT-2 (§1).
- [ ] Je sais écrire RMSNorm et SwiGLU, et dire pourquoi la largeur fait les deux tiers de $4d$ (§1).
- [ ] Je sais expliquer pourquoi le score de RoPE ne dépend que de l'écart, et ce que changent la base et YaRN (§2).
- [ ] Je sais calculer la mémoire d'un KV cache, et ce que la GQA y gagne (§3).
- [ ] Je sais écrire une génération avec cache, et prouver qu'elle donne les mêmes tokens que sans (§3).
- [ ] Je sais expliquer FlashAttention en trois phrases, et pourquoi PyTorch ne lance pas FlashAttention 2 sur une T4 (§4).
- [ ] Je sais compter les paramètres totaux et actifs d'un MoE, et écrire sa loss d'équilibrage (§5).
- [ ] Je sais entraîner un petit LLM, lire sa perplexité, et dire ce qu'une loi d'échelle prédit et ne prédit pas (§6, §7).

## Pour aller plus loin

- **Les papiers des pièces du bloc** : [RMSNorm, arXiv:1910.07467](https://arxiv.org/abs/1910.07467) ; [GLU Variants Improve Transformer, arXiv:2002.05202](https://arxiv.org/abs/2002.05202) ; [RoFormer, arXiv:2104.09864](https://arxiv.org/abs/2104.09864) ; [GQA, arXiv:2305.13245](https://arxiv.org/abs/2305.13245) ; [LLaMA, arXiv:2302.13971](https://arxiv.org/abs/2302.13971).
- **L'attention efficace** : [FlashAttention, arXiv:2205.14135](https://arxiv.org/abs/2205.14135), [FlashAttention-2, arXiv:2307.08691](https://arxiv.org/abs/2307.08691) ; le [tutoriel SDPA de PyTorch](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html).
- **Les mélanges d'experts** : [Switch Transformers, arXiv:2101.03961](https://arxiv.org/abs/2101.03961) ; [Mixtral of Experts, arXiv:2401.04088](https://arxiv.org/abs/2401.04088) ; [DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437) (§2.1.2, l'équilibrage sans loss auxiliaire).
- **Les lois d'échelle** : [Kaplan et coll., arXiv:2001.08361](https://arxiv.org/abs/2001.08361) ; [Chinchilla, arXiv:2203.15556](https://arxiv.org/abs/2203.15556).
- **Les données du lab** : [TinyStories, arXiv:2305.07759](https://arxiv.org/abs/2305.07759).
- **Les architectures de 2026, côte à côte** : la [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/) de S. Raschka, mise à jour à chaque nouveau modèle ouvert.
