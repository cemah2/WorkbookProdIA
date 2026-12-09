# P17 · Exercices

> Règle d'étude : **bloqué 15 minutes → indice 1 (`04_indices.md`) ; encore 5 minutes → indice 2, puis indice 3.** Les corrigés sont dans `05_solutions.md` : ouvre-les après avoir écrit ta réponse dans ta feuille (`mon_travail/P17_transformer_moderne/06_mes_reponses.md`).
>
> Comme depuis P15, **un énoncé donne l'objectif et les critères de réussite, pas la méthode** (BIBLE §8).
>
> Les katas (🔨) se font dans `mon_travail/P17_transformer_moderne/katas/` (copiés par `python tools/start_module.py P17`). Les tests les comparent à PyTorch (`torch.nn.RMSNorm`, `F.scaled_dot_product_attention`), à transformers (les couches de Llama, la loss de Mixtral) et à des propriétés :
>
> ```bash
> python -m pytest modules/P17_transformer_moderne/tests/test_layers.py -q      # P17.2, P17.3
> python -m pytest modules/P17_transformer_moderne/tests/test_rope.py -q        # P17.5
> python -m pytest modules/P17_transformer_moderne/tests/test_attention.py -q   # P17.7
> python -m pytest modules/P17_transformer_moderne/tests/test_kv_cache.py -q    # P17.8
> python -m pytest modules/P17_transformer_moderne/tests/test_moe.py -q         # P17.12
> ```
>
> Tant qu'une fonction lève `NotImplementedError`, ses tests s'affichent ⏳. Les tests qui utilisent transformers sont sautés s'il n'est pas installé (lab, étape A). Le lab utilise tes katas : P17.2, P17.3, P17.5 et P17.7 avant l'étape C (le modèle), P17.8 avant l'étape D (la génération) ; P17.12 n'y sert pas.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P17.1 | Du GPT-2 au LLM de 2026 : lire trois `config.json` | 🧠 | ★ | 25 min |
| P17.2 | RMSNorm, comparé à `torch.nn.RMSNorm` | 🔨 | ★ | 30 min |
| P17.3 | SwiGLU, et la largeur qui garde le budget | 🔨 | ★ | 30 min |
| P17.4 | RoPE : angles, conventions et contextes longs | 🧠 | ★★ | 25 min |
| P17.5 | RoPE et sa propriété de position relative | 🔨 | ★★ | 45 min |
| P17.6 | La mémoire du KV cache, et ce que gagne la GQA | 🧠 | ★★ | 25 min |
| P17.7 | L'attention groupée, comparée à l'attention de référence | 🔨 | ★★ | 45 min |
| P17.8 | Générer avec un cache KV, identique au recalcul | 🔨 | ★★ | 1 h |
| P17.9 | Ce que rapporte le cache KV | 📏 🔮 | ★ | 20 min |
| P17.10 | FlashAttention : des tuiles et des accès mémoire | 🧠 | ★★ | 25 min |
| P17.11 | Mélange d'experts : paramètres totaux et actifs, équilibrage | 🧠 | ★★ | 25 min |
| P17.12 | Un routeur MoE top-k et sa loss d'équilibrage | 🔨 | ★★ | 1 h |
| P17.13 | Entraîner le nano-LLM, et le prouver Llama | 🧪 | ★★ | 2 h 10 |
| P17.14 | Lois d'échelle : 6ND, Chinchilla et le sur-entraînement | 🧠 | ★★ | 25 min |
| P17.15 | Une mini loi d'échelle sur quatre tailles | 📏 🔮 | ★★ | 30 min |
| P17.16 | « Qu'est-ce qui a changé entre le Transformer de 2017 et un LLM de 2026 ? » | 💼 | ★★ | 5 min |
| P17.17 | « Combien de mémoire pour servir ce modèle à 100 utilisateurs ? » | 💼 | ★★ | 5 min |
| P17.18 | « Pourquoi les grands modèles ouverts sont-ils des mélanges d'experts ? » | 💼 | ★★ | 5 min |

---

### P17.1 — Du GPT-2 au LLM de 2026 : lire trois `config.json` 🧠 ★ ⏱️ 25 min
*P17 §1*

**Objectif** : lire un `config.json` comme un plan d'architecture.

Extraits des `config.json` de trois modèles du Hub de Hugging Face (lus le 9 décembre 2026) :

```text
GPT-2 small            n_embd 768, n_layer 12, n_head 12, n_inner null (soit 4 × n_embd),
                       activation_function "gelu_new", n_positions 1024, vocab_size 50257
SmolLM2-135M           LlamaForCausalLM, hidden_size 576, num_hidden_layers 30,
                       num_attention_heads 9, num_key_value_heads 3, intermediate_size 1536,
                       hidden_act "silu", rms_norm_eps 1e-05, rope_theta 100000,
                       max_position_embeddings 8192, vocab_size 49152,
                       tie_word_embeddings true, attention_bias false
Qwen3-30B-A3B          hidden_size 2048, num_hidden_layers 48, num_attention_heads 32,
                       num_key_value_heads 4, head_dim 128, num_experts 128,
                       num_experts_per_tok 8, moe_intermediate_size 768, rope_theta 1000000,
                       max_position_embeddings 40960, router_aux_loss_coef 0.001
```

a) Relève au moins **six** différences d'architecture entre GPT-2 et SmolLM2-135M, et dis pour chacune la section de la fiche qui l'explique.

b) Compte les paramètres de SmolLM2-135M à partir de son `config.json` (les deux RMSNorm de chaque bloc et la RMSNorm finale ont chacune `hidden_size` poids ; pas de biais ; la sortie est liée à la table des tokens). Retrouves-tu ses « 135M » ?

c) Sa largeur `intermediate_size` respecte-t-elle la règle des deux tiers de $4d$ ?

d) Combien de têtes de requêtes partagent une tête de clés dans SmolLM2-135M ? dans Qwen3-30B-A3B ?

e) Que dit `num_experts_per_tok 8` avec `num_experts 128` ? Et `router_aux_loss_coef` ?

**Critères de réussite** : six différences justifiées ; en b), un nombre à moins de 1 % de 135 millions, avec le détail du calcul.

### P17.2 — RMSNorm, comparé à `torch.nn.RMSNorm` 🔨 ★ ⏱️ 30 min
*P17 §1 · kata `katas/layers.py` (`RMSNorm`) · tests `tests/test_layers.py`*

**Objectif** : écrire la normalisation des LLM de 2026, au comportement exact de celle de PyTorch et de Llama.

**Critères de réussite** : les tests de RMSNorm passent (`-k rmsnorm`) : l'exemple à la main, l'égalité avec `torch.nn.RMSNorm` (deux formes, deux ε, poids quelconques), les gradients, une entrée bfloat16 (calcul en float32, sortie bfloat16), l'invariance par changement d'échelle, l'égalité avec `LlamaRMSNorm`, les erreurs. Tu n'as pas le droit d'appeler `torch.nn.RMSNorm` ni `F.rms_norm` dans ton kata.

### P17.3 — SwiGLU, et la largeur qui garde le budget 🔨 ★ ⏱️ 30 min
*P17 §1 · kata `katas/layers.py` (`swiglu_hidden_dim`, `SwiGLU`) · tests `tests/test_layers.py`*

**Objectif** : écrire le MLP à porte de Llama, et la règle qui fixe sa largeur.

**Critères de réussite** : les tests de SwiGLU passent (`-k swiglu`) : la largeur de Llama 2 7B (11 008) et de Llama 3 8B (14 336), la structure (trois `nn.Linear` sans biais, aux noms de Meta), la formule, l'égalité avec `LlamaMLP` de transformers, les erreurs.

### P17.4 — RoPE : angles, conventions et contextes longs 🧠 ★★ ⏱️ 25 min
*P17 §2*

**Objectif** : raisonner sur les angles de RoPE sans calculatrice ou presque.

a) Une tête de taille $d_h = 8$, base 10 000 : écris les quatre fréquences $\theta_i$, puis l'angle de chaque paire à la position 3.

b) Avec la convention « rotate half », quelles coordonnées forment la paire 1 d'une tête de taille 8 ? et avec la convention des paires voisines ?

c) Pourquoi décaler une phrase entière de 1 000 positions ne change-t-il aucun score d'attention avec RoPE, alors que cela change tout avec des positions apprises ajoutées aux embeddings ?

d) Un collègue porte vers transformers un modèle entraîné avec les paires voisines, en recopiant $\mathbf W_Q$ et $\mathbf W_K$ tels quels. Quel symptôme observe-t-il, avec quel message d'erreur ? Que doit-il faire ?

e) gpt-oss-20b déclare un étirement YaRN d'un facteur 32 depuis 4 096 positions. Combien de positions peut-il lire ? A-t-il fallu ajouter des paramètres ? Qu'est-ce qui change dans le calcul des angles ?

**Critères de réussite** : des valeurs numériques en a) ; en d), le symptôme exact et un remède qui ne demande pas de réentraîner.

### P17.5 — RoPE et sa propriété de position relative 🔨 ★★ ⏱️ 45 min
*P17 §2 · kata `katas/rope.py` (`rope_cos_sin`, `apply_rope`) · tests `tests/test_rope.py`*

**Objectif** : écrire RoPE en PyTorch, dans la convention de transformers, prêt pour le cache (des positions qui ne commencent pas à 0).

**Critères de réussite** : les tests de RoPE passent : les tables cos et sin à la main, l'égalité avec la rotation écrite en nombres complexes (deux bases), la position 0 et les longueurs, un score qui ne dépend que de l'écart (y compris de son signe), des positions décalées égales aux lignes de la table complète, le type de l'entrée gardé, l'égalité avec `apply_rotary_pos_emb` de transformers (base 500 000), les erreurs.

### P17.6 — La mémoire du KV cache, et ce que gagne la GQA 🧠 ★★ ⏱️ 25 min
*P17 §3*

**Objectif** : dimensionner la mémoire d'un service de génération.

a) SmolLM2-135M (P17.1) en bfloat16 : combien d'octets de cache par token ? pour une conversation de 8 192 tokens ? Compare à ses poids.

b) Llama 3.1 8B (32 couches, 8 têtes de clés de taille 128, bfloat16) sur un GPU de 24 Go : ses poids occupent environ 16 Go ; s'il reste 8 Go, soit $8 \times 10^9$ octets, pour le cache (on néglige le reste), combien de tokens tiennent en tout ? combien de conversations de 8 192 tokens ? Même question si le modèle était en MHA (32 têtes de clés).

c) Pourquoi le décodage (un token à la fois) est-il limité par la mémoire plutôt que par le calcul ? Réponds avec l'intensité arithmétique de P09 §6 (FLOP par octet lu).

d) Que coûte la GQA, et comment Ainslie et ses coauteurs l'ont-ils obtenue à partir d'un modèle MHA déjà entraîné ?

**Critères de réussite** : des nombres en a) et b), avec leurs unités (octets, Kio, Mio ou Go) ; en c), un argument chiffré.

### P17.7 — L'attention groupée, comparée à l'attention de référence 🔨 ★★ ⏱️ 45 min
*P17 §3 · kata `katas/attention.py` (`grouped_query_attention`) · tests `tests/test_attention.py`*

**Objectif** : écrire à la main l'attention à têtes de clés groupées, avec le masque causal du cache.

**Critères de réussite** : les tests passent : l'égalité avec `F.scaled_dot_product_attention` en MHA, GQA et MQA, causale ou non ; l'ordre des groupes (`repeat_interleave`) ; une requête face à dix clés ; trois requêtes face à sept clés (masque en bas à droite) ; le futur qui ne change pas le passé ; ton code n'appelle pas `F.scaled_dot_product_attention` ; les erreurs.

### P17.8 — Générer avec un cache KV, identique au recalcul 🔨 ★★ ⏱️ 1 h
*P17 §3 · kata `katas/kv_cache.py` (`KVCache`, `generate`) · tests `tests/test_kv_cache.py`*

**Objectif** : écrire le cache et la boucle de génération, et prouver qu'ils ne changent rien au résultat.

**Critères de réussite** : les tests passent : le cache ajoute sur l'axe du temps et compte ses positions ; avec et sans cache, les mêmes tokens (glouton, deux tailles de batch et de prompt) et les mêmes tirages à graine égale ; les appels exacts (le prompt une fois, puis un token par appel, sans appel inutile à la fin ; sans cache, toute la séquence à chaque fois) ; `max_new_tokens = 0` ; les erreurs.

### P17.9 — Ce que rapporte le cache KV 📏 🔮 ★ ⏱️ 20 min
*P17 §3 · lab, étape F*

**Objectif** : prédire, puis mesurer, l'accélération du cache sur ton nano-LLM.

🔮 **Avant de lancer `bench_cache.py`**, écris dans ta feuille : (a) pour 240 nouveaux tokens après un prompt de 16, la génération avec cache sera-t-elle moins de 2 fois, de 2 à 10 fois, ou plus de 10 fois plus rapide que sans ? (b) quand le nombre de nouveaux tokens double, l'accélération est-elle multipliée par moins de 1,2 (presque la même), par 1,2 à 1,8 (elle grandit sans doubler), ou par 1,8 ou plus (elle double, ou davantage) ?

📏 Puis mesure (étape F), recopie le tableau, et explique l'écart à ta prédiction.

**Critères de réussite** : deux prédictions fermées écrites avant la mesure ; le tableau de ta machine ; une explication qui parle du coût d'un appel sans cache (combien de tokens traverse-t-il ?) et de ce qui reste fixe à chaque appel.

### P17.10 — FlashAttention : des tuiles et des accès mémoire 🧠 ★★ ⏱️ 25 min
*P17 §4*

**Objectif** : expliquer ce que FlashAttention change, et ce qu'elle ne change pas.

a) Une couche d'attention de 32 têtes de taille 128, sur 32 768 tokens, en float16 : quelle mémoire pour sa matrice de scores, écrite à la main ? Et avec FlashAttention ?

b) Quels trois nombres la softmax en ligne garde-t-elle par requête, et pourquoi faut-il les « corriger » quand un bloc apporte un score plus grand ? Pourquoi le résultat est-il exact, et pas une approximation ?

c) Vrai ou faux, justifie : « FlashAttention divise le nombre de FLOPs de l'attention ».

d) Tu entraînes en float16 sur une T4 avec `F.scaled_dot_product_attention(..., is_causal=True)` : quel backend tourne ? Et en bfloat16 ? Et sur une L4 ?

e) Dans le tableau de l'étape E (CPU), comment la mémoire de ta GQA écrite à la main évolue-t-elle quand T double ? et celle de SDPA ? Relie chaque tendance à une formule.

**Critères de réussite** : un nombre de gigaoctets en a) ; en d), un backend par cas, avec la raison (architecture sm, type).

### P17.11 — Mélange d'experts : paramètres totaux et actifs, équilibrage 🧠 ★★ ⏱️ 25 min
*P17 §5*

**Objectif** : compter un MoE et comprendre son équilibrage.

a) À partir du `config.json` de Qwen3-30B-A3B (P17.1 ; et vocabulaire 151 936, sorties non liées), compte ses paramètres **totaux** et **actifs** par token. Pour l'attention d'une couche : $\mathbf W_Q$ et $\mathbf W_O$ de $2\,048 \times 4\,096$, $\mathbf W_K$ et $\mathbf W_V$ de $2\,048 \times 512$ ; chaque expert est un SwiGLU de largeur 768 ; le routeur, une matrice $2\,048 \times 128$ ; on néglige les normalisations.

b) Quelle mémoire faut-il pour le servir en bfloat16 ? À quel modèle dense ressemble-t-il pour le calcul par token ?

c) Quatre tokens, quatre experts, top-1. Le routeur donne à chacun les probabilités $(0{,}7 ; 0{,}1 ; 0{,}1 ; 0{,}1)$, et tous vont donc à l'expert 0. Calcule la loss d'équilibrage. Que vaudrait-elle si chaque token allait à un expert différent, avec des probabilités uniformes ?

d) Pourquoi les comptes $f_e$ n'ont-ils pas de gradient, et par où la loss agit-elle ? Que fait DeepSeek-V3 à la place ?

e) Pourquoi un MoE est-il plus avantageux pour servir beaucoup d'utilisateurs à la fois que pour un seul ?

**Critères de réussite** : en a), deux nombres à 5 % près de 30,5 et 3,3 milliards, avec le détail ; en c), deux valeurs.

### P17.12 — Un routeur MoE top-k et sa loss d'équilibrage 🔨 ★★ ⏱️ 1 h
*P17 §5 · kata `katas/moe.py` (`route_top_k`, `load_balancing_loss`, `moe_forward`) · tests `tests/test_moe.py`*

**Objectif** : écrire le routage de Mixtral, sa loss d'équilibrage, et une couche MoE qui n'appelle chaque expert que sur ses tokens.

**Critères de réussite** : les tests passent : le routage à la main (ordre, poids renormalisés, types), des poids qui somment à 1, k = E ; la loss d'équilibrage uniforme (k), à la main, égale à celle de Mixtral dans transformers, et son gradient vers l'expert le plus chargé ; la couche égale à une boucle dense, chaque expert appelé une fois sur ses seuls tokens ; les erreurs.

### P17.13 — Entraîner le nano-LLM, et le prouver Llama 🧪 ★★ ⏱️ 2 h 10
*P17 §6 · lab, étapes A à D, et H (🚀 sur Kaggle)*

**Objectif** : entraîner un petit LLM au format de Llama, construit avec tes katas, et prouver son architecture.

**Critères de réussite** : les données préparées et vérifiées (étape B) ; la loss de départ proche de $\ln 4\,096$, puis une loss de validation sous 3 après le mode rapide (étape C) ; deux histoires générées avec ton `generate` (étape D) ; l'écart avec `LlamaForCausalLM` sous 1e-4, avec ta GQA et avec SDPA ; dans ta feuille, le tableau loss et perplexité par tranche de tokens et la vitesse de ta machine en tokens par seconde ; sur Kaggle (étape H), `RAPPORT_KAGGLE.md` rempli avec les sorties de ta session.

### P17.14 — Lois d'échelle : 6ND, Chinchilla et le sur-entraînement 🧠 ★★ ⏱️ 25 min
*P17 §7*

**Objectif** : faire les calculs de budget d'un entraînement.

a) Combien de FLOPs coûte l'entraînement du mode rapide du lab (4 230 400 paramètres hors embeddings, 3 297 280 tokens) ? Ta machine l'a fait en combien de secondes : quel débit en GFLOP/s ?

b) Selon la règle de Chinchilla, sur combien de tokens entraîner un modèle d'un milliard de paramètres ? Combien de FLOPs ? Combien de jours sur une T4 qui tiendrait 20 TFLOP/s ?

c) Llama 3 8B a été entraîné sur environ 15 000 milliards de tokens : combien de tokens par paramètre ? Pourquoi Meta s'écarte-t-il de Chinchilla ?

d) Pourquoi Kaplan et ses coauteurs comptent-ils les paramètres **sans** les embeddings ? Donne l'ordre de grandeur pour la plus petite taille du lab (S1 : 94 528 paramètres hors embeddings, $d = 64$, 4 096 tokens).

**Critères de réussite** : des nombres avec leurs unités en a) et b) ; en c), un argument de coût de service.

### P17.15 — Une mini loi d'échelle sur quatre tailles 📏 🔮 ★★ ⏱️ 30 min
*P17 §7 · lab, étape G*

**Objectif** : ajuster une loi de puissance, s'en servir pour prédire, et juger la prédiction.

🔮 **Pendant que `scaling.py` entraîne S4** (il vient d'afficher sa prédiction, tirée de S1 à S3), écris dans ta feuille : la loss mesurée de S4 sera-t-elle **au-dessus** de la prédiction de plus de 0,05, **en dessous** de plus de 0,05, ou **à moins de 0,05** ? Justifie en une phrase.

📏 Puis recopie le tableau des quatre tailles, l'exposant α, l'écart entre la prédiction et la mesure, et décris la figure `runs/scaling/scaling.png`.

**Critères de réussite** : une prédiction fermée écrite avant la fin de S4 ; le tableau ; une explication de l'écart qui cite au moins deux raisons de la fiche (§7, pièges).

### P17.16 — « Qu'est-ce qui a changé entre le Transformer de 2017 et un LLM de 2026 ? » 💼 ★★ ⏱️ 5 min
*P17 §1 à §5*

Réponds à voix haute, en 60 secondes, comme en entretien : cite au moins cinq changements, et pour chacun ce qu'il résout.

### P17.17 — « Combien de mémoire pour servir ce modèle à 100 utilisateurs ? » 💼 ★★ ⏱️ 5 min
*P17 §3*

Le recruteur précise : un modèle de 8 milliards de paramètres en bfloat16, 32 couches, 8 têtes de clés de taille 128, 8 000 tokens de contexte par utilisateur. Réponds en 60 secondes, avec le calcul.

### P17.18 — « Pourquoi les grands modèles ouverts sont-ils des mélanges d'experts ? » 💼 ★★ ⏱️ 5 min
*P17 §5, §7*

Réponds en 60 secondes : ce qu'un MoE gagne, ce qu'il coûte, et ce qu'il faut surveiller à l'entraînement.
