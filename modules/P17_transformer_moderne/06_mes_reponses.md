# P17 · Mes réponses

> Ta copie personnelle (`mon_travail/P17_transformer_moderne/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`. Note chaque 🔮 **avant** la mesure.

## P17.1 — Du GPT-2 au LLM de 2026 : lire trois `config.json`

a)
1.
2.
3.
4.
5.
6.

b) Table des tokens : … · par couche : attention … + MLP … + normalisations … = … · 30 couches : … · total : …

c)
d) SmolLM2-135M : … · Qwen3-30B-A3B : …
e)

## P17.2 — RMSNorm, comparé à `torch.nn.RMSNorm`

Tests : … / … · Ce qui m'a bloqué :

## P17.3 — SwiGLU, et la largeur qui garde le budget

Tests : … / … · Ce qui m'a bloqué :

## P17.4 — RoPE : angles, conventions et contextes longs

a) θ = (… ; … ; … ; …) ; angles à la position 3 : (… ; … ; … ; …)
b) « rotate half » : … · paires voisines : …
c)
d) Symptôme : … · remède :
e)

## P17.5 — RoPE et sa propriété de position relative

Tests : … / … · Ce qui m'a bloqué :

## P17.6 — La mémoire du KV cache, et ce que gagne la GQA

a) Par token : … · 8 192 tokens : … · comparé aux poids :
b) Tokens : … · conversations : … · en MHA : …
c)
d)

## P17.7 — L'attention groupée, comparée à l'attention de référence

Tests : … / … · Ce qui m'a bloqué :

## P17.8 — Générer avec un cache KV, identique au recalcul

Tests : … / … · Ce qui m'a bloqué :

## P17.9 — Ce que rapporte le cache KV

🔮 (avant la mesure) (a) : … · (b) : …

📏 Mon tableau (`bench_cache.py`, ma machine : …) :

| nouveaux tokens | sans cache (s) | avec cache (s) | accélération | mêmes tokens |
|---|---|---|---|---|
| 32 | | | | |
| 64 | | | | |
| 128 | | | | |
| 240 | | | | |

Explication de l'écart à ma prédiction :

## P17.10 — FlashAttention : des tuiles et des accès mémoire

a) Écrite à la main : … · avec FlashAttention : …
b)
c)
d) T4, float16 : … · T4, bfloat16 : … · L4 : …
e)

## P17.11 — Mélange d'experts : paramètres totaux et actifs, équilibrage

a) Totaux : … · actifs : …
b)
c) Tous vers l'expert 0 : … · uniforme : …
d)
e)

## P17.12 — Un routeur MoE top-k et sa loss d'équilibrage

Tests : … / … · Ce qui m'a bloqué :

## P17.13 — Entraîner le nano-LLM, et le prouver Llama

Loss attendue à l'étape 0 (avant de lancer) : …

| tokens | loss de validation | perplexité |
|---|---|---|
| 0 | | |
| ~400 000 | | |
| ~1 600 000 | | |
| 3 297 280 | | |

Vitesse (tokens par seconde) : … · durée : …

Deux histoires :

```text
```

`check_llama.py` : écart avec ma GQA … ; avec SDPA …

Ce que le modèle sait faire : … · ce qu'il ne sait pas encore : …

## P17.14 — Lois d'échelle : 6ND, Chinchilla et le sur-entraînement

a) FLOPs : … · durée : … · débit : … GFLOP/s
b) Tokens : … · FLOPs : … · jours : …
c)
d)

## P17.15 — Une mini loi d'échelle sur quatre tailles

🔮 (avant la fin de S4) prédiction affichée : … · ma réponse (au-dessus, en dessous, à moins de 0,05) : … · pourquoi :

📏

| taille | N (hors embeddings) | loss de validation | perplexité | secondes |
|---|---|---|---|---|
| S1 | | | | |
| S2 | | | | |
| S3 | | | | |
| S4 | | | | |

α (S1 à S3) : … · α (les quatre) : … · écart prédiction − mesure : …

Ce que montre la figure, et deux raisons de l'écart :

## P17.16 — « Qu'est-ce qui a changé entre le Transformer de 2017 et un LLM de 2026 ? »

Mes points (puis enregistre-toi 60 s) :

## P17.17 — « Combien de mémoire pour servir ce modèle à 100 utilisateurs ? »

Mon calcul :

## P17.18 — « Pourquoi les grands modèles ouverts sont-ils des mélanges d'experts ? »

Mes points :
