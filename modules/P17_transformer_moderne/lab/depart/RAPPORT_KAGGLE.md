# Le NanoLLM sur une T4 de Kaggle — mes résultats (P17, étape H)

> Modèle à remplir. Chaque chiffre vient d'une sortie réelle de ta session Kaggle (copie les lignes utiles en dessous de chaque tableau).

**Date, session** : …  ·  **GPU** (première ligne de `sdpa_gpu_bench.py`) : …  ·  **torch** : …

## L'entraînement

| | étape C (homelab, mode rapide) | étape H (T4) |
|---|---|---|
| paramètres hors embeddings | 4 230 400 | … |
| tokens vus | 3 297 280 | … |
| durée | … s | … s |
| tokens par seconde | … | … |
| loss de validation finale | … | … |
| perplexité finale | … | … |

Ce que gagne le grand modèle, en une phrase (et à quel coût en temps) : …

## Deux histoires (`sample.py runs/t4`)

```text
(colle ici)
```

Ce qui s'est amélioré par rapport à l'étape D : …

## Les backends de SDPA sur la T4 (`sdpa_gpu_bench.py`)

```text
(colle ici la sortie)
```

- La ligne `flash` : refusée ? avec quel message ?
- `efficient` contre `math` : temps et mémoire à T = 8 192 ; comment chacun évolue quand T double : …
