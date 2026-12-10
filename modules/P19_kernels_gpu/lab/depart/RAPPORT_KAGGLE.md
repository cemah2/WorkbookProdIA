# Mes kernels sur une T4 de Kaggle — mes résultats (P19, étape F)

> Modèle à remplir sur la VM `dev` (lab, étape G), à partir des sorties de ta session Kaggle gardées à l'étape F6 : chaque chiffre vient d'une sortie réelle ; colle les lignes utiles sous chaque tableau. Les prédictions 🔮 (section 3) s'écrivent **avant** d'ouvrir Kaggle.

**Date** : …  ·  **GPU** : …  ·  **torch** : …  ·  **triton** : …  ·  **nvcc** : …

## 1. Les tests de mes katas, sur le GPU

```text
(colle ici la dernière ligne de pytest : « N passed … »)
```

Un test qui passait sur le CPU (interpréteur) et échoue sur le GPU ? Lequel, et pourquoi : …

## 2. Les trois kernels CUDA (`run_cuda.py`)

| kernel | registres par thread (ptxas) | mémoire partagée (octets) | résultat (OK ?) | temps | GB/s ou TFLOPS | PyTorch |
|---|---|---|---|---|---|---|
| `vector_add` | … | … | … | … ms | … GB/s | … ms |
| `softmax_rows` | … | … | … | … ms | … GB/s | … ms |
| `matmul_tiled` | … | … | … | … ms | … TFLOPS | … TFLOPS |

```text
(colle ici la sortie)
```

Ce que coûte à `softmax_rows` de lire chaque ligne trois fois : …

## 3. 🔮 P19.8 — Mon softmax fusionné contre PyTorch (`bench_softmax.py`)

**Mes prédictions, écrites avant de lancer** (float32, 4 096 lignes) :

| question | ma prédiction | mesure |
|---|---|---|
| a. `fused` contre `naive`, à 4 096 colonnes : combien de fois plus rapide ? | … | … |
| b. bande passante utile de `fused` à 4 096 colonnes, en % des 320 Go/s | … % | … % |
| c. `torch` contre `fused` à 4 096 colonnes : lequel gagne, de combien ? | … | … |
| d. à 16 384 colonnes : `online` contre `fused` | … | … |

```text
(colle ici les deux tableaux, float32 puis float16)
```

Où mes prédictions se sont trompées, et pourquoi (deux ou trois phrases) : …

## 4. Le produit de matrices (`bench_matmul.py`)

```text
(colle ici la sortie, float16 puis float32)
```

- Ma meilleure configuration de tuiles, en float16 : … TFLOPS, soit … % de cuBLAS.
- Le même écart en float32 : … % de cuBLAS.
- Pourquoi l'écart n'est pas le même dans les deux types (étape D : `inspect_kernel.py matmul --fp16 --count`) : …

## 5. Le code Triton écrit par `torch.compile` (`fusion.py`)

| fonction | eager (ms) | compilé (ms) | accélération | sur le CPU (étape C) |
|---|---|---|---|---|
| `bias_gelu` | … | … | … × | … × |
| `softmax_naive` | … | … | … × | … × |
| `softmax` | … | … | … × | … × |

```text
(colle ici les 20 premières lignes du kernel généré pour softmax_naive)
```

Trois choses que je reconnais dans ce code (programme, masque, réduction…) : …
