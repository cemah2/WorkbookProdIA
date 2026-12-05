# P14 · Mes réponses

> Ta copie personnelle (`mon_travail/P14_cpp_utile/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`. Note chaque 🔮 **avant** la mesure.

## P14.1 — Trois messages, trois étapes

a)

| message | étape | correction |
|---|---|---|
| 1. `'mean' was not declared in this scope` | | |
| 2. ``undefined reference to `OrtGetApiBase'`` | | |
| 3. `error while loading shared libraries: libonnxruntime.so.1…` | | |
| 4. `-1935671296 bytes`, code 0 | | |

b) `nm -C main.o | grep mean` afficherait : … ; il manque : …
c)
d) Pour une commande : … ; écrit dans le programme : … ; mon choix pour le PC de TriVision : … parce que …

## P14.2 — Lire du C++ : copies, références, durées de vie

a) Octets copiés : … ; deux signatures sans copie :
```cpp

```
b) `pixels[0]` = … ; avec un passage par valeur : …
c)
d) La ligne 8 affiche : … ; avec `t->data.size()` : …
e)
f) Option : … ; elle dirait : …

## P14.3 — La mémoire d'une image et d'une matrice

a) `a` en mémoire : … ; `a.T` : …
b) Sans `RowMajor` : … ; avec : …
c) Elle lit … au lieu de … ; avec `c_style` : …
d) HWC : indice = … ; CHW : indice = …
e) … octets ; … octets ; … octets

## P14.4 — Lire un CMakeLists, un binding et un appel d'ONNX Runtime

a) Étape : … ; message : … ; ligne manquante :
```cmake

```
b)
c) `top_k(x, 3)` : … ; `top_k(x, k=3)` : … ; à ajouter : …
d)
e)
```cpp

```
f)

## P14.5 — Softmax et top-k en C++, pour Python

Les tests : `python -m pytest modules/P14_cpp_utile/tests/test_postprocess.py -q` → … réussis.
Ce qui m'a bloqué, et comment je l'ai résolu :

## P14.6 — Réduire une image de caméra en C++, à parité avec NumPy

Les tests : `python -m pytest modules/P14_cpp_utile/tests/test_preprocess.py -q` → … réussis.
L'ordre de mes vérifications, et pourquoi :

## P14.7 — Trois bugs que le compilateur laisse passer

| bug | première ligne du rapport | ligne fautive | correction | pourquoi rien sans sanitizer |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |

Sortie finale (sous `build-asan`, sans aucun rapport) :
```text

```

## P14.8 — TriVision en C++ contre Python

**A.** Versions : g++ … ; cmake … ; pybind11 … ; `get_onnxruntime.py` : …
**B.** Chaque message et son étape :
**C.** Les quatre cibles et leurs bibliothèques : … ; la ligne du rpath : … ; `ldd` : … ; `SANITIZE` : …

**E1. 🔮 (avant)** (a) Eigen / `naive ijk` : … fois (b) … (c) …

| | `naive ijk` (ms) | `naive ikj` (ms) | Eigen (ms) | NumPy (ms) |
|---|---|---|---|---|
| mesure 1 | | | | |
| mesure 2 | | | | |

Écarts avec mes prédictions, et pourquoi :

**F2. 🔮 (avant)** (a) … (b) …
Mesures : Pillow … (…/378) ; blocs … (…/378) ; `preprocess` NumPy … ms, Pillow … ms.

**G1. 🔮 (avant)** (a) … (b) … (c) …
Mesures : `compare.py` blocs : … ; Pillow : …

**H1. 🔮 (avant)** (a) … (b) … (c) … (d) …

| variante | fils | `preprocess` p50 (ms) | `inference` p50 (ms) | `total` p50 (ms) | démarrage (s) | mémoire de pointe (Mo) |
|---|---|---|---|---|---|---|
| C++ | 1 | | | | | |
| Python, NumPy | 1 | | | | | |
| Python, `fastprep` | 1 | | | | | |
| C++ | | | | | | |
| Python, NumPy | | | | | | |
| Python, `fastprep` | | | | | | |

D'où vient l'écart de latence totale : …
Ce que gagne un programme tout en C++, que ne donne pas `--preprocess cpp` : …
**Ma conclusion** (3 lignes) :

## P14.9 — « Pourquoi écrire du C++, si Python appelle déjà du C++ ? »

Mes points (avec un chiffre de mon lab) :

## P14.10 — « Comment faire tourner un modèle sur une machine sans Python ? »

Mes points :
