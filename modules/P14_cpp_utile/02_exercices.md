# P14 · Exercices

> Règle d'étude : **bloqué 15 minutes → indice 1 (`04_indices.md`) ; encore 5 minutes → indice 2, puis indice 3.** Les corrigés sont dans `05_solutions.md` : ouvre-les après avoir écrit ta réponse dans ta feuille (`mon_travail/P14_cpp_utile/06_mes_reponses.md`).
>
> Les katas (🔨) se font dans `mon_travail/P14_cpp_utile/katas/` (copiés par `python tools/start_module.py P14`) : ce sont des fichiers C++. Les tests les **compilent** en module Python avec pybind11 (quelques secondes à la première exécution), puis les comparent à NumPy :
>
> ```bash
> python -m pytest modules/P14_cpp_utile/tests/test_postprocess.py -q    # P14.5
> python -m pytest modules/P14_cpp_utile/tests/test_preprocess.py -q     # P14.6
> ```
>
> Une erreur de compilation s'affiche comme l'échec de **chaque** test (le même message, répété) : lis la première ligne `error:` (fiche §2). Si pytest s'arrête net sur `Fatal Python error: …`, ton C++ a fait planter le processus (fiche §6, pièges). Il faut `g++` (lab, étape A) et pybind11 (`requirements.txt`).

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P14.1 | Trois messages, trois étapes | 🧠 | ★ | 15 min |
| P14.2 | Lire du C++ : copies, références, durées de vie | 🧠 | ★★ | 30 min |
| P14.3 | La mémoire d'une image et d'une matrice | 🧠 | ★★ | 15 min |
| P14.4 | Lire un CMakeLists, un binding et un appel d'ONNX Runtime | 🧠 | ★★ | 25 min |
| P14.5 | Softmax et top-k en C++, pour Python | 🔨 | ★★ | 1 h 30 |
| P14.6 | Réduire une image de caméra en C++, à parité avec NumPy | 🔨 | ★★ | 1 h |
| P14.7 | Trois bugs que le compilateur laisse passer | 🐛 | ★★ | 35 min |
| P14.8 | TriVision en C++ contre Python | 🧪 📏 🔮 | ★★ | 2 h 45 |
| P14.9 | « Pourquoi écrire du C++, si Python appelle déjà du C++ ? » | 💼 | ★★ | 5 min |
| P14.10 | « Comment faire tourner un modèle sur une machine sans Python ? » | 💼 | ★★ | 5 min |

---

### P14.1 — Trois messages, trois étapes 🧠 ★ ⏱️ 15 min
*P14 §2*

a) Pour chacun de ces messages réels, dis à quelle étape il se produit (compilation, édition de liens, chargement au lancement, ou aucune : le programme tourne), et comment le corriger :

1. `e1_undeclared.cpp:6:16: error: 'mean' was not declared in this scope`
2. ``s6_ort.cpp:(.text…+0x44): undefined reference to `OrtGetApiBase'`` (on a compilé un programme qui utilise ONNX Runtime avec `g++ -std=c++20 -O2 -I$ORT/include s6_ort.cpp -o s6`)
3. `./trivision_infer: error while loading shared libraries: libonnxruntime.so.1: cannot open shared object file: No such file or directory`
4. Le programme affiche `memory for a batch of 1000 images: -1935671296 bytes`, puis se termine avec le code 0.

b) Tu compiles `g++ -std=c++20 -c main.cpp`, puis `g++ main.o -o app`, et l'édition de liens échoue sur `undefined reference to mean(...)`. Que montrerait `nm -C main.o | grep mean` ? Qu'est-ce qui manque à la deuxième commande ?

c) Pourquoi le message 2 cite-t-il `OrtGetApiBase`, une fonction que le programme n'appelle nulle part lui-même ?

d) Pour le message 3, donne deux corrections : une qui vaut pour une seule commande, une qui est écrite dans le programme. Laquelle choisirais-tu pour un programme installé sur le PC industriel de TriVision, et pourquoi ?

### P14.2 — Lire du C++ : copies, références, durées de vie 🧠 ★★ ⏱️ 30 min
*P14 §3*

```cpp
#include <iostream>
#include <memory>
#include <vector>

struct Tensor {
  std::vector<float> data;
  explicit Tensor(std::size_t n) : data(n) {}
};

float sum(std::vector<float> v) {
  float total = 0.0f;
  for (float x : v) total += x;
  return total;
}
void scale(std::vector<float>& v, float k) {
  for (float& x : v) x *= k;
}
const float& first(const std::vector<float>& v) { return v[0]; }

int main() {
  std::vector<float> pixels(589824, 1.0f);
  std::cout << sum(pixels) << "\n";       // 1
  scale(pixels, 0.5f);                    // 2
  std::cout << pixels[0] << "\n";
  const float& p0 = first(pixels);        // 3
  pixels.push_back(2.0f);                 // 4
  std::cout << p0 << "\n";                // 5
  auto t = std::make_unique<Tensor>(10);  // 6
  auto u = std::move(t);                  // 7
  std::cout << u->data.size() << " " << (t == nullptr) << "\n";  // 8
  return 0;
}
```

`std::vector<float> pixels(589824, 1.0f)` crée 589 824 floats valant 1,0 ; `explicit` empêche une conversion automatique d'un nombre en `Tensor` (sans effet sur la suite).

a) Combien d'octets la ligne 1 copie-t-elle, et pourquoi ? Réécris la signature de `sum` pour ne rien copier, de deux façons (une référence constante, une `std::span`).
b) Que vaut `pixels[0]` après la ligne 2 ? Qu'est-ce qui changerait si `scale` recevait `std::vector<float> v` ?
c) La ligne 5 est-elle correcte ? Explique ce que fait la ligne 4 à la mémoire de `pixels`, et corrige la ligne 3.
d) Qu'affiche la ligne 8 ? Que se passerait-il si elle affichait `t->data.size()` ?
e) À quel moment le `Tensor` créé à la ligne 6 est-il détruit, et par qui ?
f) Compilé avec `-Wall -Wextra`, ce programme ne donne **aucun** avertissement. Avec quelle option de compilation trouverais-tu le problème de la ligne 5, et quel genre d'erreur signalerait-elle, en tes mots ?

### P14.3 — La mémoire d'une image et d'une matrice 🧠 ★★ ⏱️ 15 min
*P14 §5 et §6 ; P07 §1 ; workbookIA §23.5.1*

a) `a = np.arange(6, dtype=np.float32).reshape(2, 3)`. Dans quel ordre les six valeurs sont-elles rangées en mémoire ? Et pour `a.T`, sans copie (`np.shares_memory(a, a.T)` vaut `True`) ?
b) Un programme C++ reçoit l'adresse des données de `a` et en fait une `Eigen::Map<Eigen::MatrixXf>(adresse, 2, 3)`. Quelle matrice lit-il ? Même question avec `Eigen::RowMajor`.
c) Une fonction pybind11 déclare son paramètre `py::array_t<float> x` (sans `c_style`), lit `x.data()[i * cols + j]`, et reçoit `a.T` (forme (3, 2)). Que lit-elle à la place de `a.T[1, 0]` ? Que change `py::array::c_style` ?
d) Une image de caméra est un tableau (H, W, 3) en ordre C (format HWC : *height, width, channels*) ; le modèle attend (3, H, W) (format CHW). Écris l'indice, dans le tableau à une dimension, de la valeur du canal c au pixel (y, x), dans chacun des deux formats.
e) Combien d'octets pèse une image 384 × 512 × 3 en `uint8` ? Et sa version réduite 3 × 96 × 128 ? Et la même réduite en `float32` ?

### P14.4 — Lire un CMakeLists, un binding et un appel d'ONNX Runtime 🧠 ★★ ⏱️ 25 min
*P14 §4, §6 et §7*

a) Ce `CMakeLists.txt` configure sans erreur, mais `cmake --build build` échoue. À quelle étape, avec quel genre de message, et quelle ligne manque-t-il ?

```cmake
cmake_minimum_required(VERSION 3.25...4.2)
project(infer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(ORT "$ENV{HOME}/opt/onnxruntime-1.32.0")
add_executable(infer infer.cpp)
target_include_directories(infer PRIVATE "${ORT}/include")
```

b) Un collègue mesure son programme : 600 ms pour un produit de matrices que toi, avec le même code, mesures en quelques millisecondes. `build/CMakeCache.txt` contient `CMAKE_BUILD_TYPE:STRING=Debug`. Explique, et donne deux corrections.
c) Un module déclare `m.def("top_k", &top_k);` (sans `py::arg`). L'appel `top_k(x, 3)` marche-t-il ? Et `top_k(x, k=3)` ? Que faut-il ajouter ?
d) Une fonction déclarée `void f(py::array_t<float, py::array::c_style | py::array::forcecast> x)` reçoit `np.zeros((1000, 1000))[:, ::2]` (des `float64`, une vue non contiguë). Que fait pybind11 avant d'appeler `f` ? Combien d'octets cela coûte-t-il ?
e) Qu'est-ce qui ne va pas dans cette fonction ? Corrige-la.

```cpp
Ort::Value make_input(const std::vector<std::uint8_t>& frame, const Ort::MemoryInfo& memory,
                      const std::array<std::int64_t, 4>& shape) {
  std::vector<std::uint8_t> chw = trivision::box_downscale(frame, 384, 512, 4);
  return Ort::Value::CreateTensor<std::uint8_t>(memory, chw.data(), chw.size(),
                                                shape.data(), shape.size());
}
```

f) Le même modèle, la même image : ONNX Runtime pour Python et ONNX Runtime en C++ rendent-ils des logits identiques au bit près ? Donne une condition pour que ce soit vrai, et un réglage qui pourrait le rendre faux.

### P14.5 — Softmax et top-k en C++, pour Python 🔨 ★★ ⏱️ 1 h 30
*P14 §3 et §6 · kata `katas/postprocess.cpp` · tests `tests/test_postprocess.py`*

Après le modèle, il reste à transformer les logits en probabilités et à garder les meilleures classes. Écris, en C++, les deux fonctions de `postprocess.cpp`, et expose-les à Python avec pybind11 :

- `softmax(logits)` : la softmax de chaque ligne d'un tableau (n, c), numériquement stable (des logits de 1000 ne doivent pas donner d'infini), dans un **nouveau** tableau `float32` de même forme ; une erreur `ValueError` si le tableau n'a pas deux dimensions ou n'a aucune colonne ;
- `top_k(scores, k)` : un tuple `(indices, valeurs)`, de formes (n, k), `int64` et `float32`, chaque ligne triée par valeur décroissante, les égalités départagées par le plus petit indice ; `ValueError` si `k` n'est pas entre 1 et c ;
- la ligne `m.def` de `top_k`, avec les noms d'arguments `scores` et `k` (celle de `softmax` est donnée en exemple).

La docstring de chaque fonction fixe le contrat. Les tests comparent à SciPy (`scipy.special.softmax`) et à NumPy (`np.argsort(-x, kind="stable")`), sur des cas normaux, des logits extrêmes, des tableaux `float64` et non contigus, et les erreurs. Tant qu'une fonction lève `not implemented`, ses tests s'affichent ⏳.

### P14.6 — Réduire une image de caméra en C++, à parité avec NumPy 🔨 ★★ ⏱️ 1 h
*P14 §3, §6 et §7 · kata `katas/preprocess.hpp` · tests `tests/test_preprocess.py`*

La caméra de TriVision envoie des images 384 × 512 en RGB, pixel après pixel (HWC) ; le modèle de P11 attend 3 × 96 × 128 en `uint8`, plan après plan (CHW). Écris `trivision::box_downscale(frame, height, width, factor)` : chaque valeur de sortie est la **moyenne** du bloc `factor × factor` qu'elle couvre, dans le même canal, arrondie à l'entier le plus proche (les moitiés vers le haut), calculée **en entiers** ; la sortie est un nouveau `std::vector<std::uint8_t>` rangé en (3, H/f, W/f). Les arguments invalides (facteur < 1, taille nulle, taille non multiple du facteur, nombre d'octets faux) lèvent `std::invalid_argument`.

C'est un en-tête (`.hpp`), sans pybind11 : les tests l'incluent dans un petit module Python (`tests/preprocess_bindings.cpp`) pour le comparer à NumPy **à l'octet près**, et le programme C++ du lab (étape G) l'inclut tel quel. Ton kata sert donc deux fois.

### P14.7 — Trois bugs que le compilateur laisse passer 🐛 ★★ ⏱️ 35 min
*P14 §3 · lab, étape D*

`lab/bug_hunt.cpp` compile sans un avertissement et affiche trois nombres plausibles. Deux sont faux, un est juste par hasard. Compile-le avec les sanitizers, lis chaque rapport, corrige le bug qu'il désigne, recommence. **Critère de réussite** : construit avec `-DSANITIZE=ON`, le programme ne produit plus aucun rapport et affiche exactement les trois lignes attendues, écrites en tête du fichier. Le déroulé est dans `03_lab.md`, étape D.

### P14.8 — TriVision en C++ contre Python 🧪 📏 🔮 ★★ ⏱️ 2 h 45
*P14 §2 à §7 · `03_lab.md`, étapes A à C et E à I*

Installe la chaîne de compilation et ONNX Runtime en C++, construis le kit avec CMake, mesure trois produits de matrices (boucles, Eigen, NumPy), puis fais tourner le modèle de P11 sur les 378 images de validation, en Python puis en C++ avec ton prétraitement (P14.6), et compare : mêmes classes ? même latence ? même mémoire ? Chaque 🔮 se note **avant** la mesure ; le tableau 📏 de l'étape H va dans ta feuille avec ta conclusion.

### P14.9 — « Pourquoi écrire du C++, si Python appelle déjà du C++ ? » 💼 ★★ ⏱️ 5 min
*P14 §1 et §7*

Réponds en 60 secondes, à voix haute, avec un exemple chiffré tiré de ton lab. Puis réponds aux relances du corrigé.

### P14.10 — « Comment faire tourner un modèle sur une machine sans Python ? » 💼 ★★ ⏱️ 5 min
*P14 §7*

Réponds en 60 secondes, à voix haute : les étapes, ce qu'on vérifie, ce qui peut casser. Puis réponds aux relances du corrigé.
