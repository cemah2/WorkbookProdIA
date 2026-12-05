# P14 · Solutions

> À ouvrir **après** avoir écrit ta réponse. Les sorties citées sont réelles (machine de génération : 2 vCPU, Xeon à 2,1 GHz, Ubuntu 24.04, g++ 13.3 ; `solutions/lab/references_generation.txt`).

### P14.1 — Trois messages, trois étapes

**Démarche** : situer chaque message dans le schéma de la fiche §2 (compiler, lier, charger), puis chercher ce qui manque à cette étape.

a)

| message | étape | correction |
|---|---|---|
| 1. `'mean' was not declared in this scope` | **compilation** : le compilateur lit `main.cpp` et ne connaît pas `mean` | inclure l'en-tête qui la déclare (`#include "stats.hpp"`) |
| 2. ``undefined reference to `OrtGetApiBase'`` | **édition de liens** : le code compile, la définition manque | lier la bibliothèque : `-L$ORT/lib -lonnxruntime` (en CMake : `target_link_libraries`) |
| 3. `error while loading shared libraries: libonnxruntime.so.1…` | **chargement**, au lancement : le programme est construit | rpath (`-Wl,-rpath,$ORT/lib`), ou `LD_LIBRARY_PATH` |
| 4. `-1935671296 bytes`, code 0 | **aucune** : le programme tourne, c'est un comportement indéfini (débordement d'un `int`) | `std::int64_t` dès le premier facteur ; UBSan le signale (P14.7) |

b) `                 U mean(std::vector<double, std::allocator<double> > const&)` : `main.o` utilise `mean` sans la définir. Il manque `stats.o` (ou `stats.cpp`) à la commande : `g++ main.o stats.o -o app`.

c) L'API C++ d'ONNX Runtime est une couche d'**en-têtes** au-dessus de l'API C (fiche §7). Chaque objet `Ort::` appelle les fonctions de la bibliothèque à travers une table que rend `OrtGetApiBase()`, la seule fonction que la bibliothèque exporte pour cela. Ce code est dans les en-têtes, donc compilé **dans ton programme** : le message réel situe l'appel dans `Ort::detail::Global::Api(OrtApi const*)` et `Ort::detail::OrtRelease(OrtEnv*)`, des fonctions des en-têtes.

d) Pour une commande : `LD_LIBRARY_PATH=~/opt/onnxruntime-1.32.0/lib ./trivision_infer …`. Écrit dans le programme : le rpath, à l'édition de liens (`-Wl,-rpath,…` ; CMake le fait). Pour le PC industriel : le rpath, ou mieux, la bibliothèque **à côté** du programme avec un rpath `$ORIGIN` : rien à régler sur la machine, rien à oublier au redémarrage ; une variable d'environnement se perd (un autre shell, un service système qui ne la lit pas).

**Erreurs fréquentes** : corriger le code pour une erreur de liaison ; croire qu'un programme qui « marche » (code 0) est juste. **Variante** : `ldd` liste aussi ce qui est trouvé ; `readelf -d programme | grep PATH` montre le rpath écrit (`RUNPATH`).

### P14.2 — Lire du C++ : copies, références, durées de vie

**Démarche** : pour chaque ligne, qui possède la mémoire, est-elle copiée, existe-t-elle encore. Le programme réel (`e3_read.cpp`) affiche :

```text
589824
0.5
1.63195e-09
10 1
```

a) 589 824 × 4 = **2 359 296 octets** (2,4 Mo), plus une allocation et une libération : `sum` reçoit le vecteur **par valeur**. Sans copie : `float sum(const std::vector<float>& v)` ou `float sum(std::span<const float> v)` (la seconde accepte aussi un `std::array` ou un morceau de tableau).

b) `pixels[0]` vaut **0,5** : `scale` reçoit une référence et modifie l'original. Par valeur, elle modifierait une copie, détruite à sa sortie ; `pixels[0]` resterait à 1.

c) **Non**. `p0` est une référence vers `pixels[0]`. Le vecteur a été créé avec 589 824 éléments et pas de place en plus : `push_back` alloue une nouvelle zone, y déplace tout, et **rend l'ancienne**. `p0` désigne alors une mémoire rendue : la ligne 5 affiche n'importe quoi (`1.63195e-09` ici, au lieu de 0,5). Correction : copier la valeur, `const float p0 = first(pixels);` (ou garder l'indice 0 et relire `pixels[0]`).

d) `10 1` : `u` possède le `Tensor` (10 floats) ; `t`, vidé par `std::move`, vaut `nullptr` (`t == nullptr` s'affiche `1`, vrai). `t->data.size()` déréférencerait un pointeur nul : comportement indéfini, en pratique `Segmentation fault`.

e) À l'accolade fermante de `main`, par le destructeur de `u` (le `unique_ptr`), qui détruit le `Tensor`, dont le destructeur libère son `std::vector`. Personne n'écrit `delete`.

f) `-fsanitize=address` (ASan). Rapport réel :

```text
==217==ERROR: AddressSanitizer: heap-use-after-free on address 0x7ff3a35bf800 at pc 0x55f2697d820c bp 0x7ffdebc057f0 sp 0x7ffdebc057e0
    #0 0x55f2697d820b in main /tmp/p14gen/snip/e3_read.cpp:27
0x7ff3a35bf800 is located 0 bytes inside of 2359296-byte region [0x7ff3a35bf800,0x7ff3a37ff800)
```

La ligne 27 est `std::cout << p0` ; la zone rendue fait 2 359 296 octets : l'ancien tableau de `pixels`.

**Erreurs fréquentes** : penser qu'une référence « garde » l'objet en vie (c'est faux en C++) ; confondre `std::move` (un transfert) et une copie. **Variante** : `pixels.reserve(pixels.size() + 1)` avant de prendre la référence éviterait le déplacement, mais rend le code fragile : la règle reste de ne pas garder de référence dans un vecteur qui grandit.

### P14.3 — La mémoire d'une image et d'une matrice

a) `a` : `0 1 2 3 4 5` (ligne après ligne). `a.T` : **la même mémoire**, `0 1 2 3 4 5` ; seule la lecture change : forme (3, 2), pas de (4, 12) octets (avancer d'une ligne de `a.T` = un `float`, d'une colonne = une ligne de `a`). `a.T` n'est pas contigu en ordre C.

b) `Map<MatrixXf>` lit par colonnes : colonne 0 = (0, 1), colonne 1 = (2, 3), colonne 2 = (4, 5), donc `[[0, 2, 4], [1, 3, 5]]` ; avec `RowMajor` : `[[0, 1, 2], [3, 4, 5]]`, c'est-à-dire `a`. Même phénomène que l'exemple de la fiche §5.

c) `a.T[1, 0]` vaut `a[0, 1]` = **1**. La fonction calcule l'indice `1 × 2 + 0 = 2` dans la mémoire de `a`, et lit **2**. Avec `c_style`, pybind11 passe une copie contiguë de `a.T` (rangée `0 3 1 4 2 5`) : l'indice 2 donne bien 1. Sans `c_style`, il faut suivre les pas (`unchecked`, ou `x.strides()`).

d) HWC : `(y * W + x) * 3 + c`. CHW : `(c * H + y) * W + x`. Ce sont les deux formules du kata P14.6 (avec les dimensions de sortie pour CHW).

e) 384 × 512 × 3 = **589 824 octets** (576 Kio) ; 3 × 96 × 128 = **36 864 octets** ; en `float32`, quatre fois plus : **147 456 octets**. Le fichier des 378 images du lab fait donc 378 × 589 824 = 223 Mo (lab, étape F).

### P14.4 — Lire un CMakeLists, un binding et un appel d'ONNX Runtime

a) À l'**édition de liens** : les en-têtes suffisent à compiler, mais rien ne fournit les fonctions de la bibliothèque. Message réel :

```text
[100%] Linking CXX executable infer
/usr/bin/ld: CMakeFiles/infer.dir/infer.cpp.o: in function `Ort::detail::Global::DefaultInit()':
infer.cpp:(.text…+0x9): undefined reference to `OrtGetApiBase'
```

Il manque `target_link_libraries(infer PRIVATE "${ORT}/lib/libonnxruntime.so")`. Avec cette ligne, la construction réussit, et CMake écrit aussi le dossier de la bibliothèque dans le rpath du programme construit (vérifié : `RUNPATH [/…/onnxruntime-1.32.0/lib]`), sans autre réglage.

b) Le dossier `build/` a été configuré en Debug : `-O0`, pas d'optimisation, et le réglage est **mémorisé** dans le cache. Le lab le mesure : 602 ms pour les boucles `ijk` en Debug contre 151 en Release, et 567 ms contre 12,5 pour Eigen. Corrections : reconfigurer avec `-DCMAKE_BUILD_TYPE=Release` (en effaçant `build/`, ou dans un autre dossier), et garder un dossier par configuration (`build`, `build-debug`).

c) `top_k(x, 3)` marche (les arguments par position). `top_k(x, k=3)` lève `TypeError: top_k(): incompatible function arguments` : sans `py::arg`, pybind11 ne connaît pas les noms (il les appelle `arg0`, `arg1`). À ajouter : `py::arg("scores"), py::arg("k")` dans le `m.def`.

d) pybind11 convertit le tableau en un **nouveau** tableau `float32` contigu (`forcecast` pour le type, `c_style` pour l'ordre), en une seule copie : 1 000 × 500 valeurs × 4 octets = **2 000 000 octets** (2 Mo), plus le temps de les écrire. `f` reçoit ce tableau temporaire ; si elle l'écrivait, l'original ne changerait pas.

e) `chw` est une variable locale : elle est détruite au `return`, et le tenseur rendu pointe vers une mémoire rendue (`CreateTensor` ne copie pas, fiche §7). Le modèle lira n'importe quoi, ou le programme plantera. Deux corrections :

```cpp
// 1. the caller owns the memory, and keeps it alive until session.Run() returns
Ort::Value make_input(std::vector<std::uint8_t>& chw, const Ort::MemoryInfo& memory,
                      const std::array<std::int64_t, 4>& shape) {
  return Ort::Value::CreateTensor<std::uint8_t>(memory, chw.data(), chw.size(),
                                                shape.data(), shape.size());
}

// 2. the tensor owns its memory; one copy
Ort::Value make_input(const std::vector<std::uint8_t>& frame,
                      const std::array<std::int64_t, 4>& shape) {
  Ort::AllocatorWithDefaultOptions allocator;
  Ort::Value input = Ort::Value::CreateTensor<std::uint8_t>(allocator, shape.data(), shape.size());
  std::vector<std::uint8_t> chw = trivision::box_downscale(frame, 384, 512, 4);
  std::copy(chw.begin(), chw.end(), input.GetTensorMutableData<std::uint8_t>());
  return input;
}
```

f) Identiques si : mêmes octets d'entrée, même bibliothèque (même version), mêmes options (nombre de fils, niveau d'optimisation), même processeur. C'est ce que mesure le lab (étape G : écart **0** sur 378 images). Un autre nombre de fils (`--threads`) peut changer l'ordre des additions, donc les derniers chiffres ; un autre processeur (AVX-512 ou non) aussi, car ONNX Runtime choisit ses noyaux de calcul au lancement. À noter : la bibliothèque du paquet Python et celle du paquet NuGet sont deux fichiers différents (empreintes différentes), de la même version ; le lab montre qu'ils calculent ici exactement pareil.

### P14.5 — Softmax et top-k en C++, pour Python

**Démarche** : vérifier les arguments, créer la sortie, parcourir les lignes ; la stabilité numérique de la softmax vient de la soustraction du maximum (workbookIA, la softmax et l'entropie croisée) ; pour `top_k`, trier des **indices** selon les valeurs.

**La référence** (`solutions/katas/postprocess.cpp`, l'essentiel) :

```cpp
py::array_t<float> softmax(const FloatArray& logits) {
  require_matrix(logits, "logits");  // ndim == 2 and at least one column, else std::invalid_argument
  const py::ssize_t n = logits.shape(0);
  const py::ssize_t c = logits.shape(1);
  py::array_t<float> probs({n, c});
  auto in = logits.unchecked<2>();
  auto out = probs.mutable_unchecked<2>();
  for (py::ssize_t i = 0; i < n; ++i) {
    float top = in(i, 0);
    for (py::ssize_t j = 1; j < c; ++j) top = std::max(top, in(i, j));
    double total = 0.0;
    for (py::ssize_t j = 0; j < c; ++j) {
      const float e = std::exp(in(i, j) - top);
      out(i, j) = e;
      total += e;
    }
    for (py::ssize_t j = 0; j < c; ++j) out(i, j) = static_cast<float>(out(i, j) / total);
  }
  return probs;
}

std::pair<py::array_t<std::int64_t>, py::array_t<float>> top_k(const FloatArray& scores, int k) {
  require_matrix(scores, "scores");
  const py::ssize_t n = scores.shape(0);
  const py::ssize_t c = scores.shape(1);
  if (k < 1 || k > c) throw std::invalid_argument("k must be between 1 and " + std::to_string(c));
  py::array_t<std::int64_t> indices({n, static_cast<py::ssize_t>(k)});
  py::array_t<float> values({n, static_cast<py::ssize_t>(k)});
  auto in = scores.unchecked<2>();
  auto idx = indices.mutable_unchecked<2>();
  auto val = values.mutable_unchecked<2>();
  std::vector<std::int64_t> order(static_cast<std::size_t>(c));
  for (py::ssize_t i = 0; i < n; ++i) {
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](std::int64_t a, std::int64_t b) {
                        return in(i, a) > in(i, b) || (in(i, a) == in(i, b) && a < b);
                      });
    for (int j = 0; j < k; ++j) {
      idx(i, j) = order[static_cast<std::size_t>(j)];
      val(i, j) = in(i, order[static_cast<std::size_t>(j)]);
    }
  }
  return {indices, values};
}

// in PYBIND11_MODULE(postprocess, m):
m.def("top_k", &top_k, py::arg("scores"), py::arg("k"),
      "(indices, values) of the k largest values of each row, in decreasing order.");
```

Le décalage par le maximum ne change pas le résultat ($e^{z_j - m} / \sum_k e^{z_k - m} = e^{z_j} / \sum_k e^{z_k}$) mais garde les exponentielles entre 0 et 1. La somme en `double` limite l'erreur d'arrondi. `std::partial_sort` ne range que les `k` premières positions ; la règle `a < b` en cas d'égalité rend le résultat **déterministe** (`std::sort` et `std::partial_sort` ne gardent pas l'ordre des égaux).

**Erreurs fréquentes** (toutes attrapées par les tests) : oublier de soustraire le maximum (`nan` pour des logits de 1000) ; comparer seulement les valeurs dans le tri (les égalités sortent dans un ordre quelconque : `[4, 1, 2]` au lieu de `[1, 2, 4]`) ; ne pas vérifier `k > c` (le tri lit au-delà du tableau : comportement indéfini ; mesuré, `top_k(x, k=7)` rendait des valeurs absurdes comme `4.6168116e+24`, et la relecture du module a vu le processus mourir sur `Fatal Python error: Segmentation fault`) ; écrire `py::array_t<float> values({n, k})` avec `int k` (ne compile pas : il faut `static_cast<py::ssize_t>(k)`) ; écrire dans le tableau d'entrée au lieu d'un nouveau ; oublier `py::arg` (les appels `top_k(x, k=3)` échouent).

**Variante** : avec Eigen, `Eigen::Map<const RowMatrix>` sur `logits.data()` et `.rowwise().maxCoeff()` ; ou rendre le GIL pendant les boucles (`py::gil_scoped_release`) : l'accès aux données d'un tableau déjà reçu n'a pas besoin de Python, seule la création des tableaux de sortie en a besoin (à faire avant).

### P14.6 — Réduire une image de caméra en C++, à parité avec NumPy

**Démarche** : les vérifications d'abord, dans l'ordre qui évite toute division par zéro ; puis la sortie, les sommes entières, l'arrondi, l'écriture en CHW (P14.3 d).

**La référence** (`solutions/katas/preprocess.hpp`, l'essentiel) :

```cpp
if (factor < 1) throw std::invalid_argument("factor must be >= 1, got " + std::to_string(factor));
if (height < 1 || width < 1) throw std::invalid_argument("height and width must be >= 1 …");
if (height % factor != 0 || width % factor != 0) throw std::invalid_argument("… multiples of factor …");
const std::size_t rows = height, cols = width;   // (static_cast in the file)
if (frame.size() != rows * cols * 3) throw std::invalid_argument("frame has … bytes, expected …");

const std::size_t f = factor, out_rows = rows / f, out_cols = cols / f, plane = out_rows * out_cols;
const std::uint32_t area = f * f;
std::vector<std::uint8_t> out(3 * plane);
for (std::size_t oy = 0; oy < out_rows; ++oy) {
  for (std::size_t ox = 0; ox < out_cols; ++ox) {
    std::uint32_t sum[3] = {0, 0, 0};
    for (std::size_t dy = 0; dy < f; ++dy) {
      const std::uint8_t* pixel = frame.data() + ((oy * f + dy) * cols + ox * f) * 3;
      for (std::size_t dx = 0; dx < f; ++dx, pixel += 3) {
        sum[0] += pixel[0];
        sum[1] += pixel[1];
        sum[2] += pixel[2];
      }
    }
    for (std::size_t c = 0; c < 3; ++c)
      out[c * plane + oy * out_cols + ox] = static_cast<std::uint8_t>((sum[c] + area / 2) / area);
  }
}
return out;
```

Le pointeur `pixel` avance de 3 octets à chaque pixel du bloc : on lit les trois canaux d'un pixel ensemble, dans l'ordre de la mémoire HWC. L'écriture, elle, saute d'un plan à l'autre (CHW). `(sum + area / 2) / area` est l'arrondi « moitié vers le haut » en entiers : pour un bloc 4 × 4, on ajoute 8 avant de diviser par 16. Les calculs d'indices en `std::size_t` évitent tout débordement, même pour une image 4K.

**Erreurs fréquentes** (attrapées par les tests) : une somme en `std::uint8_t` (elle déborde dès 256 : l'image blanche devient grise, `15` au lieu de 255) ; une division entière sans l'arrondi (les moyennes 0,5 donnent 0) ; une sortie en HWC au lieu de CHW (le test du facteur 1 le voit) ; tester `height % factor` **avant** `factor < 1` : avec un facteur nul, le `%` divise un entier par zéro et tout le processus meurt, pytest compris (`Fatal Python error: Floating-point exception`, mesuré).

**Variante** : le résultat est identique à NumPy à l'octet près, et 24 à 35 fois plus rapide que la version NumPy de `infer.py` (0,16 à 0,24 ms contre 5,7 ms, lab étape H). On pourrait encore paralléliser les lignes de sortie (plusieurs fils) : inutile ici, la réduction ne pèse plus que 3 % du temps total.

### P14.7 — Trois bugs que le compilateur laisse passer

Les trois rapports réels et leurs corrections sont dans `03_lab.md`, étape D (référence repliée) ; le fichier corrigé est `solutions/lab/bug_hunt_fixed.cpp`. En résumé :

| bug | rapport | ligne | correction | pourquoi rien sans sanitizer |
|---|---|---|---|---|
| 1 | `heap-buffer-overflow`, `READ of size 8` | 17 (`recent_mean`) | `i < values.size()` | la case après le tableau valait 0 : la moyenne était juste par hasard |
| 2 | `heap-use-after-free` | 35 (le `cout` de `first`), mémoire rendue par le `push_back` de la ligne 34 | `const double first = latencies_ms[0];` (une copie) | la mémoire rendue contient d'autres octets, qui s'affichent comme un nombre (`1.13596e-313`) |
| 3 | `runtime error: signed integer overflow: 196608000 * 12 cannot be represented in type 'int'` | 24 (`batch_bytes`) | `std::int64_t{batch} * 3 * height * width * 4` | le débordement d'un `int` signé n'est pas vérifié : le résultat « fait le tour » et devient négatif |

**Critère** : sous `build-asan`, plus aucun rapport et les trois lignes attendues (`10.8 ms`, `9.8 ms`, `2359296000 bytes`). **Erreurs fréquentes** : corriger le 3 par `std::int64_t bytes = batch * …` (le produit est encore calculé en `int`) ; corriger plusieurs bugs à la fois sans relancer (on ne sait plus lequel a résolu quoi) ; conclure de la sortie Release qu'il n'y a « que » deux bugs. **Variante** : `-D_GLIBCXX_ASSERTIONS` (vérifications de la bibliothèque standard, `operator[]` compris) attrape aussi le premier bug, en Release.

### P14.8 — TriVision en C++ contre Python

Les références de chaque étape sont repliées dans `03_lab.md`. Les points à retrouver dans ta feuille :

- **A à C** : `g++` 15.2, `cmake` 4.2.3, pybind11 3.1.0 sur Ubuntu 26.04 ; ONNX Runtime 1.32.0 depuis NuGet, empreinte vérifiée ; quatre cibles (`bug_hunt` sans bibliothèque ; `matmul_bench` avec `Eigen3::Eigen` ; `trivision_infer` avec `libonnxruntime.so` et tes katas ; `fastprep` avec pybind11 et tes katas) ; le rpath vient de `BUILD_RPATH` (et CMake l'écrirait de toute façon, P14.4 a).
- **E** (🔮) : Eigen environ **11 fois** plus rapide que `ijk`, `ikj` **8 fois** (le même calcul, dans l'ordre de la mémoire), NumPy **6 à 7 fois** plus rapide qu'Eigen sans `-march=native` ; avec `-march=native`, Eigen rejoint NumPy (1,94 ms) ; en Debug, Eigen perd un facteur 45.
- **F** (🔮) : Pillow 0,892 (337/378, comme P11), blocs **0,886** (335/378) : un léger décalage entre l'entraînement et le service ; la réduction NumPy coûte 5,6 ms.
- **G** (🔮) : 378/378 classes identiques et **écart 0** entre les logits C++ et Python (blocs) ; 361/378 contre Pillow.
- **H** (📏 🔮) : inférence **égale** (7,1 ms à 1 fil) ; total **2 fois** plus faible en C++ (7,4 contre 14,1 ms), mais uniquement grâce à la réduction ; Python + ton C++ (`fastprep`) fait aussi bien (7,3 ms) ; mémoire de pointe **proche** (179 contre 202 à 215 Mo) ; démarrage **2 fois** plus court (0,13 contre 0,22 s). Un second passage, plus tard, a donné d'autres durées (réduction C++ 0,12 ms, NumPy 4,0 ms, inférence 6,4 ms) et les mêmes rapports.

**Conclusion attendue** : la vitesse d'un modèle ne dépend pas du langage qui l'appelle, mais de la bibliothèque qui le calcule. Le C++ paie là où Python fait **lui-même** le travail (la réduction : 24 à 35 fois plus rapide), et pour le déploiement (pas d'interpréteur, un peu moins de mémoire, un démarrage plus court). La bonne démarche : mesurer, isoler la partie lente, la réécrire en C++ et l'appeler depuis Python ; réécrire tout le programme seulement si la machine cible l'exige. Sur tes 12 vCPU, les durées baissent, l'accélération par fil est faible pour une image à la fois, les classes et les logits restent identiques.

### P14.9 — « Pourquoi écrire du C++, si Python appelle déjà du C++ ? »

**Réponse modèle (60 s)** : « C'est vrai : NumPy, PyTorch, ONNX Runtime calculent déjà en C ou en C++, et réécrire l'appel d'un modèle en C++ ne le rend pas plus rapide. J'ai mesuré : le même ResNet-18 prend 7,1 ms par image depuis Python et depuis C++, parce que c'est la même bibliothèque. Le C++ sert dans trois cas. Un, une partie du travail se fait **en Python** et ne se vectorise pas bien : dans mon lab, réduire l'image prenait 5,7 ms en NumPy et 0,2 ms en C++, appelé depuis Python par pybind11 ; la latence totale a été divisée par deux. Deux, la machine cible n'a pas Python ou ne doit pas l'avoir : logiciel embarqué, application existante en C++ ; on gagne aussi un peu de mémoire et un démarrage plus court. Trois, on veut utiliser une bibliothèque C++ sans équivalent Python. Dans tous les cas : profiler d'abord, réécrire seulement ce qui est lent. »

**Relances probables** :
- *Comment décides-tu ce qui est lent ?* Un profileur (P09 §1) ou des chronomètres par étape, comme `preprocess` et `inference` dans le lab ; jamais à l'intuition.
- *Pourquoi pas Numba ou Cython ?* Ce sont de bonnes options pour accélérer une boucle **dans** Python ; le C++ se justifie quand on veut le même code hors de Python (le même `preprocess.hpp` sert au test, à Python et au programme C++), ou une bibliothèque C++.
- *Quels risques ?* Les bugs de mémoire (comportement indéfini : sanitizers en intégration continue), une construction plus complexe (CMake, compilateurs, compatibilité des binaires), un code plus cher à relire et à maintenir.

**Erreurs qui coûtent cher** : affirmer que « le C++ est dix fois plus rapide » sans mesure ; proposer de tout réécrire ; oublier le décalage de prétraitement entre l'entraînement et le service.

### P14.10 — « Comment faire tourner un modèle sur une machine sans Python ? »

**Réponse modèle (60 s)** : « J'exporte le modèle dans un format neutre, ONNX (ou LiteRT pour un téléphone), et je vérifie l'export contre le framework d'origine sur des images de référence. Sur la machine cible, un programme C++ charge le modèle avec le runtime (ONNX Runtime, OpenVINO ou TensorRT selon le matériel) : une session, un tenseur posé sur l'image, `Run`. Le point le plus fragile est le **prétraitement** : il doit être identique à celui de l'entraînement ; je l'écris une seule fois en C++, je l'appelle aussi depuis Python, et je le teste à l'octet près. Je livre le programme, la bibliothèque à côté (rpath `$ORIGIN`) et le fichier du modèle, versionné et séparé du binaire pour le mettre à jour sans recompiler. Avant de déployer : mêmes logits qu'en Python sur les images de référence, accuracy sur la validation, latence et mémoire mesurées **sur la machine cible**. »

**Relances probables** :
- *Comment prouves-tu que le prétraitement est le même ?* Des tests de parité (le kata P14.6 compare le C++ à NumPy à l'octet près) et un jeu d'images « dorées » dont on connaît les logits attendus ; et une mesure de l'accuracy avec le prétraitement du service (le lab : 0,886 contre 0,892).
- *Et si la machine n'a pas l'AVX-512 ?* ONNX Runtime choisit ses noyaux au lancement ; mon propre code ne doit pas être compilé avec `-march=native` d'une autre machine ; on mesure sur la cible.
- *Comment mettre à jour le modèle ?* Un fichier versionné, une sortie canary ou progressive (P12 §4), un retour arrière possible.

**Erreurs qui coûtent cher** : livrer sans test de parité ; un prétraitement réécrit « à peu près pareil » ; dépendre de `LD_LIBRARY_PATH` sur la machine cible ; mesurer sur sa machine de développement au lieu de la cible.
