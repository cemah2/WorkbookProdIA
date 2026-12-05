# P14 · Lab — TriVision en C++ : compiler, déboguer, mesurer contre Python (exercices P14.7 et P14.8)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` seule ; pas de GPU |
| **Durée** | 3 h 20 environ (dont 35 min pour le débogage P14.7) ; les programmes eux-mêmes tournent en quelques secondes |
| **Ce qui change** | trois paquets du système (`build-essential`, `cmake`, `libeigen3-dev`, par `apt`) ; pybind11 dans l'environnement Python du dépôt (`requirements.txt`) ; `~/opt/onnxruntime-1.32.0/` (35 Mo : la bibliothèque C++ d'ONNX Runtime ; son paquet de 184 Mo est téléchargé puis effacé) ; le dossier `mon_travail/P14_cpp_utile/lab/` (jusqu'à 280 Mo avant le nettoyage de l'étape I : images, modèle copié, constructions) |
| **Prérequis** | la fiche ; le kata P14.6 **réussi** avant l'étape G (le programme C++ inclut ton `preprocess.hpp`) ; le modèle `teacher.onnx` du lab de P11 (`mon_travail/P11_optimiser_inference/lab/models/`, gardé à son nettoyage) ; les images de TriVision dans `/data/trivision/images/` (P08) |
| **Snapshot conseillé** | non : `sudo apt remove` et `rm -rf` défont tout (étape I) |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération : **2 vCPU** (Xeon à 2,1 GHz, avec AVX-512 et AMX, des instructions de calcul matriciel des Xeon récents), Ubuntu **24.04** (g++ 13.3, CMake 3.28). C'est une VM partagée : ses durées ont varié d'un facteur 1,5 entre deux passages à quelques heures d'intervalle (étape H) ; on compare toujours des variantes mesurées dans la même fenêtre. Ta VM `dev` a 12 vCPU, Ubuntu 26.04 (g++ 15.2, CMake 4.2) et un Xeon E-2378G (AVX-512, sans AMX) : tes durées et tes versions différeront ; les classes, les logits et les tailles de fichiers, non.

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille (`06_mes_reponses.md`) **avant** de lancer la commande. Les références sont repliées : ouvre-les après ta mesure.

```mermaid
flowchart LR
  A["A. apt, pybind11,<br>get_onnxruntime.py"] --> C["C. cmake<br>4 cibles"]
  B["B. hello/<br>à la main"] --> C
  C --> D["D. bug_hunt<br>sanitizers (P14.7)"]
  C --> E["E. matmul_bench<br>boucles, Eigen, NumPy"]
  F["F. prepare.py, infer.py<br>Python"] --> G["G. trivision_infer<br>C++ (ton P14.6)"]
  C --> G
  G --> H["H. measure.py<br>C++ contre Python"]
```

---

## Étape A · Préparer (25 min)

**A1. Les outils.** Sur `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
sudo apt update && sudo apt install -y build-essential cmake libeigen3-dev
g++ --version | head -1
cmake --version | head -1
uv pip install -r requirements.txt
python -c "import pybind11; print(pybind11.__version__)"
python tools/start_module.py P14
cd mon_travail/P14_cpp_utile/lab
```

`build-essential` installe le compilateur `g++`, `make` et les en-têtes de la bibliothèque standard ; `cmake` l'outil du §4 ; `libeigen3-dev` les en-têtes d'Eigen (dans `/usr/include/eigen3`) et son fichier de configuration pour CMake. `head -1` ne garde que la première ligne. **Résultat attendu** sur Ubuntu 26.04 (versions des paquets vérifiées le 5 décembre 2026, fiche §1) : une ligne `g++ (Ubuntu …) 15.2.0`, puis `cmake version 4.2.3`, puis `3.1.0` (pybind11), puis une ligne `✅ créé` par fichier copié : deux katas (`postprocess.cpp`, `preprocess.hpp`), ta feuille de réponses, et le kit du lab (`CMakeLists.txt`, `hello/`, `exemples/` (les exemples complets de la fiche), `bug_hunt.cpp`, `matmul_bench.cpp`, `matmul_numpy.py`, `get_onnxruntime.py`, `prepare.py`, `infer.py`, `trivision_infer.cpp`, `fastprep.cpp`, `compare.py`, `measure.py`, `trivision_split.csv`). Pour revenir en arrière : `sudo apt remove cmake libeigen3-dev` (garde `build-essential` : `g++` sert aussi à `torch.compile`, P09).

**A2. ONNX Runtime pour le C++.** Le paquet Python ne contient pas les en-têtes C++. `get_onnxruntime.py` télécharge le paquet officiel de Microsoft sur NuGet, vérifie son empreinte SHA-256, et range la bibliothèque et les en-têtes dans `~/opt/onnxruntime-1.32.0` (lis sa docstring, et l'encadré 🕰️ de la fiche §7 : l'archive habituelle de GitHub n'est plus téléchargeable) :

```bash
python get_onnxruntime.py
ls ~/opt/onnxruntime-1.32.0 ~/opt/onnxruntime-1.32.0/lib
```

**Résultat attendu** (référence ; ton dossier personnel à la place de `/home/<toi>`) :

```text
downloading https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.32.0/microsoft.ml.onnxruntime.1.32.0.nupkg (184 MB)
package: SHA-256 OK
/home/<toi>/opt/onnxruntime-1.32.0: 16 headers in include/, 34.8 MB in lib/
```

puis `LICENSE  ThirdPartyNotices.txt  include  lib` et, dans `lib/`, `libonnxruntime.so  libonnxruntime.so.1  libonnxruntime.so.1.32.0`. Les deux premiers sont des **liens symboliques** (des raccourcis, `ls -l` les montre avec `->`) vers le troisième : le programme demande `libonnxruntime.so.1` (le nom gravé dans la bibliothèque, son *soname*), l'édition de liens cherche `libonnxruntime.so`. Si l'empreinte ne correspond pas, le script s'arrête sans rien installer.

**A3. Le modèle et les images.** Le modèle de P11 (fiche de P11 §2 : il reçoit des images `uint8` (N, 3, 96, 128) et normalise lui-même) :

```bash
mkdir -p models
cp ../../P11_optimiser_inference/lab/models/teacher.onnx models/
ls -l models/teacher.onnx
ls /data/trivision/images
```

**Résultat attendu** : `teacher.onnx` de 44 800 996 octets (44,8 Mo, la taille de P11 ; à quelques octets près si ton export diffère), et les six dossiers `cardboard glass metal paper plastic trash`.

---

## Étape B · Compiler et lier à la main (20 min)

Le dossier `hello/` contient le programme en deux fichiers de la fiche (§2). Refais chaque étape, et note dans ta feuille ce que produit chaque commande :

```bash
cd hello
g++ -std=c++20 -Wall -c stats.cpp
g++ -std=c++20 -Wall -c main.cpp
ls
g++ main.o stats.o -o hello && ./hello
g++ -std=c++20 main.cpp -o hello2              # stats.cpp forgotten
nm -C stats.o | grep mean
nm -C main.o | grep mean
g++ -std=c++20 -O2 -shared -fPIC stats.cpp -o libstats.so
g++ -std=c++20 main.cpp -L. -lstats -o hello_shared
./hello_shared
ldd hello_shared | grep stats
g++ -std=c++20 main.cpp -L. -lstats -Wl,-rpath,'$ORIGIN' -o hello_shared && ./hello_shared
cd ..
```

**Résultat attendu** : celui de la fiche (§2) : `mean latency: 10.55 ms`, puis `undefined reference to mean(…)` pour `hello2`, `T` puis `U` pour `nm`, `error while loading shared libraries: libstats.so…` et `libstats.so => not found` avant le rpath, `mean latency: 10.55 ms` après. Dans ta feuille, range chaque message dans son étape : compilation, édition de liens, chargement.

---

## Étape C · Construire le kit avec CMake (25 min)

Lis `CMakeLists.txt` (67 lignes commentées ; la syntaxe de CMake est au §4 de la fiche), puis :

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DPython_EXECUTABLE=$(which python) -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build -j 4
ls build
```

`-DPython_EXECUTABLE=$(which python)` dit à CMake quel Python viser (celui de l'environnement du dépôt, activé en A1) ; `python -m pybind11 --cmakedir` affiche le dossier où pybind11 range son fichier de configuration pour CMake. `\` en fin de ligne continue la commande sur la ligne suivante. **Résultat attendu** (référence, extrait) :

```text
-- The CXX compiler identification is GNU 13.3.0
...
-- Configuring done (1.3s)
-- Generating done (0.0s)
-- Build files have been written to: /tmp/p14gen/mt/lab/build
[ 12%] Building CXX object CMakeFiles/bug_hunt.dir/bug_hunt.cpp.o
[ 25%] Building CXX object CMakeFiles/matmul_bench.dir/matmul_bench.cpp.o
[ 37%] Linking CXX executable bug_hunt
[ 37%] Built target bug_hunt
[ 50%] Building CXX object CMakeFiles/trivision_infer.dir/trivision_infer.cpp.o
[ 62%] Linking CXX executable matmul_bench
[ 62%] Built target matmul_bench
[ 75%] Building CXX object CMakeFiles/fastprep.dir/fastprep.cpp.o
[ 87%] Linking CXX executable trivision_infer
[ 87%] Built target trivision_infer
[100%] Linking CXX shared module fastprep.cpython-313-x86_64-linux-gnu.so
[100%] Built target fastprep
```

puis, dans `build/`, les trois programmes (`bug_hunt`, `matmul_bench`, `trivision_infer`), le module `fastprep.cpython-313-x86_64-linux-gnu.so`, et les fichiers de CMake (`CMakeCache.txt`, `Makefile`, `compile_commands.json`…). Environ 10 s sur 2 vCPU. Si ton kata P14.6 n'est pas encore écrit, la construction réussit quand même, avec quatre avertissements `unused parameter` dans `preprocess.hpp` pour chaque cible qui l'inclut (`trivision_infer` et `fastprep` : huit lignes) : le squelette compile, il lève seulement `not implemented` à l'exécution.

Dans ta feuille : (1) les quatre cibles et, pour chacune, ses bibliothèques (pour `fastprep`, `pybind11_add_module` ajoute lui-même Python et pybind11) ; (2) la ligne qui écrit le rpath de `trivision_infer` ; vérifie-la avec `ldd build/trivision_infer | grep onnx` (une ligne `libonnxruntime.so.1 => /home/<toi>/opt/onnxruntime-1.32.0/lib/libonnxruntime.so.1`) ; (3) ce que fait l'option `SANITIZE` (étape D).

---

## Étape D · 🐛 Trois bugs que le compilateur laisse passer (35 min, P14.7)

**D1. Le programme tel qu'il est.** Lis `bug_hunt.cpp` (40 lignes), puis :

```bash
./build/bug_hunt
```

**Résultat attendu** (référence) :

```text
mean of the last 3 latencies: 10.8 ms
first latency: 1.13596e-313 ms
memory for a batch of 1000 images: -1935671296 bytes
```

Le compilateur n'a rien dit, le programme se termine normalement (code 0). La première ligne est juste ; les deux autres sont fausses (ta deuxième valeur peut différer : c'est de la mémoire au hasard).

**D2. Avec les sanitizers.** Une construction à part, en Debug, avec ASan et UBSan (fiche §3) :

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSANITIZE=ON
cmake --build build-asan --target bug_hunt
./build-asan/bug_hunt
```

`--target bug_hunt` ne construit que ce programme. Un avertissement de CMake sur pybind11 (`fastprep is skipped`) est normal ici : cette construction n'en a pas besoin (si tu as installé ONNX Runtime ailleurs que dans `~/opt`, un second avertissement, `ONNX Runtime not found`, l'est aussi). L'option `SANITIZE` ajoute `-fsanitize=address,undefined` et `-fno-omit-frame-pointer` (cette dernière garde de quoi afficher la chaîne des appels). Lis le rapport, une soixantaine de lignes : la ligne `ERROR: AddressSanitizer: …` dit **quoi**, la **première** ligne `#0 … in … bug_hunt.cpp:NN` dit **où** (fichier et ligne de ton code ; les autres `#0`, plus bas, sont dans la bibliothèque), la ligne `SUMMARY` résume. Le bloc `Shadow bytes around the buggy address` et sa légende, à la fin, décrivent la mémoire autour de la faute : tu peux les ignorer.

**D3. La boucle de débogage.** Corrige la ligne désignée, reconstruis (`cmake --build build-asan --target bug_hunt`), relance ; recommence jusqu'à ce que le programme ne produise plus aucun rapport et affiche les trois lignes attendues, écrites en tête du fichier. Note dans ta feuille, pour chaque bug : le rapport (première ligne), la ligne fautive, ta correction, et pourquoi le programme sans sanitizer ne disait rien.

<details>
<summary>Référence (machine de génération, extraits des trois rapports)</summary>

1er lancement : ASan s'arrête dans `recent_mean`.

```text
==1364==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x503000000060 at pc 0x55e6ff57558b bp 0x7ffd6727fe90 sp 0x7ffd6727fe80
READ of size 8 at 0x503000000060 thread T0
    #0 0x55e6ff57558a in recent_mean(std::vector<double, std::allocator<double> > const&, unsigned long) /tmp/p14gen/mt/lab/bug_hunt.cpp:17
    #1 0x55e6ff5759f9 in main /tmp/p14gen/mt/lab/bug_hunt.cpp:31
0x503000000060 is located 0 bytes after 32-byte region [0x503000000040,0x503000000060)
SUMMARY: AddressSanitizer: heap-buffer-overflow /tmp/p14gen/mt/lab/bug_hunt.cpp:17 in recent_mean(std::vector<double, std::allocator<double> > const&, unsigned long)
```

Lecture de 8 octets (un `double`) **juste après** une zone de 32 octets (les quatre latences) : la boucle va jusqu'à `i <= values.size()`, un tour de trop. Correction : `i < values.size()`. Sans sanitizer, la valeur lue après le tableau valait 0 ici : la moyenne était juste **par hasard**.

2e lancement (dans un terminal, la première ligne s'affiche avant le rapport) :

```text
mean of the last 3 latencies: 10.8 ms
==1551==ERROR: AddressSanitizer: heap-use-after-free on address 0x503000000040 at pc 0x55e99f633ca8 bp 0x7ffd30282990 sp 0x7ffd30282980
READ of size 8 at 0x503000000040 thread T0
    #0 0x55e99f633ca7 in main /tmp/p14gen/mt/lab/bug_hunt.cpp:35
...
freed by thread T0 here:
    ...
    #7 0x55a78cd4cc85 in std::vector<double, std::allocator<double> >::push_back(double&&) /usr/include/c++/13/bits/stl_vector.h:1299
    #8 0x55a78cd4ab0e in main /tmp/p14gen/mt/lab/bug_hunt.cpp:34
```

Lecture d'une mémoire **déjà rendue** : `first` est une référence vers `latencies_ms[0]` ; le `push_back` de la ligne 34 a déplacé le tableau (il n'avait plus de place) et rendu l'ancienne mémoire. Correction : copier la valeur, `const double first = latencies_ms[0];`.

3e lancement : ASan ne dit plus rien, UBSan parle, et le programme continue.

```text
/tmp/p14gen/mt/lab/bug_hunt.cpp:24:13: runtime error: signed integer overflow: 196608000 * 12 cannot be represented in type 'int'
mean of the last 3 latencies: 10.8 ms
first latency: 9.8 ms
memory for a batch of 1000 images: -1935671296 bytes
```

Le produit `1000 × 3 × 384 × 512 × 4 = 2 359 296 000` dépasse le plus grand `int` (2 147 483 647) ; le compilateur a regroupé les facteurs dans un autre ordre (`196608000 * 12`), le résultat est le même. Correction : calculer en 64 bits dès le premier facteur, `const std::int64_t bytes = std::int64_t{batch} * 3 * height * width * 4;`. Écrire seulement `std::int64_t bytes = batch * …` ne suffit pas : le produit est calculé en `int`, puis converti.

Après les trois corrections (`solutions/lab/bug_hunt_fixed.cpp`) :

```text
mean of the last 3 latencies: 10.8 ms
first latency: 9.8 ms
memory for a batch of 1000 images: 2359296000 bytes
```

</details>

---

## Étape E · 🔮 📏 Des boucles, Eigen, NumPy (20 min)

`matmul_bench.cpp` multiplie deux matrices 512 × 512 de `float32` de trois façons : les trois boucles du manuel (`naive ijk`), les mêmes boucles dans un autre ordre (`naive ikj` : la boucle intérieure parcourt une **ligne**, dans l'ordre de la mémoire), et Eigen (sur un seul fil). `matmul_numpy.py` fait le même produit avec NumPy, limité à un fil lui aussi. Chaque programme affiche la durée médiane (ms) et le débit en GFLOP/s (milliards d'opérations par seconde : un produit de matrices n × n en compte $2n^3$).

**E1. 🔮 Prédis**, en Release : (a) combien de fois Eigen sera plus rapide que `naive ijk` : 1, 3, 10 ou 100 fois ? (b) `naive ikj` sera-t-il plus rapide que `naive ijk` ? (c) NumPy sera-t-il plus rapide, aussi rapide, ou plus lent qu'Eigen ?

**E2. La mesure**, deux fois chacun :

```bash
./build/matmul_bench && ./build/matmul_bench
python matmul_numpy.py && python matmul_numpy.py
```

Remplis le tableau de ta feuille (les médianes, en ms). Les programmes vérifient aussi que les trois résultats C++ sont égaux (`max gap`, l'écart maximal entre deux résultats).

<details>
<summary>Référence (machine de génération, Release, options par défaut)</summary>

```text
n = 512, float32, 1 thread(s) for Eigen
naive ijk: 151.696 ms (1.76956 GFLOP/s)
naive ikj: 17.8924 ms (15.0028 GFLOP/s), max gap 0
Eigen    : 12.4535 ms (21.5551 GFLOP/s), max gap 0
n = 512, float32, 1 thread, openblas 0.3.27
NumPy    : 2.11 ms (127 GFLOP/s)
```

(second passage : 150,8 ; 17,8 ; 14,3 ms ; NumPy 1,97 ms)

(a) Environ **11 fois** (151 contre 12,5 à 14,3 ms). (b) Oui, **8 fois** : mêmes opérations, même ordre des additions (d'où `max gap 0`), mais la boucle intérieure de `ikj` lit B et écrit C dans l'ordre de la mémoire ; le compilateur la transforme en instructions vectorielles (plusieurs `float` à la fois), et les caches servent. Celle d'`ijk` saute de 512 `float` (2 Ko) à chaque tour. (c) NumPy est **6 à 7 fois** plus rapide qu'Eigen ici : OpenBLAS choisit au lancement le code AVX-512 du processeur, alors qu'Eigen, compilé sans `-march=native`, se limite aux instructions SSE2 de tout processeur x86-64 (fiche §5).

**Extension (facultative)** : `cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DNATIVE=ON && cmake --build build-native --target matmul_bench`, puis la même chose en Debug (`-B build-debug -DCMAKE_BUILD_TYPE=Debug`). Référence : avec `-march=native`, Eigen passe à 1,94 ms (138 GFLOP/s, l'égal de NumPy) et `ikj` à 10,7 ms ; `max gap` vaut alors 1,3e-5 (les instructions FMA, multiplication et addition en une seule opération, arrondissent une fois au lieu de deux). En Debug : 602 ms (`ijk`), 501 ms (`ikj`), et **567 ms pour Eigen**, 45 fois plus lent qu'en Release : la bibliothèque compte sur l'optimiseur.

</details>

---

## Étape F · 🔮 Les images de la caméra, et Python (20 min)

**F1. Les images.** `prepare.py` décode les 378 photos de validation avec Pillow, **sans les réduire**, et les écrit l'une après l'autre dans un seul fichier, comme les enverrait une caméra : 384 × 512 × 3 octets par image (hauteur × largeur × canaux), en HWC (lis sa docstring). Les scripts affichent, eux, les tailles en largeur × hauteur (`512x384`), comme Pillow.

```bash
python prepare.py
```

**Résultat attendu** (référence, à l'identique) :

```text
data/frames.u8: 378 frames 512x384, 223.0 MB
data/frames.txt: labels per class [60, 75, 61, 89, 72, 21]
```

**F2. 🔮 Prédis** : `infer.py` réduit chaque image à 96 × 128, puis lance le modèle avec ONNX Runtime pour Python. Avec `--resize pillow`, il réduit comme PJ2 l'a fait pour **entraîner** le modèle (le redimensionnement bilinéaire de Pillow) ; avec `--resize box` (le défaut), il fait la moyenne de chaque bloc 4 × 4, exactement ton kata P14.6, écrit ici en NumPy. (a) L'accuracy avec Pillow sera-t-elle celle de P11 (0,892, soit 337/378) ? (b) Avec les blocs : plus haute, égale ou plus basse ? Combien d'images de différence ?

**F3. La mesure** (un fil de calcul pour ONNX Runtime, `--threads 1` par défaut) :

```bash
python infer.py --model models/teacher.onnx --resize pillow
python infer.py --model models/teacher.onnx
```

Chaque commande affiche le temps de démarrage (`ready after` : les imports et le chargement du modèle), l'accuracy, puis les latences par image : `preprocess` (la réduction), `inference` (le modèle et le choix de la classe), `total` ; `p50` et `p95` sont la médiane et le 95e percentile (P06 §5, P11 §1). Elle écrit les logits de chaque image dans `results/predictions_py_<variante>.csv`.

<details>
<summary>Référence (machine de génération)</summary>

```text
model models/teacher.onnx, 1 thread(s), 378 frames 512x384 -> 128x96 (pillow, Python)
ready after 0.238 s (imports and model loaded)
accuracy 0.892 (337/378)
preprocess  p50 1.036 ms  p95 1.456 ms
inference   p50 7.181 ms  p95 9.514 ms
total       p50 8.221 ms  p95 10.925 ms
predictions: results/predictions_py_pillow.csv
model models/teacher.onnx, 1 thread(s), 378 frames 512x384 -> 128x96 (box, Python)
ready after 0.224 s (imports and model loaded)
accuracy 0.886 (335/378)
preprocess  p50 5.632 ms  p95 8.084 ms
inference   p50 8.153 ms  p95 9.747 ms
total       p50 13.808 ms  p95 17.544 ms
predictions: results/predictions_py_box_numpy.csv
```

(a) Oui : 337/378, exactement P11 ; les mêmes pixels que l'entraînement donnent le même résultat. (b) **Plus basse, de 2 images** (335/378) : le modèle n'a jamais vu d'images réduites par blocs. Les deux réductions ne diffèrent que par un léger flou, et pourtant des prédictions changent (l'étape G compte combien). C'est un **décalage entre l'entraînement et le service** (*training-serving skew*) : en production, on réduit les images **exactement** comme à l'entraînement, ou on réentraîne avec la réduction du service. Ici, la différence (2 images) est dans le bruit de mesure (P11 §6), mais on la connaît et on la documente.

Note aussi la latence de `preprocess` en NumPy : 5,6 ms, cinq fois plus que Pillow (écrit en C) et presque autant que le modèle. `reshape` puis `sum` sur deux axes non contigus est une opération que NumPy fait mal (P07 §1).

</details>

---

## Étape G · 🔮 TriVision en C++, à parité (20 min)

Ton kata P14.6 doit être réussi : `trivision_infer` inclut ton `katas/preprocess.hpp`. Lis `trivision_infer.cpp` en commençant par `main` : la lecture de `frames.txt`, la création de la session (comme l'exemple du §7), puis la boucle `for (int i = 0; i < count; ++i)` : lire une image, ton prétraitement, `predict`, la classe. Les commentaires expliquent les quelques constructions nouvelles ; la lecture des options (`parse`) et l'écriture du CSV peuvent se survoler. Si tu l'as écrit après l'étape C, reconstruis d'abord : `cmake --build build -j 4`.

**G1. 🔮 Prédis** : sur les 378 images, le programme C++ (réduction par blocs, ton code) et `infer.py` (réduction par blocs, NumPy) auront-ils (a) les mêmes classes ? (b) les mêmes logits au bit près ? (c) Et le C++ contre la version Pillow : combien d'images de même classe ?

**G2. La mesure.**

```bash
./build/trivision_infer --model models/teacher.onnx --threads 1
python compare.py results/predictions_py_box_numpy.csv results/predictions_cpp.csv
python compare.py results/predictions_py_pillow.csv results/predictions_cpp.csv
```

`compare.py` compte les images de même classe et donne l'écart maximal entre les logits. Si ton kata n'est pas fini, le programme s'arrête sur `error: not implemented: P14.6` (code de sortie 1).

<details>
<summary>Référence (machine de génération)</summary>

```text
model models/teacher.onnx, 1 thread(s), 378 frames 512x384 -> 128x96 (box, C++)
ready after 0.134 s (model loaded)
accuracy 0.886 (335/378)
preprocess  p50 0.236 ms  p95 0.261 ms
inference   p50 6.932 ms  p95 7.782 ms
total       p50 7.158 ms  p95 8.029 ms
predictions: results/predictions_cpp.csv
same class: 378/378; max |logits gap|: 0
same class: 361/378; max |logits gap|: 1.06
```

(a) Oui, 378/378. (b) Oui, **écart 0** : ton prétraitement donne les mêmes octets que NumPy (les tests de P14.6 le garantissent), et le modèle tourne dans la même bibliothèque, avec le même nombre de fils, sur la même machine : même calcul, mêmes arrondis. Avec un autre nombre de fils, les additions se regrouperaient autrement et les derniers chiffres pourraient changer (PJ2). (c) 361/378 : 17 images changent de classe entre la réduction de Pillow et la réduction par blocs, dans les deux sens (deux de plus sont fausses au total, étape F) ; elles dépendent de la réduction, pas du langage.

</details>

---

## Étape H · 📏 🔮 C++ contre Python (30 min)

**H1. 🔮 Prédis**, à 1 fil : (a) la latence `inference` du C++ contre celle de Python : 10 fois plus faible, 2 fois, ou à peu près égale ? (b) la latence `total` du C++ contre celle de `infer.py` avec NumPy : 10 fois plus faible, 2 fois, ou à peu près égale ? (c) la mémoire de pointe du programme C++ contre celle de Python : 10 fois moins, 2 fois moins, ou proche ? (d) le temps de démarrage (`ready after`) du C++ contre Python : 10 fois plus court, 2 fois, ou à peu près égal ?

**H2. La mesure.** `measure.py` lance une commande et affiche à la fin sa durée totale et sa **mémoire de pointe** (le RSS maximal, P11 §1). Trois variantes, à 1 fil puis à tous les fils de la VM (`nproc` affiche leur nombre : 12 sur ta VM, 2 à la génération) ; la troisième utilise ton prétraitement C++ **depuis Python**, par le module `fastprep` construit à l'étape C (lis `fastprep.cpp` : il rend le GIL pendant le calcul) :

```bash
for t in 1 $(nproc); do
  python measure.py ./build/trivision_infer --model models/teacher.onnx --threads $t
  python measure.py python infer.py --model models/teacher.onnx --threads $t
  python measure.py python infer.py --model models/teacher.onnx --threads $t --preprocess cpp
done
```

`$(nproc)` est remplacé par le nombre de fils ; la boucle `for` lance les trois commandes pour chaque valeur. Lance-la **deux fois**, et remplis le tableau de ta feuille avec les médianes (`p50`) et la mémoire. Puis réponds : d'où vient l'écart de latence totale entre C++ et Python ? Que gagne-t-on à réécrire **tout** le programme en C++, que ne donne pas déjà `--preprocess cpp` ?

<details>
<summary>Référence (machine de génération : trois passages, médianes des p50)</summary>

| variante | fils | `preprocess` (ms) | `inference` (ms) | `total` (ms) | démarrage (s) | mémoire de pointe (Mo) |
|---|---|---|---|---|---|---|
| C++ (`trivision_infer`) | 1 | 0,24 | 7,16 | 7,40 | 0,12 à 0,14 | 179 |
| Python, NumPy | 1 | 5,66 | 8,43 | 14,1 | 0,21 à 0,24 | 202 |
| Python, ton C++ (`fastprep`) | 1 | 0,16 | 7,12 | 7,29 | 0,21 à 0,26 | 211 à 215 |
| C++ (`trivision_infer`) | 2 | 0,24 | 3,72 | 3,96 | 0,12 à 0,14 | 179 |
| Python, NumPy | 2 | 5,61 | 4,02 | 9,66 | 0,21 à 0,22 | 211 |
| Python, ton C++ (`fastprep`) | 2 | 0,16 | 3,77 | 3,94 | 0,21 | 206 |

(a) **À peu près égale** : 7,1 ms des deux côtés (avec `fastprep`). Le modèle tourne dans la même bibliothèque C++ ; Python n'ajoute qu'un appel de fonction, quelques microsecondes. (Avec la réduction NumPy, l'inférence Python mesure 7,9 à 8,9 ms : les 5,6 ms de NumPy juste avant semblent ralentir le modèle, en vidant les caches du processeur ; une hypothèse, pas une mesure directe.) (b) **2 fois plus faible** (7,4 contre 14,1 ms), mais l'écart vient **entièrement** de la réduction de l'image, 5,7 ms en NumPy contre 0,2 ms en C++. Python qui appelle ton C++ (`fastprep`) fait **aussi bien** que le programme C++ entier (7,3 ms). (c) **Proche** : 179 contre 202 à 215 Mo. L'essentiel est ONNX Runtime et le modèle (45 Mo de poids, sans doute aussi leurs copies réorganisées pour le calcul) ; Python, NumPy et Pillow ajoutent 25 à 35 Mo. (d) **Environ 2 fois plus court** : 0,13 s contre 0,22 s ; Python paie ses imports, environ 0,1 s, une fois au démarrage.

Que gagne-t-on au programme tout en C++ ? Pas de latence, ici ; un peu de mémoire et de démarrage ; et surtout **pas de Python à installer et à maintenir** sur la machine cible : une bibliothèque de 35 Mo et un exécutable de 132 Ko. La règle : mesurer d'abord, puis réécrire **la partie lente** (ici, la réduction), et seulement elle ; tout réécrire se justifie par le déploiement, pas par la vitesse.

À deux fils, l'inférence est presque deux fois plus rapide (3,7 ms contre 7,1) ; sur tes 12 fils, l'accélération sera bien moindre que 12 : un modèle aussi petit, sur une image à la fois, a peu de travail à partager.

Un second passage, quelques heures plus tard sur la même VM (1 fil, deux fois chaque variante) : C++ 0,12 / 6,4 à 6,6 / 6,6 à 6,7 ms (`preprocess` / `inference` / `total`), 168 Mo ; Python avec NumPy 4,0 / 7,4 à 7,6 / 11,4 à 11,6 ms, 201 Mo ; Python avec `fastprep` 0,12 / 6,4 à 6,5 / 6,6 ms, 211 Mo. Toutes les durées ont bougé (la réduction en C++ est passée de 0,24 à 0,12 ms, même binaire) : une VM partagée ralentit ou accélère selon ses voisins. Les rapports, eux, sont restés ; d'où la règle : comparer des variantes mesurées ensemble, et répéter.

</details>

---

## Étape I · Nettoyage (5 min)

```bash
rm -rf data results models build build-asan build-native build-debug hello/*.o hello/hello hello/hello2 hello/hello_shared hello/libstats.so
```

`rm -rf` supprime les dossiers et leur contenu, sans confirmation : relis la ligne avant de la lancer. Le lab se refait en quelques minutes (étapes C, F). Garde `~/opt/onnxruntime-1.32.0` si tu veux refaire le lab ou poursuivre en C++ (35 Mo) ; sinon `rm -rf ~/opt/onnxruntime-1.32.0`. Les paquets `cmake` et `libeigen3-dev` peuvent rester (ou `sudo apt remove cmake libeigen3-dev`).
