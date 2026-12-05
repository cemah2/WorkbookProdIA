# P14 · (option) Le C++ utile — fiche de cours

| | |
|---|---|
| **Durée** | 10 h 10 : lecture 2 h 45, questions 1 h 25, katas 2 h 30, lab 3 h 20 (dont le débogage P14.7), entretiens 10 min |
| **Métiers** | ML Engineer, ingénieur en robotique (l'option de la phase 6) |
| **Quand** | pendant la partie VI de workbookIA (chapitres 25 à 29), après P11 ; module **facultatif** : le parcours ML Engineer peut passer directement à PJ3 |
| **Prérequis** | workbookIA ch. 23 (§23.3.4 : la forme des tenseurs d'images ; §23.5.1 : l'ordre C, ligne par ligne) ; P07 (§1 : un tenseur, c'est un stockage et une façon de le lire), P09 (§1 : mesurer ; g++ installé à l'étape A de son lab), P11 (§1 : mesurer l'inférence ; §2 : ONNX et ONNX Runtime ; le modèle `teacher.onnx` de son lab) ; aucune connaissance du C ou du C++ |
| **Matériel** | 🖥️ la VM `dev` seule ; pas de GPU |

## Ce que tu sauras faire

1. **Compiler** et **lier** un programme C++ en plusieurs fichiers, et **reconnaître** à quelle étape (compilation, édition de liens, chargement) une erreur se produit (§2).
2. **Lire** du C++ moderne : types, références, `std::vector`, classes, RAII, pointeurs intelligents, exceptions ; **repérer** une copie inutile ou une référence qui pend (§3).
3. **Trouver** un bug de mémoire avec les sanitizers (§3).
4. **Décrire** une construction avec CMake : cibles, bibliothèques, Release et Debug (§4).
5. **Calculer** avec Eigen sans confondre l'ordre des lignes et des colonnes (§5).
6. **Exposer** une fonction C++ à Python avec pybind11, et la **tester** avec pytest contre NumPy (§6).
7. **Exécuter** un modèle ONNX depuis un programme C++ avec ONNX Runtime, et **comparer** honnêtement avec Python (§7).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Le C++ est partout sous Python : PyTorch, NumPy, ONNX Runtime, OpenCV, llama.cpp, ROS 2 (§1) sont écrits en C ou en C++. Le but n'est pas d'en devenir expert, mais de savoir le lire et en écrire un peu (§1).
2. Un programme C++ se **compile** (chaque `.cpp` devient un fichier objet), se **lie** (les objets et les bibliothèques deviennent un exécutable), puis se **charge** (les bibliothèques partagées sont trouvées au lancement) ; chaque étape a ses erreurs (§2).
3. En C++, chaque variable a un type fixe ; `const T&` passe un objet sans le copier ; une **référence** vers un objet détruit ou déplacé « pend », sans message (§3).
4. **RAII** : une ressource (mémoire, fichier, session de modèle) est libérée par le destructeur de l'objet qui la possède, à la sortie de son bloc ; `std::unique_ptr` remplace `new` et `delete` (§3).
5. Un comportement indéfini (lecture hors d'un tableau, débordement d'un entier) ne plante pas toujours : les **sanitizers** le trouvent (§3).
6. **CMake** décrit les cibles (programmes, bibliothèques) et leurs dépendances ; `cmake -S . -B build` prépare, `cmake --build build` construit ; **Release** optimise, **Debug** aide à déboguer (§4).
7. **Eigen** fait l'algèbre linéaire en C++ ; ses matrices sont rangées **par colonnes** par défaut, NumPy **par lignes** : `Eigen::RowMajor` et `Eigen::Map` évitent les surprises (§5).
8. **pybind11** transforme des fonctions C++ en module Python ; `py::array_t` reçoit un tableau NumPy sans copie ; une exception C++ devient une exception Python (§6).
9. **ONNX Runtime** en C++ : un environnement, des options, une session, un tenseur posé sur ta mémoire, `Run` ; c'est la même bibliothèque que sous Python (§7).
10. Réécrire en C++ se décide sur **mesure** : où passe le temps, quelle mémoire, quel démarrage ; le lab compare Python et C++ étape par étape (§7).

Le chemin d'une image dans le lab :

```mermaid
flowchart LR
  F["data/frames.u8<br>images 384 × 512 × 3<br>(la caméra)"] --> P["ton prétraitement<br>preprocess.hpp (P14.6)<br>384 × 512 → 3 × 96 × 128"]
  P --> O["ONNX Runtime<br>teacher.onnx (P11)"]
  O --> L["logits → classe"]
  P -. "le même fichier, via pybind11" .-> Y["infer.py (Python)"]
  Y --> O
```

---

## §1 · Pourquoi du C++, et jusqu'où

*Exercices : P14.9.*

**Pourquoi.** Depuis P00, tu écris du Python. Mais ce Python appelle sans cesse du code compilé : `np.sum` est une boucle en C, `torch.matmul` une bibliothèque en C++, `onnxruntime.InferenceSession` une bibliothèque en C++ habillée pour Python. Un jour, tu devras lire ce code pour comprendre un bug ou une lenteur, l'appeler depuis un logiciel qui n'a pas Python (le programme de pilotage d'une machine, une carte embarquée), ou accélérer une boucle que NumPy ne sait pas vectoriser.

> 💡 **Intuition** — Python est le chef de chantier : il décide, il enchaîne, il parle aux humains. Le C++ est l'engin de chantier : rapide et puissant, mais il faut le conduire avec attention, et il ne pardonne pas les erreurs de manœuvre. L'analogie s'arrête là : le chef de chantier n'est pas lent par nature ; quand il délègue le gros travail à l'engin (NumPy, PyTorch), il va aussi vite que lui.

> 📖 **Définitions**
> - **C++** : un langage **compilé** (traduit en code machine avant l'exécution, au lieu d'être interprété ligne à ligne comme Python), à **typage statique** (le type de chaque variable est fixé à l'écriture), qui laisse le programmeur gérer la mémoire. Il évolue par **normes** publiées par l'ISO (l'Organisation internationale de normalisation) : C++11, C++17, C++20, C++23… Ce module écrit du **C++20** (option `-std=c++20`).
> - **Code machine** : les instructions que le processeur exécute directement (additionner deux nombres, lire la mémoire…), propres à une famille de processeurs (ici x86-64).
> - **Bibliothèque** : du code compilé, prêt à être utilisé par d'autres programmes (§2).

| où | ce qui est en C ou en C++ | ce que tu y fais |
|---|---|---|
| PyTorch | tout le calcul (ATen, la bibliothèque des opérations ; libtorch, PyTorch sans Python) ; `torch.compile` génère même du C++ sur CPU (P09 §5) | lire une trace d'erreur, écrire une extension |
| ONNX Runtime | toute la bibliothèque ; le paquet Python contient `libonnxruntime.so.1.32.0` et un module `onnxruntime_pybind11_state…so` (vérifié dans `site-packages/onnxruntime/capi/`) | servir un modèle sans Python (§7) |
| NumPy, OpenCV (la bibliothèque de vision classique), llama.cpp (des modèles de langue sur CPU), LiteRT (P13) | le cœur de calcul | lire, compiler, déboguer |
| robotique (ROS 2, l'intergiciel des robots, présenté en P23) | les nœuds rapides (`rclcpp`, sa bibliothèque C++) | lire et écrire (option P21 à P23) |
| embarqué | souvent tout le programme | inférence sur une carte |

Ce qu'un recruteur attend d'un ML engineer : **lire** du C++ moderne, **compiler** un projet CMake, **exposer** une fonction à Python, **appeler** un runtime d'inférence depuis C++, et savoir **quand** cela vaut la peine. Personne n'attend de toi la métaprogrammation par templates (§3) ou l'écriture de ta propre gestion de la mémoire.

Les outils de ce module (vérifiés le 5 décembre 2026) :

| outil | version sur ta VM (Ubuntu 26.04) | rôle |
|---|---|---|
| `g++` (GCC) | 15.2 | le compilateur |
| CMake | 4.2.3 | décrire la construction (§4) |
| Eigen | 3.4.0 (paquet `libeigen3-dev`) | l'algèbre linéaire (§5) ; Eigen 5.0 existe (septembre 2025), le paquet d'Ubuntu reste en 3.4 |
| pybind11 | 3.1.0 (6 août 2026, par `requirements.txt`) | du C++ pour Python (§6) |
| ONNX Runtime (C/C++) | 1.32.0 (13 novembre 2026) | l'inférence (§7) |

La machine de génération est en Ubuntu 24.04 (g++ 13.3, CMake 3.28.3) : les sorties de cette fiche viennent de là ; tes messages peuvent différer d'un mot, pas sur le fond.

> 🏭 **En entreprise** — Le C++ d'une équipe ML se trouve dans quatre endroits : les extensions (une opération sur mesure pour PyTorch), le service d'inférence (ONNX Runtime, TensorRT de P11, Triton de P12 sont en C++), l'embarqué, et les bibliothèques de calcul. La règle de bon sens : **on écrit du C++ quand une mesure le justifie**, pas par principe ; le code C++ coûte plus cher à écrire, à relire et à maintenir.

> 🧩 **Le minimum à savoir : la syntaxe du C++ pour qui connaît Python** — Les programmes de ce module n'utilisent que ceci. Lis-le une fois ; reviens-y quand une ligne t'arrête.
>
> | en Python | en C++ | à retenir |
> |---|---|---|
> | un script s'exécute de haut en bas | `int main() { … return 0; }` | le programme commence dans la fonction `main` ; `return 0;` rend le code de sortie 0 (succès, §2) |
> | `print("x =", x)` | `std::cout << "x = " << x << "\n";` | `<<` envoie chaque morceau vers la sortie (avec `#include <iostream>`) ; `"\n"` passe à la ligne ; un `bool` s'affiche `1` (vrai) ou `0` (faux) |
> | `# commentaire` | `// commentaire` | |
> | l'indentation délimite un bloc | `{ … }` délimite un bloc ; chaque instruction finit par `;` | un `;` oublié est signalé sur la ligne **suivante** |
> | `x = 3` | `int x = 3;` ou `auto x = 3;` | une variable se **déclare** avec son type (§3) ; `auto` le laisse déduire |
> | `def f(a, b): return a + b` | `double f(double a, double b) { return a + b; }` | le type rendu devant le nom ; `void` : la fonction ne rend rien |
> | `if a > 0 and not b:` | `if (a > 0 && !b) { … } else { … }` | `&&` (et), `\|\|` (ou), `!` (non), `==`, `!=` |
> | `for i in range(n):` | `for (int i = 0; i < n; ++i) { … }` | départ, condition, pas ; `++i` ajoute 1 à `i` |
> | `for x in v:` | `for (float x : v) { … }` ou `for (float& x : v)` | la seconde forme modifie les éléments de `v` (§3) |
> | `int(x)`, `float(x)` | `static_cast<int>(x)`, `std::int64_t{x}` | une conversion explicite ; sans elle, le calcul se fait dans le type des opérandes |
> | `0.5` | `0.5` (un `double`) ou `0.5f` (un `float`) | le suffixe `f` donne un `float` (32 bits) |
> | `import numpy` | `#include <vector>`, `#include "stats.hpp"` | inclure un en-tête (§2) ; les noms de la bibliothèque standard commencent par `std::` |
> | `Alias = list[float]` | `using FloatVec = std::vector<float>;` | un autre nom pour un type |
> | `"texte"` (`str`) | `std::string s = "texte";` (`#include <string>`) | un `"texte"` seul est une chaîne à la C, de type `const char*` |
> | `[1, 2, 3]` de taille fixe | `int t[3] = {1, 2, 3};` ou `std::array<int, 3>` | un tableau de taille fixe |
> | — | `&x` | l'**adresse** de `x` (§3, pointeurs) ; `&f` celle d'une fonction |
> | `v[0]`, `v[-1]`, `len(v)` | `v[0]`, `v[v.size() - 1]`, `v.size()` | pas d'indice négatif ; `v.begin()` et `v.end()` désignent le début et la fin de `v` pour les algorithmes de `<algorithm>` (`std::sort(v.begin(), v.end())`), `v.begin() + k` la position `k` |
>
> Pour aller plus loin que ce tableau : le cours gratuit LearnCpp (fin de la fiche).

---

## §2 · Compiler, lier, charger

*Exercices : P14.1 ; lab : étape B.*

**Pourquoi.** Python lit ton fichier et l'exécute. Le C++ passe par trois étapes avant de calculer quoi que ce soit, et chacune a ses erreurs. Un débutant perd des heures à corriger le code d'une erreur qui vient en fait de l'édition de liens, ou d'une bibliothèque introuvable au lancement.

> 🖥️ **Homelab** — `g++` est déjà sur ta VM `dev` depuis P09 (étape A de son lab, pour `torch.compile`) ; le lab de ce module ajoute CMake et Eigen, et range ONNX Runtime pour le C++ dans ton dossier personnel.

> 💡 **Intuition** — Une encyclopédie en plusieurs volumes. Chaque chapitre est traduit séparément (**compiler**) ; puis on relie les volumes et on vérifie que chaque renvoi « voir tel article » mène quelque part (**lier**) ; enfin, au moment de lire, on va chercher sur l'étagère le volume d'annexes qu'on n'a pas recopié (**charger** une bibliothèque partagée). L'analogie s'arrête là : un renvoi cassé dans un livre se voit à la lecture ; en C++, l'éditeur de liens refuse tout le livre.

> 📖 **Définitions**
> - **Fichier source** (`.cpp`) : le code que tu écris. **En-tête** (`.hpp` ou `.h`) : les **déclarations** (le nom et le type d'une fonction, sans son code) que d'autres fichiers incluent.
> - **Préprocesseur** : la première passe ; `#include "stats.hpp"` **recopie** le fichier inclus à cet endroit ; `#pragma once` empêche de le recopier deux fois.
> - **Compilateur** (`g++`, de GCC, la *GNU Compiler Collection*) : traduit **un** fichier source (et tout ce qu'il inclut, une **unité de traduction**) en un **fichier objet** (`.o`) : du code machine dont certains appels restent en suspens.
> - **Symbole** : le nom d'une fonction ou d'une variable dans un fichier objet. Le compilateur y code aussi les types des paramètres (un nom « décoré », illisible) ; `nm -C fichier.o` liste les symboles et les décode (`-C`) : `T` = défini ici, `U` = utilisé mais défini ailleurs (*undefined*).
> - **Édition de liens** (*linking*, par le programme `ld`) : rassemble les fichiers objets et les bibliothèques en un **exécutable**, et relie chaque symbole `U` à sa définition.
> - **Bibliothèque statique** (`.a`) : copiée dans l'exécutable à l'édition de liens. **Bibliothèque partagée** (`.so`, *shared object*) : un fichier à part, que plusieurs programmes utilisent ; le **chargeur dynamique** (`ld-linux`) la trouve au lancement.
> - **Où le chargeur cherche** : les dossiers du système (`/lib`, `/usr/lib`…), ceux de la variable `LD_LIBRARY_PATH`, et le **rpath**, un chemin écrit dans l'exécutable à l'édition de liens. `ldd programme` montre ce qu'il trouve, `readelf -d programme | grep PATH` le rpath écrit (`-d` : la section des dépendances du programme) (les éditeurs de liens récents l'écrivent sous le nom `RUNPATH`). `$ORIGIN`, dans un rpath, désigne le dossier de l'exécutable.
> - **Code de sortie** : le nombre qu'un programme rend au shell en se terminant (`echo $?` l'affiche) ; 0 = succès.
> - **Options de `g++`** : `-std=c++20` (la norme), `-c` (compiler seulement, produire un `.o`), `-o nom` (le fichier produit), `-Wall -Wextra` (les avertissements), `-O0`/`-O2`/`-O3` (le niveau d'optimisation : 0 = aucune), `-g` (les informations de débogage), `-I dossier` (où chercher les en-têtes), `-L dossier` et `-lnom` (où chercher et quelle bibliothèque `libnom.so` lier), `-shared -fPIC` (produire une bibliothèque partagée ; *position-independent code*, un code qui fonctionne à n'importe quelle adresse), `-Wl,-rpath,…` (passer l'option rpath à l'éditeur de liens).

```mermaid
flowchart LR
  H["stats.hpp<br>(déclaration)"] -. "#include" .-> M["main.cpp"]
  H -. "#include" .-> S["stats.cpp<br>(définition)"]
  M -- "g++ -c" --> MO["main.o<br>mean : U"]
  S -- "g++ -c" --> SO["stats.o<br>mean : T"]
  MO --> LD["édition de liens<br>g++ main.o stats.o"]
  SO --> LD
  LD --> E["hello<br>(exécutable)"]
  E -. "au lancement" .-> SH["libstdc++.so.6, libc.so.6<br>(chargeur dynamique)"]
```

**Un exemple qui tourne : un programme en deux fichiers** (le dossier `hello/` du lab). `stats.hpp` déclare `double mean(const std::vector<double>& values);`, `stats.cpp` la définit, `main.cpp` l'appelle sur quatre latences. **Résultat** (machine de génération) :

```text
$ g++ -std=c++20 -Wall -c stats.cpp
$ g++ -std=c++20 -Wall -c main.cpp
$ g++ main.o stats.o -o hello
$ ./hello
mean latency: 10.55 ms
$ g++ -std=c++20 main.cpp -o hello2
/usr/bin/ld: /tmp/ccYlLg0E.o: in function `main':
main.cpp:(.text+0xa1): undefined reference to `mean(std::vector<double, std::allocator<double> > const&)'
collect2: error: ld returned 1 exit status
$ nm -C stats.o | grep mean
0000000000000000 T mean(std::vector<double, std::allocator<double> > const&)
$ nm -C main.o | grep mean
                 U mean(std::vector<double, std::allocator<double> > const&)
```

Les deux premières commandes compilent chaque fichier en `.o` (rien ne s'affiche : tout va bien) ; la troisième lie. La quatrième oublie `stats.cpp` : `main.cpp` compile (l'en-tête promet que `mean` existe), mais `ld`, l'éditeur de liens, ne trouve sa définition nulle part. `undefined reference` est **toujours** une erreur de liaison : le code est correct, il manque un fichier ou une bibliothèque (`collect2`, dans la dernière ligne, est l'intermédiaire par lequel `g++` lance `ld`). `nm` le confirme : `T` dans `stats.o`, `U` dans `main.o`.

**La troisième étape, le chargement.** On fait de `stats.cpp` une bibliothèque partagée, puis on la lie :

```text
$ g++ -std=c++20 -O2 -shared -fPIC stats.cpp -o libstats.so
$ g++ -std=c++20 main.cpp -L. -lstats -o hello_shared
$ ./hello_shared
./hello_shared: error while loading shared libraries: libstats.so: cannot open shared object file: No such file or directory
$ ldd hello_shared
	linux-vdso.so.1 (0x00007f3ca5f37000)
	libstats.so => not found
	libstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6 (0x00007f3ca5c00000)
	...
$ g++ -std=c++20 main.cpp -L. -lstats -Wl,-rpath,'$ORIGIN' -o hello_shared
$ ./hello_shared
mean latency: 10.55 ms
```

L'édition de liens a réussi (`-L.` : cherche aussi dans le dossier courant), mais au lancement, le chargeur ne cherche pas dans le dossier courant : `not found` (la première ligne de `ldd`, `linux-vdso.so.1`, est fournie par le noyau lui-même, sans fichier). Le rpath `$ORIGIN` (entre apostrophes, pour que le shell ne le remplace pas) lui dit de chercher à côté de l'exécutable. `LD_LIBRARY_PATH=. ./hello_shared` marche aussi, mais seulement pour cette commande.

**Une erreur de compilation**, pour comparer (un `std::vector` affecté à un `float` ; le fichier complet est `lab/exemples/s1_error.cpp`, comme tous les exemples de la fiche, avec en tête la commande pour le compiler) :

```text
s1_error.cpp: In function 'int main()':
s1_error.cpp:7:16: error: cannot convert 'std::vector<float>' to 'float' in initialization
    7 |   float best = logits;  // a vector is not a float
      |                ^~~~~~
      |                |
      |                std::vector<float>
s1_error.cpp:7:9: warning: unused variable 'best' [-Wunused-variable]
```

Le format est toujours `fichier:ligne:colonne: error: message`, suivi de la ligne fautive et d'un `^` sous l'endroit précis. Lis la **première** erreur d'abord : les suivantes en sont souvent des conséquences. `warning` n'empêche pas de compiler, mais signale presque toujours un vrai problème.

> ✅ **Comment vérifier** — `echo $?` après une commande (0 = succès) ; `ls *.o` après `-c` ; `ldd programme` pour les bibliothèques ; `nm -C fichier.o | grep nom` pour un symbole introuvable.

> ⚠️ **Pièges**
> - **`undefined reference to …`** : une erreur de **liaison**, pas de code. Un `.cpp` oublié dans la commande, une bibliothèque oubliée (`-lnom`), ou une fonction déclarée mais jamais définie. Remède : trouver qui définit le symbole (`nm -C`) et l'ajouter.
> - **`error while loading shared libraries: libX.so: cannot open shared object file`** : une erreur de **chargement**, le programme est construit. Remède : un rpath à la construction (CMake le fait, §4), sinon `LD_LIBRARY_PATH`.
> - **Compiler sans optimisation** (`-O0`, le défaut de `g++`) : le programme est correct mais plusieurs fois plus lent. Remède : `-O2` ou `-O3` pour mesurer (le lab le montre, étape E).
> - **Ignorer les avertissements** : `-Wall -Wextra` signalent variables inutilisées, comparaisons douteuses, conversions qui perdent de l'information. Remède : les lire tous, et les corriger.

> 🏭 **En entreprise** — Personne ne tape ces commandes à la main au-delà de deux fichiers : un système de construction (CMake, §4) le fait. Mais quand la construction échoue, il faut savoir lire l'étape qui a échoué. Les équipes compilent en intégration continue avec `-Wall -Wextra -Werror` (un avertissement devient une erreur), et distribuent des binaires compatibles avec de vieux systèmes : c'est le sens des étiquettes `manylinux` des paquets Python compilés.

---

## §3 · Le C++ qu'il faut savoir lire

*Exercices : P14.2, P14.7 ; lab : étape D.*

**Pourquoi.** Le code C++ que tu liras (un exemple d'ONNX Runtime, un binding pybind11, une extension PyTorch) utilise toujours les mêmes briques. Et les bugs les plus coûteux du C++ ne sont pas des erreurs de compilation : ce sont des programmes qui compilent, tournent, et rendent un nombre faux.

> 💡 **Intuition** — En Python, une variable est une étiquette collée sur un objet ; deux étiquettes peuvent désigner le même objet. En C++, une variable est une **boîte** d'une taille et d'un type fixés ; `b = a` **copie** le contenu de la boîte. Une **référence** est une seconde étiquette sur une boîte existante ; un **pointeur** est l'adresse d'une boîte, écrite sur un papier. L'analogie s'arrête là : si la boîte est détruite, l'étiquette et le papier restent, et rien ne t'avertit qu'ils ne désignent plus rien.

> 📖 **Définitions**
> - **Types de base** : `int` (entier signé de 32 bits sur ta machine : jusqu'à 2 147 483 647), `std::int64_t` et `std::uint8_t` (entiers de taille garantie : 64 bits signé, 8 bits sans signe, de 0 à 255, le type d'un pixel), `std::size_t` (entier sans signe, le type des tailles et des indices), `float` (32 bits), `double` (64 bits), `bool`. `auto x = …` laisse le compilateur déduire le type ; `const` interdit de modifier.
> - **Fonction** : `double mean(const std::vector<double>& values) { … }` : le type rendu, le nom, les paramètres typés, le corps. Chaque instruction finit par `;`, chaque bloc est entre `{ }`.
> - **Passage par valeur** (`std::vector<float> v`) : la fonction reçoit une **copie**. **Par référence** (`std::vector<float>& v`) : elle travaille sur l'original. **Par référence constante** (`const std::vector<float>& v`) : sur l'original, sans pouvoir le modifier ; c'est le choix normal pour un gros objet en entrée.
> - **Pointeur** : `T* p` contient l'adresse d'un `T` ; `*p` est l'objet, `p->membre` un de ses membres, `nullptr` l'adresse « rien ».
> - **`std::vector<T>`** : un tableau de `T` **contigus** en mémoire (comme un tableau NumPy à une dimension), qui peut grandir : `v.size()`, `v[i]` (sans vérification), `v.at(i)` (avec), `v.data()` (l'adresse du premier élément), `v.push_back(x)` (ajoute à la fin ; si la place réservée, la **capacité** `v.capacity()`, est pleine, **déplace tout** ailleurs ; un vecteur créé avec `n` éléments a en général une capacité de `n`). Les `< >` désignent un **template** : `vector` est un modèle de classe, `vector<float>` sa version pour des `float`.
> - **`std::span<const T>`** (C++20) : une **vue** sur des `T` contigus, faite d'une adresse et d'une longueur, sans copie ; un `std::vector` se convertit tout seul en `span`. **`std::array<T, N>`** : un tableau de taille fixe.
> - **`namespace`** : un préfixe de noms (`std::` pour la bibliothèque standard ; le lab définit `trivision::`). `#include <vector>` inclut un en-tête de la bibliothèque standard ; `#include "preprocess.hpp"`, un fichier du projet.
> - **Classe** (`class` ou `struct`) : des données (les **membres**) et des fonctions. Le **constructeur** (même nom que la classe) initialise l'objet ; le **destructeur** (`~Nom()`) s'exécute **automatiquement** quand l'objet disparaît, à la fin de son bloc.
> - **RAII** (*Resource Acquisition Is Initialization*) : une ressource (mémoire, fichier, verrou, session de modèle) est prise par le constructeur d'un objet et rendue par son destructeur ; on ne peut pas oublier de la rendre.
> - **Pointeurs intelligents** : `std::unique_ptr<T>` (un seul propriétaire ; l'objet est détruit avec lui ; `std::make_unique<T>(…)` le crée), `std::shared_ptr<T>` (plusieurs propriétaires, l'objet est détruit avec le dernier). `std::move(x)` transfère le contenu de `x` au lieu de le copier. Dans du C++ moderne, `new` et `delete` à la main sont une alerte.
> - **Exceptions** : `throw std::invalid_argument("message")` interrompt la fonction ; `try { … } catch (const std::exception& e) { … }` la rattrape ; `e.what()` donne le message. Une exception non rattrapée arrête le programme.
> - **Lambda** : une petite fonction écrite sur place, `[&](int a, int b) { return a < b; }` ; `[&]` lui donne accès aux variables autour.
> - **Comportement indéfini** (*undefined behaviour*, UB) : une opération que la norme ne définit pas : lire hors d'un tableau, utiliser un objet détruit, déborder un entier signé, suivre un pointeur nul (`p->…` quand `p` vaut `nullptr`), diviser un entier par zéro. Le programme peut planter, rendre un nombre faux, ou sembler marcher.
> - **Sanitizers** : des options de compilation qui ajoutent des vérifications et arrêtent le programme à la première faute, avec le fichier et la ligne : `-fsanitize=address` (**ASan**, les accès mémoire) et `-fsanitize=undefined` (**UBSan**, les autres comportements indéfinis). Le programme devient environ 2 fois plus lent avec ASan (le chiffre de la documentation de Clang, un autre compilateur qui partage ces outils avec GCC) : on s'en sert pour tester, pas en production.

**Un exemple qui tourne : copies, références, destructeurs.** Une classe `Buffer` qui annonce sa création, ses copies et sa destruction (`lab/exemples/s2_basics.cpp` ; l'extrait ci-dessous remplace les affichages par des commentaires) :

```cpp
struct Buffer {
  std::string name;
  std::vector<float> values;
  Buffer(std::string n, std::size_t size) : name(std::move(n)), values(size) { /* prints "create" */ }
  Buffer(const Buffer& other) : name(other.name + "'"), values(other.values) { /* prints "COPY" */ }
  ~Buffer() { /* prints "destroy" */ }
};
float first_by_value(Buffer b) { return b.values[0]; }       // receives a copy
float first_by_ref(const Buffer& b) { return b.values[0]; }  // receives the original

// in main():
{ Buffer image("image", 36864); }           // 1. a block
Buffer frame("frame", 589824);              // 2. by value, then by const reference
first_by_value(frame);
first_by_ref(frame);
auto owned = std::make_unique<Buffer>("owned", 10);  // 3. std::unique_ptr
std::unique_ptr<Buffer> other = std::move(owned);
```

**Résultat** (machine de génération) :

```text
1. a block { }:
  create image (36864 floats)
  destroy image
2. by value, then by const reference:
  create frame (589824 floats)
  COPY frame -> frame'
  destroy frame'
3. std::unique_ptr: one owner, freed when it goes away
  create owned (10 floats)
  owned is empty, other holds owned
4. end of main:
  destroy owned
  destroy frame
```

Ligne par ligne : `image` est détruit à l'accolade fermante de son bloc, sans `delete` ni ramasse-miettes (le mécanisme de Python qui libère plus tard les objets dont plus personne ne se sert) : c'est le RAII. Le passage par valeur **copie** les 589 824 floats de `frame` (2,4 Mo), puis détruit la copie ; le passage par `const&` ne copie rien. `std::move` transfère l'objet de `owned` à `other` : `owned` est vide, rien n'est copié. En fin de `main`, les objets sont détruits dans l'ordre inverse de leur création.

**Le comportement indéfini, en deux lignes** (`lab/exemples/s7_bounds.cpp` : un `std::vector<int>` de trois étiquettes, lu à l'indice 3) :

```text
$ ./s7
labels[3]    = 0  (no check: undefined behaviour)
terminate called after throwing an instance of 'std::out_of_range'
  what():  vector::_M_range_check: __n (which is 3) >= this->size() (which is 3)
```

`labels[3]` lit la mémoire **après** le tableau et rend 0, sans message : un nombre plausible et faux. `labels.at(3)` vérifie l'indice et lève `std::out_of_range`, que personne ne rattrape : le programme s'arrête (`terminate`), et le shell ajoute une ligne `Aborted` (par exemple `Aborted (core dumped)`, code de sortie 134). Si tu rediriges la sortie vers un fichier, la première ligne peut manquer : elle attendait dans un tampon, perdu à l'arrêt brutal. Le lab (étape D, P14.7) te fait chasser trois bugs de ce genre avec les sanitizers.

> ✅ **Comment vérifier** — Compiler avec `-Wall -Wextra` et lire chaque avertissement ; tester une fois avec `-fsanitize=address,undefined` (zéro rapport attendu) ; pendant la mise au point, `.at(i)` plutôt que `[i]`.

> ⚠️ **Pièges**
> - **Copier un gros objet sans le vouloir** : un paramètre `std::vector<float> v` copie tout le tableau à chaque appel. Remède : `const std::vector<float>&` (ou `std::span<const float>`).
> - **Une référence ou un pointeur vers un élément d'un `std::vector` qui grandit** : `push_back` peut déplacer tous les éléments ; la référence désigne alors une mémoire rendue. Remède : copier la valeur, ou garder un indice.
> - **Rendre une référence vers une variable locale** : la variable meurt à la fin de la fonction. Remède : rendre une valeur (le compilateur l'optimise sans copie).
> - **Débordement d'un `int`** : 1 000 images de 3 × 384 × 512 floats font 2 359 296 000 octets, plus que 2 147 483 647. Remède : `std::int64_t` ou `std::size_t` pour les tailles et les produits.
> - **Mélanger signé et non signé** : `v.size() - 1` vaut 18 446 744 073 709 551 615 quand `v` est vide (`size_t` ne descend pas sous 0). Remède : tester `v.empty()` d'abord.
> - **Une variable non initialisée** : `int total;` contient n'importe quoi. Remède : toujours initialiser (`int total = 0;`).

> 🏭 **En entreprise** — Les règles de référence sont les *C++ Core Guidelines* (Bjarne Stroustrup, le créateur du langage, et Herb Sutter) : RAII partout, pas de `new`/`delete` à la main, `const` par défaut. Les équipes les font respecter par des analyseurs (`clang-tidy`) et lancent leurs tests sous sanitizers en intégration continue. En entretien, savoir expliquer RAII et une référence qui pend vaut mieux que réciter la norme.

---

## §4 · CMake : décrire la construction

*Exercices : P14.4 ; lab : étape C.*

**Pourquoi.** Le lab construit quatre programmes et un module Python, avec trois bibliothèques (Eigen, ONNX Runtime, pybind11), en Release et en Debug. Les commandes `g++` à la main deviendraient des lignes de 300 caractères, différentes sur chaque machine. Il faut un fichier qui **décrit** ce qu'on veut construire, et un outil qui en déduit les commandes.

> 💡 **Intuition** — CMake est l'architecte : il lit le plan (`CMakeLists.txt`), regarde le terrain (le compilateur, les bibliothèques installées) et écrit les ordres de travail. `make` ou Ninja sont les ouvriers qui les exécutent, et ne refont que ce qui a changé. L'analogie s'arrête là : l'architecte ne vérifie pas le code ; une erreur de C++ reste une erreur du compilateur.

> 📖 **Définitions**
> - **`CMakeLists.txt`** : le fichier de description du projet, dans le dossier des sources.
> - **Configurer** : `cmake -S . -B build` lit les sources (`-S`), trouve le compilateur et les bibliothèques, et écrit les fichiers de construction dans un **dossier de construction** séparé (`-B build`) ; on ne mélange jamais les produits de la construction et les sources. **Construire** : `cmake --build build` lance le vrai outil (`make` par défaut) ; `-j 4` : quatre compilations en parallèle.
> - **Cible** (*target*) : un produit de la construction. `add_executable(hello main.cpp stats.cpp)` déclare un programme et ses sources ; `add_library` une bibliothèque.
> - **`target_include_directories(cible PRIVATE dossier)`** : ajoute `-I dossier` pour cette cible ; **`target_link_libraries(cible PRIVATE bib)`** : lie une bibliothèque, et ajoute ses en-têtes si elle les déclare (c'est le cas d'`Eigen3::Eigen`). `PRIVATE` : pour cette cible seulement.
> - **`find_package(Eigen3 3.4 REQUIRED NO_MODULE)`** : cherche une bibliothèque installée par le fichier de configuration qu'elle fournit (`Eigen3Config.cmake`) ; `REQUIRED` arrête tout si elle manque.
> - **Type de construction** : `-DCMAKE_BUILD_TYPE=Release` (optimisé : `-O3 -DNDEBUG` ; `NDEBUG` retire les `assert(condition)`, des vérifications qui arrêtent le programme si la condition est fausse) ou `Debug` (`-g`, sans optimisation : lent, mais lisible par un **débogueur** comme `gdb`, qui exécute le programme pas à pas). `-DNOM=valeur` règle une variable ; elle reste mémorisée dans `build/CMakeCache.txt`.
> - **`option(NOM "aide" OFF)`** : un interrupteur réglable par `-DNOM=ON` ; le lab en a deux, `SANITIZE` et `NATIVE`.
> - **La syntaxe de CMake** : des commandes `nom(arguments)` ; `set(ORT "…")` crée une variable, `${ORT}` lit sa valeur, `$ENV{HOME}` celle d'une variable d'environnement ; `if(…)`, `else()`, `endif()` ; `message(WARNING "…")` affiche un avertissement ; `set(X … CACHE PATH "aide")` crée une variable réglable par `-DX=…`. D'autres commandes du lab : `add_compile_options` et `add_link_options` (des options pour toutes les cibles), `set_target_properties` (une propriété d'une cible, comme son rpath).
> - **`compile_commands.json`** : la liste exacte des commandes de compilation (`CMAKE_EXPORT_COMPILE_COMMANDS`), que les éditeurs de code lisent pour comprendre le projet.

**Un exemple qui tourne : le programme du §2 avec CMake.** Le fichier entier :

```cmake
cmake_minimum_required(VERSION 3.25...4.2)  # the CMake versions this file was written for
project(hello LANGUAGES CXX)                # a C++ project named hello
set(CMAKE_CXX_STANDARD 20)                  # -std=c++20
add_executable(hello main.cpp stats.cpp)    # a target: the program and its sources
```

**Résultat** (machine de génération) :

```text
$ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
-- The CXX compiler identification is GNU 13.3.0
...
-- Configuring done (0.2s)
-- Generating done (0.0s)
-- Build files have been written to: /tmp/p14gen/snip/hello_cmake/build
$ cmake --build build
[ 33%] Building CXX object CMakeFiles/hello.dir/main.cpp.o
[ 66%] Building CXX object CMakeFiles/hello.dir/stats.cpp.o
[100%] Linking CXX executable hello
[100%] Built target hello
$ ./build/hello
mean latency: 10.55 ms
$ touch stats.cpp && cmake --build build
[ 33%] Building CXX object CMakeFiles/hello.dir/stats.cpp.o
[ 66%] Linking CXX executable hello
[100%] Built target hello
```

On retrouve les deux compilations et l'édition de liens du §2. `touch stats.cpp` change la date du fichier comme si on l'avait modifié : seul `stats.cpp` est recompilé, puis tout est relié. Sur un projet de mille fichiers, c'est la différence entre trente secondes et une heure. Le `CMakeLists.txt` du lab, plus long, se lit de la même façon (étape C).

> ✅ **Comment vérifier** — `cmake --build build --verbose` affiche les vraies commandes de `g++` (on y retrouve `-O3`, les `-I` et les bibliothèques) ; `ls build` montre les produits.

> ⚠️ **Pièges**
> - **Une bibliothèque introuvable** : `find_package` échoue à la configuration. Le message réel, Eigen absent :
>   ```text
>   CMake Error at CMakeLists.txt:3 (find_package):
>     Could not find a package configuration file provided by "Eigen3" (requested
>     version 3.4) with any of the following names:
>       Eigen3Config.cmake
>       eigen3-config.cmake
>   ```
>   Remède : installer le paquet de développement (`libeigen3-dev`), ou donner son dossier (`-DEigen3_DIR=…`).
> - **Un réglage mémorisé** : `-DCMAKE_BUILD_TYPE=Debug` une fois, et le dossier `build/` reste en Debug. Remède : un dossier par configuration (`build`, `build-debug`, `build-asan`), ou effacer `build/` et reconfigurer.
> - **Configurer dans le dossier des sources** (`cmake .`) : des dizaines de fichiers générés se mêlent à ton code. Remède : toujours `-B build`.
> - **Mesurer un programme construit en Debug** : il peut être des dizaines de fois plus lent ; une bibliothèque comme Eigen y perd presque tout (le lab le mesure). Remède : vérifier `CMAKE_BUILD_TYPE` avant toute mesure.

> 🏭 **En entreprise** — CMake est le standard de fait : PyTorch, ONNX Runtime, OpenCV, LLVM (une famille de compilateurs) se construisent avec. On y ajoute Ninja (un outil qui exécute les ordres de construction, plus rapide que `make`), des *presets* (des configurations nommées dans `CMakePresets.json`), et un gestionnaire de paquets C++ (vcpkg, Conan) pour les dépendances. Lire un `CMakeLists.txt` inconnu, c'est chercher les `add_executable`, `add_library` et `target_link_libraries` : le graphe des cibles.

---

## §5 · Eigen : l'algèbre linéaire en C++

*Exercices : P14.3 ; lab : étape E.*

**Pourquoi.** Écrire un produit de matrices en trois boucles est facile ; l'écrire **vite** demande des semaines (des blocs adaptés aux **caches**, les petites mémoires rapides du processeur, et des **instructions vectorielles**, qui calculent plusieurs nombres à la fois : les jeux d'instructions de P01 §4). En C++, on prend une bibliothèque : Eigen est la plus répandue (TensorFlow, ROS, de nombreux logiciels de robotique et de vision). C'est l'équivalent C++ de NumPy pour les matrices.

> 🔗 **Pont** — workbookIA §23.5.1 (« Remodeler ») : un tenseur est une seule liste de valeurs, lue en ordre C, le dernier indice variant le plus vite. P07 §1 : un tenseur, c'est un stockage, une forme et des pas. Eigen, par défaut, lit le même stockage dans l'autre ordre.

> 💡 **Intuition** — Avec Eigen, `c = a * b + d` n'est pas calculé opération par opération : Eigen écrit une **recette** (« produit, puis somme ») et l'exécute d'un bloc à l'affectation, sans tableau intermédiaire. L'analogie s'arrête là : certaines recettes (les produits) gardent un intermédiaire par sécurité, et `noalias()` le supprime quand tu sais qu'il est inutile.

> 📖 **Définitions**
> - **Bibliothèque d'en-têtes** (*header-only*) : tout le code est dans les en-têtes ; rien à lier, il suffit de `-I/usr/include/eigen3` (ou `Eigen3::Eigen` en CMake).
> - **`Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic>`**, abrégé **`MatrixXf`** : une matrice de `float` dont la taille est fixée à l'exécution ; `Vector3f` : un vecteur de 3 `float` de taille fixe. `m(i, j)` : un élément ; `m * v` : un produit ; `m.transpose()` : la transposée.
> - **Ordre de rangement** : **par colonnes** (*column-major*, le défaut d'Eigen et de Fortran, un ancien langage de calcul scientifique : les éléments d'une colonne se suivent en mémoire) ou **par lignes** (*row-major*, l'ordre C de NumPy et de PyTorch, workbookIA §23.5.1). `Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>` range par lignes.
> - **`Eigen::Map<T>(adresse, lignes, colonnes)`** : une matrice Eigen qui **lit la mémoire d'un autre** (un `std::vector`, un tableau NumPy) sans la copier. Écrire dans la `Map` écrit dans le tableau d'origine.
> - **Expression** (*expression template*) : le type que rend `a + b` avant l'affectation : une recette, pas un résultat. **`c.noalias() = a * b`** : affirme que `c` n'est ni `a` ni `b`, et évite un tableau temporaire.

**Un exemple qui tourne : le même tableau, deux lectures** (`lab/exemples/s4_eigen.cpp`, avec `#include <Eigen/Dense>` en tête) :

```cpp
std::vector<float> data = {1, 2, 3, 4, 5, 6};  // a NumPy array (2, 3) in C order
using RowMajor = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
Eigen::Map<Eigen::MatrixXf> wrong(data.data(), 2, 3);  // Eigen's default: column-major
Eigen::Map<RowMajor> right(data.data(), 2, 3);
std::cout << "column-major view:\n" << wrong << "\nrow-major view:\n" << right << "\n";
Eigen::Vector3f w(0.5f, -1.0f, 2.0f);
std::cout << "right * w = " << (right * w).transpose() << "\n";  // a matrix-vector product
right(0, 0) = 100;  // a Map writes into the vector itself
std::cout << "data[0] = " << data[0] << "\n";
```

**Résultat** (`g++ -std=c++20 -O2 -I/usr/include/eigen3 s4_eigen.cpp -o s4 && ./s4`, machine de génération) :

```text
column-major view:
1 3 5
2 4 6
row-major view:
1 2 3
4 5 6
right * w = 4.5   9
data[0] = 100
```

Les six mêmes nombres, deux matrices différentes, **sans aucun message** : lue par colonnes, la mémoire d'un tableau NumPy donne une matrice mélangée (ici, ni la bonne, ni sa transposée en forme 2 × 3). Le produit vaut bien $1 \times 0{,}5 - 2 + 3 \times 2 = 4{,}5$ et $2 - 5 + 12 = 9$. La dernière ligne prouve qu'une `Map` ne copie pas : écrire dans `right` a modifié `data`.

> ✅ **Comment vérifier** — Sur une petite matrice, comparer le résultat d'Eigen à celui de NumPy (le lab compare trois produits et affiche l'écart maximal) ; afficher une `Map` avant de calculer avec.

> ⚠️ **Pièges**
> - **L'ordre par défaut** : une `Map<MatrixXf>` sur des données NumPy ou PyTorch lit par colonnes. Remède : `Eigen::RowMajor` pour tout ce qui vient de Python (pybind11 a le même piège avec ses conversions Eigen, sa documentation le signale).
> - **`auto` avec une expression** : `auto c = a + b;` garde la **recette**, qui pointe vers `a` et `b` ; si l'un change ou disparaît, `c` aussi. Remède : écrire le type (`Eigen::MatrixXf c = a + b;`) ou `(a + b).eval()`, qui calcule la recette tout de suite.
> - **Eigen en Debug** : sans optimisation, ses couches d'abstraction ne disparaissent pas, et un produit devient des dizaines de fois plus lent. Remède : mesurer en Release.
> - **Les options du processeur** : sans `-march=native`, le compilateur vise le processeur x86-64 de base (ses instructions vectorielles, SSE2, traitent 4 `float` à la fois), pour que le programme tourne partout, et Eigen n'utilise pas l'AVX-512 du Xeon (16 `float` à la fois, P01). Avec, le programme est plus rapide mais ne tourne que sur des processeurs aussi récents. Remède : décider selon la machine cible (le lab mesure les deux).

> 🏭 **En entreprise** — Eigen sert dans la vision et la robotique (géométrie, filtres, optimisation), et dans les bibliothèques qui ont besoin d'algèbre sans dépendre d'une BLAS. Pour de très gros produits de matrices, on appelle une BLAS optimisée (*Basic Linear Algebra Subprograms*, la bibliothèque standard des produits de matrices, P07 : OpenBLAS, MKL ; NumPy en utilise déjà une). Un recruteur en robotique attend que tu lises du code Eigen et que tu saches l'ordre de rangement de chaque tableau.

---

## §6 · pybind11 : du C++ pour Python

*Exercices : P14.4, P14.5, P14.6 ; lab : étape H.*

**Pourquoi.** Deux situations reviennent sans cesse : une boucle Python trop lente que NumPy ne sait pas vectoriser, et une bibliothèque C++ existante qu'on veut appeler depuis Python. Réécrire tout le programme en C++ est rarement la bonne réponse ; écrire **une** fonction en C++ et l'appeler depuis Python l'est souvent. C'est ainsi que sont faits NumPy, PyTorch et ONNX Runtime : le paquet Python d'ONNX Runtime est lui-même un module pybind11 (§1).

> 💡 **Intuition** — pybind11 est un interprète à la frontière : il traduit un `int` Python en `int` C++, un tableau NumPy en adresse mémoire, une exception C++ en exception Python, dans les deux sens. L'analogie s'arrête là : pour un tableau NumPy, il ne traduit rien du tout s'il peut l'éviter ; il te prête la mémoire du tableau.

> 📖 **Définitions**
> - **Module d'extension** : un fichier `.so` que Python importe comme un module ; son nom se termine par un suffixe propre à la version de Python (`.cpython-313-x86_64-linux-gnu.so` ; `sysconfig.get_config_var('EXT_SUFFIX')` le donne).
> - **`PYBIND11_MODULE(nom, m) { … }`** : déclare le module ; `nom` doit être **le nom du fichier** (sans le suffixe). **`m.def("f", &f, py::arg("x"), "doc")`** : expose la fonction C++ `f` (`&f` : son adresse) sous le nom `f`, avec un argument nommé `x` et une documentation ; `m.doc() = "…"` documente le module.
> - **Conversions automatiques** : `int`, `double`, `bool`, `std::string` dans les deux sens ; `std::pair` et `std::tuple` deviennent des tuples ; `std::vector` une liste (avec `#include <pybind11/stl.h>`, en copiant).
> - **`py::array_t<T, options>`** : un tableau NumPy de `T`, reçu par le **protocole de tampon** (*buffer protocol*, la façon standard d'exposer sa mémoire en Python), sans copie quand c'est possible. `py::array::forcecast` convertit les autres types (des `float64` vers `float32`) ; `py::array::c_style` exige l'ordre C contigu, et fait une copie contiguë si le tableau ne l'est pas (une vue `x[:, ::2]`, P07 §1) ; `c_style | forcecast` (le `|` combine les deux options) demande les deux.
> - **Lire et écrire un `py::array_t`** : `a.ndim()`, `a.shape(i)`, `a.size()`, `a.data()` (l'adresse), `a.unchecked<2>()` (un accès `(i, j)` sans vérification, pour les boucles), `a.mutable_unchecked<2>()` (en écriture). `py::array_t<float> out({n, c});` crée un nouveau tableau, possédé par Python ; les dimensions sont des `py::ssize_t` (l'entier signé de pybind11 pour les tailles) : un `int k` s'écrit `{n, static_cast<py::ssize_t>(k)}`, sinon la compilation échoue sur `no matching function for call to 'array_t(<brace-enclosed initializer list>)'`.
> - **Traduction des exceptions** : `std::invalid_argument` (comme `std::domain_error`, `std::length_error`, `std::range_error`) → `ValueError`, `std::out_of_range` → `IndexError`, `std::bad_alloc` → `MemoryError`, `std::overflow_error` → `OverflowError`, les autres `std::exception` → `RuntimeError`.
> - **GIL** (*Global Interpreter Lock*) : le verrou qui ne laisse qu'un fil d'exécution à la fois manipuler les objets Python. Un calcul C++ qui ne touche aucun objet Python peut le rendre (`py::gil_scoped_release`) pour laisser travailler les autres fils (le `fastprep.cpp` du lab le fait).
> - **Compiler un module** : à la main, `g++ -O2 -std=c++20 -shared -fPIC $(python -m pybind11 --includes) f.cpp -o f$(suffixe)` ; avec CMake, `find_package(pybind11 CONFIG)` puis `pybind11_add_module(nom f.cpp)`.

**Un exemple qui tourne : un premier module** (`lab/exemples/minimath.cpp`) :

```cpp
#include <stdexcept>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;

double scale_sum(py::array_t<double, py::array::c_style | py::array::forcecast> values,
                 double factor) {
  if (factor <= 0) throw std::invalid_argument("factor must be positive");
  double total = 0.0;
  const double* data = values.data();  // the NumPy array's memory, without a copy
  for (py::ssize_t i = 0; i < values.size(); ++i) total += data[i] * factor;
  return total;
}

PYBIND11_MODULE(minimath, m) {
  m.doc() = "a first C++ module";
  m.def("scale_sum", &scale_sum, py::arg("values"), py::arg("factor") = 1.0,
        "Sum of values * factor.");
}
```

On le compile, puis on l'importe :

```bash
g++ -O2 -std=c++20 -shared -fPIC $(python -m pybind11 --includes) minimath.cpp \
    -o minimath$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
python -c "
import numpy as np, minimath
print(minimath.scale_sum(np.arange(4.0), factor=2.0))
print(minimath.scale_sum([1, 2, 3]))
print(minimath.scale_sum.__doc__)
try:
    minimath.scale_sum(np.ones(3), factor=-1)
except ValueError as error:
    print('ValueError:', error)"
```

`$(commande)` remplace la commande par ce qu'elle affiche : `python -m pybind11 --includes` donne les deux `-I` (les en-têtes de Python et ceux de pybind11). **Résultat** (machine de génération) :

```text
12.0
6.0
scale_sum(values: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], factor: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> float

Sum of values * factor.

ValueError: factor must be positive
```

$(0 + 1 + 2 + 3) \times 2 = 12$ ; une liste Python `[1, 2, 3]` a été convertie en tableau de `double` (`forcecast`), et `factor` a pris sa valeur par défaut. pybind11 a écrit la signature Python tout seul. Le `throw std::invalid_argument` est devenu un `ValueError`, que Python peut rattraper ; une chaîne `'abc'` à la place du tableau donne `TypeError: scale_sum(): incompatible function arguments`.

> ✅ **Comment vérifier** — Tester le module avec pytest contre NumPy, sur des cas normaux, des cas limites et des erreurs : c'est exactement ce que font les tests des katas P14.5 et P14.6 (ils compilent ton fichier, puis l'importent). Un test vérifie aussi que le tableau d'entrée n'a pas été modifié.

> ⚠️ **Pièges**
> - **Un nom de module différent du nom de fichier** : `ImportError: dynamic module does not define module export function (PyInit_mathx)` (mesuré en renommant `minimath…so` en `mathx…so`). Remède : `PYBIND11_MODULE(nom, m)` et le fichier `nom.cpython-…so` portent le même nom.
> - **Un tableau non contigu lu comme contigu** : sans `c_style`, `a.data()` d'une vue `x[:, ::2]` donne la mémoire d'origine, avec ses trous. Remède : `c_style` (une copie contiguë si besoin), ou les accès `unchecked`, qui suivent les pas (*strides*).
> - **Rendre l'adresse d'un `std::vector` local** dans un `py::array_t` sans le copier : le vector meurt à la fin de la fonction, le tableau Python pointe dans le vide. Remède : créer le tableau de sortie avec `py::array_t<T> out(forme)` et écrire dedans, ou copier.
> - **Modifier le C++ sans recompiler, ou sans relancer Python** : un module déjà importé ne se recharge pas. Remède : recompiler, puis relancer l'interpréteur (les tests le font à chaque `pytest`).
> - **Une division entière par zéro (ou un `%`) ou un accès hors du tableau dans ton C++** : ce n'est pas une exception Python ; le processus Python entier meurt, pytest compris, avec `Fatal Python error: Floating-point exception` ou `Fatal Python error: Segmentation fault` (le shell ajoute `Floating point exception` ou `Segmentation fault`). Une division de `float` par zéro, elle, donne `inf` ou `nan` sans planter. Remède : vérifier les arguments en tête de fonction et lever `std::invalid_argument`.

> 🏭 **En entreprise** — pybind11 est le choix le plus courant ; nanobind (du même auteur, plus léger et plus rapide à compiler), Cython et l'API C de Python sont les alternatives. PyTorch a son propre outil pour ses extensions (`torch.utils.cpp_extension`), construit sur pybind11. Pour distribuer un module, on le compile en *wheel* (le format des paquets Python compilés) avec scikit-build-core, une wheel par version de Python et par système.

---

## §7 · ONNX Runtime en C++ : TriVision sans Python

*Exercices : P14.4, P14.8, P14.10 ; lab : étapes F à H.*

**Pourquoi.** Imagine que le PC industriel de TriVision pilote déjà le tapis roulant avec un logiciel en C++, comme souvent dans l'industrie. Y ajouter Python (un interpréteur, NumPy, des dizaines de paquets, leurs mises à jour) est possible, mais lourd. ONNX Runtime a une API C++ : le modèle exporté en P11 se charge directement dans le programme existant. Et comme le paquet Python est une enveloppe autour de la même bibliothèque, les deux doivent prédire les mêmes classes ; à quel chiffre près, le lab le mesure.

> 🔗 **Pont** — P11 §2 : l'export ONNX de TriVision, la session ONNX Runtime en Python et la vérification de parité ; P11 §1 : la latence p50 et p95 et la mémoire de pointe, que le lab réutilise pour comparer Python et C++.

> 💡 **Intuition** — La bibliothèque d'ONNX Runtime est un moteur ; Python et C++ sont deux tableaux de bord branchés dessus. L'analogie s'arrête là : chaque tableau de bord a ses propres coûts (démarrer, préparer l'image avant de la donner au moteur), et c'est ce que le lab mesure.

> 📖 **Définitions**
> - **API C et API C++** : ONNX Runtime expose une API en C (des fonctions et des pointeurs, stable d'une version à l'autre) ; l'API C++ (`onnxruntime_cxx_api.h`) est une couche d'en-têtes au-dessus, qui ajoute le RAII et les exceptions. Le code de ces en-têtes est compilé **dans ton programme**, et appelle les fonctions de la bibliothèque.
> - **`Ort::Env`** : l'environnement, un par programme (journal, réglages globaux). **`Ort::SessionOptions`** : les réglages d'une session (`SetIntraOpNumThreads(n)` : le nombre de fils de calcul ; `SetGraphOptimizationLevel` : les optimisations de graphe de P11 §2). **`Ort::Session`** : le modèle chargé et optimisé ; détruit, il libère tout (RAII).
> - **Noms des entrées et des sorties** : `session.GetInputNameAllocated(0, allocator)` rend un `Ort::AllocatedStringPtr`, un pointeur intelligent vers le nom (ici `images`) ; garde-le vivant tant que tu t'en sers. `Ort::AllocatorWithDefaultOptions` est l'**allocateur** par défaut d'ONNX Runtime, l'objet qui lui fournit de la mémoire.
> - **`Ort::Value::CreateTensor<T>(memory_info, adresse, nombre, forme, rang)`** : un tenseur posé **sur ta mémoire**, sans copie ; la mémoire doit vivre jusqu'à la fin de `Run`. `Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)` dit que cette mémoire est sur le CPU (les deux arguments : les réglages ordinaires).
> - **`session.Run(options, noms d'entrée, tenseurs, n, noms de sortie, n)`** : exécute le modèle (`Ort::RunOptions{nullptr}` : les options par défaut) et rend un `std::vector<Ort::Value>` ; `GetTensorData<float>()` donne l'adresse des résultats.
> - **`Ort::Exception`** : l'exception levée par ONNX Runtime (modèle introuvable, mauvais type, mauvaise forme).

> 🕰️ **Mise à jour (novembre 2026)** — Depuis le 17 novembre 2026, le dépôt GitHub `microsoft/onnxruntime` répond « 404 » (son code, ses versions et l'archive `onnxruntime-linux-x64-1.32.0.tgz` qu'on téléchargeait pour le C++), sans explication de Microsoft ; d'autres dépôts liés (`onnxruntime-genai`, `onnxscript`) aussi. Les paquets publiés restent en ligne : `pip install onnxruntime` (PyPI) et le paquet officiel `Microsoft.ML.OnnxRuntime` sur NuGet (le dépôt de paquets de l'écosystème .NET de Microsoft, où il publie aussi la bibliothèque C++), qui contient la bibliothèque et les en-têtes pour Linux. Le script du lab (`get_onnxruntime.py`) prend ce paquet NuGet, vérifie son empreinte SHA-256, et range les fichiers comme dans l'ancienne archive. La documentation du site `onnxruntime.ai` répondait encore le 5 décembre 2026. Une leçon de **chaîne d'approvisionnement** (tout ce dont ton logiciel dépend, et d'où ça vient) : une dépendance téléchargée doit avoir une empreinte vérifiée **et** une source de secours.

**Un exemple qui tourne : le modèle de P11, une image grise** (`lab/exemples/s6_ort.cpp`, l'essentiel ; le fichier complet prend le chemin du modèle en argument) :

```cpp
Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
Ort::SessionOptions options;
options.SetIntraOpNumThreads(1);
Ort::Session session(env, "teacher.onnx", options);  // loads and optimizes the model

Ort::AllocatorWithDefaultOptions allocator;
auto input_name = session.GetInputNameAllocated(0, allocator);
auto output_name = session.GetOutputNameAllocated(0, allocator);
auto shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
// prints the input name, its shape and the output name

std::vector<std::uint8_t> image(3 * 96 * 128, 128);  // a grey image, C order (3, 96, 128)
std::array<std::int64_t, 4> dims = {1, 3, 96, 128};
auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
Ort::Value input = Ort::Value::CreateTensor<std::uint8_t>(memory, image.data(), image.size(),
                                                          dims.data(), dims.size());
const char* inputs[] = {input_name.get()};
const char* outputs[] = {output_name.get()};
auto results = session.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, 1);
const float* logits = results[0].GetTensorData<float>();  // 6 floats
```

Compilé à la main dans `lab/exemples/` (`ORT` est le dossier d'ONNX Runtime, installé à l'étape A du lab : `ORT=~/opt/onnxruntime-1.32.0`), puis lancé sur le modèle copié à l'étape A3 : `g++ -std=c++20 -O2 -I$ORT/include s6_ort.cpp -L$ORT/lib -lonnxruntime -Wl,-rpath,$ORT/lib -o s6 && ./s6 ../models/teacher.onnx`. **Résultat** (machine de génération), puis la même image dans ONNX Runtime pour Python :

```text
input images [ -1 3 96 128 ], output logits
logits: 0.338526 -0.0604949 -0.102407 -0.784013 0.711417 -0.158355
[ 0.33852628 -0.06049493 -0.10240701 -0.78401315  0.71141696 -0.1583553 ]
```

`-1` : la dimension du batch est libre (l'export de P11 l'a voulu ainsi). Les logits sont les mêmes ; `std::cout` en affiche 6 chiffres par défaut, NumPy 8. L'image, un `std::vector` de 36 864 octets rangés comme un tableau NumPy (3, 96, 128) en ordre C, n'a jamais été copiée : `CreateTensor` a posé le tenseur dessus. Le lab fait le même chemin avec les vraies images et ton prétraitement, et compare aux logits de Python sur les 378 images de validation.

> ✅ **Comment vérifier** — Mêmes entrées, mêmes logits que Python (le lab : `compare.py`, nombre de classes identiques et écart maximal des logits) ; puis la même accuracy que P11 sur la validation.

> ⚠️ **Pièges**
> - **Le mauvais type d'entrée** : un tenseur `float` pour une entrée `uint8` lève `Ort::Exception` : `Unexpected input data type. Actual: (tensor(float)) , expected: (tensor(uint8))`. Remède : lire le type et la forme dans la session (comme l'exemple) ou dans Netron (P11).
> - **Une exception non rattrapée** : sans `try`/`catch`, un modèle introuvable arrête le programme : `terminate called after throwing an instance of 'Ort::Exception'` puis `what():  Load model from teacher.onnx failed:Load model teacher.onnx failed. File doesn't exist`. Remède : un `try`/`catch (const Ort::Exception& e)` autour de `main`, qui affiche `e.what()` et rend un code de sortie non nul (le programme du lab le fait).
> - **La bibliothèque introuvable au lancement** : `error while loading shared libraries: libonnxruntime.so.1: cannot open shared object file` (§2). Remède : le rpath (`-Wl,-rpath,…` ; CMake : `BUILD_RPATH`).
> - **Libérer la mémoire de l'image avant `Run`** : `CreateTensor` ne copie pas ; si le `std::vector` meurt avant, le modèle lit une mémoire rendue. Remède : garder le vector vivant jusqu'au retour de `Run`.
> - **Des en-têtes et une bibliothèque de versions différentes** : les en-têtes demandent à la bibliothèque une version précise de son API ; une bibliothèque plus ancienne ne la fournit pas. Remède : les deux de la même version (le script du lab les prend dans le même paquet).
> - **Comparer des programmes réglés différemment** : par défaut, ONNX Runtime prend tous les cœurs (`0` fil = automatique) ; un programme à 1 fil contre un autre à 12 ne compare pas les langages. Remède : le même nombre de fils des deux côtés (le lab : `--threads`).

> 🏭 **En entreprise** — L'inférence en C++ sert là où Python est absent ou indésirable : logiciel embarqué, application de bureau, moteur de jeu, service à très faible latence, et dans les serveurs d'inférence eux-mêmes (Triton, P12, est en C++). On y garde les mêmes règles qu'en Python : le modèle versionné, un test de parité avec Python à chaque nouvelle version, des mesures sur la machine cible. Le lab montre ce qu'on y gagne vraiment.

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| `error: …` avec `fichier:ligne:colonne` | erreur de compilation | lire la première erreur ; corriger le code (§2) |
| `undefined reference to …` | un `.cpp` ou une bibliothèque manquent à l'édition de liens | `nm -C`, ajouter le fichier ou `-lnom` (§2) |
| `error while loading shared libraries: … cannot open shared object file` | bibliothèque partagée introuvable au lancement | rpath ; sinon `LD_LIBRARY_PATH` (§2, §7) |
| un nombre plausible mais faux, sans plantage | comportement indéfini (hors tableau, référence qui pend, débordement) | sanitizers `-fsanitize=address,undefined` (§3) |
| programme lent sans raison | construit sans optimisation (Debug, `-O0`) | Release ; vérifier `CMAKE_BUILD_TYPE` (§2, §4) |
| `Could not find a package configuration file provided by "…"` | bibliothèque absente pour CMake | installer le paquet `-dev`, ou `-D…_DIR` (§4) |
| matrice Eigen mélangée, sans erreur | ordre par colonnes appliqué à des données en ordre C | `Eigen::RowMajor` (§5) |
| `ImportError: dynamic module does not define module export function` | nom de module différent du nom de fichier | même nom dans `PYBIND11_MODULE` et le fichier (§6) |
| Python meurt (`Fatal Python error: Segmentation fault`, `… Floating-point exception`) | faute de mémoire ou division entière par zéro dans le C++ | vérifier les arguments, lever `std::invalid_argument` (§6) |
| `Unexpected input data type` | tenseur du mauvais type | lire le type d'entrée du modèle (§7) |

## Auto-évaluation

- [ ] Je sais compiler et lier un programme en deux fichiers, et dire à quelle étape appartient une erreur (§2).
- [ ] Je sais lire une fonction C++ et dire ce qui est copié, ce qui est référencé, et quand chaque objet est détruit (§3).
- [ ] Je sais trouver un bug de mémoire avec ASan et UBSan, et lire leur rapport (§3).
- [ ] Je sais lire et modifier un `CMakeLists.txt` : cibles, bibliothèques, Release et Debug (§4).
- [ ] Je sais passer un tableau NumPy à Eigen sans me tromper d'ordre (§5).
- [ ] Je sais écrire un module pybind11 qui reçoit un tableau NumPy, rend un tableau, lève `ValueError`, et le tester contre NumPy (§6).
- [ ] Je sais exécuter un modèle ONNX en C++ et prouver qu'il donne les mêmes logits qu'en Python (§7).
- [ ] Je sais dire, mesures à l'appui, ce qu'on gagne et ce qu'on ne gagne pas à passer de Python au C++ (§7, lab).

## Pour aller plus loin

- **[LearnCpp](https://www.learncpp.com/)** : un cours de C++ moderne gratuit et complet, du premier programme aux pointeurs intelligents ; le meilleur complément à ce module si tu veux aller plus loin.
- **[Les C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines)** (Stroustrup et Sutter) : les règles du C++ moderne, à consulter quand tu relis du code.
- **[Le tutoriel de CMake](https://cmake.org/cmake/help/latest/guide/tutorial/index.html)** : un projet construit pas à pas, de la première cible aux tests et à l'installation.
- **[La documentation d'Eigen](https://libeigen.gitlab.io/)** : le guide de démarrage, le tutoriel et la page sur l'ordre de rangement.
- **[pybind11 et NumPy](https://pybind11.readthedocs.io/en/latest/advanced/pycpp/numpy.html)** : `py::array_t`, `c_style`, `forcecast`, les accès `unchecked`.
- **[ONNX Runtime en C++](https://onnxruntime.ai/docs/get-started/with-cpp.html)** : la page de démarrage, et les liens vers la documentation de l'API C.
