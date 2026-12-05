# P14 · Indices

> **Bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3.** Les 💼 n'ont pas d'indices : leur corrigé donne une réponse modèle.

### P14.1 — Trois messages, trois étapes

1. Fiche §2 : les trois étapes, le schéma, et les pièges (chacun cite son message type).
2. Une erreur avec `fichier:ligne:colonne: error:` vient du compilateur ; `undefined reference` vient de `ld` ; `error while loading shared libraries` arrive au lancement. Un programme qui rend un nombre faux sans planter relève du §3. Pour c), regarde la définition de l'API C++ d'ONNX Runtime au §7.
3. b) Un `U` dans un `.o` est un symbole utilisé mais défini ailleurs : qui le définit ? d) L'une des corrections est une variable d'environnement, l'autre une option de l'édition de liens (`-Wl,-rpath,…`) ; demande-toi ce qui se passe si quelqu'un lance le programme sans connaître la variable.

### P14.2 — Lire du C++ : copies, références, durées de vie

1. Fiche §3 : les définitions (passage par valeur, par référence, `std::vector`, `std::unique_ptr`, `std::move`) et les pièges ; l'exemple `Buffer`.
2. Pour chaque ligne, demande-toi : qui possède la mémoire ? est-elle copiée ? existe-t-elle encore au moment où on la lit ? Un `std::vector` créé avec `n` éléments n'a, en général, pas de place pour un de plus.
3. a) Un `float` fait 4 octets. c) Après un `push_back` qui manque de place, les éléments sont dans une nouvelle zone et l'ancienne est rendue. d) Un `unique_ptr` dont on a pris le contenu par `std::move` vaut `nullptr`. f) Fiche §3, les sanitizers.

### P14.3 — La mémoire d'une image et d'une matrice

1. Fiche §5 (l'exemple des six nombres) et §6 (`c_style`) ; P07 §1 (stockage, pas) ; workbookIA §23.5.1 (l'ordre C).
2. Écris les six cases mémoire, puis remplis la matrice demandée colonne par colonne (Eigen par défaut) ou ligne par ligne. Pour `a.T`, `np.shares_memory` dit que rien n'a bougé en mémoire : seule la façon de lire change.
3. d) En HWC, une ligne de l'image occupe `W * 3` octets et un pixel 3 ; en CHW, un plan occupe `H * W` octets et une ligne `W`. e) Multiplie les trois dimensions ; un `float32` fait 4 octets.

### P14.4 — Lire un CMakeLists, un binding et un appel d'ONNX Runtime

1. Fiche §4 (cibles, `target_link_libraries`, type de construction), §6 (`m.def`, `py::arg`, `c_style`, `forcecast`), §7 (`CreateTensor`, pièges).
2. a) Les en-têtes suffisent à compiler ; que faut-il à l'édition de liens ? b) `CMAKE_BUILD_TYPE` est mémorisé dans le cache. c) Sans `py::arg`, pybind11 ne connaît pas les noms des paramètres. e) À quel moment la mémoire de `chw` est-elle rendue, et quand le modèle la lira-t-il ?
3. a) Une ligne `target_link_libraries(infer PRIVATE …)`. d) `forcecast` et `c_style` peuvent produire une seule copie, à la fois convertie et contiguë : combien de valeurs a la vue, et combien d'octets fait un `float32` ? e) Deux solutions : le vector vit chez l'appelant, ou le tenseur possède sa propre mémoire (`Ort::Value::CreateTensor<std::uint8_t>(allocator, forme, rang)`, puis une copie dans `GetTensorMutableData<std::uint8_t>()`).

### P14.5 — Softmax et top-k en C++, pour Python

1. Fiche §6 (l'exemple `minimath`, `py::array_t`, `unchecked`, la création d'un tableau, la traduction des exceptions) et §3 (`std::vector`, lambda, exceptions) ; la docstring de chaque fonction ; pour `std::partial_sort` et `std::iota`, la page de cppreference (`https://en.cppreference.com/w/cpp/algorithm/partial_sort`).
2. Pour chaque fonction : vérifie les arguments et lève `std::invalid_argument` ; crée le tableau de sortie (`py::array_t<float> probs({n, c});`) ; parcours les lignes avec `unchecked<2>()` en lecture et `mutable_unchecked<2>()` en écriture. Softmax : le maximum de la ligne, puis les exponentielles décalées, leur somme, la division. Top-k : les indices 0 à c − 1 (`std::iota`), triés par valeur décroissante avec une règle pour les égalités (`std::partial_sort` ne trie que les k premiers). La ligne `m.def` de `top_k` suit celle de `softmax`, avec deux `py::arg`.
3. Les lignes clés :

   ```cpp
   auto in = logits.unchecked<2>();
   auto out = probs.mutable_unchecked<2>();
   std::partial_sort(order.begin(), order.begin() + k, order.end(),
                     [&](std::int64_t a, std::int64_t b) { /* larger value first, then smaller index */ });
   return {indices, values};  // std::pair becomes a Python tuple
   ```

   Les dimensions d'un `py::array_t` sont des `py::ssize_t` : avec `int k`, écris `{n, static_cast<py::ssize_t>(k)}` (sinon : `no matching function for call to 'array_t(<brace-enclosed initializer list>)'`). `order.begin() + k` désigne la position `k` du vecteur `order` (fiche, l'encadré 🧩). Si pytest s'arrête net sur `Fatal Python error: Segmentation fault`, ton code lit hors d'un tableau (un `k` trop grand non vérifié, par exemple) : vérifie les arguments **avant** toute boucle.

### P14.6 — Réduire une image de caméra en C++, à parité avec NumPy

1. Fiche §3 (`std::span`, `std::vector`, les types entiers, les exceptions) ; ta réponse à P14.3 d) (les deux formules d'indice) ; la docstring de `box_downscale`.
2. D'abord toutes les vérifications, **dans cet ordre** : le facteur (avant toute division ou tout `%` par lui), la hauteur et la largeur, la divisibilité, le nombre d'octets. Puis le vecteur de sortie de `3 × (H/f) × (W/f)` valeurs ; quatre boucles (ligne et colonne de sortie, puis ligne et colonne dans le bloc) qui accumulent les trois canaux dans des entiers de 32 bits ; enfin l'arrondi entier et l'écriture en CHW.
3. Le squelette :

   ```cpp
   std::uint32_t sum[3] = {0, 0, 0};          // one sum per channel, wide enough for 16 * 255
   // for each pixel of the block: sum[c] += frame[((oy * f + dy) * width + (ox * f + dx)) * 3 + c];
   out[(c * out_rows + oy) * out_cols + ox] = static_cast<std::uint8_t>((sum[c] + area / 2) / area);
   ```

   Si pytest s'arrête net sur `Fatal Python error: Floating-point exception`, ton code divise (ou fait un `%`) un entier par un facteur nul avant de l'avoir vérifié.

### P14.7 — Trois bugs que le compilateur laisse passer

1. Fiche §3 : comportement indéfini, sanitizers, pièges (une boucle, une référence, un débordement) ; lab, étape D2 pour lire un rapport.
2. Dans chaque rapport, la ligne `#0 … bug_hunt.cpp:NN` désigne l'endroit ; le type d'erreur (`heap-buffer-overflow`, `heap-use-after-free`, `signed integer overflow`) désigne la famille. Corrige **un** bug à la fois, puis reconstruis et relance.
3. Les trois familles, dans l'ordre : une boucle qui fait un tour de trop ; une référence vers un élément d'un `std::vector` qui grandit ; un produit d'`int` trop grand pour un `int`. Pour le dernier, le **premier** facteur doit déjà être en 64 bits : une conversion explicite (l'encadré 🧩 de la fiche).

### P14.8 — TriVision en C++ contre Python

1. `03_lab.md`, étape par étape ; fiche §2 (étape B), §4 (C), §5 (E), §7 (F à H) ; P11 §1 pour lire des percentiles et une mémoire de pointe.
2. Pour chaque 🔮, découpe le travail en étapes (démarrer, préparer l'image, faire tourner le modèle) et demande-toi, pour chacune, quel code la fait et dans quel langage. Pour la mémoire, fais la liste de ce que chaque programme charge.
3. Si `trivision_infer` manque après l'étape C : CMake n'a pas trouvé ONNX Runtime (un avertissement `ONNX Runtime not found` à la configuration) ; refais A2, puis reconfigure. Si `import fastprep` échoue : la configuration n'a pas trouvé pybind11 (`-Dpybind11_DIR=$(python -m pybind11 --cmakedir)`), ou le module a été construit pour un autre Python (`-DPython_EXECUTABLE=$(which python)`, avec l'environnement du dépôt activé).
