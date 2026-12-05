# P13 · Keras 3, TensorFlow et JAX — corrigés

> Les mesures citées viennent de la machine de génération (2 vCPU, Keras 3.16.0, TensorFlow 2.22.0, JAX 0.11.2, PyTorch 2.11.0) ; toutes les sorties sont dans `solutions/lab/references_generation.txt`.

### P13.1 — Quel framework, pour quoi ?

a)
1. **JAX** : le code existe, écrit pour des TPU ; le réécrire coûterait plus cher que d'apprendre à le lire (§5, les sept étapes).
2. **LiteRT** : l'application embarque un fichier `.tflite` et le runtime LiteRT ; le modèle peut venir de Keras (export `litert`) ou de PyTorch (`litert-torch`).
3. **TensorFlow, ou Keras 3 avec le backend TensorFlow** : le serveur attend un SavedModel ; garder la chaîne existante évite de changer le service et ses clients.
4. **PyTorch** : Transformers abandonne TensorFlow et Flax à partir de sa version 5 (annoncée en décembre 2025).

b)
1. **Faux** : Keras 3 calcule aussi avec JAX ou PyTorch. Mais TensorFlow reste nécessaire pour `tf.data` et pour les exports SavedModel et LiteRT (lab : ils rechargent le modèle sous TensorFlow).
2. **Faux** : Keras lit `KERAS_BACKEND` à son premier import ; changer la variable ensuite ne change rien, sans message (mesuré, fiche §1).
3. **Faux** : JAX 0.12.1 exige NumPy 2.2 ou plus, et le workbook garde NumPy 2.1.3 (la version de workbookIA) ; d'où JAX 0.11.2.
4. **Vrai** : mesuré au lab (étape E), mêmes classes sur 378 images, logits à 3e-6 près.

**Erreur fréquente** : choisir « le meilleur framework » dans l'absolu ; la bonne réponse dépend de ce qui existe déjà (code, serveur, appareil).

### P13.2 — Lire un modèle Keras

a) et b), vérifiés par `model.summary()` à la génération :

| couche | sortie | paramètres |
|---|---|---|
| `Conv2D(8, 3, padding="same")` | (None, 32, 32, 8) | 3 × 3 × 3 × 8 + 8 = **224** |
| `BatchNormalization()` | (None, 32, 32, 8) | 4 × 8 = **32** (16 entraînables : γ et β ; 16 non : moyenne et variance glissantes) |
| `MaxPooling2D(2)` | (None, 16, 16, 8) | 0 |
| `Conv2D(16, 3)` (sans bordure) | (None, 14, 14, 16) | 3 × 3 × 8 × 16 + 16 = **1 168** |
| `GlobalAveragePooling2D()` | (None, 16) | 0 |
| `Dense(10)` | (None, 10) | 16 × 10 + 10 = **170** |

Total **1 594**, dont **16 non entraînables** : les statistiques glissantes de la batchnorm, mises à jour par des moyennes et non par le gradient.

c) Oui : c'est une chaîne, chaque couche reçoit la sortie de la précédente. Deux branches qui partent d'une même couche, non : il faut l'API fonctionnelle (ou une classe).

d) Transposer en (16, 32, 32, 3) : `x.permute(0, 2, 3, 1)` en PyTorch, `np.transpose(x, (0, 2, 3, 1))` en NumPy. Tel quel, Keras refuse la forme (il attend 3 canaux en dernier, il en trouve 32) ; un `reshape` passerait, en mélangeant les pixels (fiche §5).

**Variante** : `keras.Input(shape=(3, 32, 32))` avec `data_format="channels_first"` dans chaque couche existe, mais tout le reste de l'écosystème Keras attend les canaux en dernier.

### P13.3 — `compile`, `fit`, callbacks et `tf.data`

a) Sans `from_logits=True`, la loss traite les logits comme des probabilités : la valeur calculée est fausse et l'apprentissage se dégrade, **sans aucun message**. Remède : `keras.losses.SparseCategoricalCrossentropy(from_logits=True)` (ou une softmax en dernière couche, moins stable).

b) Meilleure `val_loss` : 0,90 à l'epoch 3. Les epochs 4 à 8 (0,95 ; 0,92 ; 0,93 ; 0,91 ; 0,94) ne l'améliorent pas : 5 epochs sans progrès, l'entraînement s'arrête **après l'epoch 8**, et `restore_best_weights=True` remet les poids de **l'epoch 3**. Sans cette option, le modèle garderait ceux de l'epoch 8.

c) `shuffle` puis `batch` mélange les **exemples**, puis les groupe : chaque lot contient des exemples de partout. `batch` puis `shuffle` mélange l'ordre des **lots**, mais chaque lot garde des exemples voisins : avec des données rangées, des lots d'une seule classe.

d) Le réservoir de 100 ne voit que les 100 prochaines images : les premiers lots ne contiennent presque que des `cardboard`, les suivants des `glass`… Il faut un réservoir de la taille du jeu (`shuffle(1765)`), ou mélanger les indices une fois en NumPy avant de construire le dataset.

e) `prefetch` prépare le lot suivant (lecture, conversion, mélange) **pendant** que le modèle calcule sur le lot courant : le CPU qui prépare et le calcul se recouvrent, au lieu d'attendre l'un l'autre (P09 §2, le goulot du `DataLoader`).

f) Ce modèle contient `RandomFlip`, dont `call` a `training=True` par défaut : appelé sans l'argument, il retourne encore des images au hasard. Mesuré : deux appels `best(x)` sur les mêmes 64 images diffèrent de 0,75 sur les logits, et un appel `best(x)` diffère de 0,54 de `best(x, training=False)`. `Dropout` et `BatchNormalization`, eux, ont `training=False` (ou `None`, traité comme l'inférence) par défaut.

### P13.4 — JAX : pur ou pas ?

a) Affiche **2** (mesuré) : le corps s'exécute au **traçage**, une fois par forme d'entrée ; le deuxième appel, même forme, réutilise le code compilé ; le troisième (forme 4) trace à nouveau. Un état global modifié dans une fonction `jit` n'est pas un compteur d'appels. Correction : compter **hors** de la fonction (`counter += 1` juste avant chaque appel, ou une petite fonction Python qui incrémente puis appelle `double`) ; pour afficher quelque chose à chaque exécution, `jax.debug.print`.

b) `TypeError: JAX arrays are immutable and do not support in-place item assignment.` Correction : `x = x.at[1].set(5.0)`.

c) `TracerBoolConversionError: Attempted boolean conversion of traced array with shape bool[].` : au traçage, `x.sum() > 0` n'a pas de valeur. Correction : `jnp.where(x.sum() > 0, x, -x)` (ou `jax.lax.cond`).

d) **Non** : même clé, mêmes nombres, `noise_a` et `noise_b` sont égaux. Correction : `key_a, key_b = jax.random.split(key)`, une clé par tirage.

e) Un **dictionnaire** de mêmes clés (`"w"`, `"b"`) et de mêmes formes ((5, 3) et (3,)) : le gradient de la loss par rapport à chaque tableau.

f) Le **lancement** du calcul : JAX rend la main avant la fin (exécution asynchrone). Il faut `f_jit(x).block_until_ready()` avant d'arrêter le chronomètre, et ne pas compter le premier appel (la compilation).

### P13.5 — Traduire d'un framework à l'autre

a)
```python
block = [
    layers.Conv2D(32, 3, padding="same", use_bias=False),
    layers.BatchNormalization(momentum=0.9, epsilon=1e-5),  # PyTorch: momentum 0.1, eps 1e-5
    layers.ReLU(),
    layers.MaxPooling2D(2),
]
```
Pour un pas de 1 et un noyau 3, `padding=1` et `padding="same"` sont identiques. Le momentum de Keras est le complément de celui de PyTorch (1 − 0,1 = 0,9), et l'epsilon de Keras vaut 1e-3 par défaut.

b) (512, 10) : le poids transposé, `W.T`.

c) (3, 3, 3, 32) : `W.transpose(2, 3, 1, 0)`, soit (kh, kw, entrée, sortie).

d) `keras.optimizers.Adam(learning_rate=1e-3, epsilon=1e-8)` : l'epsilon par défaut de Keras est 1e-7, celui de PyTorch 1e-8 ; β₁ = 0,9 et β₂ = 0,999 sont les mêmes. Les pas ne sont pourtant pas **exactement** les mêmes : Keras ajoute epsilon à √v **avant** la correction du biais (l'« epsilon chapeau » du papier d'Adam, dit sa documentation), PyTorch **après**. L'epsilon effectif de Keras vaut donc epsilon / √(1 − β₂ᵗ), bien plus grand pendant les premiers pas ; l'écart ne compte que lorsque les gradients sont petits devant epsilon. Pour un portage exact, on compare les poids après un pas, comme un test de parité (§5).

e)
```python
loss = loss_fn(model, batch)  # forward
optimizer.zero_grad()
loss.backward()  # the gradients, into p.grad
optimizer.step()  # the update
```
`params` est un pytree (un dictionnaire imbriqué) de tableaux : tous les poids du modèle, hors du modèle ; `opt_state` contient l'état de l'optimiseur (les moyennes d'Adam), que PyTorch garde dans l'objet `optimizer`.

**Erreur fréquente** : traduire mot à mot sans les valeurs par défaut ; le modèle tourne, et diverge lentement de l'original.

### P13.6 — Porter un modèle PyTorch en Keras 3, au chiffre près

**Démarche** : lister les poids des deux côtés (`state_dict()` et `layer.get_weights()`), puis les convertir couche par couche, en vérifiant chaque couche contre PyTorch (c'est ce que font les tests).

```python
def to_channels_last(images: np.ndarray) -> np.ndarray:
    images = np.asarray(images)
    if images.ndim != 4:
        raise ValueError(f"expected images (N, C, H, W), got shape {images.shape}")
    return np.ascontiguousarray(images.transpose(0, 2, 3, 1))


def copy_torch_to_keras(torch_model, keras_model) -> None:
    state = {name: t.detach().cpu().numpy() for name, t in torch_model.state_dict().items()}
    keras_model.get_layer("conv1").set_weights([state["conv1.weight"].transpose(2, 3, 1, 0)])
    keras_model.get_layer("conv2").set_weights(
        [state["conv2.weight"].transpose(2, 3, 1, 0), state["conv2.bias"]]
    )
    keras_model.get_layer("bn1").set_weights(
        [
            state["bn1.weight"],
            state["bn1.bias"],
            state["bn1.running_mean"],
            state["bn1.running_var"],
        ]
    )
    _, height, width, channels = keras_model.get_layer("flatten").input.shape
    weight = state["fc1.weight"].reshape(-1, channels, height, width).transpose(2, 3, 1, 0)
    keras_model.get_layer("fc1").set_weights(
        [weight.reshape(height * width * channels, -1), state["fc1.bias"]]
    )
    keras_model.get_layer("fc2").set_weights([state["fc2.weight"].T, state["fc2.bias"]])
```

**Le point délicat, `fc1`** : sa colonne `j` reçoit, chez PyTorch, l'entrée numéro `j` de la carte aplatie dans l'ordre (C, H, W). On redonne à la matrice sa forme (sortie, C, H, W), on la transpose en (H, W, C, sortie), l'ordre de Keras, puis on l'aplatit en (H·W·C, sortie). Résultat mesuré : 3e-8 d'écart sur les logits de 64 images.

**Erreurs fréquentes** (mesurées, fiche §5) : `fc1.weight.T` sans réordonner (0,058 d'écart pour des logits de 0,05 : le test sur le réseau entier échoue alors que ceux des convolutions passent) ; les quatre vecteurs de la batchnorm dans le désordre (moyenne et variance échangées : `nan`) ; `reshape` au lieu de `transpose` pour les images (0,02).

**Variante** : remplacer `Flatten` par `GlobalAveragePooling2D` dans les deux réseaux supprime le problème de l'ordre (une moyenne par canal, un seul ordre possible) ; c'est un choix d'architecture, à faire avant d'entraîner.

### P13.7 — Une loss en JAX, son gradient à la main, et `jax.grad`

```python
def cross_entropy(params, x, y):
    logits = linear_logits(params, x)
    picked = jnp.take_along_axis(logits, y[:, None], axis=1)[:, 0]
    return jnp.mean(jax.nn.logsumexp(logits, axis=1) - picked)


def manual_grads(params, x, y):
    logits = linear_logits(params, x)
    error = (jax.nn.softmax(logits, axis=1) - jax.nn.one_hot(y, logits.shape[1])) / x.shape[0]
    return {"w": x.T @ error, "b": error.sum(axis=0)}


def sgd_step(params, x, y, lr):
    loss, grads = jax.value_and_grad(cross_entropy)(params, x, y)
    return jax.tree.map(lambda p, g: p - lr * g, params, grads), loss
```

**La dérivée** : pour un exemple, $\partial L / \partial z_k = p_k - [k = y]$ (la softmax moins la bonne réponse, workbookIA ch. 18) ; la moyenne sur $n$ exemples divise par $n$ ; comme $z = xW + b$, $\partial L / \partial W = x^\top (P - Y)/n$ et $\partial L / \partial b$ est la somme des lignes de $(P - Y)/n$. Tests : moins de 1e-5 d'écart avec `jax.grad`, et une loss exacte pour des logits de plusieurs centaines (grâce à `logsumexp`).

**Erreurs fréquentes** : `jnp.log(jnp.sum(jnp.exp(logits)))` (inf pour des logits de 800) ; oublier `/ n` (gradient n fois trop grand) ; appeler `jax.grad` dans `manual_grads` (le kata perd son objet : un test l'interdit) ; une boucle Python sur les exemples, ou un `if` sur les valeurs (refusé sous `jit`) ; modifier le dictionnaire `params` reçu (`params[k] = …` : les tableaux JAX sont immuables, mais pas le dictionnaire ; un test l'appelle sans `jit` pour le voir).

**Variante** : `jax.nn.log_softmax(logits)` puis `-jnp.mean(log_p[jnp.arange(n), y])` ; et, pour vérifier un gradient sans `jax.grad`, les différences finies de workbookIA §18.14 (en float64 : `jax.config.update("jax_enable_x64", True)`).

### P13.8 — `vmap` : un exemple écrit, un lot calculé

```python
def batched_mlp(params, xs):
    return jax.vmap(mlp, in_axes=(None, 0))(params, xs)


def per_example_grads(params, xs, ys):
    return jax.vmap(jax.grad(example_loss), in_axes=(None, 0, 0))(params, xs, ys)


def ensemble_logits(stacked_params, xs):
    return jax.vmap(batched_mlp, in_axes=(0, None))(stacked_params, xs)


def pairwise_sq_dists(a, b):
    def sq_dist(u, v):
        return jnp.sum((u - v) ** 2)

    one_row = jax.vmap(sq_dist, in_axes=(None, 0))  # one u, every v
    return jax.vmap(one_row, in_axes=(0, None))(a, b)  # every u
```

**Pourquoi le test du nombre d'opérations** : une boucle Python est déroulée au traçage (fiche §4 : 150 opérations pour 50 tours) ; avec `vmap`, JAX écrit le calcul une fois, pour un lot de taille quelconque : le jaxpr a la même longueur pour 4 et pour 32 exemples.

**Erreurs fréquentes** : `mlp(params, xs)` directement (erreur de forme : `w1 @ x` attend un vecteur `x` de taille d, pas une matrice (n, d)) ; `in_axes=0` pour tout (JAX découperait aussi les paramètres, et se plaindrait de tailles incohérentes) ; une boucle et `jnp.stack` (juste, mais le test la refuse).

**Variante** : `pairwise_sq_dists` par diffusion, `jnp.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)` : même résultat ; `vmap` évite d'avoir à raisonner sur les axes ajoutés.

### P13.9 — Un pipeline `tf.data` pour TriVision

```python
def make_dataset(images, labels, *, batch_size, training, seed=0):
    images, labels = np.asarray(images), np.asarray(labels)
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"expected images (N, 3, H, W), got shape {images.shape}")
    if labels.shape != (len(images),):
        raise ValueError(f"expected {len(images)} labels, got shape {labels.shape}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")

    def convert(image, label):
        image = tf.transpose(tf.cast(image, tf.float32) / 255.0, perm=(1, 2, 0))  # (H, W, 3)
        return image, tf.cast(label, tf.int32)

    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(convert, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size, drop_remainder=training)
    return dataset.prefetch(tf.data.AUTOTUNE)
```

**Les choix** : mélanger les indices (avant `map`) coûte moins que mélanger des images déjà converties en float ; `map` en parallèle garde l'ordre (le défaut de `tf.data` est déterministe) ; `drop_remainder=True` à l'entraînement donne des lots de taille fixe (utile à JAX, qui recompile pour chaque nouvelle forme, fiche §4) ; à l'évaluation, on garde le dernier lot pour noter **toutes** les images.

**Erreurs fréquentes** (les deux premières sont attrapées par les tests, sur des images rangées dans l'ordre) : `shuffle` après `batch` (P13.3 c) ; un réservoir plus petit que le jeu ; `reshuffle_each_iteration=False` (le même ordre à chaque epoch) ; `tf.reshape` au lieu de `tf.transpose` ; convertir tout le tableau en float32 en NumPy avant (4 fois plus de mémoire, et le travail n'est plus parallèle).

**Variante** : `.cache()` après le `map` garde les images converties en mémoire après la première epoch ; utile quand la conversion coûte cher (décoder des JPEG), inutile ici.

### P13.10 — TriVision en Keras 3 : PyTorch, JAX, export LiteRT

Références (machine de génération, 2 vCPU) :
- **A** : `3.16.0 0.11.2 2.22.0 2.4.1` ; 1 765 et 378 images ; archive de 19,8 Mo.
- **B** : `conv1` 3 × 3 × 3 × 32 = **864** (pas de biais) ; `bn1` 4 × 32 = **128**, dont 64 entraînables (γ, β) ; non entraînables : 2 × (32 + 64 + 128) = **448** (moyennes et variances glissantes des trois batchnorms). Total 94 694, et 94 701 dans `train.py` : la `Normalization` adaptée ajoute moyenne (3), variance (3) et compteur (1).
- **C** : 🔮 (a) non, l'epoch 19 (0,706) ; (b) environ 0,70. `EarlyStopping`, lui, a remis en mémoire les poids de la meilleure `val_loss` (l'epoch 18) : d'où le rechargement de `best.keras` avant de mesurer.
- **E** : 🔮 (a) oui, 378/378 ; (b) non, 2,9e-6 d'écart (l'ordre des additions diffère d'une bibliothèque à l'autre).
- **F** : 🔮 (a) 3,6 fois (381,1 contre 107,0 ko) ; (b) 15 images (363/378), et 1,3 point d'accuracy en moins ; (c) 0,28 ms, 3,6 fois moins que le meilleur appel Keras. Le SavedModel par défaut n'est pas déterministe (`RandomFlip` actif) ; celui de `ExportArchive` redonne les logits de Keras exactement.
- **G** : 🔮 environ 6 fois (6,61 contre 1,06 ms ; 132 ms au premier appel) ; réseau à 0,55 sur la validation ; en tête des gradients par exemple, deux cartons pris pour du plastique.

**Ce qu'on attend de ta feuille** : tes mesures, et pour chaque 🔮 la raison de l'écart avec ta prédiction. Sur 12 vCPU, les durées baissent ; l'ordre des backends peut changer ; les accuracies doivent rester entre 0,68 et 0,73 environ, les tailles de fichiers à l'identique.

### P13.11 — Un modèle, trois backends

| backend | 1re epoch (s) | epoch médiane (s) | meilleure val accuracy (epoch) | `model(x, training=False)` (ms) | `predict_on_batch` (ms) |
|---|---|---|---|---|---|
| PyTorch | 5,46 | 4,80 | 0,706 (19) | 2,68 | 2,50 |
| JAX | 9,13 | 7,56 (6 à 11) | 0,717 (16) | 4,09 | 1,01 |
| TensorFlow | 3,98 | 3,37 | 0,709 (19) | 6,45 | 1,25 |

🔮 (a) Sur 2 vCPU : TensorFlow, PyTorch, puis JAX, dont les epochs varient beaucoup (une autre exécution : 9,6 s de médiane), parce que ses calculs se disputent les deux cœurs avec les threads de `tf.data`. (b) Non : 0,706 à 0,717, des écarts dans l'intervalle de Wilson (environ ± 4,6 points) ; chaque backend tire ses propres nombres aléatoires, mais deux exécutions du même backend donnent le même résultat. (c) JAX (1,01 ms), puis TensorFlow : `predict_on_batch` passe par une fonction préparée d'avance (compilée par XLA sous JAX, un graphe TensorFlow sous TensorFlow) ; l'appel direct `model(x)`, lui, exécute les opérations une à une (4 à 6,5 ms).

**Conclusion attendue** : sur ce CPU, TensorFlow entraîne le plus vite ; pour servir une image, la façon d'appeler compte autant que le backend (de 1 à 6,5 ms pour le même modèle), et LiteRT fait mieux que tous (0,28 ms, étape F). On mesure sur sa machine avant de choisir.

### P13.12 — « TensorFlow, PyTorch ou JAX : lequel pour un nouveau projet ? »

**Réponse modèle (60 s)** : « Ça dépend de ce qui existe déjà, de l'équipe et de la cible. Pour un nouveau projet de recherche ou de produit qui part de modèles publics, je prends PyTorch : la plupart des modèles et des dépôts récents sont en PyTorch, et Hugging Face ne garde que lui dans Transformers à partir de la version 5. JAX a du sens sur TPU ou dans une équipe qui l'utilise déjà, comme chez Google DeepMind : ses transformations, grad, jit et vmap, et la répartition sur plusieurs puces sont excellentes. TensorFlow, je le garde quand une infrastructure existe : TF Serving, des pipelines tf.data, ou des applications mobiles. Et Keras 3 permet de ne pas trancher tout de suite, puisque le même modèle tourne sur les trois backends. Quel que soit le choix, je prévois l'export : ONNX ou LiteRT selon la cible. »

**Relances** : « Pourquoi pas tout en Keras 3 ? » (la portabilité est réelle, mais l'écosystème de chaque backend, ses bibliothèques et ses outils de profilage, restent propres à lui ; et il faut rester dans l'API Keras) ; « Avez-vous comparé les backends ? » (oui : au lab, sur CPU, TensorFlow entraînait le plus vite, JAX le moins ; on mesure sur sa machine) ; « Et pour l'inférence ? » (le format d'export compte plus que le framework d'entraînement).

**Erreurs qui coûtent cher** : un avis tranché sans critère (« TensorFlow est mort ») ; ignorer ce qui existe déjà dans l'entreprise.

### P13.13 — « Comment déployer un modèle sur un téléphone ou une carte embarquée ? »

**Réponse modèle (60 s)** : « L'appareil n'a ni Python ni PyTorch : il faut un fichier compact et un petit runtime. Chez Google, c'est LiteRT, l'ancien TensorFlow Lite : un fichier .tflite, exécuté par un interpréteur qui délègue au CPU via XNNPACK, ou au GPU et au NPU du téléphone. Depuis Keras, c'est `model.export(format="litert")` ; depuis PyTorch, le convertisseur litert-torch ; ONNX Runtime Mobile est l'autre voie. Je quantifie ensuite : int8 dynamique, sans données, ou statique, calibré sur quelques centaines d'exemples représentatifs. Sur TriVision, l'int8 divisait la taille par 3,6 ; le dynamique ne changeait qu'une prédiction sur 378, le statique quinze. Et je vérifie tout : mêmes entrées, mêmes sorties qu'avant l'export, accuracy et latence mesurées sur l'appareil cible. »

**Relances** : « Comment choisissez-vous entre int8 dynamique et statique ? » (la mesure : taille, latence, accord avec le modèle float ; le statique est nécessaire sans calcul flottant) ; « Un export qui a mal tourné ? » (au lab, un SavedModel qui gardait une couche d'augmentation active : deux appels, deux réponses ; trouvé par la comparaison) ; « Et si l'opération n'est pas supportée par LiteRT ? » (la remplacer dans le modèle, ou autoriser des opérations TensorFlow, au prix de la taille du runtime).

**Erreurs qui coûtent cher** : livrer un export sans l'avoir comparé au modèle d'origine ; parler de quantification sans mesure d'accuracy.

### P13.14 — « On vous confie un dépôt de recherche en JAX : par où commencez-vous ? »

**Réponse modèle (60 s)** : « D'abord le cadre : README, licence, fichiers de dépendances, pour connaître les versions de JAX et des bibliothèques autour, Flax et Optax en général. Puis les points d'entrée : le script d'entraînement et sa configuration. Ensuite le modèle : en JAX, c'est une fonction pure qui prend les paramètres et les données ; je repère la fonction de passe avant, la loss, et le pas d'entraînement, souvent compilé avec jax.jit, avec jax.value_and_grad et une mise à jour Optax. Je fais tourner un batch minuscule en affichant les formes, et `jax.make_jaxpr` si je dois voir ce qui est tracé. Je fais attention aux pièges propres à JAX : les clés aléatoires qu'on découpe, les formes fixes pour éviter les recompilations, le float32 par défaut. Et si je dois porter le modèle en PyTorch, je fais un test de parité, couche par couche. »

**Relances** : « Qu'est-ce qu'une fonction pure, pourquoi JAX l'exige ? » (même entrée, même sortie, aucun effet de bord ; c'est ce qui permet de la tracer une fois, puis de la dériver, compiler, vectoriser) ; « Pourquoi le premier pas est-il si lent ? » (le traçage et la compilation, 132 ms au lab, puis 1 ms par pas) ; « Comment vérifiez-vous un portage ? » (mêmes poids, mêmes entrées, sorties comparées à 1e-5 près).

**Erreurs qui coûtent cher** : vouloir tout réécrire avant d'avoir fait tourner le code ; confondre l'état caché de PyTorch (l'optimiseur, le générateur aléatoire) avec l'état explicite de JAX.
