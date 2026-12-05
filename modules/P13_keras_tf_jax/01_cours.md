# P13 · Keras 3, TensorFlow et JAX — fiche de cours

| | |
|---|---|
| **Durée** | 9 h 35 : lecture 2 h 20, questions 1 h 40, katas 3 h, lab 2 h 20, entretiens 15 min |
| **Métiers** | ML Engineer, AI Research Engineer |
| **Quand** | pendant la partie VI de workbookIA (chapitres 25 à 29), après P12 (ou juste après P11 : P13 ne se sert pas de P12) |
| **Prérequis** | workbookIA ch. 18 (§18.14 : vérifier un gradient ; §18.15 : un micro-autograd), ch. 20 (§20.4.4 : la batchnorm), ch. 21 (§21.7 : la convolution et le format des images), ch. 23 et 24 (écrits d'après un livre en Keras 2, traduits en PyTorch ; l'annexe `annexes/keras_vers_pytorch.md`) ; workbookMaths M18 (la rétropropagation) ; P07 (§3 : l'autograd), P08 (§2 et §3 : la boucle d'entraînement, le checkpoint, l'early stopping ; §6 : le dataset de TriVision), P09 (§5 : `torch.compile`), P11 (§2 et §3 : l'export ONNX, l'int8) |
| **Matériel** | 🖥️ la VM `dev` seule ; pas de GPU |

## Ce que tu sauras faire

1. **Situer** Keras 3, TensorFlow et JAX, et dire lequel tu rencontreras où (§1).
2. **Écrire** un modèle Keras (séquentiel ou fonctionnel), l'**entraîner** avec `compile`, `fit` et des callbacks, sur trois backends (§2).
3. **Construire** un pipeline de données `tf.data` (§2).
4. **Exporter** un modèle en SavedModel et en LiteRT (float32 et int8), et **vérifier** l'export (§3).
5. **Écrire** du JAX : fonctions pures, `jit`, `grad`, `vmap`, clés aléatoires explicites (§4).
6. **Traduire** entre PyTorch, Keras et JAX, **porter** des poids au chiffre près, et **lire** un dépôt inconnu (§5).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. PyTorch reste ton framework principal ; Keras 3, TensorFlow et JAX se rencontrent dans les offres d'emploi, les dépôts de code et les appareils embarqués : il faut savoir les lire et en écrire un peu (§1).
2. Keras 3 est une bibliothèque de haut niveau : le même modèle s'entraîne sur JAX, TensorFlow ou PyTorch, choisi par la variable `KERAS_BACKEND` **avant** d'importer Keras (§1).
3. Un modèle Keras s'écrit comme une pile de couches (séquentiel) ou comme un graphe d'appels de couches (fonctionnel) ; `compile` fixe l'optimiseur, la loss et les métriques ; `fit` écrit la boucle d'entraînement à ta place (§2).
4. Les **callbacks** (checkpoint, early stopping, journal) sont des objets que `fit` appelle à des moments fixés, par exemple à la fin de chaque epoch (§2).
5. `tf.data` décrit le chargement : mélanger (`shuffle`), convertir (`map`), grouper (`batch`), préparer le lot suivant (`prefetch`) (§2).
6. Pour l'embarqué, LiteRT (l'ancien TensorFlow Lite) : un fichier `.tflite` et un petit runtime ; l'int8 divise la taille du fichier par près de 4 (§3).
7. Un export se vérifie : mêmes images, mêmes logits ; le lab trouve ainsi un SavedModel qui ne répond pas deux fois pareil (§3).
8. JAX transforme des **fonctions pures** : `grad` les dérive, `jit` les compile, `vmap` les applique à un lot ; l'aléatoire passe par des **clés** explicites (§4).
9. Un tableau JAX ne se modifie pas : on en crée un autre (`x.at[i].set(v)`) (§4).
10. Porter un modèle, c'est traduire des conventions : canaux en dernier, noyaux transposés, momentum de batchnorm inversé, epsilons différents, ordre d'aplatissement ; puis comparer les sorties, couche par couche, à 1e-5 près (§5).

Le chemin des images dans ce module :

```mermaid
flowchart LR
  D["images uint8<br>(N, 3, 48, 64)<br>cache de P08"] --> P["tf.data<br>(kata P13.9)"]
  P --> K["modèle Keras 3<br>fonctionnel"]
  K -->|"KERAS_BACKEND"| B1["PyTorch"]
  K -->|"KERAS_BACKEND"| B2["JAX (XLA)"]
  K -->|"KERAS_BACKEND"| B3["TensorFlow"]
  K --> F["best.keras<br>architecture + poids"]
  F --> S["SavedModel<br>(un serveur)"]
  F --> L["LiteRT .tflite<br>float32, int8<br>(un appareil)"]
```

---

## §1 · Le paysage : Keras 3, TensorFlow, JAX

*Exercices : P13.1, P13.12.*

**Pourquoi.** Depuis P07, tu travailles en PyTorch, et c'est un bon choix. Mais beaucoup d'offres d'emploi de ML engineer citent TensorFlow ; Google publie ses modèles et une partie de sa recherche en JAX ; un téléphone Android exécute ses modèles avec LiteRT. Tu recevras du code écrit autrement que le tien : il faut savoir le lire, l'exécuter, et parfois le porter.

> 💡 **Intuition** — Keras est une voiture dont on peut changer le moteur. Le volant, les pédales et le tableau de bord (l'API : les couches, `compile`, `fit`) restent les mêmes ; sous le capot, PyTorch, JAX ou TensorFlow font les calculs. L'analogie s'arrête là : on ne change pas de moteur en roulant (un programme Python n'a qu'un backend), et chaque moteur a ses habitudes qui remontent parfois jusqu'au tableau de bord (la compilation, le format des images).

> 📖 **Définitions**
> - **TensorFlow** (Google, 2015) : un framework de deep learning et une plateforme de production : un moteur de calcul en C++, le format de modèle **SavedModel**, un serveur (TF Serving), un chargeur de données (`tf.data`), la conversion vers les appareils embarqués. Le code TensorFlow 2 s'exécute ligne à ligne (le mode **eager**), ou compilé en **graphe** (la liste des opérations, optimisée d'un bloc) par `tf.function`.
> - **Keras 3** (fin 2023) : une bibliothèque de haut niveau (couches, modèles, losses, optimiseurs, boucle `fit`) qui confie les calculs à un **backend** : JAX, TensorFlow ou PyTorch. Depuis TensorFlow 2.16, `tf.keras` désigne Keras 3 ; l'ancien Keras 2 survit dans le paquet `tf_keras`.
> - **JAX** (Google, 2018) : NumPy (`jax.numpy`, les mêmes fonctions) plus des **transformations de fonctions** qui se combinent : `grad` (dériver), `jit` (compiler), `vmap` (appliquer à un lot). Il compile avec **XLA** (*Accelerated Linear Algebra*), un compilateur qui fusionne les opérations pour le CPU, le GPU et le TPU (les puces de calcul de Google).
> - **Flax** et **Optax** : les bibliothèques de réseaux de neurones et d'optimiseurs les plus utilisées au-dessus de JAX, qui n'a lui-même ni couches ni optimiseurs.
> - **LiteRT** (*Lite Runtime*) : le nom, depuis septembre 2024, de TensorFlow Lite, le runtime de Google pour les téléphones, les cartes embarquées et les microcontrôleurs ; un modèle y est un fichier `.tflite`.

| framework | où tu le croiseras | ce qu'il apporte |
|---|---|---|
| PyTorch | la recherche, la plupart des dépôts récents, Hugging Face (sa bibliothèque Transformers abandonne TensorFlow et Flax à partir de sa version 5, annoncée en décembre 2025) | ton framework principal (P07 à P12) |
| TensorFlow | des systèmes en production depuis des années (TF Serving, `tf.data`), les applications mobiles (LiteRT) ; Google le maintient, mais recommande Keras 3, JAX ou PyTorch pour les nouveaux projets d'IA générative (annonce de TensorFlow 2.21, mars 2026) | la stabilité, l'outillage de production, l'export vers l'embarqué |
| JAX | Google DeepMind (le laboratoire d'IA de Google : ses modèles de langue Gemini et Gemma ont été entraînés avec JAX), les TPU, une partie de la recherche | la vitesse sur accélérateur, des transformations qui se combinent, un contrôle fin |
| Keras 3 | les débutants, les livres (dont celui que suit workbookIA), des modèles publiés pour les trois backends (KerasHub) | une API courte, un code portable d'un backend à l'autre |

Les versions de ce module (vérifiées le 5 décembre 2026) :

| paquet | version du workbook | publiée le | remarque |
|---|---|---|---|
| `keras` | 3.16.0 | 3 décembre 2026 | |
| `tensorflow-cpu` | 2.22.0 | 30 novembre 2026 | TensorFlow sans le code GPU : le homelab n'a pas de GPU |
| `jax`, `jaxlib` | 0.11.2 | 17 septembre 2026 | la 0.12.1 (18 novembre) exige NumPy 2.2 ; le workbook garde NumPy 2.1.3, la version de workbookIA |
| `ai-edge-litert` | 2.4.1 | 26 novembre 2026 | le runtime LiteRT pour Python |

**Un exemple qui tourne : choisir le backend.** Sur la VM `dev`, après l'installation du lab (étape A) :

```bash
python -c "import keras; print(keras.backend.backend(), keras.__version__)"
for b in jax torch tensorflow; do KERAS_BACKEND=$b python -c "import keras; print(keras.backend.backend())"; done
```

**Résultat** (machine de génération, sans les lignes de journal de TensorFlow, voir les pièges) :

```text
tensorflow 3.16.0
jax
torch
tensorflow
```

Sans réglage, Keras prend TensorFlow ; au premier import, il écrit ce choix dans `~/.keras/keras.json`. La variable d'environnement `KERAS_BACKEND` l'emporte sur ce fichier. `VARIABLE=valeur commande` la donne à cette seule commande (P12) ; `for b in …; do …; done` répète la commande pour chaque valeur de `b`.

> ✅ **Comment vérifier** — `keras.backend.backend()` dit quel moteur calcule. Les scripts du lab l'affichent sur leur première ligne.

> ⚠️ **Pièges**
> - **Choisir le backend trop tard** : Keras lit `KERAS_BACKEND` une seule fois, à son premier import. Mesuré : avec `KERAS_BACKEND=jax`, puis `os.environ["KERAS_BACKEND"] = "torch"` **après** `import keras`, le backend reste `jax`, sans message. Remède : régler la variable avant tout import, y compris celui d'un module qui importe Keras ; dans un notebook, redémarrer le noyau.
> - **Du code Keras 2** (`from tensorflow import keras` dans un vieux projet, `model.fit_generator`, fichiers `.h5`) : il ne tourne pas tel quel sur Keras 3. L'annexe `annexes/keras_vers_pytorch.md` de workbookIA donne les correspondances ; le guide officiel de migration est cité à la fin.
> - **Les lignes de journal de TensorFlow** : à chaque import, TensorFlow écrit (deux fois) `WARNING: All log messages before absl::InitializeLog() is called are written to STDERR`, puis `I0000 … oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders.`, et deux lignes `cpu_feature_guard` sur les instructions du processeur. Ce ne sont pas des erreurs (oneDNN est la bibliothèque de calcul d'Intel, P09 §3). `TF_CPP_MIN_LOG_LEVEL=2` masque les lignes `cpu_feature_guard`, pas les autres ; les scripts du lab le règlent. Sur un processeur sans AVX-512, une ligne `E0000 … oneDNN supports DT_UINT8 only on platforms with AVX-512` peut aussi apparaître à l'entraînement : sans conséquence, TensorFlow prend un autre code.

> 🕰️ **Mise à jour (2026)** — `tf.keras` est Keras 3 depuis TensorFlow 2.16 (mars 2024). TensorFlow Lite s'appelle LiteRT depuis septembre 2024 ; son interpréteur Python vit désormais dans le paquet `ai-edge-litert`, et celui de TensorFlow est déprécié (§3). Keras 3.16 (décembre 2026) sort le backend OpenVINO dans un paquet à part et accepte des backends externes (MLX, sur les Mac).

> 🏭 **En entreprise** — Une équipe garde en général **un** framework par projet. On rencontre Keras 3 chez ceux qui entraînent sur TPU avec le backend JAX et servent avec TensorFlow, et dans les modèles prêts à l'emploi de KerasHub. Pour passer d'un framework à l'autre en production, on préfère un format neutre (ONNX, P11) ou un export natif (§3) à une réécriture. Un recruteur n'attend pas que tu maîtrises les trois : il attend que tu saches lire du code TensorFlow ou JAX, en exécuter un morceau, et dire pourquoi tu choisirais l'un ou l'autre.

---

## §2 · Keras 3 : modèles, `compile` et `fit`, callbacks, `tf.data`

*Exercices : P13.2, P13.3, P13.9, P13.10, P13.11.*

**Pourquoi.** Keras est le chemin le plus court entre une idée et un modèle entraîné : la boucle, les métriques, la sauvegarde du meilleur modèle tiennent en dix lignes. C'est aussi la langue du livre que suit workbookIA, et de beaucoup de tutoriels.

> 🔗 **Pont** — workbookIA, ch. 23 (§23.6 : construire le modèle ; §23.6.3 : « compiler » ; §23.9 : sauvegarder ; §23.10 : les callbacks) et ch. 24 (§24.6 : l'API fonctionnelle) : ces fiches traduisent le livre, écrit en Keras 2, vers PyTorch. Ici, on fait le chemin inverse, en Keras 3. P08 §2 et §3 : la boucle que tu as écrite à la main, avec checkpoint et early stopping ; `fit` fait la même chose.

> 💡 **Intuition** — `fit`, c'est le programme d'une machine à laver : tu choisis le programme (`compile`), tu appuies sur le bouton (`fit`), et les callbacks sont les options qui s'enclenchent à des moments fixés (« à la fin de chaque cycle, note la température »). Ta boucle PyTorch de P08, c'est le lavage à la main : chaque geste est visible. L'analogie s'arrête là : on peut ouvrir la machine (réécrire `train_step`, la fonction que `fit` appelle à chaque pas), et le linge ne se lave pas mieux à la main.

> 📖 **Définitions**
> - **Modèle séquentiel** (`keras.Sequential([...])`) : une pile de couches, chacune reçoit la sortie de la précédente.
> - **Modèle fonctionnel** : on part d'une entrée **symbolique** (un tenseur sans valeurs, qui n'a qu'une forme et un type : il sert à décrire l'enchaînement des couches), `inputs = keras.Input(shape=(48, 64, 3))` (la forme d'**un** exemple, sans le batch), on **appelle** chaque couche sur le résultat de la précédente, puis `keras.Model(inputs, outputs)`. Il permet les branches, les entrées multiples, les couches partagées. Comme en PyTorch, on peut aussi écrire une classe (`class M(keras.Model)` avec une méthode `call`).
> - **`compile(optimizer, loss, metrics)`** : fixe l'optimiseur, la loss et les métriques, et la compilation (`jit_compile` : par défaut, Keras compile avec XLA sous JAX ; sous TensorFlow, seulement s'il y a un accélérateur ; sous PyTorch, non) ; **`fit(données, validation_data=…, epochs=…, callbacks=[…])`** : entraîne et rend un historique (un objet `History`) ; **`evaluate`**, **`predict`** : mesurent et prédisent sur un jeu entier ; **`model(x, training=False)`** : un appel direct, comme `model(x)` en PyTorch.
> - **`training`** : l'argument qui joue le rôle de `model.train()` et `model.eval()` en PyTorch (dropout actif ou non, batchnorm qui apprend ses statistiques ou les utilise). `fit` passe `training=True`, `predict` et `evaluate` `training=False` ; un appel direct `model(x)` sans cet argument laisse chaque couche choisir (voir les pièges).
> - **Callback** : un objet dont `fit` appelle les méthodes (`on_epoch_begin`, `on_epoch_end`…) aux moments correspondants. Keras en fournit : `ModelCheckpoint` (sauvegarder le meilleur modèle), `EarlyStopping` (arrêter quand la validation ne progresse plus), `CSVLogger` (un fichier, une ligne par epoch), `ReduceLROnPlateau` (baisser le learning rate).
> - **Couches de prétraitement** : des couches qui préparent les données dans le modèle. `Normalization` soustrait une moyenne et divise par un écart type, appris par `adapt(données)` ; `RandomFlip` retourne l'image au hasard, en entraînement seulement.
> - **`model.get_layer("nom")`** : une couche par son nom ; **`keras.ops.convert_to_numpy(t)`** : un tenseur du backend (JAX, PyTorch ou TensorFlow) en tableau NumPy, quel que soit le backend.
> - **Fichier `.keras`** : une archive zip qui contient la configuration du modèle (son architecture, en JSON), ses poids et sa configuration de compilation ; elle se recharge avec `keras.saving.load_model`, sous **n'importe quel** backend.

**Un exemple qui tourne : un modèle séquentiel.** Pour une image 48 × 64 en couleur :

```python
import keras
from keras import layers

model = keras.Sequential(
    [
        keras.Input(shape=(48, 64, 3)),  # one image: height, width, channels LAST
        layers.Conv2D(16, 3, activation="relu"),  # 16 filters 3x3, no padding ("valid")
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(6),  # 6 logits, no softmax
    ],
    name="tiny",
)
model.summary()
```

**Résultat** (machine de génération, backend JAX ; extrait, sans les lignes de séparation ni le détail des paramètres entraînables) :

```text
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ conv2d (Conv2D)                 │ (None, 46, 62, 16)     │           448 │
│ max_pooling2d (MaxPooling2D)    │ (None, 23, 31, 16)     │             0 │
│ flatten (Flatten)               │ (None, 11408)          │             0 │
│ dense (Dense)                   │ (None, 6)              │        68,454 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 68,902 (269.15 KB)
```

Lis-le comme en PyTorch. `None` est le batch, de taille libre. La convolution sans bordure fait perdre un pixel de chaque côté (48 → 46, 64 → 62) ; ses 448 paramètres sont 3 × 3 × 3 × 16 poids plus 16 biais. Le pooling divise par deux (46 → 23, 62 → 31). L'aplatissement donne 23 × 31 × 16 = 11 408 nombres, et la couche dense 11 408 × 6 + 6 = 68 454 paramètres. Remarque l'ordre `(46, 62, 16)` : chez Keras, les **canaux sont en dernier**.

**L'entraîner.** Sur les tableaux NumPy des images de TriVision (`x_train` : 1 765 images (48, 64, 3) en float32 entre 0 et 1 ; `y_train` : leurs classes, de 0 à 5) :

```python
model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
history = model.fit(
    x_train, y_train, validation_data=(x_val, y_val), epochs=3, batch_size=32, verbose=2
)
print(type(history).__name__, {k: [round(v, 3) for v in vs] for k, vs in history.history.items()})
```

`SparseCategoricalCrossentropy` est l'entropie croisée avec des étiquettes entières (0 à 5), comme `nn.CrossEntropyLoss` ; `from_logits=True` dit que le modèle sort des logits, sans softmax. `verbose=2` écrit une ligne par epoch. **Résultat** (machine de génération ; le même modèle, recréé sous le backend TensorFlow avec la graine `keras.utils.set_random_seed(0)` ; script complet `s9.py` dans `solutions/lab/references_generation.txt`, qui contient aussi les sorties du lab : n'y regarde pas avant tes 🔮) :

```text
Epoch 1/3
56/56 - 1s - 22ms/step - accuracy: 0.3326 - loss: 1.6368 - val_accuracy: 0.4471 - val_loss: 1.4669
Epoch 2/3
56/56 - 1s - 10ms/step - accuracy: 0.5059 - loss: 1.3473 - val_accuracy: 0.4974 - val_loss: 1.3262
Epoch 3/3
56/56 - 0s - 9ms/step - accuracy: 0.5456 - loss: 1.2204 - val_accuracy: 0.5185 - val_loss: 1.2940
History {'accuracy': [0.333, 0.506, 0.546], 'loss': [1.637, 1.347, 1.22], 'val_accuracy': [0.447, 0.497, 0.519], 'val_loss': [1.467, 1.326, 1.294]}
```

56 pas par epoch : 1 765 images en batches de 32, le dernier batch (5 images) gardé. Avec des tableaux, `fit` mélange lui-même les exemples à chaque epoch (`shuffle=True` par défaut). `fit` rend un objet `History` : son attribut `history` est un dictionnaire, une liste par métrique, une valeur par epoch (la dernière ligne, arrondie).

**Le modèle du lab, en fonctionnel** (`lab/depart/trivision_keras.py`, extrait) :

```python
inputs = keras.Input(shape=(48, 64, 3), name="image")
x = layers.RandomFlip("horizontal", name="flip")(inputs)  # for training (see the pitfalls)
x = normalizer(x)  # Normalization, adapted
for i, filters in enumerate((32, 64, 128), start=1):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
    x = layers.BatchNormalization(name=f"bn{i}")(x)
    x = layers.ReLU(name=f"relu{i}")(x)
    x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
x = layers.GlobalAveragePooling2D(name="gap")(x)
x = layers.Dropout(0.3, name="dropout")(x)
outputs = layers.Dense(num_classes, name="logits")(x)
model = keras.Model(inputs, outputs, name="trivision_cnn")
```

`padding="same"` complète l'image pour garder sa taille ; `use_bias=False` : pas de biais dans la convolution, puisque la batchnorm qui suit en apporte un (son β) ; `GlobalAveragePooling2D` (le pooling moyen global) remplace chaque canal par sa moyenne sur toute l'image, (6, 8, 128) → 128 nombres, sans paramètre. Une `BatchNormalization` a quatre nombres par canal : γ et β, appris par le gradient, et la moyenne et la variance glissantes, mises à jour par des moyennes (les paramètres « non entraînables » du résumé). Le lab entraîne ce modèle avec ton pipeline `tf.data`, un learning rate qui décroît en cosinus (`keras.optimizers.schedules.CosineDecay`), et trois callbacks :

```python
callbacks = [
    keras.callbacks.ModelCheckpoint(
        out / "best.keras", monitor="val_accuracy", save_best_only=True
    ),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    keras.callbacks.CSVLogger(out / "history.csv"),
]
history = model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=callbacks, verbose=2)
```

`ModelCheckpoint` écrit le modèle dans `best.keras` chaque fois que la `val_accuracy` bat son record. `EarlyStopping` arrête l'entraînement après `patience=5` epochs sans amélioration de la `val_loss` ; avec `restore_best_weights=True`, il remet dans le modèle, à la fin de `fit`, les poids de l'epoch où la `val_loss` était la plus basse, même s'il n'a pas eu à arrêter.

**`tf.data` : le chargement en recette.** Keras accepte des tableaux NumPy, un `DataLoader` de PyTorch, ou un `tf.data.Dataset`, quel que soit le backend. `tf.data` décrit le chargement comme une suite d'étapes, exécutées en C++, en parallèle, pendant que le modèle calcule.

> 📖 **Définitions**
> - **`tf.data.Dataset`** : une suite d'éléments (un exemple, ou un batch) décrite par une recette ; rien n'est calculé avant qu'on la parcoure (une boucle `for`, ou `fit`). Chaque parcours est une **epoch**.
> - **`from_tensor_slices((x, y))`** : un élément par ligne des tableaux ; **`map(f, num_parallel_calls=tf.data.AUTOTUNE)`** : applique `f` à chaque élément, sur plusieurs threads (`AUTOTUNE` : TensorFlow choisit le nombre) ; **`shuffle(taille, seed=…)`** : mélange avec un réservoir de `taille` éléments (`reshuffle_each_iteration=True` : un autre ordre à chaque epoch) ; **`batch(n, drop_remainder=…)`** : groupe par `n` (et jette ou garde le dernier lot incomplet) ; **`prefetch(tf.data.AUTOTUNE)`** : prépare le lot suivant pendant que le modèle calcule le courant.
> - Dans `map`, on écrit des opérations de TensorFlow : `tf.cast(x, tf.float32)` change le type, `tf.transpose(x, perm=(1, 2, 0))` réordonne les axes (comme `np.transpose`).
> - **`element_spec`** : le type et la forme des éléments, sans rien calculer.

```python
import tensorflow as tf

dataset = (
    tf.data.Dataset.range(10)  # the numbers 0 to 9, one element each
    .shuffle(10, seed=0, reshuffle_each_iteration=True)
    .map(lambda i: (i * 10, i % 2), num_parallel_calls=tf.data.AUTOTUNE)  # (x, y) pairs
    .batch(4, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)
print(dataset.element_spec)
for epoch in (1, 2):
    print(f"epoch {epoch}:", [x.numpy().tolist() for x, _ in dataset])
```

**Résultat** (machine de génération) :

```text
(TensorSpec(shape=(4,), dtype=tf.int64, name=None), TensorSpec(shape=(4,), dtype=tf.int64, name=None))
epoch 1: [[20, 0, 10, 40], [50, 60, 90, 70]]
epoch 2: [[90, 30, 60, 50], [70, 20, 10, 80]]
```

Deux lots complets par epoch (les deux éléments restants sont jetés), un ordre différent à chaque epoch, et la forme `(4,)` connue d'avance grâce à `drop_remainder=True`. L'ordre des étapes compte : `shuffle` **avant** `batch` mélange les exemples ; après, il mélangerait les lots entiers. Le kata P13.9 écrit le pipeline des images de TriVision.

> ✅ **Comment vérifier** — `model.summary()` : les formes et le nombre de paramètres, à recalculer à la main pour une couche ou deux. `dataset.element_spec` et `next(iter(dataset))` : la forme et le type d'un lot. Après l'entraînement, `keras.saving.load_model("best.keras")` doit redonner l'accuracy notée par le checkpoint.

> ⚠️ **Pièges**
> - **Appeler `model(x)` sans `training=False`** : `Dropout` et `BatchNormalization` se mettent alors en mode inférence, mais `RandomFlip`, dont l'argument `training` vaut `True` par défaut, continue de retourner des images au hasard. Mesuré sur le modèle du lab : deux appels `model(x)` sur les mêmes 64 images diffèrent de 0,75 sur les logits. Remède : écrire `model(x, training=False)` à chaque appel hors de `fit`.
> - **Oublier `from_logits=True`** : `SparseCategoricalCrossentropy()` suppose par défaut que le modèle sort des **probabilités**. Sur des logits, la loss calculée est fausse, sans aucun message. Remède : `from_logits=True` si la dernière couche n'a pas de softmax (c'est le cas recommandé, plus stable).
> - **Le momentum de la batchnorm** (workbookIA §20.4.4) : les deux nombres se lisent à l'envers. `BatchNormalization(momentum=0.99)` de Keras garde 99 % de l'ancienne statistique ; `nn.BatchNorm2d(momentum=0.1)` de PyTorch donne 10 % à la nouvelle, donc garde 90 % de l'ancienne. L'équivalent de PyTorch 0,1 est Keras 0,9. Et l'epsilon vaut 1e-3 chez Keras, 1e-5 chez PyTorch (§5).
> - **Deux callbacks, deux critères** : au lab, `ModelCheckpoint` garde la meilleure `val_accuracy` dans `best.keras`, `EarlyStopping` remet en mémoire les poids de la meilleure `val_loss` ; ce ne sont pas forcément les mêmes epochs. Remède : choisir le critère qui compte, et le donner aux deux (le lab recharge `best.keras` pour mesurer).
> - **`fit` ne mélange pas un `tf.data.Dataset`** : avec un dataset, l'argument `shuffle=True` de `fit` est ignoré, avec l'avertissement ``UserWarning: `shuffle=True` was passed, but will be ignored since the data `x` was provided as a tf.data.Dataset``. Le mélange se fait dans le pipeline (`train.py` passe `shuffle=False` pour le dire).
> - **`predict` pour une seule image, sous TensorFlow** : `predict` découpe un grand tableau en lots ; pour une image, son coût fixe domine. Mesuré à la génération (modèle du lab, 2 vCPU, backend TensorFlow) : 41 ms par image avec `predict`, 6,6 ms avec `model(x, training=False)`, 1,5 ms avec `predict_on_batch`. Sous PyTorch et JAX, l'écart est bien plus petit. Remède : `predict` pour un jeu entier, `predict_on_batch` ou l'appel direct pour une requête, et une mesure sur ton backend (P06).
> - **Recharger avec la compilation d'un autre backend** : un modèle entraîné sous JAX garde `jit_compile=True` dans son fichier ; rechargé sous PyTorch, Keras compile alors avec `torch.compile`, qui recompile couche après couche (`torch._dynamo hit config.recompile_limit (8)`, mesuré au lab). Remède : `load_model(chemin, compile=False)` pour prédire.

> 🏭 **En entreprise** — Keras sert à monter vite une base solide, et à entraîner sur TPU avec le backend JAX. Pour les modèles avancés, on réécrit `train_step` (la fonction que `fit` appelle à chaque pas) plutôt que la boucle entière. Les modèles pré-entraînés de KerasHub se chargent en une ligne. Un recruteur attend que tu saches écrire `compile`, `fit` et deux callbacks, et que tu connaisses les pièges de `from_logits` et du momentum.

---

## §3 · Exporter pour un serveur ou un appareil : SavedModel et LiteRT

*Exercices : P13.10, P13.11, P13.13.*

**Pourquoi.** Le PC industriel de TriVision avait ONNX Runtime (P11). Un téléphone, une caméra intelligente ou une carte embarquée n'ont ni Python, ni la place pour PyTorch ou TensorFlow : il leur faut un fichier compact et un runtime de quelques mégaoctets. Côté serveur, beaucoup d'infrastructures attendent un SavedModel.

> 🔗 **Pont** — P11 §2 : exporter, c'est figer le calcul du modèle dans un fichier qu'un autre moteur exécute ; P11 §3 : l'int8 dynamique (poids seuls) et statique (poids et activations, calibrées sur des exemples) ; P11 §6 : on vérifie qu'on n'a rien cassé, en comparant les sorties.

> 💡 **Intuition** — Le SavedModel est un plat cuisiné livré avec sa recette, pour une cuisine professionnelle (un serveur) qui peut le réchauffer et l'adapter. Le fichier LiteRT est le même plat, mis sous vide pour une gamelle : plus petit, prêt à manger, impossible à modifier. L'analogie s'arrête là : un plat sous vide ne réduit pas en int8, et on goûte toujours après la mise sous vide (la vérification).

> 📖 **Définitions**
> - **SavedModel** : un dossier (`saved_model.pb`, le graphe ; `variables/`, les poids) avec des **points d'entrée** nommés, les fonctions qu'un client peut appeler (`serve`, `serving_default`). Il se recharge sans Keras : `tf.saved_model.load(dossier)`.
> - **`model.export(chemin, format=…)`** : l'export de Keras 3 ; `format` vaut `"tf_saved_model"` (le défaut), `"litert"`, `"onnx"`, `"openvino"` ou `"torch"`. Sous le backend TensorFlow, SavedModel et LiteRT passent par les outils de TensorFlow ; sous JAX, le SavedModel passe par `jax2tf` (une conversion de JAX vers TensorFlow) ; sous PyTorch, LiteRT passe par `litert-torch`. Le lab recharge le modèle sous TensorFlow pour exporter, le chemin le plus simple, quel que soit le backend qui l'a entraîné.
> - **Fichier LiteRT** (`.tflite`) : le graphe et les poids dans un format binaire lu sans décodage (FlatBuffers) ; l'**interpréteur** LiteRT l'exécute, avec un **délégué** (*delegate*) qui confie les opérations à une bibliothèque rapide (XNNPACK sur CPU) ou à un accélérateur.
> - **Signature runner** : la façon simple d'appeler un modèle LiteRT, par le nom de son point d'entrée et de ses entrées : `run = interpreter.get_signature_runner("serving_default")`, puis `run(image=x)["output_0"]`.
> - **Quantification dynamique** (*dynamic range*) : les poids stockés en int8, les calculs en float ; aucune donnée nécessaire. **Quantification entière** (*full integer*), l'int8 **statique** de P11 : poids **et** activations en int8, avec des échelles calibrées sur un **jeu représentatif** (`representative_dataset`, quelques centaines d'exemples).

**Un exemple qui tourne : le petit modèle du §2, en LiteRT.** Le modèle séquentiel entraîné plus haut (backend TensorFlow), exporté en float32 puis en int8 dynamique, et exécuté comme le ferait un petit appareil : une image à la fois, avec le seul runtime LiteRT (`ai_edge_litert`), sans TensorFlow ni Keras :

```python
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter

model.export("tiny_fp32.tflite", format="litert", verbose=False)
int8_weights = [tf.lite.Optimize.DEFAULT]  # dynamic range: weights stored in int8
model.export("tiny_int8.tflite", format="litert", verbose=False, optimizations=int8_weights)
interpreter = Interpreter(model_path="tiny_int8.tflite", num_threads=2)
run = interpreter.get_signature_runner("serving_default")
print(list(run.get_input_details()))  # ['keras_tensor']: the input's name
logits = run(keras_tensor=image[None])["output_0"]  # one image, batch of 1
```

Le script complet (comparaison avec Keras sur les 378 images, chronomètre) est la fin de `s9.py`. **Résultat** (machine de génération, 2 vCPU) :

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
tiny_fp32.tflite: 278.4 kB, same class as Keras 378/378, max |logits gap| 1.72e-05, 0.084 ms per image
tiny_int8.tflite: 73.2 kB, same class as Keras 378/378, max |logits gap| 9.13e-03, 0.088 ms per image
```

En float32, LiteRT redonne les logits de Keras à 2e-5 près. En int8, le fichier est 3,8 fois plus petit (les poids passent de 4 octets à 1) et ne change aucune classe, mais n'est pas plus rapide : sur un si petit modèle, le calcul en int8 ne rapporte rien. La quantification réduit toujours la taille, pas toujours la latence : comme en P11, on mesure sur sa cible. Le lab (étape F) fait de même avec le modèle de TriVision, en ajoutant l'int8 entier (statique).

**Et le SavedModel ?** Au lab, `export.py` exporte le modèle de TriVision en SavedModel (`model.export(…, format="tf_saved_model")`), puis appelle deux fois le SavedModel rechargé sur les mêmes 64 images. **Résultat** (machine de génération) :

```text
trivision_savedmodel_default: max |logits - Keras logits| = 7.47e-01, between two calls = 5.82e-01
trivision_savedmodel: max |logits - Keras logits| = 0.00e+00, between two calls = 0.00e+00
```

Le SavedModel fait par défaut **n'est pas déterministe** : deux appels identiques donnent des logits différents (de 0,6 à 0,75 ici ; l'accuracy reste proche de celle du modèle, mais une même image peut changer de classe d'un appel à l'autre). La cause : son point d'entrée appelle le modèle sans préciser `training=False`, et la couche `RandomFlip`, dont l'argument `training` vaut `True` par défaut, retourne encore des images au hasard. Le second SavedModel déclare son point d'entrée lui-même :

```python
archive = keras.export.ExportArchive()
archive.track(model)  # the weights to save
archive.add_endpoint(
    name="serve",
    fn=lambda images: model(images, training=False),  # inference mode, explicitly
    input_signature=[keras.InputSpec(shape=(None, 48, 64, 3), dtype="float32")],
)
archive.write_out(str(saved))
```

L'export LiteRT de Keras, lui, appelle déjà le modèle en mode inférence (le lab le vérifie). Sans la vérification, ce défaut serait parti en production.

> ✅ **Comment vérifier** — Pour chaque export : les logits sur des images connues, comparés à ceux de Keras (à 1e-5 près en float32), la part de classes identiques, et **deux appels** sur les mêmes images, qui doivent donner la même chose. Puis l'accuracy et la latence sur la cible.

> ⚠️ **Pièges**
> - **Une couche aléatoire dans le modèle exporté** : le SavedModel par défaut garde `RandomFlip` actif (mesuré ci-dessus). Remède : un point d'entrée avec `training=False` (`ExportArchive`), ou l'augmentation dans le pipeline de données plutôt que dans le modèle.
> - **L'ancien interpréteur** : `tf.lite.Interpreter` existe encore dans TensorFlow 2.22, mais avertit : `Warning: tf.lite.Interpreter is deprecated and is scheduled for deletion in TF 2.20. Please use the LiteRT interpreter from the ai_edge_litert package.` (le message annonce une suppression en 2.20 ; en 2.22, l'interpréteur est toujours là). Remède : `from ai_edge_litert.interpreter import Interpreter`, la même API.
> - **Mélanger les deux façons d'appeler l'interpréteur** : après `get_signature_runner()`, un appel à `allocate_tensors()` lève `RuntimeError: There is at least 1 reference to internal data in the interpreter in the form of a numpy array or slice.` Remède : n'utiliser que le signature runner (il alloue lui-même).
> - **L'int8 sans mesure** : la quantification entière touche aussi les activations, et change en général plus de prédictions que la dynamique ; combien, cela dépend du modèle. Remède : calibrer sur des images représentatives, comparer l'accuracy et l'accord (P11 §6).
> - **Des formes fixes** : l'export LiteRT depuis le backend PyTorch remplace chaque dimension libre par 1 ; il faut lui donner une signature d'entrée à la taille maximale (documentation de `Model.export`). Le lab exporte depuis TensorFlow, qui garde le batch libre.

> 🏭 **En entreprise** — Sur Android, LiteRT s'ajoute comme une dépendance de l'application ; sa nouvelle API (*CompiledModel*) choisit le GPU ou la puce d'IA (NPU) du téléphone. Les modèles PyTorch se convertissent directement avec `litert-torch`. Côté serveur, un SavedModel se sert avec TF Serving, ou avec Triton (P12). Un recruteur attend que tu expliques le choix float32 ou int8, et que tu dises comment tu as vérifié l'export.

---

## §4 · JAX : des fonctions pures, transformées

*Exercices : P13.4, P13.7, P13.8, P13.10, P13.14.*

**Pourquoi.** Une grande partie du code de Google et de DeepMind, et beaucoup de papiers récents, sont en JAX. JAX pousse aussi à l'extrême une idée utile partout : un modèle est une **fonction** des paramètres et des données. Rien de caché, donc facile à dériver, à compiler et à répartir sur plusieurs machines.

> 🔗 **Pont** — workbookIA, ch. 18 (§18.14 : vérifier un gradient par différences finies ; §18.15 : un micro-autograd) et workbookMaths M18 : la rétropropagation. P07 §3 : l'autograd de PyTorch enregistre les opérations **pendant** le calcul (`loss.backward()`) ; JAX transforme la **fonction** elle-même (`jax.grad(f)` est une nouvelle fonction). P09 §5 : `torch.compile` a le même rôle que `jax.jit`.

> 💡 **Intuition** — Une formule de mathématiques : mêmes entrées, même sortie, et rien d'autre ne bouge. On peut la dériver, la simplifier, l'appliquer à une colonne entière de valeurs. JAX traite tes fonctions ainsi. L'analogie s'arrête là : ta fonction est du Python, et ce qui n'est pas dans la formule (un `print`, une variable globale, un tirage aléatoire caché) n'est vu qu'une fois, quand JAX lit la fonction.

> 📖 **Définitions**
> - **Fonction pure** : une fonction dont le résultat ne dépend que de ses arguments, et qui ne modifie rien d'autre (pas de variable globale, pas d'écriture dans un argument). Les paramètres d'un modèle entrent comme arguments et ressortent mis à jour.
> - **Traçage** (*tracing*) : pour transformer une fonction, JAX l'exécute une fois avec des valeurs symboliques (des **tracers**, qui ont une forme et un type mais pas de valeur) et note chaque opération. La liste obtenue est un **jaxpr** (`jax.make_jaxpr(f)(x)` l'affiche).
> - **`jax.jit(f)`** : compile `f` avec XLA au premier appel (pour ces formes et ces types d'entrées), puis réutilise le code compilé. **`jax.grad(f)`** : la fonction qui calcule le gradient de `f` (scalaire) par rapport à son premier argument ; **`jax.value_and_grad(f)`** : la valeur et le gradient ensemble. **`jax.vmap(f, in_axes=…)`** : la version de `f` qui traite un lot le long de l'axe indiqué de chaque argument (`None` : argument partagé, non découpé).
> - **Pytree** : un dictionnaire, une liste ou un tuple (imbriqués) de tableaux, par exemple `{"w": W, "b": b}`. `grad`, `jit` et `vmap` les acceptent ; `jax.tree.map(f, arbre)` applique `f` à chaque tableau.
> - **Clé aléatoire** : `jax.random.key(0)` ; un tirage prend une clé explicite (`jax.random.normal(clé, forme)`), et une même clé redonne toujours les mêmes nombres. Pour en avoir d'autres, on la découpe : `k1, k2 = jax.random.split(clé)`.
> - **Exécution asynchrone** : JAX rend la main avant la fin du calcul ; `resultat.block_until_ready()` attend la fin (indispensable pour chronométrer).
> - **`jax.nn`** : les fonctions de réseau de neurones de JAX (`jax.nn.softmax`, `jax.nn.one_hot`, `jax.nn.logsumexp`…) ; **`jax.tree.leaves(arbre)`** : la liste des tableaux d'un pytree.

**Un exemple qui tourne : `grad` et le jaxpr.**

```python
import jax
import jax.numpy as jnp


def f(x):
    return jnp.sum(jnp.tanh(x) ** 2)


x = jnp.arange(3.0)
print("grad f(x) =", jax.grad(f)(x))
print("by hand   =", 2 * jnp.tanh(x) * (1 - jnp.tanh(x) ** 2))
print(jax.make_jaxpr(f)(x))
```

**Résultat** (machine de génération) :

```text
grad f(x) = [0.         0.63969994 0.13621868]
by hand   = [0.         0.6397     0.13621867]
{ lambda ; a:f32[3]. let
    b:f32[3] = tanh a
    c:f32[3] = integer_pow[y=2] b
    d:f32[] = reduce_sum[axes=(0,) out_sharding=None] c
  in (d,) }
```

(`out_sharding=None` : le résultat n'est pas réparti sur plusieurs appareils.) Le gradient de JAX et la dérivée à la main ($\frac{d}{dx}\tanh^2 x = 2\tanh x\,(1-\tanh^2 x)$) coïncident au dernier chiffre de float32 près. Le jaxpr montre ce que JAX a retenu de `f` : trois opérations sur un tableau `f32[3]` (float32, 3 valeurs). Le kata P13.7 fait la même vérification sur une vraie loss.

**`jit`, mesuré.** Une fonction de 50 petites étapes, dans une boucle Python :

```python
def many_small_ops(x):
    for _ in range(50):  # a Python loop: unrolled when JAX traces the function
        x = jnp.sin(x) * 0.9 + 0.1
    return x


x = jnp.ones(1000)
fast = jax.jit(many_small_ops)
fast(x).block_until_ready()  # the first call traces and compiles: timed apart
# then 200 calls of many_small_ops(x) and of fast(x), each followed by .block_until_ready()
print("operations in the jaxpr:", len(jax.make_jaxpr(many_small_ops)(x).jaxpr.eqns))
```

**Résultat** (machine de génération ; le script complet, `s5.py`, est dans `solutions/lab/references_generation.txt`) :

```text
first jit call: 64.9 ms
eager: 3.413 ms per call
jit: 0.111 ms per call
operations in the jaxpr: 150
```

Sans `jit`, chaque opération part seule vers le CPU : 150 allers et retours. Avec `jit`, la boucle Python a été déroulée au traçage (150 opérations dans le jaxpr), et XLA les a fusionnées en un seul calcul : 30 fois plus rapide ici, une fois payé le premier appel (65 ms de traçage et de compilation) ; sur une seconde machine (Xeon à 2,1 GHz, 2 vCPU), 17 à 20 fois : le facteur dépend du processeur, pas l'ordre de grandeur. Sur une grosse multiplication de matrices (256 × 512 par 512 × 512), le gain est nul (mesuré sur la seconde machine : 0,56 ms sans `jit`, 0,53 avec ; puis 0,66 et 0,69), car le calcul lui-même domine : il n'y a qu'une opération, rien à fusionner (script `s5b.py`).

**`vmap` et les clés.**

```python
def dist(u, v):  # written for TWO vectors
    return jnp.sqrt(jnp.sum((u - v) ** 2))


a, b = jnp.ones((4, 3)), jnp.zeros((5, 3))
one_v = jax.vmap(dist, in_axes=(0, None))(a, b[0])  # every row of a, one v
pairs = jax.vmap(jax.vmap(dist, (None, 0)), (0, None))(a, b)  # every pair
print(one_v.shape, pairs.shape)

key = jax.random.key(42)
print(jax.random.normal(key, (3,)), jax.random.normal(key, (3,)))  # the same key twice
k1, k2 = jax.random.split(key)
print(jax.random.normal(k1, (3,)), jax.random.normal(k2, (3,)))  # two new keys
```

**Résultat** (machine de génération) :

```text
(4,) (4, 5)
[-0.02830462  0.46713185  0.29570296] [-0.02830462  0.46713185  0.29570296]
[ 0.07592554 -0.48634264  1.2903206 ] [ 0.60576403  0.7990441  -0.908927  ]
```

`in_axes=(0, None)` : découper `a` le long de son axe 0, partager `v`. Deux `vmap` imbriqués donnent le tableau des 4 × 5 distances, sans boucle.

Même clé, mêmes nombres : un programme JAX est reproductible par construction, mais réutiliser une clé par erreur donne des tirages identiques là où on les voulait indépendants.

> ✅ **Comment vérifier** — Un gradient se compare à une dérivée calculée à la main ou à des différences finies (workbookIA §18.14 ; `jax.test_util.check_grads` le fait) ; `jax.make_jaxpr(f)(x)` montre ce que JAX a tracé ; une durée se mesure après `block_until_ready()` et après le premier appel.

> ⚠️ **Pièges** (les « *sharp bits* » de la documentation de JAX ; messages recopiés de la machine de génération)
> - **Modifier un tableau** : `a[0] = 1.0` lève `TypeError: JAX arrays are immutable and do not support in-place item assignment. Instead of x[idx] = y, use x = x.at[idx].set(y)`. Remède : `a = a.at[0].set(1.0)`, qui crée un nouveau tableau.
> - **Un `if` Python sur une valeur tracée** : dans une fonction `jit`, `if x > 0:` lève `TracerBoolConversionError: Attempted boolean conversion of traced array with shape bool[].` Au traçage, `x` n'a pas de valeur. Remède : `jnp.where(x > 0, x, 0.0)` (calcule les deux valeurs, garde la bonne), ou `jax.lax.cond(condition, f_si_vrai, f_si_faux, x)`, le `if` de JAX, qui trace les deux branches.
> - **Un `print` dans une fonction `jit`** : il s'exécute au traçage seulement. Mesuré : trois appels (deux de forme 2, un de forme 3) affichent deux lignes, `tracing with JitTracer(float32[2])` puis `JitTracer(float32[3])`. Remède : `jax.debug.print`.
> - **Une nouvelle forme, une nouvelle compilation** : mesuré, `jit` d'une somme : 30 ms pour 10 valeurs, 0,16 ms au second appel, puis 30 ms pour 11 valeurs et encore 30 ms pour 12. Remède : des lots de taille fixe (compléter le dernier, ou le jeter comme `drop_remainder`).
> - **Réutiliser une clé** : mêmes nombres (ci-dessus). Remède : `split` à chaque nouveau tirage.
> - **Le float64** : désactivé par défaut. `jnp.array(1.0, dtype=jnp.float64)` donne un float32 et avertit `Explicitly requested dtype float64 requested in array is not available, and will be truncated to dtype float32.` Remède, si on en a besoin : `jax.config.update("jax_enable_x64", True)` au démarrage.
> - **Chronométrer sans attendre** : sans `block_until_ready()`, on mesure le lancement du calcul, pas le calcul.

> 🏭 **En entreprise** — Au-dessus de JAX : Flax (les modules de réseau ; son API actuelle, NNX, garde l'état dans des objets, comme `nn.Module`), Optax (les optimiseurs), Orbax (les checkpoints). Le même code passe d'un CPU à un pod de TPU (des centaines de TPU reliées entre elles) en annotant comment répartir les tableaux. Gemini et Gemma ont été entraînés avec JAX (leurs rapports techniques le disent). Un recruteur d'équipe JAX attend que tu expliques `grad`, `jit` et `vmap`, la pureté, et que tu reconnaisses une erreur de traçage.

---

## §5 · Traduire : PyTorch ↔ Keras ↔ JAX, et lire un dépôt inconnu

*Exercices : P13.5, P13.6, P13.14.*

**Pourquoi.** On te confie un modèle entraîné en PyTorch qu'il faut livrer sur un téléphone via Keras et LiteRT, ou un papier dont le code est en JAX. Les erreurs de portage sont silencieuses : le modèle tourne, et ses sorties sont un peu, ou complètement, fausses.

> 🔗 **Pont** — workbookIA §23.3.4 : la forme des tenseurs d'images, (N, C, H, W) ou (N, H, W, C), et pourquoi on passe de l'une à l'autre par une permutation des axes, jamais par un `reshape`. P11 §6 : vérifier un export par les sorties, à une tolérance fixée.

> 💡 **Intuition** — Traduire un livre : les mots se traduisent au dictionnaire (`Dense` pour `Linear`), les **expressions** piègent (« canaux en dernier », « momentum dans l'autre sens »). L'analogie s'arrête là : une traduction de livre se juge au goût ; un portage se vérifie au chiffre près, sur les mêmes entrées.

> 📖 **Définition** — Un **test de parité** compare, sur les mêmes entrées, les sorties de deux implémentations du même modèle (après export, conversion ou portage), couche par couche si besoin, avec une tolérance fixée d'avance (1e-5 en float32, P11 §6).

**Les mêmes idées, trois écritures.**

| | PyTorch | Keras 3 | JAX (avec Flax et Optax) |
|---|---|---|---|
| un modèle | `nn.Module` et `forward` | `keras.Model` (séquentiel, fonctionnel, ou classe avec `call`) | une fonction pure `f(params, x)` ; `nnx.Module` avec Flax |
| les poids | `model.state_dict()` | `model.get_weights()`, `layer.set_weights([...])` | un pytree de tableaux |
| entraînement ou inférence | `model.train()`, `model.eval()` | `model(x, training=True)` ou `False` | un argument explicite |
| le gradient | `loss.backward()`, puis `p.grad` | dans `fit` (ou `tf.GradientTape`, l'enregistreur de gradients de TensorFlow, sous ce backend) | `jax.grad(loss)(params, x, y)` |
| l'optimiseur | `torch.optim.AdamW`, `opt.step()` ; son état (les moyennes d'Adam) est dans l'objet | `compile(optimizer=…)` | `optax.adamw` : une fonction de mise à jour, et l'état de l'optimiseur dans un pytree à part (`opt_state`) |
| la boucle | écrite à la main (P08) | `fit` | écrite à la main, un pas `jit` |
| compiler | `torch.compile` (P09) | `jit_compile` | `jax.jit` |
| l'aléatoire | un générateur global (`torch.manual_seed`) | `keras.utils.set_random_seed` | des clés explicites |
| les images | (N, C, H, W) | (N, H, W, C) par défaut | (N, H, W, C) le plus souvent |

**Les conventions qui cassent un portage** (valeurs par défaut lues dans le code installé, machine de génération) :

| | PyTorch 2.11 | Keras 3.16 |
|---|---|---|
| poids d'une couche dense | `Linear(3, 4).weight` : (4, 3), soit (sortie, entrée) | `Dense(4)` sur 3 entrées : `kernel` (3, 4), soit (entrée, sortie) |
| noyau de convolution | `Conv2d(3, 8, 3).weight` : (8, 3, 3, 3), soit (sortie, entrée, kh, kw) | `Conv2D(8, 3)` : (3, 3, 3, 8), soit (kh, kw, entrée, sortie) |
| aplatir une carte de caractéristiques | dans l'ordre (C, H, W) | dans l'ordre (H, W, C) |
| batchnorm : momentum, epsilon | 0,1 (le poids de la **nouvelle** statistique), 1e-5 | 0,99 (le poids de l'**ancienne**), 1e-3 |
| layernorm : epsilon | 1e-5 | 1e-3 |
| Adam : epsilon | 1e-8 | 1e-7 |
| Adam : où l'epsilon s'ajoute | à √v corrigé du biais | à √v avant la correction (l'« epsilon chapeau » du papier d'Adam) : même avec le même epsilon, les premiers pas diffèrent un peu |
| AdamW : weight decay | 0,01 | 0,004 |
| entropie croisée | `nn.CrossEntropyLoss` attend des logits | `from_logits=False` par défaut |
| initialisation des couches denses | Kaiming uniforme, biais aléatoires (workbookIA ch. 16) | Glorot uniforme, biais nuls |

**Un exemple qui tourne : le kata P13.6.** Un petit CNN PyTorch (deux convolutions, une batchnorm, deux couches denses) et son jumeau Keras. Copier les poids **avec** les bonnes transpositions donne, sur 64 images au hasard, un écart maximal de 3e-8 entre les logits. Les erreurs typiques, mesurées sur le même réseau (logits de 0,05 en moyenne) :

```text
correct port                         : max gap 2.98e-08
images reshaped instead of transposed: max gap 1.97e-02
fc1 transposed but not reordered     : max gap 5.78e-02
bn1 mean and variance swapped        : max gap nan
```

Aucune n'a levé d'erreur. Un `reshape` à la place d'une transposition garde les nombres dans le même ordre et mélange les pixels : l'image n'a plus de sens, mais elle a la bonne forme. Une couche dense après l'aplatissement, transposée sans réordonner ses lignes, mélange les canaux : l'écart (0,058) dépasse la taille moyenne des logits (0,05). Une moyenne et une variance échangées donnent une variance négative, et des `nan`. Seul le test de parité voit ces défauts.

```mermaid
flowchart LR
  T["poids PyTorch<br>state_dict"] --> C["convertir<br>transposer, réordonner,<br>renommer"]
  C --> K["poids Keras<br>set_weights"]
  X["mêmes images"] --> TT["sorties PyTorch<br>(eval)"]
  X --> KK["sorties Keras<br>(training=False)"]
  TT --> P{"écart ≤ 1e-5 ?<br>couche par couche"}
  KK --> P
```

**Lire un dépôt inconnu, en sept étapes.**
1. **Le cadre** : le README, la licence, les fichiers de dépendances (`requirements.txt`, `pyproject.toml`) : quel framework, quelles versions.
2. **Les points d'entrée** : le script d'entraînement, celui d'évaluation, la configuration (YAML, `argparse`, Hydra : P05).
3. **Le modèle** : la classe ou la fonction qui fait la passe avant (`forward`, `call`, ou une fonction `apply` en JAX) ; note chaque couche et la forme de sa sortie.
4. **Les données** : la disposition des images (canaux en premier ou en dernier), la normalisation, l'augmentation.
5. **La loss et l'optimiseur**, avec leurs valeurs par défaut (le tableau ci-dessus).
6. **Une exécution minuscule** : un batch, en affichant les formes (`model.summary()`, `jax.make_jaxpr`, `print(x.shape)`) ; c'est le moment des surprises.
7. **Un test de parité**, si tu portes ou exportes : mêmes poids, mêmes entrées, sorties comparées couche par couche.

> ✅ **Comment vérifier** — Le test de parité, sur plusieurs entrées (dont des images réelles), à une tolérance écrite d'avance ; si l'écart final est grand, compare couche par couche pour trouver la première qui diverge.

> ⚠️ **Pièges**
> - **`reshape` au lieu d'une transposition** pour passer de (N, C, H, W) à (N, H, W, C) : forme juste, image détruite (mesuré : 0,02 d'écart sur des logits de 0,05). Remède : `x.transpose(0, 2, 3, 1)` pour un tableau NumPy, `x.permute(0, 2, 3, 1)` pour un tenseur PyTorch.
> - **L'aplatissement** : la couche dense qui suit un `Flatten` attend ses entrées dans l'ordre (H, W, C) chez Keras, (C, H, W) chez PyTorch. Remède : réordonner les lignes de sa matrice (kata P13.6), ou remplacer l'aplatissement par un pooling global.
> - **Les valeurs par défaut** : momentum et epsilon de la batchnorm, epsilon d'Adam, `from_logits`. Un modèle porté avec un epsilon de 1e-3 au lieu de 1e-5 donne des sorties légèrement différentes partout. Remède : recopier explicitement chaque hyperparamètre, ne jamais compter sur les défauts.
> - **`padding="same"` avec un pas de 2** : TensorFlow et Keras complètent davantage à droite et en bas quand le total est impair ; PyTorch, avec `padding=1`, complète des deux côtés. Les sorties se décalent d'un pixel. Remède : un test de parité sur la première couche à pas 2.
> - **Comparer en mode entraînement** : dropout et batchnorm changent les sorties. Remède : `model.eval()` d'un côté, `training=False` de l'autre.

> 🏭 **En entreprise** — On évite de porter à la main quand un format neutre suffit : ONNX (P11), ou les exports natifs (§3). Keras sait aussi envelopper un module PyTorch (`keras.layers.TorchModuleWrapper`, sous le backend PyTorch) ou exporter un modèle vers PyTorch (`format="torch"`). Quand il faut porter, le test de parité est le livrable : un recruteur demandera « comment avez-vous vérifié ? ».

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| le backend n'est pas celui demandé | `KERAS_BACKEND` réglé après l'import de Keras | la variable avant tout import ; redémarrer le noyau (§1) |
| loss bizarre, modèle qui apprend mal, sans erreur | `from_logits` oublié sur un modèle qui sort des logits | `SparseCategoricalCrossentropy(from_logits=True)` (§2) |
| `predict` très lent sur une image | coût fixe de `predict`, fait pour un jeu entier | `model(x, training=False)` ou `predict_on_batch` (§2) |
| `torch._dynamo hit config.recompile_limit` au rechargement | configuration de compilation d'un autre backend | `load_model(…, compile=False)` (§2) |
| `model(x)` ou un SavedModel qui répond différemment à chaque appel | couche aléatoire (`RandomFlip`) active sans `training=False` | `model(x, training=False)` ; `ExportArchive` avec `training=False` (§2, §3) |
| `tf.lite.Interpreter is deprecated` | l'ancien interpréteur de TensorFlow | `ai_edge_litert.interpreter.Interpreter` (§3) |
| `TypeError: JAX arrays are immutable` | écriture en place dans un tableau JAX | `x.at[i].set(v)` (§4) |
| `TracerBoolConversionError` | `if` Python sur une valeur tracée | `jnp.where`, `jax.lax.cond` (§4) |
| chaque appel `jit` est lent | une nouvelle forme d'entrée à chaque appel | des formes fixes (§4) |
| tirages identiques là où on les voulait différents | une clé réutilisée | `jax.random.split` (§4) |
| portage qui « marche » mais prédit mal | `reshape` au lieu de transposition, aplatissement, momentum, epsilon | test de parité couche par couche (§5) |

## Auto-évaluation

- [ ] Je sais dire où l'on rencontre TensorFlow, JAX et Keras 3, et choisir un backend avant d'importer Keras (§1).
- [ ] Je sais écrire un modèle Keras séquentiel et fonctionnel, recalculer ses paramètres, et l'entraîner avec `compile`, `fit` et deux callbacks (§2).
- [ ] Je sais écrire un pipeline `tf.data` (convertir, mélanger, grouper, préparer) et dire pourquoi l'ordre des étapes compte (§2).
- [ ] Je sais exporter un modèle en SavedModel et en LiteRT, choisir entre float32 et int8, et vérifier l'export (§3).
- [ ] Je sais écrire une fonction pure en JAX, la dériver, la compiler, la vectoriser, et reconnaître les erreurs de traçage (§4).
- [ ] Je sais utiliser des clés aléatoires explicites et dire pourquoi on ne les réutilise pas (§4).
- [ ] Je sais porter des poids de PyTorch vers Keras (dense, convolution, batchnorm, aplatissement) et le prouver par un test de parité (§5).

## Pour aller plus loin

- **Les guides de Keras** : [l'API fonctionnelle](https://keras.io/guides/functional_api/), [l'entraînement avec `fit`](https://keras.io/guides/training_with_built_in_methods/), [écrire ses callbacks](https://keras.io/guides/writing_your_own_callbacks/), et [migrer de Keras 2 vers Keras 3](https://keras.io/guides/migrating_to_keras_3/).
- **Le guide de `tf.data`** : [construire un pipeline](https://www.tensorflow.org/guide/data) et [ses performances](https://www.tensorflow.org/guide/data_performance) (`prefetch`, `map` en parallèle, `cache`).
- **La documentation de JAX** : [« How to think in JAX »](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html) et [« JAX – The Sharp Bits »](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html), les pièges du §4 et d'autres.
- **La documentation de LiteRT** : [la présentation](https://ai.google.dev/edge/litert) et [la quantification après entraînement](https://ai.google.dev/edge/litert/models/post_training_quantization).
