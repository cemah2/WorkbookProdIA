# P13 · Keras 3, TensorFlow et JAX — indices

> Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3.** Les entretiens (💼) n'ont pas d'indices : leur réponse modèle est dans `05_solutions.md`.

### P13.1 — Quel framework, pour quoi ?

1. Fiche §1 : le tableau « où tu le croiseras », le tableau des versions, et le premier piège.
2. Pour chaque situation, demande-toi ce qui est déjà là (le code, le serveur, l'appareil) : on change rarement de framework sans raison. Pour les vrai ou faux, cherche le moment où Keras lit son backend, et la condition de JAX 0.12.1 sur NumPy.
3. L'appareil n'exécute ni PyTorch ni TensorFlow : il lui faut un fichier et un runtime ; et un fichier `.keras` range des poids indépendants du backend (lab, étape E).

### P13.2 — Lire un modèle Keras

1. Fiche §2 : le résumé du modèle séquentiel et le calcul de ses paramètres.
2. `padding="same"` garde la taille, sans bordure (`"valid"`, le défaut) on perd `noyau - 1` pixels ; une convolution a `kh × kw × entrées × sorties + sorties` paramètres ; une batchnorm en a 4 par canal, dont 2 appris par gradient.
3. Les deux paramètres non appris de la batchnorm sont ses statistiques glissantes (workbookIA §20.4.4). Pour d), cherche dans le §5 la disposition des images de chaque framework, et le piège du `reshape`.

### P13.3 — `compile`, `fit`, callbacks et `tf.data`

1. Fiche §2 : les définitions, l'exemple `tf.data` et les pièges.
2. a) Que suppose une loss sans `from_logits` sur ce qu'elle reçoit ? b) Note, epoch après epoch, la meilleure `val_loss` vue jusque-là et le nombre d'epochs sans amélioration. c) et d) Un réservoir de mélange de taille 100 ne peut choisir que parmi les 100 prochains éléments.
3. e) Pense au CPU qui prépare un lot pendant que le modèle calcule le précédent. f) Regarde l'argument `training` de `RandomFlip.call` dans le premier piège du §2.

### P13.4 — JAX : pur ou pas ?

1. Fiche §4 : les définitions (traçage, `jit`, clés) et les pièges, avec leurs messages.
2. a) Le corps d'une fonction `jit` s'exécute-t-il à chaque appel, ou une fois par forme d'entrée ? b) à d) Chaque extrait correspond à un piège du §4. e) `grad` rend une structure comme son premier argument.
3. f) JAX rend la main avant la fin du calcul : qu'attend-on avant d'arrêter le chronomètre ?

### P13.5 — Traduire d'un framework à l'autre

1. Fiche §5 : les deux tableaux, et le kata P13.6 pour les formes des poids.
2. a) Chaque argument a son équivalent ; attention aux valeurs par défaut de la batchnorm, que tu dois écrire explicitement. b) et c) (sortie, entrée) devient (entrée, sortie) ; pour la convolution, nomme les quatre axes avant de transposer.
3. d) Compare l'epsilon d'Adam **et l'endroit où il s'ajoute** (tableau des conventions). e) `value_and_grad` fait `forward` et `backward` ; `update` et `apply_updates` font `step` ; `opt_state` est l'état de l'optimiseur (tableau « les mêmes idées »).

### P13.6 — Porter un modèle PyTorch en Keras 3, au chiffre près

1. Fiche §5 (les tableaux, le test de parité, les erreurs mesurées) ; la docstring de `copy_torch_to_keras` liste les quatre différences. `layer.get_weights()` te montre l'ordre et les formes attendus par chaque couche Keras : affiche-les avant de copier.
2. Récupère les poids PyTorch en NumPy (`state_dict()`, puis `.detach().cpu().numpy()`), puis couche par couche : transposer les noyaux de convolution, garder les quatre vecteurs de la batchnorm dans l'ordre de Keras, transposer les couches denses. Pour `fc1`, la difficulté est l'ordre de ses entrées : la forme de la carte avant l'aplatissement est `keras_model.get_layer("flatten").input.shape`.
3. Les lignes clés :

   ```python
   conv = state["conv1.weight"].transpose(2, 3, 1, 0)  # (out, in, kh, kw) -> (kh, kw, in, out)
   _, height, width, channels = keras_model.get_layer("flatten").input.shape
   w = state["fc1.weight"].reshape(-1, channels, height, width)  # (out, C, H, W)
   ```

   Il reste à faire passer `w` à la forme (H, W, C, out), puis (H·W·C, out). `to_channels_last` est une transposition `(0, 2, 3, 1)`, suivie de `np.ascontiguousarray`.

### P13.7 — Une loss en JAX, son gradient à la main, et `jax.grad`

1. Fiche §4 (`grad`, `value_and_grad`, `jax.nn`, pytrees, les pièges) ; workbookIA ch. 18 pour la dérivée de l'entropie croisée par rapport aux logits.
2. `cross_entropy` : pour chaque exemple, `logsumexp` des logits moins le logit de la bonne classe ; `jax.nn.logsumexp` soustrait le maximum pour toi, et `jnp.take_along_axis` prend, sur chaque ligne, la colonne indiquée par `y`. `manual_grads` : la dérivée de la loss moyenne par rapport aux logits est `(softmax - onehot) / n` (`jax.nn.softmax`, `jax.nn.one_hot`) ; la règle de dérivation en chaîne à travers `z = x @ w + b` donne les deux gradients par un produit de matrices et une somme. `sgd_step` : `jax.value_and_grad` (la loss et le gradient en un appel), puis `jax.tree.map` pour construire le nouveau dictionnaire.
3. Le squelette :

   ```python
   picked = jnp.take_along_axis(logits, y[:, None], axis=1)[:, 0]  # z[y_i], shape (n,)
   error = ...  # dL/dz, shape (n, c)
   return {"w": ... @ error, "b": error.sum(axis=...)}
   new_params = jax.tree.map(lambda p, g: ..., params, grads)
   ```

### P13.8 — `vmap` : un exemple écrit, un lot calculé

1. Fiche §4 (`vmap`, `in_axes`, l'exemple des distances et ses deux `vmap` imbriqués) ; pour chaque fonction, demande-toi quel argument se découpe et lequel est partagé.
2. `batched_mlp` : `vmap` de `mlp`, en découpant `xs` et en partageant `params` (`None`). `per_example_grads` : `vmap` appliqué à `jax.grad(example_loss)`, en découpant `xs` et `ys`. `ensemble_logits` : `vmap` de `batched_mlp`, en découpant cette fois les paramètres. `pairwise_sq_dists` : la distance de deux vecteurs, puis un `vmap` sur les lignes de `b`, et un second, autour, sur les lignes de `a`.
3. Le squelette :

   ```python
   jax.vmap(mlp, in_axes=(..., ...))(params, xs)
   jax.vmap(jax.grad(example_loss), in_axes=(..., ..., ...))(params, xs, ys)
   ```

   Un `in_axes=0` sur un dictionnaire découpe **chacun** de ses tableaux le long de l'axe 0 ; `None` le passe entier à chaque exemple.

### P13.9 — Un pipeline `tf.data` pour TriVision

1. Fiche §2 (`tf.data` : définitions, exemple, l'ordre des étapes, `tf.cast` et `tf.transpose`) ; la docstring, qui fixe chaque comportement.
2. D'abord les vérifications des entrées, en NumPy. Puis `from_tensor_slices((images, labels))` ; à l'entraînement seulement, `shuffle` avec un réservoir de la taille du jeu, la graine, et un nouveau mélange à chaque epoch ; puis `map` d'une fonction qui convertit **une** image (type, division par 255, axes en (H, W, 3)) et son étiquette (`tf.int32`) ; puis `batch` (le dernier lot jeté à l'entraînement seulement) et `prefetch`.
3. Le squelette :

   ```python
   def convert(image, label):
       image = tf.transpose(..., perm=(1, 2, 0))  # (3, H, W) -> (H, W, 3)
       return image, tf.cast(label, tf.int32)


   dataset = tf.data.Dataset.from_tensor_slices((images, labels))
   if training:
       dataset = dataset.shuffle(..., seed=seed, reshuffle_each_iteration=True)
   dataset = dataset.map(convert, num_parallel_calls=tf.data.AUTOTUNE)
   ```

### P13.10 — TriVision en Keras 3 : PyTorch, JAX, export LiteRT

1. `03_lab.md`, étapes A à C et E à H ; fiche §2 à §4. Les scripts affichent ce qu'ils font : lis leur docstring avant de les lancer.
2. Une erreur `katas/pipeline.py not found` (ou `autodiff.py`) : lance `python tools/start_module.py P13` depuis la racine du dépôt. Une erreur `NotImplementedError: P13.9` (ou `P13.7`, `P13.8`) : le kata n'est pas encore écrit ; réussis ses tests d'abord. Un script qui ignore le backend : `KERAS_BACKEND` doit être réglé avant l'import de Keras (fiche §1) ; `train.py` le fait pour toi avec `--backend`.
3. Pour les 🔮 de l'étape F : 4 octets par poids en float32, 1 en int8, et un graphe qui ne rétrécit pas ; l'int8 statique change aussi les activations. Pour l'étape G : `jit` supprime les allers et retours entre Python et le calcul ; plus le calcul lui-même est gros, moins il y a à gagner.

### P13.11 — Un modèle, trois backends

1. `03_lab.md`, étape D ; fiche §1 (ce qu'est un backend) et §2 (les façons d'appeler un modèle).
2. Les durées sont dans `runs/<backend>/summary.json` ; la première epoch contient la compilation sous JAX et TensorFlow, d'où la médiane des suivantes. Lance un entraînement à la fois : deux en même temps se disputent les cœurs.
3. Pour b), chaque backend tire ses propres nombres aléatoires ; pour juger un écart d'accuracy, prends l'intervalle de Wilson de PJ2. Pour c), quel appel est compilé sous chaque backend ?
