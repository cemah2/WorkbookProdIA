# P13 · Keras 3, TensorFlow et JAX — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P13_keras_tf_jax/06_mes_reponses.md` (créée par `python tools/start_module.py P13`, étape A du lab), et tes katas dans `mon_travail/P13_keras_tf_jax/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`. Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**.
> **Ordre conseillé** : les questions P13.1 à P13.5 au fil de la lecture de la fiche ; les katas P13.6 à P13.9 ; puis le lab, qui se sert de tes katas (`train.py` importe ton pipeline P13.9, `jax_train.py` tes katas P13.7 et P13.8) ; les entretiens (P13.12 à P13.14) à la fin.
> L'énoncé d'un kata donne le **contrat** ; la méthode est dans les indices (BIBLE §8). Lis d'abord la docstring en entier. Les tests choisissent le backend JAX pour Keras, sauf si tu règles `KERAS_BACKEND` avant de les lancer.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P13.1 | Quel framework, pour quoi ? | 🧠 | ★ | 15 min |
| P13.2 | Lire un modèle Keras | 🧠 | ★★ | 25 min |
| P13.3 | `compile`, `fit`, callbacks et `tf.data` | 🧠 | ★★ | 25 min |
| P13.4 | JAX : pur ou pas ? | 🧠 | ★★ | 15 min |
| P13.5 | Traduire d'un framework à l'autre | 🧠 | ★★ | 20 min |
| P13.6 | Porter un modèle PyTorch en Keras 3, au chiffre près | 🔨 | ★★ | 1 h |
| P13.7 | Une loss en JAX, son gradient à la main, et `jax.grad` | 🔨 | ★★ | 40 min |
| P13.8 | `vmap` : un exemple écrit, un lot calculé | 🔨 | ★★ | 45 min |
| P13.9 | Un pipeline `tf.data` pour TriVision | 🔨 | ★★ | 35 min |
| P13.10 | TriVision en Keras 3 : PyTorch, JAX, export LiteRT | 🧪 🔮 | ★★ | 1 h 55 |
| P13.11 | Un modèle, trois backends | 📏 🔮 | ★★ | 25 min |
| P13.12 | « TensorFlow, PyTorch ou JAX : lequel pour un nouveau projet ? » | 💼 | ★★ | 5 min |
| P13.13 | « Comment déployer un modèle sur un téléphone ou une carte embarquée ? » | 💼 | ★★ | 5 min |
| P13.14 | « On vous confie un dépôt de recherche en JAX : par où commencez-vous ? » | 💼 | ★★ | 5 min |

---

## 🧠 Compréhension

### P13.1 — Quel framework, pour quoi ? 🧠 ★ ⏱️ 15 min
*P13 §1*

a) Pour chaque situation, dis ce que tu utiliserais (PyTorch, TensorFlow, Keras 3 et quel backend, JAX, LiteRT), en une phrase de justification :
1. reprendre un dépôt de recherche de Google DeepMind, écrit pour des TPU ;
2. une application Android qui classe des photos de déchets sans connexion réseau ;
3. une équipe sert un modèle avec TF Serving depuis 2019 et te demande de le réentraîner sur de nouvelles données ;
4. un nouveau projet qui part d'un modèle de la bibliothèque Transformers de Hugging Face.

b) Vrai ou faux, en justifiant :
1. Keras 3 ne peut pas fonctionner sans TensorFlow installé.
2. Dans un script, `import keras` puis `os.environ["KERAS_BACKEND"] = "torch"` fait calculer Keras avec PyTorch.
3. On peut installer JAX 0.12.1 dans l'environnement du workbook.
4. Un fichier `.keras` entraîné avec le backend JAX se recharge avec le backend PyTorch.

### P13.2 — Lire un modèle Keras 🧠 ★★ ⏱️ 25 min
*P13 §2*

```python
inputs = keras.Input(shape=(32, 32, 3))
x = layers.Conv2D(8, 3, padding="same")(inputs)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D(2)(x)
x = layers.Conv2D(16, 3)(x)
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(10)(x)
model = keras.Model(inputs, outputs)
```

a) Donne la forme de sortie de chaque couche (avec `None` pour le batch).
b) Donne le nombre de paramètres de chaque couche, puis le total, et combien ne sont **pas** entraînables (et ce qu'ils contiennent).
c) Ce modèle peut-il s'écrire en `keras.Sequential` ? Et un modèle dont deux branches partent de la même couche ?
d) Tu veux lui donner un batch d'images `(16, 3, 32, 32)` venant d'un `DataLoader` de PyTorch. Que dois-tu faire, et que se passerait-il si tu le donnais tel quel ?

### P13.3 — `compile`, `fit`, callbacks et `tf.data` 🧠 ★★ ⏱️ 25 min
*P13 §2*

a) Un collègue écrit `model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])` pour un modèle dont la dernière couche est `Dense(6)`, sans activation. Qu'est-ce qui ne va pas, et quel en est le symptôme ?
b) Avec `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`, la `val_loss` vaut, de l'epoch 1 à 10 : 1,20 ; 1,00 ; 0,90 ; 0,95 ; 0,92 ; 0,93 ; 0,91 ; 0,94 ; 0,96 ; 0,97. Après quelle epoch l'entraînement s'arrête-t-il, et les poids de quelle epoch le modèle garde-t-il ?
c) Quelle différence entre `ds.shuffle(1000).batch(32)` et `ds.batch(32).shuffle(1000)` ?
d) Les 1 765 images d'entraînement sont rangées par classe (toutes les `cardboard`, puis toutes les `glass`…). Que donne `ds.shuffle(100)` ? Que faut-il à la place ?
e) À quoi sert `prefetch`, et que recouvre-t-il ?
f) `train.py` mesure la latence avec `best(x, training=False)` et non `best(x)`. Pourquoi est-ce indispensable pour **ce** modèle, alors que `Dropout` et `BatchNormalization` se mettraient seuls en mode inférence ?

### P13.4 — JAX : pur ou pas ? 🧠 ★★ ⏱️ 15 min
*P13 §4*

Pour chaque extrait, prédis ce qui se passe (valeur affichée ou erreur), puis propose une correction s'il y a lieu.

a)
```python
counter = 0


@jax.jit
def double(x):
    global counter
    counter += 1
    return x * 2


double(jnp.ones(3))
double(jnp.ones(3))
double(jnp.ones(4))
print(counter)
```

b)
```python
x = jnp.zeros(3)
x[1] = 5.0
```

c)
```python
@jax.jit
def sign_flip(x):
    return x if x.sum() > 0 else -x


sign_flip(jnp.array([1.0, -3.0]))
```

d)
```python
key = jax.random.key(0)
noise_a = jax.random.normal(key, (2,))
noise_b = jax.random.normal(key, (2,))
```
Les deux bruits sont-ils indépendants ?

e) `params = {"w": jnp.ones((5, 3)), "b": jnp.zeros(3)}` et `loss(params, x, y)` rend un scalaire. Que rend `jax.grad(loss)(params, x, y)` (type, clés, formes) ?
f) Un collègue chronomètre `t = time.perf_counter(); y = f_jit(x); print(time.perf_counter() - t)` et trouve 0,02 ms pour un calcul qui devrait en prendre 50. Qu'a-t-il mesuré ?

### P13.5 — Traduire d'un framework à l'autre 🧠 ★★ ⏱️ 20 min
*P13 §5*

a) Écris en Keras 3, **avec le même comportement**, ce bloc PyTorch : `nn.Conv2d(3, 32, 3, padding=1, bias=False)`, `nn.BatchNorm2d(32)`, `nn.ReLU()`, `nn.MaxPool2d(2)`.
b) Le poids d'un `nn.Linear(512, 10)` a la forme (10, 512). Quelle est la forme du `kernel` de la couche Keras équivalente, et comment l'obtient-on ?
c) Même question pour le poids (32, 3, 3, 3) d'un `nn.Conv2d(3, 32, 3)`.
d) Tu portes un entraînement qui utilise `torch.optim.Adam(params, lr=1e-3)`. Quel optimiseur Keras s'en approche le plus, et pourquoi ses pas ne seront-ils pas exactement les mêmes au début de l'entraînement ?
e) Dans un dépôt JAX, tu lis :
```python
loss, grads = jax.value_and_grad(loss_fn)(params, batch)
updates, opt_state = optimizer.update(grads, opt_state, params)
params = optax.apply_updates(params, updates)
```
Écris les lignes PyTorch qui font la même chose, et dis ce que contient `params`.

---

## 🔨 Katas

### P13.6 — Porter un modèle PyTorch en Keras 3, au chiffre près 🔨 ★★ ⏱️ 1 h
*P13 §5 · `katas/port.py` · tests : `test_port.py`*

Le fichier fournit un petit CNN PyTorch (`TorchNet`) et son jumeau Keras (`build_keras_net`), qui calculent la même fonction. Écris `to_channels_last` (les images, de la disposition de PyTorch à celle de Keras) et `copy_torch_to_keras` (tous les poids du réseau PyTorch dans le réseau Keras), pour que les deux donnent les mêmes logits à 1e-5 près. Les tests comparent à PyTorch la sortie de `conv1`, de `bn1` et de `conv2`, puis les logits ; si seuls les logits diffèrent, le message le dit.

### P13.7 — Une loss en JAX, son gradient à la main, et `jax.grad` 🔨 ★★ ⏱️ 40 min
*P13 §4 · `katas/autodiff.py` · tests : `test_autodiff.py`*

Pour un classifieur linéaire (une régression softmax), écris l'entropie croisée en JAX (`cross_entropy`, pure et stable pour de grands logits), son gradient dérivé à la main (`manual_grads`), et un pas de descente de gradient (`sgd_step`) qui laisse JAX calculer le gradient et fonctionne sous `jax.jit`. Les tests comparent ta loss à un calcul en float64, et ton gradient à celui de `jax.grad` (qu'ils t'interdisent dans `manual_grads`). Au lab (étape G), `sgd_step` entraîne un classifieur sur les images de TriVision.

### P13.8 — `vmap` : un exemple écrit, un lot calculé 🔨 ★★ ⏱️ 45 min
*P13 §4 · `katas/vectorize.py` · tests : `test_vectorize.py`*

Le fichier fournit un réseau écrit pour **un** exemple, avec la convention de PyTorch pour ses poids : il n'accepte pas un lot tel quel. Avec `jax.vmap`, écris sa version pour un lot (`batched_mlp`), un gradient par exemple (`per_example_grads`), plusieurs modèles d'un coup (`ensemble_logits`) et un tableau de distances (`pairwise_sq_dists`). Les tests comparent à des boucles Python, et vérifient que le nombre d'opérations de JAX ne grandit pas avec la taille du lot. Au lab (étape G), `per_example_grads` désigne les images d'entraînement qui tirent le plus le modèle.

### P13.9 — Un pipeline `tf.data` pour TriVision 🔨 ★★ ⏱️ 35 min
*P13 §2 · `katas/pipeline.py` · tests : `test_pipeline.py`*

Écris `make_dataset`, qui transforme les images du cache de P08 (uint8, disposition de PyTorch) en lots pour Keras (float32 entre 0 et 1, canaux en dernier), mélangés de façon reproductible à l'entraînement, dans l'ordre à l'évaluation. Les tests vérifient les types, les formes, les valeurs, la couverture d'une epoch et le mélange (sur des images rangées dans l'ordre, pour voir s'il porte sur tout le jeu). Au lab, `train.py` entraîne TriVision avec ton pipeline, sur les trois backends.

---

## 🧪 Lab

### P13.10 — TriVision en Keras 3 : PyTorch, JAX, export LiteRT 🧪 🔮 ★★ ⏱️ 1 h 55
*P13 §2 à §4 · `03_lab.md`, étapes A à C et E à H*

Sur la VM `dev` : prépare les images, lis le modèle fonctionnel, entraîne-le avec le backend PyTorch, recharge le fichier entraîné sous les trois backends, exporte-le en SavedModel et en LiteRT (float32, int8 dynamique, int8 statique), mesure les fichiers LiteRT image par image, puis entraîne en JAX pur avec tes katas. Les 🔮 et les mesures se notent dans ta feuille.

### P13.11 — Un modèle, trois backends 📏 🔮 ★★ ⏱️ 25 min
*P13 §1 et §2 · `03_lab.md`, étape D*

Prédis, puis mesure, la durée d'une epoch et la latence d'une image du même modèle sous PyTorch, JAX et TensorFlow, sur ta VM. Remplis le tableau de ta feuille et conclus en trois lignes.

---

## 💼 Entretiens

> Réponds **à voix haute**, en 60 secondes, comme en entretien ; puis lis la réponse modèle et les relances.

### P13.12 — « TensorFlow, PyTorch ou JAX : lequel pour un nouveau projet ? » 💼 ★★ ⏱️ 5 min
*P13 §1*

### P13.13 — « Comment déployer un modèle sur un téléphone ou une carte embarquée ? » 💼 ★★ ⏱️ 5 min
*P13 §3*

### P13.14 — « On vous confie un dépôt de recherche en JAX : par où commencez-vous ? » 💼 ★★ ⏱️ 5 min
*P13 §4 et §5*
