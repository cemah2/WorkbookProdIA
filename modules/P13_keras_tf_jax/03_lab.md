# P13 · Lab — TriVision en Keras 3, sur trois backends, jusqu'à LiteRT (exercices P13.10 et P13.11)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` seule ; pas de GPU |
| **Durée** | 2 h 20 environ, dont une dizaine de minutes d'entraînements à attendre (sur 2 vCPU ; moins sur tes 12 vCPU) |
| **Ce qui change** | quatre paquets Python et leurs dépendances (`keras`, `tensorflow-cpu`, `jax`, `ai-edge-litert`, par `requirements.txt` : environ 400 Mo à télécharger, 1,8 Go une fois installés, dont 1,4 Go pour TensorFlow) ; `~/.keras/keras.json`, écrit par Keras à son premier import ; le dossier `mon_travail/P13_keras_tf_jax/` (données, entraînements et exports du lab : environ 25 Mo) |
| **Prérequis** | la fiche ; les katas **réussis** avant les étapes qui les importent : P13.9 avant C, P13.7 et P13.8 avant G ; le cache `/data/trivision/cache_64x48.pt` de P08 (étape G de P08) |
| **Snapshot conseillé** | non : seul l'environnement Python change (`uv pip uninstall` le remet en l'état) |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération : **2 vCPU** (Xeon à 2,3 GHz), sans GPU. Ta VM `dev` en a 12 : tes durées seront plus courtes, et l'ordre des backends peut changer (c'est la question de l'étape D). Les accuracies, elles, doivent être proches, et les tailles de fichiers identiques.

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille (`06_mes_reponses.md`) **avant** de lancer la commande. Les références sont repliées : ouvre-les après ta mesure.

```mermaid
flowchart LR
  A["A. prepare.py<br>cache .pt → .npz"] --> C["C, D. train.py<br>--backend torch | jax | tensorflow<br>(ton pipeline P13.9)"]
  B["B. trivision_keras.py<br>le modèle"] --> C
  C --> R["runs/&lt;backend&gt;/best.keras"]
  R --> E["E. check_portable.py<br>3 backends, mêmes logits ?"]
  R --> F["F. export.py<br>SavedModel, LiteRT"]
  F --> L["F. litert_bench.py<br>une image à la fois"]
  A --> G["G. jax_train.py<br>JAX pur (P13.7, P13.8)"]
```

---

## Étape A · Préparer (20 min)

**A1. Les paquets et le module.** Sur `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
uv pip install -r requirements.txt
python -c "
import keras, jax, tensorflow as tf
from importlib.metadata import version
print(keras.__version__, jax.__version__, tf.__version__, version('ai-edge-litert'))"
python tools/start_module.py P13
cd mon_travail/P13_keras_tf_jax/lab
```

`uv pip install -r requirements.txt` ajoute Keras, TensorFlow (version CPU), JAX et le runtime LiteRT, aux versions de la fiche (§1). `importlib.metadata.version` lit la version d'un paquet installé, utile quand le paquet n'a pas d'attribut `__version__`. **Résultat attendu** : d'abord les lignes de journal de TensorFlow, sans conséquence (fiche §1) : deux fois `WARNING: All log messages before absl::InitializeLog() …` suivi de `I0000 … oneDNN custom operations are on…`, et, selon ton processeur, deux lignes `cpu_feature_guard` (`This TensorFlow binary is optimized…`). Puis :

```text
3.16.0 0.11.2 2.22.0 2.4.1
```

et une ligne `✅ créé` par fichier copié : quatre katas, ta feuille de réponses, et le kit du lab (`prepare.py`, `trivision_data.py`, `trivision_keras.py`, `train.py`, `check_portable.py`, `export.py`, `litert_bench.py`, `jax_train.py`).

**A2. Les images, sans PyTorch.** Le cache de P08 est un fichier PyTorch ; les scripts de ce lab tournent aussi sous JAX et TensorFlow, et certains n'importent jamais PyTorch. `prepare.py` copie les images d'entraînement et de validation dans une archive NumPy (`.npz`), lisible partout. Les images de test restent intactes (PJ2).

```bash
python prepare.py --cache /data/trivision/cache_64x48.pt
```

**Résultat attendu** (référence, à l'identique) :

```text
train: images uint8 (1765, 3, 48, 64), labels per class [283, 348, 287, 416, 336, 95]
val: images uint8 (378, 3, 48, 64), labels per class [60, 75, 61, 89, 72, 21]
data/trivision_64x48.npz: 19.8 MB
```

---

## Étape B · Lire le modèle (15 min)

```bash
KERAS_BACKEND=jax python trivision_keras.py
```

Lis d'abord le code de `build_model` (fiche §2), puis le résumé. **Résultat attendu** (référence, extrait) :

```text
│ flip (RandomFlip)               │ (None, 48, 64, 3)      │             0 │
│ normalize (Normalization)       │ (None, 48, 64, 3)      │             0 │
│ conv1 (Conv2D)                  │ (None, 48, 64, 32)     │           864 │
│ bn1 (BatchNormalization)        │ (None, 48, 64, 32)     │           128 │
│ pool1 (MaxPooling2D)            │ (None, 24, 32, 32)     │             0 │
…
│ gap (GlobalAveragePooling2D)    │ (None, 128)            │             0 │
│ logits (Dense)                  │ (None, 6)              │           774 │
 Total params: 94,694 (369.90 KB)
 Trainable params: 94,246 (368.15 KB)
 Non-trainable params: 448 (1.75 KB)
```

Dans ta feuille, retrouve trois nombres à la main : les 864 paramètres de `conv1` (sans biais : `use_bias=False`, la batchnorm qui suit en a un), les 128 de `bn1` (dont combien entraînables ?), et les 448 non entraînables du modèle. `padding="same"` complète l'image pour garder 48 × 64 ; chaque pooling divise par deux.

---

## Étape C · 🔮 Entraîner avec le backend PyTorch (20 min)

**C1. 🔮 Prédis** : (a) l'epoch que gardera `ModelCheckpoint` sera-t-elle forcément la dernière (la 20e) ? (b) l'accuracy de validation du meilleur modèle, à 10 points près (PJ2 te donne un ordre de grandeur, avec un autre modèle et d'autres images).

**C2. L'entraînement.** Il importe ton kata P13.9 (le pipeline `tf.data`) :

```bash
python train.py --backend torch
```

`--backend` règle `KERAS_BACKEND` **avant** que le script importe Keras (lis le haut de `train.py`). Les lignes de journal de TensorFlow s'affichent d'abord (le pipeline `tf.data` l'importe, même sous PyTorch) ; sur un processeur sans AVX-512, une ligne `E0000 … oneDNN supports DT_UINT8 only on platforms with AVX-512` peut s'y ajouter, sans conséquence (fiche §1). Le script adapte la couche `Normalization` aux images d'entraînement, compile le modèle (AdamW, learning rate qui décroît en cosinus sur les 20 epochs, entropie croisée sur des logits), l'entraîne avec trois callbacks de Keras et un callback écrit dans le script (`EpochTimer`, qui chronomètre chaque epoch), recharge le meilleur modèle et mesure la latence d'une image. Il écrit `runs/torch/` : `best.keras`, `history.csv` (une ligne par epoch), `summary.json`. Environ 2 minutes sur 2 vCPU.

<details>
<summary>Référence (machine de génération, extrait)</summary>

```text
backend torch, Keras 3.16.0, 94,701 parameters
Epoch 1/20
55/55 - 5s - 99ms/step - accuracy: 0.4295 - loss: 1.5167 - val_accuracy: 0.3201 - val_loss: 1.6937
…
Epoch 19/20
55/55 - 5s - 99ms/step - accuracy: 0.7222 - loss: 0.7717 - val_accuracy: 0.7063 - val_loss: 0.9063
Epoch 20/20
55/55 - 5s - 97ms/step - accuracy: 0.7227 - loss: 0.7632 - val_accuracy: 0.6931 - val_loss: 0.9067
{
  "backend": "torch",
  "epochs_run": 20,
  "first_epoch_s": 5.46,
  "median_epoch_s": 4.8,
  "best_val_accuracy": 0.7063,
  "best_epoch": 19,
  "call_1_image_ms": 2.68,
  "predict_on_batch_1_image_ms": 2.5
}
```

(a) Non : le checkpoint a gardé l'epoch 19 (0,706), la 20e était moins bonne (0,693). Attention, deux critères : `EarlyStopping` a remis en mémoire, à la fin de `fit`, les poids de la meilleure `val_loss` (l'epoch 18) ; c'est pourquoi le script recharge `best.keras` (la meilleure `val_accuracy`) avant de mesurer (fiche §2). (b) Environ 0,70 : un petit CNN entraîné de zéro, en 64 × 48, loin du ResNet-18 pré-entraîné de PJ2. Le modèle annonce 94 701 paramètres, 7 de plus que le résumé de l'étape B : la couche `Normalization`, une fois adaptée, garde la moyenne (3 valeurs), la variance (3) et le nombre d'exemples vus (1). `EarlyStopping` ne s'est pas déclenché : la `val_loss` n'a jamais stagné 5 epochs de suite (son minimum, 0,905, est à l'epoch 18).

</details>

---

## Étape D · 📏 🔮 Le même modèle, trois backends (25 min, P13.11)

**D1. 🔮 Prédis**, pour ta VM : (a) le classement des trois backends par durée d'une epoch ; (b) les trois atteindront-ils exactement la même accuracy ? (c) sous quel backend `predict_on_batch` sera-t-il le plus rapide pour une image ?

**D2. Les deux autres entraînements** (environ 3 et 1 min 30 sur 2 vCPU) :

```bash
python train.py --backend jax
python train.py --backend tensorflow
```

Remplis le tableau de ta feuille avec les trois `summary.json` (`cat runs/*/summary.json`). « Médiane » : la durée du milieu quand on range les epochs 2 à 20, moins sensible qu'une moyenne à une epoch lente ; la première epoch est à part, car JAX et TensorFlow y compilent le modèle.

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

| backend | 1re epoch (s) | epoch médiane (s) | meilleure val accuracy (epoch) | `model(x, training=False)`, 1 image (ms) | `predict_on_batch`, 1 image (ms) |
|---|---|---|---|---|---|
| PyTorch | 5,46 | 4,80 | 0,706 (19) | 2,68 | 2,50 |
| JAX | 9,13 | 7,56 | 0,717 (16) | 4,09 | 1,01 |
| TensorFlow | 3,98 | 3,37 | 0,709 (19) | 6,45 | 1,25 |

(a) Ici, TensorFlow, puis PyTorch, puis JAX. Les epochs de JAX ont varié de 6 à 11 s, et une autre exécution a donné une médiane de 9,6 s : sur 2 vCPU, ses calculs se disputent les cœurs avec les threads de `tf.data`. JAX est surtout conçu pour les accélérateurs (GPU, TPU) ; sur un CPU, le meilleur backend se mesure. (b) Non, mais de peu (0,706 à 0,717) : chaque backend a son propre générateur aléatoire (tirage des poids initiaux, dropout, retournements), donc un autre entraînement, et sur 378 images de validation, l'intervalle de Wilson (PJ2) d'une accuracy de 0,71 fait environ ± 4,6 points : ces écarts ne sont pas significatifs. Deux exécutions du même backend, elles, ont donné exactement le même résultat (JAX : 0,7169 à l'epoch 16, deux fois). (c) JAX, puis TensorFlow : `predict_on_batch` y appelle une fonction compilée. L'appel direct `model(x, training=False)` est plus lent sous ces deux backends (il exécute les opérations une à une), et le plus rapide sous PyTorch, qui n'a pas de compilation à ce moment-là.

</details>

Dans ta feuille (P13.11), conclus en trois lignes : quel backend pour entraîner sur ta VM, lequel pour servir une image, et ce qui a le plus d'effet entre le backend et la façon d'appeler le modèle.

---

## Étape E · 🔮 Un fichier, trois backends (10 min)

**E1. 🔮 Prédis** : le modèle entraîné sous JAX, rechargé sous PyTorch et TensorFlow, donnera-t-il (a) les mêmes classes sur les 378 images ? (b) les mêmes logits au bit près ?

```bash
python check_portable.py runs/jax/best.keras
```

Un processus Python ne peut avoir qu'un backend : le script lance un processus enfant par backend (lis la fonction `child`), chacun recharge le fichier avec `compile=False` (les poids et l'architecture, sans la configuration de compilation : fiche §2), puis le parent compare.

<details>
<summary>Référence</summary>

```text
model runs/jax/best.keras: 378 validation images, compared with jax
backend     | accuracy | max |logits - jax logits| | same class
jax         |   0.7169 |                 0.00e+00 | 378/378
torch       |   0.7169 |                 2.86e-06 | 378/378
tensorflow  |   0.7169 |                 2.86e-06 | 378/378
```

(a) Oui, 378 sur 378. (b) Non : 3e-6 d'écart, l'ordre des additions diffère d'une bibliothèque de calcul à l'autre (l'arrondi du float32, P07). Le fichier `.keras` range les poids sous une forme indépendante du backend ; c'est ce qui permet d'entraîner sous l'un et d'exporter sous l'autre (étape F).

</details>

---

## Étape F · 🔮 Exporter : SavedModel et LiteRT (30 min)

**F1. 🔮 Prédis** : (a) combien de fois le fichier LiteRT int8 sera plus petit que le float32 ; (b) combien d'images sur 378 changeront de classe avec l'int8 statique (poids et activations) ; (c) la latence d'une image avec LiteRT en float32, comparée aux 1 à 6,5 ms de Keras (étape D).

**F2. L'export.** Le script recharge le modèle entraîné sous JAX avec le backend **TensorFlow** (sous ce backend, les exports SavedModel et LiteRT passent par les outils de TensorFlow : le chemin le plus simple, fiche §3), puis écrit cinq artefacts dans `export/` (lis sa docstring) :

```bash
python export.py runs/jax/best.keras
```

**Résultat attendu** (référence ; la ligne `fully_quantize: 0, …`, écrite par le convertisseur pendant la calibration de l'int8 statique, est normale) :

```text
fully_quantize: 0, inference_type: 6, input_inference_type: FLOAT32, output_inference_type: FLOAT32
trivision_savedmodel_default: max |logits - Keras logits| = 7.47e-01, between two calls = 5.82e-01
trivision_savedmodel: max |logits - Keras logits| = 0.00e+00, between two calls = 0.00e+00
trivision_savedmodel/             456.1 kB (graph + weights)
trivision_fp32.tflite             381.1 kB
trivision_int8_dynamic.tflite     107.0 kB
trivision_int8_static.tflite      105.9 kB
```

Les deux premières lignes de mesure sont le 🐛 de la fiche (§3), vivant : le SavedModel fait par `model.export()` sans réglage n'est pas déterministe, deux appels sur les mêmes images diffèrent (tes valeurs différeront aussi : ce sont des retournements tirés au hasard) ; celui dont le point d'entrée appelle le modèle avec `training=False` (`keras.export.ExportArchive`, lis le code) redonne exactement les logits de Keras. Ne livre jamais un export que tu n'as pas comparé.

**F3. Comme sur un appareil.** `litert_bench.py` n'importe ni TensorFlow, ni Keras, ni PyTorch : NumPy et le runtime LiteRT seulement, ce qu'aurait une carte embarquée. Il exécute chaque fichier une image à la fois.

```bash
python litert_bench.py export/*.tflite
python litert_bench.py export/*.tflite --threads 1
```

`export/*.tflite` : le shell remplace le motif par la liste des fichiers qui finissent par `.tflite` dans `export/`. `--threads 1` : un seul cœur, comme un petit processeur.

<details>
<summary>Référence (2 vCPU)</summary>

```text
378 validation images, one at a time, 2 threads
file                          |  size kB | accuracy | same class as Keras | max |logits gap| | ms per image
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
trivision_fp32.tflite         |    381.1 |   0.7169 |           378/378 |         1.91e-06 |        0.279
trivision_int8_dynamic.tflite |    107.0 |   0.7196 |           377/378 |         4.14e-02 |        0.132
trivision_int8_static.tflite  |    105.9 |   0.7037 |           363/378 |         1.15e+00 |        0.190
```

Avec un seul thread : 0,517, 0,154 et 0,233 ms par image. (a) 3,6 fois plus petit : les poids passent de 4 octets à 1, le graphe et les échelles restent. (b) 15 images (363 sur 378), et 1,3 point d'accuracy en moins ; l'int8 dynamique n'en change qu'une. (c) 0,28 ms : 3,6 fois moins que le meilleur appel Keras (1,01 ms), et sans aucun framework autour. `INFO: Created TensorFlow Lite XNNPACK delegate for CPU.` dit que le runtime a confié les calculs à XNNPACK, sa bibliothèque rapide pour CPU (fiche §3). L'int8 statique est ici plus lent que le dynamique : il ajoute des conversions entre float et int8 à l'entrée et à la sortie, et le runtime choisit d'autres noyaux de calcul ; sur un autre processeur, l'ordre peut s'inverser (la relecture du module a mesuré 0,24 à 0,31 ms pour le statique, 0,13 à 0,16 pour le dynamique). Ici, l'int8 dynamique est le meilleur compromis : 3,6 fois plus petit, 2 fois plus rapide, presque rien de changé ; sur un microcontrôleur sans calcul flottant, il faudrait l'int8 statique.

</details>

---

## Étape G · 🔮 JAX pur, avec tes katas (15 min)

**G1. 🔮 Prédis** : combien de fois `jax.jit` accélérera le pas d'entraînement du classifieur linéaire (ton `sgd_step`, P13.7) : 1 fois (rien), environ 5, environ 50 ?

```bash
python jax_train.py
```

Pas de Keras ici : les paramètres sont des dictionnaires de tableaux, le pas d'entraînement une fonction pure, et l'aléatoire passe par des clés. Les images sont réduites à 12 × 16 pixels (la moyenne de chaque bloc de 4 × 4), 576 nombres par image.

<details>
<summary>Référence (2 vCPU)</summary>

```text
JAX 0.11.2 on cpu; features (1765, 576)
linear: without jit 6.61 ms per step; with jit: first call 132 ms (tracing + compilation), then 1.058 ms per step (6 times faster)
linear: loss 0.984 after 301 steps, val accuracy 0.474
same key, same numbers: True
mlp: loss 0.086 after 500 steps, val accuracy 0.550
per-example gradient norms: median 2.298, max 33.793
the 5 training images with the largest gradient:
  image  152: norm 33.79, label cardboard predicted plastic
  image  225: norm 31.13, label cardboard predicted plastic
  image  686: norm 28.00, label metal     predicted glass
  image 1651: norm 25.99, label plastic   predicted plastic
  image  881: norm 24.92, label metal     predicted metal
```

**jit** : 6 fois plus rapide. Le pas fait une grande multiplication (1 765 × 576 par 576 × 6) et quelques opérations : le calcul pèse plus que les allers et retours que `jit` supprime ; l'exemple de la fiche (§4), fait de 150 petites opérations, gagnait 30 fois. Le premier appel (132 ms) paie le traçage et la compilation.

**Le réseau** (le `mlp` de P13.8, 128 neurones cachés) apprend par cœur : loss d'entraînement 0,086, mais 0,55 sur la validation, moins bien que le CNN (0,70) qui voit les images entières et leur structure ; c'est un réseau sur des pixels réduits, sans régularisation. **Tes gradients par exemple** désignent les images d'entraînement que le modèle tient le plus mal : en tête, deux cartons pris pour du plastique et un métal pris pour du verre. L'image 1651, elle, est bien classée, mais avec peu de confiance : la probabilité de la bonne classe est loin de 1, donc le gradient reste grand. En pratique, c'est une façon de trouver des étiquettes douteuses ou des cas difficiles à revoir (P08 §4 : regarder les erreurs).

</details>

---

## Étape H · Nettoyage (5 min)

Aucun module suivant ne réutilise les résultats de ce lab : PJ3 repart du modèle PyTorch de PJ2. Libère la place :

```bash
rm -rf data runs export __pycache__
```

`rm -rf` supprime les dossiers et leur contenu, sans confirmation (`__pycache__` : les fichiers compilés que Python a écrits en important `trivision_data` et `trivision_keras`) : vérifie que tu es bien dans `mon_travail/P13_keras_tf_jax/lab` (`pwd`). Garde les paquets : ils font partie de l'environnement du workbook (`requirements.txt`). `~/.keras/keras.json` peut rester : il ne contient que le backend par défaut.
