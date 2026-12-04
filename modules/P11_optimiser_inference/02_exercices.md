# P11 · Optimiser l'inférence — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P11_optimiser_inference/06_mes_reponses.md` (créée par `python tools/start_module.py P11`, étape A du lab), et tes katas dans `mon_travail/P11_optimiser_inference/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`. Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**.
> **Ordre conseillé** : les questions P11.1 à P11.6 au fil de la lecture de la fiche ; les katas P11.7 à P11.12 ; puis le lab (ses scripts importent **tes** katas : `export.py` utilise P11.10, `bench_cpu.py` P11.8 et P11.10, `prune_teacher.py` P11.8, P11.10 et P11.11, `train_student.py` P11.9 ; réussis-les avant les étapes concernées) ; les entretiens (P11.16 à P11.18) à la fin.
> L'énoncé d'un kata donne le **contrat** ; la méthode est dans les indices (BIBLE §8). Lis d'abord la docstring du kata en entier. Les tests de P11.10 et P11.12 exportent de petits modèles en ONNX : quelques secondes chacun.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P11.1 | Lire un profil de latence | 🧠 | ★★ | 20 min |
| P11.2 | Ce que contient un fichier ONNX | 🧠 | ★ | 15 min |
| P11.3 | Échelle et point zéro, à la main | 🧠 | ★★ | 20 min |
| P11.4 | Quantifier, élaguer ou distiller ? | 🧠 | ★★ | 15 min |
| P11.5 | Le bon moteur pour la cible | 🧠 | ★★ | 15 min |
| P11.6 | Le budget de perte d'accuracy | 🧠 | ★★ | 20 min |
| P11.7 | Quantifier et déquantifier | 🔨 | ★★ | 50 min |
| P11.8 | Un banc de latence par taille de batch | 🔨 | ★★ | 35 min |
| P11.9 | La loss de distillation | 🔨 | ★★ | 30 min |
| P11.10 | La parité entre deux versions d'un modèle | 🔨 | ★★ | 35 min |
| P11.11 | L'élagage par magnitude | 🔨 | ★★ | 45 min |
| P11.12 | Un export que le serveur refuse | 🐛 | ★★ | 25 min |
| P11.13 | Le modèle TriVision sur ton Xeon | 🧪 🔮 | ★★ | 3 h 05 |
| P11.14 | TensorRT sur une T4 | 🧪 🔮 🚀 | ★★ | 1 h |
| P11.15 | Le tableau latence et accuracy | 📏 🔮 | ★★ | 30 min |
| P11.16 | « Notre modèle est trop lent en production : que faites-vous ? » | 💼 | ★★ | 5 min |
| P11.17 | « Expliquez-moi la quantification int8 » | 💼 | ★★ | 5 min |
| P11.18 | « ONNX, torch.export, TensorRT : quelle différence ? » | 💼 | ★★ | 5 min |

---

## 🧠 Compréhension

### P11.1 — Lire un profil de latence 🧠 ★★ ⏱️ 20 min
*P11 §1*

Un collègue a mesuré un modèle de détection de défauts sur le PC d'une autre ligne de production, avec `latency_profile` (100 appels mesurés par taille de batch) :

| batch | p50 (ms) | p95 (ms) | p99 (ms) | débit (images/s) |
|---|---|---|---|---|
| 1 | 4,0 | 4,6 | 9,8 | 240 |
| 4 | 9,5 | 10,2 | 11,0 | 410 |
| 16 | 31,0 | 33,5 | 35,0 | 510 |
| 64 | 118,0 | 125,0 | 140,0 | 540 |

a) Au batch de 1, la p99 vaut plus du double de la p50, ce qui n'arrive plus aux batches suivants. Propose deux explications, et ce que tu vérifierais.
b) La ligne doit répondre à chaque pièce en moins de 12 ms (p99). Quelle taille de batch choisirait `best_batch_size` ? Et avec un budget de 5 ms ?
c) Les pièces arrivent **une par une**, toutes les 20 ms. Le batch de 4 est-il vraiment utilisable ? Que coûte l'attente des 3 pièces suivantes ?
d) Pourquoi le débit ne gagne-t-il presque plus rien entre 16 et 64 images ?
e) Le collègue avait d'abord mesuré 20 appels par batch, et trouvé une p99 de 4,7 ms au batch de 1. Laquelle des deux mesures crois-tu, et pourquoi ?

### P11.2 — Ce que contient un fichier ONNX 🧠 ★ ⏱️ 15 min
*P11 §2*

Voici la description, par `export.py` (étape G du lab), du petit CNN de TriVision (220 254 paramètres) exporté :

```text
models/student_plain.onnx: 0.9 MB, 18 nodes
  images: UINT8 ['batch', 3, 96, 128]
  logits: FLOAT ['batch', 6]
  operators: Conv 4, Relu 4, MaxPool 3, Div 2, Cast 1, Sub 1, ReduceMean 1, Reshape 1, Gemm 1
```

a) Retrouve les 0,9 Mo par un calcul.
b) Le modèle PyTorch a 4 couches `BatchNorm2d`. Où sont-elles passées ?
c) À quoi servent `Cast`, `Div` et `Sub`, et pourquoi est-ce une bonne idée de les avoir dans le fichier ?
d) Que signifie `'batch'` dans la forme de l'entrée ? Qu'afficherait la même ligne si l'export avait oublié `dynamic_shapes` ? (`export.py` exporte avec un exemple de 2 images, fiche §2.)
e) Vrai ou faux, en une phrase chacune : (1) ce fichier peut être servi sur une machine où PyTorch n'est pas installé ; (2) ONNX Runtime rendra exactement, au bit près, les logits de PyTorch ; (3) si `forward` contenait `if x.mean() > 0.5: …`, le fichier garderait les deux branches.

### P11.3 — Échelle et point zéro, à la main 🧠 ★★ ⏱️ 20 min
*P11 §3*

a) Les sorties d'une couche ReLU6 sont entre 0 et 6,2 (calibration). Calcule l'échelle et le point zéro en **uint8 asymétrique** (de 0 à 255). Quantifie puis déquantifie 2,0 ; 6,2 ; 7,0 ; −0,5.
b) Les poids d'une couche sont entre −0,4 et 0,25. Calcule l'échelle en **int8 symétrique** (point zéro 0, $s = \max |x| / 127$). Quantifie 0,25 ; −0,4 ; 0,001. Combien de valeurs entières différentes la plage $[-0{,}4 ; 0{,}25]$ utilise-t-elle ?
c) Un poids de convolution a deux canaux de sortie : l'un entre −0,02 et 0,02, l'autre entre −2,0 et 2,0. Avec une seule échelle symétrique pour le tenseur, combien d'entiers différents le premier canal peut-il prendre ? Et par canal ? Conclus.
d) Le ResNet-18 de PJ2 a 11 179 590 paramètres. Estime la taille du modèle en int8, et compare aux 11,4 Mo du fichier quantifié : que contient le reste ?
e) Pourquoi élargit-on toujours la plage pour qu'elle contienne 0 ?

### P11.4 — Quantifier, élaguer ou distiller ? 🧠 ★★ ⏱️ 15 min
*P11 §3 et §4*

Pour chaque situation, dis quelle technique tu essaierais **d'abord**, et ce que tu en attends (vitesse, taille, mémoire, accuracy).

a) Le modèle de 45 Mo doit tenir dans les 16 Mo de mémoire flash d'une caméra intelligente, qui calcule en int8.
b) Sur le Xeon du homelab, il faut diviser la latence par 2, sans perdre plus d'un point d'accuracy.
c) Un collègue a élagué 80 % des poids (non structuré) et annonce une inférence 5 fois plus rapide sur CPU, sans l'avoir mesurée. Que lui réponds-tu ?
d) Tu disposes d'un très bon modèle de 300 millions de paramètres, de 10 000 images étiquetées et d'un million d'images sans étiquette ; il faut un modèle 20 fois plus petit.
e) Ton entreprise sert sur des GPU A100 (architecture Ampere). Quelle forme d'élagage peut, là, accélérer le calcul ?

### P11.5 — Le bon moteur pour la cible 🧠 ★★ ⏱️ 15 min
*P11 §5*

a) Sur la VM `dev`, `lscpu | grep -o -w -E "avx512_vnni|amx_int8|avx512_bf16" | sort -u` n'affiche que `avx512_vnni`. Quel format int8 choisis-tu (S8S8 ou U8S8), et pourquoi ? Les gains int8 de ta VM seront-ils plus grands ou plus petits que ceux de la machine de génération ?
b) Un collègue mesure OpenVINO à 1,3 ms par image sur un Xeon récent, contre 3,7 ms pour ONNX Runtime en float32, et conclut qu'OpenVINO est presque 3 fois plus rapide. Quelle question lui poses-tu ?
c) La construction d'un moteur TensorRT s'arrête sur `TRT only supports symmetric quantization - zeroPt must be all zeros`. Que s'est-il passé, et que changes-tu dans `quantize_onnx.py` ?
d) Tu copies le moteur TensorRT construit sur la T4 de Kaggle vers un serveur équipé d'une autre carte NVIDIA. Que se passe-t-il ?
e) Un tutoriel de 2024 écrit `config.set_flag(trt.BuilderFlag.FP16)`. Avec TensorRT 11, que se passe-t-il, et comment obtient-on un moteur en float16 ?

### P11.6 — Le budget de perte d'accuracy 🧠 ★★ ⏱️ 20 min
*P11 §6*

Sur les 378 images de validation, le modèle float32 de PJ2 en classe correctement 337. Deux versions int8 se comparent à lui (mesures de génération) :
- par canal (U8S8) : 3 bascules, dont 2 corrigent une erreur et 1 en crée une ;
- par tenseur (S8S8) : 16 bascules, dont 2 corrigent une erreur, 11 en créent une, et 3 changent une erreur en une autre ; 6 des 16 sont des objets en métal (61 images de métal en validation).

a) Calcule l'accuracy et l'accord de chaque version.
b) Les intervalles de Wilson à 95 % (PJ2) de 0,892 et de 0,868, sur 378 images, sont environ [0,856 ; 0,919] et [0,830 ; 0,898]. Peut-on conclure, avec eux seuls, que la version par tenseur est moins bonne ? Pourquoi l'analyse des bascules en dit-elle plus ?
c) Quel est l'accord de la version par tenseur sur les seules images de métal ? Qu'en conclus-tu pour la surveillance d'un modèle optimisé, classe par classe, et en particulier pour la classe la plus rare de TriVision (`trash`, 21 images en validation) ?
d) Propose, pour TriVision, un budget écrit **avant** les mesures (trois critères chiffrés), et dis quelle version int8 il retient.

---

## 🔨 Katas

### P11.7 — Quantifier et déquantifier 🔨 ★★ ⏱️ 50 min
*P11 §3 · `katas/quantize.py` · tests : `test_quantize.py`*

Écris `affine_params` (l'échelle et le point zéro d'une plage, symétriques ou non), `quantize` et `dequantize` (par tenseur, ou par canal le long d'un axe), `per_channel_params` et `round_trip_error`. Les tests comparent tes entiers à ceux de `torch.quantize_per_tensor` et `torch.quantize_per_channel`, et ton aller-retour à `torch.fake_quantize_per_tensor_affine`. Puis, dans ta feuille, calcule avec ton kata l'erreur d'aller-retour par tenseur et par canal sur un poids de **ton** modèle de PJ2 (le snippet est dans l'étape D du lab).

### P11.8 — Un banc de latence par taille de batch 🔨 ★★ ⏱️ 35 min
*P11 §1 · `katas/bench.py` · tests : `test_bench.py`*

Écris `latency_profile` (échauffement, appels chronométrés, percentiles et débit, pour chaque taille de batch), `best_batch_size` (le meilleur débit sous un budget de p99) et `budget_report` (une ligne par taille). Les tests utilisent une horloge factice, qui n'avance que pendant les appels, et `np.percentile` comme référence. `bench_cpu.py` et `prune_teacher.py` mesurent avec ta fonction.

### P11.9 — La loss de distillation 🔨 ★★ ⏱️ 30 min
*P11 §4 · `katas/distill.py` · tests : `test_distill.py`*

Écris `soft_targets` et `distillation_loss` ($\alpha\,T^2\,\mathrm{KL} + (1 - \alpha)\,\mathrm{CE}$). Les tests comparent ta loss à un calcul terme à terme en NumPy, vérifient qu'aucun gradient ne remonte vers le professeur, que la loss reste finie avec des logits de ±1 000, et que le facteur $T^2$ garde la même échelle de gradient à $T = 10$ et $T = 40$. `train_student.py` entraîne l'élève avec ta loss.

### P11.10 — La parité entre deux versions d'un modèle 🔨 ★★ ⏱️ 35 min
*P11 §2 et §6 · `katas/parity.py` · tests : `test_parity.py`*

Écris `compare_outputs` (écart maximal absolu et relatif, `allclose`, accord, bascules), `ort_run` (exécuter un fichier ONNX avec ONNX Runtime, quel que soit le nom de son entrée) et `check_export` (comparer un modèle PyTorch et son export). Un test construit un fichier ONNX à la main (une multiplication de matrices et une addition), un autre exporte un petit CNN puis te le donne laissé en mode entraînement. `export.py` et `bench_cpu.py` vérifient chaque variante avec tes fonctions.

### P11.11 — L'élagage par magnitude 🔨 ★★ ⏱️ 45 min
*P11 §4 · `katas/prune.py` · tests : `test_prune.py`*

Écris `prunable_weights`, `magnitude_masks` (global ou par couche), `apply_masks` et `sparsity_report`. Les tests comparent tes masques à ceux de `torch.nn.utils.prune` (`global_unstructured` et `l1_unstructured`), pour quatre parcimonies et deux portées, et vérifient qu'une couche aux poids cent fois plus petits est vidée la première par l'élagage global. `prune_teacher.py` élague le modèle de PJ2 avec tes fonctions.

---

## 🐛 Débogage

### P11.12 — Un export que le serveur refuse 🐛 ★★ ⏱️ 25 min
*P11 §2 · `katas/export_bug.py` · tests : `test_export_bug.py`*

La docstring du module rapporte deux erreurs d'ONNX Runtime. **Avant de corriger**, reproduis-les depuis `mon_travail/P11_optimiser_inference/katas` :

```python
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from export_bug import export_for_serving
from torch import nn


class Deployable(nn.Module):  # uint8 images -> logits
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 4, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 6)
        )

    def forward(self, images):
        return self.net(images.float() / 255)


folder = Path(tempfile.mkdtemp())  # a temporary folder: nothing is written in katas/
path = export_for_serving(Deployable(), folder / "bug.onnx")
session = ort.InferenceSession(str(path))
print([(i.name, i.shape, i.type) for i in session.get_inputs()])
for x in (np.zeros((1, 3, 96, 128), np.uint8), np.zeros((8, 3, 96, 128), np.float32)):
    try:
        session.run(None, {"images": x})
    except Exception as error:  # the first two lines of the message of ONNX Runtime
        print(x.dtype, x.shape, "->", " ".join(s.strip() for s in str(error).splitlines()[:2]))
```

Note dans ta feuille ce qu'affiche la première ligne (le type et la forme de l'entrée), puis, pour chaque erreur, la ligne de `export_for_serving` qui la cause. Corrige ta copie sans changer la signature ; les tests exportent un petit modèle et l'interrogent avec des batches uint8 de 1, 8 et 3 images.

---

## 🧪 Labs

### P11.13 — Le modèle TriVision sur ton Xeon 🧪 🔮 ★★ ⏱️ 3 h 05
*P11 §1 à §5 · `03_lab.md`, étapes A à G*

Suis le lab. Ce qui est évalué (dans ta feuille de réponses) :

1. **Étapes A et B** : la vérification de ton modèle de PJ2 sur la validation, puis la sortie d'`export.py` ; ton explication de chaque ligne de la description du graphe.
2. **Étape C** : ta prédiction **écrite avant** la mesure, puis les trois lignes PyTorch, ONNX Runtime sans optimisations et ONNX Runtime ; l'accélération due au moteur, et celle due aux seules optimisations de graphe.
3. **Étape D** : tes prédictions, puis les quatre lignes int8 ; laquelle tu retiens et pourquoi ; l'effet du nombre d'images de calibration (50 contre 200) ; l'erreur d'aller-retour sur un poids de ton modèle, avec ton kata P11.7.
4. **Étape E** : tes prédictions, puis les deux lignes OpenVINO ; ce que tu en conclus sur le matériel de ta VM.
5. **Étape F** : la sortie de `prune_teacher.py` (le balayage, puis 70 % réentraîné) ; tes réponses aux trois questions de l'étape.
6. **Étape G** : les dernières lignes des deux entraînements de l'élève et la comparaison avec le professeur.

### P11.14 — TensorRT sur une T4 🧪 🔮 🚀 ★★ ⏱️ 1 h
*P11 §5 · `03_lab.md`, étape H · Kaggle, « GPU T4 x2 », environ 30 min de quota*

1. **H1** : la liste des fichiers que tu as téléversés ; puis (H3) la version de TensorRT installée et la ligne `CUDA Version` de `nvidia-smi`.
2. **H2** : tes prédictions, **écrites avant** d'ouvrir le notebook.
3. **H3** : le tableau de `trt_bench.py` (PyTorch en float32 et en float16, TensorRT en float32, float16 et int8) ; la durée de construction de chaque moteur.
4. **H4** : tes réponses aux trois questions de l'étape (la meilleure précision pour la T4, la comparaison avec ton Xeon, ce qu'apporte TensorRT par rapport à PyTorch en float16).

---

## 📏 Mesures

### P11.15 — Le tableau latence et accuracy 📏 🔮 ★★ ⏱️ 30 min
*P11 §1 et §6 · `03_lab.md`, étape I*

**Avant** de lire ton tableau complet (étapes C à G), écris dans ta feuille : (a) le budget de TriVision, trois critères chiffrés (p99 au batch de 1, accuracy minimale, accord minimal) ; (b) ta prédiction de la variante qui gagnera. Puis remplis le tableau avec **tes** mesures de la VM `dev`, élimine les variantes hors budget, choisis la version à servir en PJ3, et justifie ton choix en cinq lignes (marge de latence, mémoire, taille, simplicité du service, risque). Compare enfin ton tableau à celui de la machine de génération : quelles lignes changent le plus d'une machine à l'autre, et pourquoi ?

---

## 💼 Entretiens

> Réponds **à voix haute**, en une minute, sans notes ; enregistre-toi si tu peux. Puis compare avec la réponse modèle de `05_solutions.md`.

### P11.16 — « Notre modèle est trop lent en production : que faites-vous ? » 💼 ★★ ⏱️ 5 min
*P11 §1 à §6*

L'interlocuteur décrit un classifieur d'images servi par PyTorch sur des serveurs sans GPU, dont la p99 dépasse l'objectif. Relances probables : « Par quoi commencez-vous ? » ; « Et si la quantification fait perdre 3 points ? » ; « Comment savez-vous que la version optimisée ne casse rien ? »

### P11.17 — « Expliquez-moi la quantification int8 » 💼 ★★ ⏱️ 5 min
*P11 §3*

Relances probables : « Dynamique ou statique ? » ; « Pourquoi par canal pour les poids ? » ; « Qu'est-ce que la QAT, et quand l'utilisez-vous ? »

### P11.18 — « ONNX, torch.export, TensorRT : quelle différence ? » 💼 ★★ ⏱️ 5 min
*P11 §2 et §5*

Relances probables : « Pourquoi ne pas servir directement le modèle PyTorch ? » ; « Que peut-on perdre à l'export ? » ; « Un moteur TensorRT se déploie-t-il partout ? »
