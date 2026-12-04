# P11 · Lab — Le modèle TriVision en production : ONNX, int8, OpenVINO, élagage, distillation, TensorRT (exercices P11.13 à P11.15)

| | |
|---|---|
| **Machines** | 🖥️ la VM `dev` pour les étapes A à G, I et J ; 🚀 un notebook Kaggle « GPU T4 x2 » pour H |
| **Durée** | 4 h 40 environ, en trois séances possibles : A à E (2 h), F et G (1 h 05), H et I (1 h 30) ; J : 5 min |
| **Ce qui change** | quatre paquets Python dans l'environnement du dépôt (`onnx`, `onnxscript`, `onnxruntime`, `openvino`, par `requirements.txt`) ; le dossier `mon_travail/P11_optimiser_inference/` (environ 800 Mo au plus fort dans `lab/`, avant le nettoyage de l'étape J : modèles, résultats, élèves, archive pour Kaggle ; ignorés par git) ; sur Kaggle, un jeu de données privé (environ 140 Mo) et une session temporaire |
| **Prérequis** | la fiche (§1 et §2 pour B et C, §3 pour D, §5 pour E et H, §4 pour F et G, §6 pour I) ; les katas P11.8 et P11.10 **réussis** avant l'étape B, P11.11 avant F, P11.9 avant G (les scripts importent tes fonctions) ; ton modèle final de PJ2 (`best.pt`) ; le cache `/data/trivision/cache_128x96.pt` du lab de P09 ; un compte Kaggle vérifié par téléphone (`00_setup/README.md`) pour H |
| **Snapshot conseillé** | aucun : rien n'est installé dans le système, seulement dans l'environnement Python du dépôt |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération du module : **2 vCPU** d'un Xeon de génération Sapphire Rapids, qui a VNNI, mais aussi **AMX** et **bfloat16**, que le Xeon E-2378G de ton homelab n'a pas ; Python 3.13, PyTorch 2.11.0, ONNX Runtime 1.32.0, OpenVINO 2026.5.0. Ta VM `dev` a 12 vCPU sans AMX : tes **durées** seront différentes, et c'est voulu, les 🔮 portent sur ces différences. Le modèle de référence est celui de la solution de PJ2 (accuracy de validation 0,892) ; si tu utilises le tien, tes accuracies seront les tiennes, mais les **écarts** entre variantes (accord, bascules) doivent ressembler à ceux de la référence.

> ⚠️ **Une mesure à la fois** — Pendant une mesure, ne lance rien d'autre sur le serveur : ni un entraînement sur une autre VM, ni JupyterLab qui calcule. Les VM partagent les mêmes cœurs physiques.

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille de réponses (`06_mes_reponses.md`) **avant** de lancer la commande. Les résultats de référence sont repliés : ouvre-les **après** ta mesure. Une prédiction fausse n'est pas une faute : c'est elle qui fixe ce que tu as appris.

---

## Étape A · Préparer (15 min)

**A1. Les paquets.** Dans la VM `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
uv pip install -r requirements.txt
python -c "import onnx, onnxscript, onnxruntime, openvino; print(onnx.__version__, onnxscript.__version__, onnxruntime.__version__, openvino.__version__)"
```

`uv pip install -r requirements.txt` installe ce qui manque à l'environnement du dépôt (P02 §2) : ici les quatre paquets du module. **Résultat attendu** : `1.23.2 0.7.2 1.32.0 2026.5.0-23836-f36b4c17f38-releases/2026/5` (OpenVINO ajoute à sa version le numéro de sa construction ; seul le début, `2026.5.0`, compte). Pour revenir en arrière : `uv pip uninstall onnx onnxscript onnxruntime openvino`.

**A2. Démarrer le module.**

```bash
python tools/start_module.py P11
cd mon_travail/P11_optimiser_inference/lab
```

**Résultat attendu** (extrait) : une ligne `✅ créé` par fichier copié dans `mon_travail/P11_optimiser_inference/` : six katas, ta feuille de réponses, et les neuf fichiers du kit dans `lab/` (`data.py`, `models.py`, `export.py`, `quantize_onnx.py`, `bench_cpu.py`, `prune_teacher.py`, `train_student.py`, `trt_bench.py`, `trivision_split.csv`).

**A3. Ton modèle.** Copie le `best.pt` du run final de PJ2 dans le dossier du lab, puis vérifie-le sur la validation :

```bash
cp ~/trivision-train/runs/<ton run final>/best.pt best.pt
python models.py --weights best.pt
```

`models.py` reconstruit ResNet-18 avec la tête de 6 classes de PJ2, charge tes poids (`weights_only=True` : aucun code ne peut s'exécuter depuis le fichier, P06 §2) et l'enveloppe dans `Deployable`, qui reçoit des images `uint8` et fait lui-même la normalisation d'ImageNet. **Résultat attendu** (référence) :

```text
teacher: ResNet-18, 11,179,590 parameters, 12 threads
validation: 337/378 = 0.892 in 1.6 s
```

Ton accuracy doit être celle de ton run de PJ2 (son `summary.json`). Si tu n'as pas fait PJ2, entraîne le modèle de référence avec la solution du dépôt (environ 2 min sur 12 vCPU, plus le téléchargement des poids d'ImageNet, 46,8 Mo) :

```bash
cd ~/WorkbookProdIA/projets/PJ2_trivision/solution
uv sync --locked
uv run python -m trivision.train data.root=/data/trivision model.freeze_epochs=0 run.name=r18p-128-nofreeze
cp runs/r18p-128-nofreeze/best.pt ~/WorkbookProdIA/mon_travail/P11_optimiser_inference/lab/best.pt
cd ~/WorkbookProdIA/mon_travail/P11_optimiser_inference/lab
```

Si le cache 128 × 96 manque : `python data.py cache --dest /data/trivision --size 128x96` (et `python data.py download --dest /data/trivision` d'abord si les images manquent aussi).

**A4. Ton processeur.**

```bash
lscpu | grep -o -w -E "avx512_vnni|avx_vnni|amx_int8|avx512_bf16" | sort -u
```

`grep -o -w -E` n'affiche que les mots cherchés ; `sort -u` les trie sans doublons. **Résultat attendu** sur la VM `dev` (type de CPU `host`, P01) : `avx512_vnni` seul (à vérifier : la référence n'a pas pu tourner sur le homelab). La machine de génération affichait les quatre. Note la tienne dans ta feuille : les étapes D et E en dépendent.

**A5. Tes katas.** Les scripts importent tes fonctions depuis `../katas` :

```bash
cd ~/WorkbookProdIA
python -m pytest modules/P11_optimiser_inference/tests/test_bench.py modules/P11_optimiser_inference/tests/test_parity.py -q
cd mon_travail/P11_optimiser_inference/lab
```

**Résultat attendu** : `… passed`, aucun `failed`. Sinon, termine ces deux katas avant l'étape B.

---

## Étape B · Exporter en ONNX (15 min, P11.13)

**B1. L'export.**

```bash
python export.py --weights best.pt
```

`export.py` exporte `Deployable` avec `torch.onnx.export(..., dynamo=True)` et une dimension de batch libre (fiche §2), décrit le graphe, puis compare PyTorch et ONNX Runtime sur 64 images de validation avec **ton** `check_export` (P11.10), et essaie des batches de 1 et 7 images. **Résultat attendu** (référence) :

```text
exported in 2.2 s (torch 2.11.0+cpu, dynamo exporter)
models/teacher.onnx: 44.8 MB, 53 nodes
  images: UINT8 ['batch', 3, 96, 128]
  logits: FLOAT ['batch', 6]
  operators: Conv 20, Relu 17, Add 8, Div 2, Cast 1, Sub 1, MaxPool 1, ReduceMean 1, Reshape 1, Gemm 1
parity on 64 validation images: max_abs 3.55e-06, max_rel 7.76e-07, allclose True, agreement 1.000
batch of 1: logits (1, 6), float32, finite True
batch of 7: logits (7, 6), float32, finite True
```

Des avertissements de l'exportateur peuvent précéder ces lignes (`FutureWarning`, lignes `[torch.onnx]`) : ils ne concernent pas ton modèle. Dans ta feuille, explique chaque ligne : la taille, le type et la forme de l'entrée, ce que sont les 20 `Conv`, où sont passées les 20 BatchNorm de ResNet-18, à quoi servent `Cast`, `Div` et `Sub`, et pourquoi `max_abs` n'est pas exactement 0.

**B2. (Facultatif) Voir le graphe.** Copie le fichier sur ton ordinateur (`scp dev:WorkbookProdIA/mon_travail/P11_optimiser_inference/lab/models/teacher.onnx .`, depuis ton ordinateur) et ouvre-le dans [Netron](https://netron.app) : chaque nœud montre ses entrées, ses poids et ses attributs.

---

## Étape C · 🔮 PyTorch contre ONNX Runtime (30 min, P11.13)

`bench_cpu.py` mesure chaque **variante** dans un processus à part (fiche §1) : latence p50 et p99 aux batches de 1, 8 et 32 (ton `latency_profile`, 5 appels d'échauffement puis 100 mesurés), débit au batch de 32, accuracy de validation, accord et écart maximal avec la **référence** (PyTorch en float32, toujours mesuré en premier, avec ton `compare_outputs`), taille du fichier, temps de chargement (import compris) et mémoire de pointe. `python bench_cpu.py --list` affiche les variantes ; le tableau est aussi écrit dans `results/bench.md` et `results/bench.csv`. **Chaque lancement réécrit ces deux fichiers** : recopie le tableau dans ta feuille avant de lancer la mesure suivante. Une variante dont le fichier manque (par exemple, les int8 avant l'étape D) est sautée, avec une ligne `skipped` qui le dit.

**C1. 🔮 Prédis** pour ta VM (12 threads) : (a) le rapport des latences au batch de 1, PyTorch / ONNX Runtime, plus grand ou plus petit que les 2,4 de la machine de génération (2 threads) ? (b) Avec 6 fois plus de threads que la machine de génération, ta latence au batch de 1 sera-t-elle 6 fois plus petite ? Et ton débit au batch de 32 ?

**C2. Mesure.**

```bash
python bench_cpu.py --weights best.pt --only torch-fp32,ort-fp32-noopt,ort-fp32
```

Les colonnes : `b=1 p50 ms` et `b=1 p99 ms` (latence au batch de 1), `b=32 img/s` (débit au batch de 32), `accuracy`, `agreement` (part des 378 images dont la classe prédite est celle de la référence), `max abs` (plus grand écart des logits avec la référence), `MB` (fichier du modèle), `load s` (import de la bibliothèque et chargement), `peak RSS MB` (mémoire de pointe du processus).

<details>
<summary>Référence (machine de génération, 2 threads ; à ouvrir après ta mesure)</summary>

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement | max abs | MB | load s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| torch-fp32 | 9.16 | 12.28 | 230 | 0.892 | 1.000 | 0 | 44.8 | 1.54 | 482 |
| ort-fp32-noopt | 6.23 | 8.18 | 180 | 0.892 | 1.000 | 7e-06 | 44.8 | 1.67 | 240 |
| ort-fp32 | 3.74 | 4.66 | 291 | 0.892 | 1.000 | 8.1e-06 | 44.8 | 0.12 | 282 |

Le moteur seul (mêmes poids) divise la latence au batch de 1 par 2,4 (9,16 → 3,74 ms, 5,42 ms de gagnées) ; les optimisations de graphe en font à peu près la moitié (6,23 → 3,74 ms, 2,49 ms). Au batch de 32, le gain tombe à 1,3 : le coût fixe de chaque appel (Python, lancement de chaque opération) pèse moins quand chaque appel calcule 32 images. La mémoire de pointe passe de 482 à 282 Mo (PyTorch n'est plus chargé). Les temps de chargement varient beaucoup d'une exécution à l'autre (cache du disque) : ne conclus rien d'un écart de moins d'une seconde.

</details>

**C3. 🔮 Les threads.** Prédis la latence au batch de 1 et le débit au batch de 32 d'ONNX Runtime avec **un seul** thread, puis avec 6, et mesure les deux :

```bash
python bench_cpu.py --reference ort-fp32 --only ort-fp32 --threads 1 --results results_t1
python bench_cpu.py --reference ort-fp32 --only ort-fp32 --threads 6 --results results_t6
```

`--reference ort-fp32` évite de remesurer PyTorch ; `--results results_t1` garde ce tableau à part. Compare avec la ligne `ort-fp32` de C2 (12 threads).

<details>
<summary>Référence (à ouvrir après ta mesure)</summary>

Machine de génération : 1 thread, 7,51 ms et 149 images/s ; 2 threads, 3,74 ms et 291 images/s : le double, presque exactement. Sur ta VM, entre 1, 6 et 12 threads : un seul appel de batch 1 a peu de travail à partager, et chaque thread de plus rapporte moins ; le débit d'un gros batch suit mieux. C'est pourquoi un service qui reçoit beaucoup de requêtes lance souvent plusieurs **processus** de quelques threads (P06 §5) plutôt qu'un seul de 12.

</details>

---

## Étape D · 🔮 Quantifier en int8 (40 min, P11.13)

**D1. 🔮 Prédis**, avant de lire la suite : (a) des quatre variantes int8 de D3, laquelle sera la plus rapide au batch de 1, et l'une d'elles sera-t-elle **plus lente** que float32 ? (b) Combien d'images (sur 378) la version par tenseur fera-t-elle changer de classe ? Et la version par canal ? (c) Sur ta VM (VNNI sans AMX), l'accélération de l'int8 sera-t-elle plus grande ou plus petite que sur la machine de génération ?

**D2. Quantifier.**

```bash
python quantize_onnx.py models/teacher.onnx
```

Le script prépare le graphe (`quant_pre_process`), puis écrit une version **dynamique** et trois **statiques**, calibrées sur 200 images d'entraînement (fiche §3) : `teacher_s8_tensor` (par tenseur, activations int8), `teacher_s8_channel` (par canal, activations int8), `teacher_u8_channel` (par canal, activations uint8). **Résultat attendu** (référence ; tes durées seront plus courtes) :

```text
teacher_pre.onnx: 44.8 MB in 0.6 s; Conv 20, Relu 17, Add 8, Div 2, Cast 1, Sub 1
teacher_dyn.onnx: 11.3 MB in 0.2 s; Mul 42, Add 29, Cast 22, Reshape 21, ConvInteger 20, DynamicQuantizeLinear 18
calibration: 200 training images, method minmax
teacher_s8_tensor.onnx: 11.3 MB in 2.4 s; DequantizeLinear 74, QuantizeLinear 32, Conv 20, Add 8, Div 2, Cast 1
teacher_s8_channel.onnx: 11.4 MB in 2.6 s; DequantizeLinear 74, QuantizeLinear 32, Conv 20, Add 8, Div 2, Cast 1
teacher_u8_channel.onnx: 11.4 MB in 2.7 s; DequantizeLinear 74, QuantizeLinear 32, Conv 20, Add 8, Div 2, Cast 1
```

Si ONNX Runtime affiche des lignes `WARNING` pendant la quantification, elles n'arrêtent rien ; seule une erreur (`Traceback`) doit t'arrêter.

**D3. Mesurer.**

```bash
python bench_cpu.py --weights best.pt --only ort-fp32,ort-int8-dyn,ort-int8-tensor,ort-int8-channel,ort-int8-u8
```

<details>
<summary>Référence (machine de génération, avec AMX ; à ouvrir après ta mesure)</summary>

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement | max abs | MB | load s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| ort-fp32 | 3.74 | 4.66 | 291 | 0.892 | 1.000 | 8.1e-06 | 44.8 | 0.12 | 282 |
| ort-int8-dyn | 27.80 | 35.87 | 46 | 0.870 | 0.963 | 1.1 | 11.3 | 0.34 | 194 |
| ort-int8-tensor | 7.01 | 8.95 | 264 | 0.868 | 0.958 | 1.2 | 11.3 | 0.54 | 220 |
| ort-int8-channel | 6.33 | 12.04 | 254 | 0.889 | 0.992 | 0.71 | 11.4 | 0.86 | 220 |
| ort-int8-u8 | 1.76 | 3.31 | 836 | 0.894 | 0.992 | 0.71 | 11.4 | 0.41 | 129 |

(La ligne `torch-fp32`, mesurée en premier comme référence, est celle de l'étape C.) La dynamique est la plus lente de toutes (une première exécution avait donné 18,6 ms, celle-ci 27,8 : le bruit de la VM) ; par tenseur, 16 images changent de classe ; par canal, 3. Seule la version U8S8 est plus rapide que float32 : 2,1 fois en latence, 2,9 fois en débit, et 2,2 fois moins de mémoire. Sur ta VM, sans AMX, l'U8S8 devrait rester la plus rapide (VNNI multiplie justement des octets non signés par des octets signés), avec un gain sans doute plus petit : c'est ta mesure qui le dit.

</details>

**D4. 🔮 La calibration.** Prédis l'effet d'une calibration sur 50 images au lieu de 200, puis mesure, dans un dossier à part pour ne pas écraser les modèles de D2 :

```bash
mkdir -p models_c50 && cp models/teacher.onnx models_c50/
python quantize_onnx.py models_c50/teacher.onnx --calib 50
python bench_cpu.py --weights best.pt --models models_c50 --results results_c50 --only ort-int8-u8
```

<details>
<summary>Référence (à ouvrir après ta mesure)</summary>

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement | max abs | MB | load s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| torch-fp32 | 9.99 | 10.87 | 205 | 0.892 | 1.000 | 0 | 44.8 | 1.66 | 469 |
| ort-int8-u8 | 1.76 | 3.89 | 950 | 0.884 | 0.987 | 1.1 | 11.4 | 0.06 | 129 |

Avec 50 images : 5 bascules au lieu de 3, une accuracy de 0,884 au lieu de 0,894. La vitesse ne change pas (la calibration ne fixe que des échelles). Avec si peu d'images, certaines activations n'ont pas vu leurs valeurs extrêmes : leurs plages sont trop étroites, et ces valeurs saturent. Tu peux aussi essayer `--method percentile` (il ignore les valeurs extrêmes).

</details>

**D5. Ton kata sur tes poids.** Mesure, avec ton kata P11.7, l'erreur moyenne d'aller-retour d'un poids de ton modèle :

```bash
python -c "
import sys; sys.path.insert(0, '../katas')
import models
from quantize import round_trip_error
w = dict(models.teacher('best.pt').net.named_parameters())['layer4.1.conv2.weight'].detach()
print(f'per tensor {round_trip_error(w, per_channel=False):.3e}, per channel {round_trip_error(w, per_channel=True):.3e}')
"
```

**Résultat attendu** (référence) : `per tensor 5.325e-04, per channel 1.538e-04` : par canal, chaque poids est en moyenne 3,5 fois mieux représenté.

---

## Étape E · 🔮 OpenVINO (20 min, P11.13)

**E1. 🔮 Prédis** pour ta VM : OpenVINO en float32 sera-t-il plus rapide ou plus lent qu'ONNX Runtime en float32 ? Et en int8 (le même fichier U8S8) ?

**E2. Mesure.** `bench_cpu.py` compile le modèle pour chaque taille de batch (une forme fixe par compilation), avec 12 threads et la précision forcée à float32 (`INFERENCE_PRECISION_HINT`, fiche §5) :

```bash
python bench_cpu.py --weights best.pt --only ort-fp32,ort-int8-u8,ov-fp32,ov-int8
```

<details>
<summary>Référence (machine de génération ; à ouvrir après ta mesure)</summary>

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement | max abs | MB | load s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| ov-fp32 | 5.52 | 8.03 | 232 | 0.892 | 1.000 | 1.1e-05 | 44.8 | 4.55 | 462 |
| ov-int8 | 1.12 | 2.14 | 1752 | 0.892 | 0.989 | 0.71 | 11.4 | 0.41 | 233 |

Et la **simulation du homelab** (la même machine, oneDNN limité à AVX-512 et VNNI : `ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI python bench_cpu.py …`) :

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement |
|---|---|---|---|---|---|
| ov-fp32 | 5.45 | 6.58 | 247 | 0.892 | 1.000 |
| ov-int8 | 1.72 | 2.12 | 1126 | 0.892 | 0.989 |

En float32, OpenVINO n'a pas battu ONNX Runtime sur cette machine ; en int8, il est le plus rapide ; sans AMX, son débit au batch de 32 baisse d'un tiers (1 126 images/s au lieu de 1 752 : AMX lui faisait gagner 56 %). Sur ta VM, la ligne simulée est la meilleure prévision. Le chargement d'OpenVINO compile le modèle pour chaque forme : plusieurs secondes au premier lancement (4,55 s ici), moins ensuite.

</details>

**E3. (Facultatif) Le type réel de chaque couche.** Retire l'indication de précision et regarde ce que fait OpenVINO de ton processeur :

```bash
python -c "
import collections, openvino as ov
core = ov.Core()
print(core.get_property('CPU', 'OPTIMIZATION_CAPABILITIES'))
compiled = core.compile_model(core.read_model('models/teacher.onnx'), 'CPU')
kinds = collections.Counter(op.get_rt_info()['runtimePrecision'].astype(str) for op in compiled.get_runtime_model().get_ordered_ops())
print(kinds)
"
```

Si la liste des capacités contient `BF16`, une partie des couches calcule en `bf16` par défaut ; la machine de génération affichait `Counter({'f32': 86, 'bf16': 26, 'i32': 22, 'u8': 2})`. Sur ta VM, attends-toi à `f32` partout, sauf les entrées (`u8`, les pixels) et les petits calculs sur les formes des tenseurs, en entiers (`i32`).

---

## Étape F · 🔮 Élaguer (30 min, P11.13)

**F1. 🔮 Prédis** : (a) l'accuracy du modèle élagué globalement à 50 % puis à 70 %, sans réentraînement ; (b) sa latence au batch de 1 en PyTorch ; (c) la taille de ses poids une fois compressés par gzip.

**F2. Le balayage.** Pour chaque parcimonie, globale puis par couche, **tes** fonctions P11.11 mettent à zéro les plus petits poids ; le script mesure l'accuracy, l'accord avec le modèle non élagué, la taille compressée et la latence (ton `latency_profile`, PyTorch, batch de 1) :

```bash
python prune_teacher.py --weights best.pt
```

<details>
<summary>Référence (machine de génération ; à ouvrir après ta mesure)</summary>

```text
unpruned: accuracy 0.892, weights 41.5 MB gzipped, latency 8.02 ms (PyTorch, batch 1)
global 30%             zeros 0.300 | accuracy 0.878 | agreement 0.984 | 32.1 MB gzipped | 8.06 ms
global 50%             zeros 0.500 | accuracy 0.876 | agreement 0.947 | 24.6 MB gzipped | 8.14 ms
global 70%             zeros 0.700 | accuracy 0.733 | agreement 0.765 | 16.6 MB gzipped | 7.19 ms
global 80%             zeros 0.800 | accuracy 0.331 | agreement 0.341 | 12.3 MB gzipped | 7.31 ms
global 90%             zeros 0.900 | accuracy 0.246 | agreement 0.249 | 7.7 MB gzipped | 8.07 ms
  global 90%, emptiest layers: layer4.1.conv2.weight 0.98, layer4.0.conv2.weight 0.93, layer4.1.conv1.weight 0.92
layer 30%              zeros 0.300 | accuracy 0.889 | agreement 0.974 | 32.2 MB gzipped | 7.99 ms
layer 50%              zeros 0.500 | accuracy 0.847 | agreement 0.878 | 24.7 MB gzipped | 7.99 ms
layer 70%              zeros 0.700 | accuracy 0.384 | agreement 0.399 | 16.7 MB gzipped | 8.08 ms
layer 80%              zeros 0.800 | accuracy 0.228 | agreement 0.233 | 12.4 MB gzipped | 8.53 ms
layer 90%              zeros 0.900 | accuracy 0.095 | agreement 0.082 | 7.8 MB gzipped | 8.20 ms
  layer 90%, emptiest layers: fc.weight 0.90, layer2.0.downsample.0.weight 0.90, layer1.0.conv1.weight 0.90
```

</details>

**F3. Réentraîner, puis servir.** Élague à 70 % (global), réentraîne 2 epochs en remettant les zéros après chaque pas, exporte, puis mesure le modèle élagué dans ONNX Runtime :

```bash
python prune_teacher.py --weights best.pt --sparsity 0.7 --finetune 2 --export models/teacher_pruned.onnx
python bench_cpu.py --weights best.pt --only ort-fp32,teacher-pruned
```

<details>
<summary>Référence (à ouvrir après ta mesure)</summary>

```text
global 70%             zeros 0.700 | accuracy 0.733 | agreement 0.765 | 16.6 MB gzipped | 7.11 ms
  fine-tuning epoch 1/2: train loss 0.251 in 27 s
  fine-tuning epoch 2/2: train loss 0.109 in 29 s
+ 2 epoch(s) tuned     zeros 0.700 | accuracy 0.881 | agreement 0.931 | 16.6 MB gzipped | 8.19 ms
models/teacher_pruned.onnx: 44.8 MB, 53 nodes
```

Puis, dans ONNX Runtime : `teacher-pruned`, 3,53 ms au batch de 1 et 276 images/s, contre 3,74 ms et 291 images/s pour le modèle complet : la même vitesse, au bruit près ; accuracy 0,881, 26 bascules.

</details>

Réponds dans ta feuille : (1) pourquoi l'élagage global résiste-t-il mieux que l'élagage par couche ? (2) Pourquoi la latence ne baisse-t-elle pas, et pourquoi le fichier ONNX pèse-t-il toujours 44,8 Mo ? (3) Que faudrait-il pour que l'élagage accélère vraiment ce modèle sur ta VM ?

---

## Étape G · 🔮 Distiller (35 min, P11.13)

**G1. 🔮 Prédis** : (a) l'accuracy de validation du petit CNN entraîné seul (PJ2 te donne un repère), puis distillé ; (b) sa latence au batch de 1 dans ONNX Runtime, comparée au professeur en int8 (étape D).

**G2. Entraîner les deux élèves.** La même recette (15 epochs, AdamW, warmup puis cosinus, retournements et décalages), seule la loss change ; en mode `kd`, **ta** `distillation_loss` (P11.9) compare l'élève au professeur sur le même batch augmenté :

```bash
python train_student.py --mode plain --out students/trinet_plain.pt
python train_student.py --mode kd --teacher best.pt --out students/trinet_kd.pt
python export.py --kind student --weights students/trinet_plain.pt --out models/student_plain.onnx
python export.py --kind student --weights students/trinet_kd.pt --out models/student_kd.onnx
python bench_cpu.py --weights best.pt --only ort-int8-u8,student-plain,student-kd
```

<details>
<summary>Référence (machine de génération ; à ouvrir après ta mesure)</summary>

Dernières lignes des entraînements (2 vCPU ; environ 8 s par epoch seul, 17 s avec le professeur) :

```text
epoch 15/15: loss 0.633 | val acc 0.738 | 8.5 s        (plain)
epoch 15/15: loss 0.859 | val acc 0.741 | 17.0 s       (kd, T = 4, alpha = 0.5)
```

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement | max abs | MB | load s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| student-plain | 1.22 | 2.75 | 1328 | 0.738 | 0.730 | 8.6 | 0.9 | 0.04 | 177 |
| student-kd | 0.87 | 1.62 | 938 | 0.741 | 0.743 | 6.3 | 0.9 | 0.03 | 177 |

L'accord est mesuré contre le professeur : l'élève distillé lui ressemble un peu plus (0,743 contre 0,730), mais ne gagne que 3 millièmes d'accuracy. Les deux élèves ont la même architecture : l'écart de leurs latences (1,22 et 0,87 ms) et de leurs débits est le bruit de la machine. Une variante, `--alpha 0.9`, a donné 0,749 : toujours dans le bruit (± 4,4 points). Face au professeur en int8 (1,76 ms, 0,894), l'élève est un peu plus rapide, et perd 15 points.

</details>

---

## Étape H · 🚀 TensorRT sur une T4 (1 h, P11.14)

> 🚀 **GPU** — Plateforme : Kaggle, notebook avec **Settings → Accelerator → GPU T4 x2** (un seul GPU sert) et **Internet → On** (les deux exigent un compte vérifié par téléphone). Durée : environ 1 h la première fois, dont 30 min de quota GPU (l'installation de TensorRT et la construction des trois moteurs en prennent la moitié). **Cette étape n'a pas pu être exécutée à la génération** (pas de GPU) : aucun résultat de référence mesuré. Garde tes résultats dans ta feuille : envoyés avec ton retour d'étude (demande E de `docs/METHODE.md`), ils deviendront la référence du module.

**H1. Préparer les fichiers, sur la VM `dev`.** Il faut d'abord avoir lancé `bench_cpu.py` au moins une fois (étape C) : c'est lui qui écrit les images de validation dans `results/val_images.npy` et `results/val_labels.npy`. Le modèle servi reçoit des images `uint8` ; TensorRT n'accepte ce type que dans des cas limités (une entrée aussitôt convertie), et comme cette étape n'a pas pu être essayée à la génération, le kit prend le chemin sûr : une version du modèle à entrée **float32** (les mêmes pixels, de 0 à 255, convertis par PyTorch avant l'appel), puis ses deux variantes pour TensorRT (float16 et int8 symétrique, fiche §5) :

```bash
python export.py --weights best.pt --out models/teacher_f32in.onnx --input-dtype float32
python quantize_onnx.py models/teacher_f32in.onnx --tensorrt
mkdir -p kaggle_upload
cp best.pt models/teacher_f32in.onnx models/teacher_f32in_fp16.onnx models/teacher_f32in_trt_int8.onnx results/val_images.npy results/val_labels.npy kaggle_upload/
python -m zipfile -c p11_kaggle.zip kaggle_upload/
ls -lh p11_kaggle.zip
```

**Résultat attendu** (référence) : `teacher_f32in_trt_int8.onnx: 11.4 MB …`, `teacher_f32in_fp16.onnx: 22.5 MB …`, puis une archive d'environ 140 Mo. Contrôlés sur CPU à la génération, les trois fichiers donnent une accuracy de 0,892 (float32), 0,892 (float16, écart maximal 0,011) et 0,881 (int8 symétrique, accord 0,974). Copie l'archive sur ton ordinateur (`scp dev:WorkbookProdIA/mon_travail/P11_optimiser_inference/lab/p11_kaggle.zip .`), puis, sur Kaggle : **Datasets → New Dataset**, glisse l'archive, donne un titre (`p11-trivision`), laisse la visibilité **Private**, et **Create**. Kaggle décompresse l'archive.

**H2. 🔮 Prédis**, avant d'ouvrir le notebook : (a) le classement des cinq variantes au batch de 1 (PyTorch en float32 et en float16, TensorRT en float32, float16 et int8) ; (b) le gain de TensorRT int8 sur TensorRT float16 au batch de 32 ; (c) TensorRT au batch de 1 fera-t-il mieux que ton Xeon en int8 (étape D) ?

**H3. Le notebook.** Nouveau notebook, réglages ci-dessus, puis **Add Input** : ton jeu de données `p11-trivision`. Dans des cellules successives :

```python
!nvidia-smi
!ls -R /kaggle/input/p11-trivision | head
```

Lis la version de CUDA en haut à droite de `nvidia-smi` (`CUDA Version: 12.x` ou `13.x`) et le chemin réel des fichiers (le dossier `kaggle_upload` est peut-être un niveau plus bas). Puis installe TensorRT 11.5, dans sa version pour CUDA 12 ou pour CUDA 13 selon cette ligne (l'installation télécharge plus d'un gigaoctet), et lance le banc :

```python
!pip install tensorrt-cu12==11.5.0.63     # with "CUDA Version: 12.x"; with 13.x: tensorrt-cu13==11.5.0.63
!git clone --depth 1 https://github.com/cemah2/WorkbookProdIA
%cd WorkbookProdIA/modules/P11_optimiser_inference/lab/depart
!python trt_bench.py --files /kaggle/input/p11-trivision/kaggle_upload
```

`trt_bench.py` (dans le dépôt public : il n'importe aucun de tes katas, il embarque sa propre copie du banc) mesure PyTorch sur le GPU en float32 et en float16 (`autocast`), puis construit et mesure un moteur TensorRT par fichier. Chaque appel chronométré se termine par une synchronisation du GPU. Copie le tableau et les durées de construction dans ta feuille.

**H4. Réponds** : quelle précision choisirais-tu pour la T4, et pourquoi ? Comment se compare-t-elle à ton Xeon en int8, au batch de 1 et au batch de 32 ? Qu'apporte TensorRT par rapport à PyTorch en float16 ? Arrête la session à la fin (**Run → Stop session**) : le quota compte tant qu'elle est ouverte.

<details>
<summary>Ce qui est attendu (sans référence mesurée)</summary>

Les ordres de grandeur, non mesurés : la T4 calcule bien plus vite en float16 qu'en float32 (65 TFLOPS en float16 mixte contre 8,1 en float32, P09) ; l'int8 symétrique de TensorRT devrait encore gagner au batch de 32. Au batch de 1, un modèle aussi petit occupe mal un GPU : le coût fixe de chaque appel pèse, et un bon CPU n'est pas loin. Les accuracies doivent retrouver celles du contrôle sur CPU de H1, à quelques images près. Si la construction échoue : relis le message (un opérateur que le parseur ONNX de TensorRT refuse, un point zéro non nul) ; si le démarrage bloque, redémarre la session.

</details>

---

## Étape I · 📏 🔮 Le tableau complet et la décision (30 min, P11.15)

Fais d'abord le travail **avant mesure** de P11.15 (budget, prédiction). Puis mesure toutes les variantes que tu as construites, d'une traite (environ 4 min sur 2 vCPU) :

```bash
python bench_cpu.py --weights best.pt
```

<details>
<summary>Référence (machine de génération, 2 threads ; à ouvrir après ta mesure)</summary>

| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement | max abs | MB | load s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| torch-fp32 | 9.16 | 12.28 | 230 | 0.892 | 1.000 | 0 | 44.8 | 1.54 | 482 |
| ort-fp32-noopt | 6.23 | 8.18 | 180 | 0.892 | 1.000 | 7e-06 | 44.8 | 1.67 | 240 |
| ort-fp32 | 3.74 | 4.66 | 291 | 0.892 | 1.000 | 8.1e-06 | 44.8 | 0.12 | 282 |
| ort-int8-dyn | 27.80 | 35.87 | 46 | 0.870 | 0.963 | 1.1 | 11.3 | 0.34 | 194 |
| ort-int8-tensor | 7.01 | 8.95 | 264 | 0.868 | 0.958 | 1.2 | 11.3 | 0.54 | 220 |
| ort-int8-channel | 6.33 | 12.04 | 254 | 0.889 | 0.992 | 0.71 | 11.4 | 0.86 | 220 |
| ort-int8-u8 | 1.76 | 3.31 | 836 | 0.894 | 0.992 | 0.71 | 11.4 | 0.41 | 129 |
| ov-fp32 | 5.52 | 8.03 | 232 | 0.892 | 1.000 | 1.1e-05 | 44.8 | 4.55 | 462 |
| ov-int8 | 1.12 | 2.14 | 1752 | 0.892 | 0.989 | 0.71 | 11.4 | 0.41 | 233 |
| student-plain | 1.22 | 2.75 | 1328 | 0.738 | 0.730 | 8.6 | 0.9 | 0.04 | 177 |
| student-kd | 0.87 | 1.62 | 938 | 0.741 | 0.743 | 6.3 | 0.9 | 0.03 | 177 |
| teacher-pruned | 3.53 | 4.63 | 276 | 0.881 | 0.931 | 4.4 | 44.8 | 1.46 | 278 |

Avec le budget de la fiche (§6 : p99 au batch de 1 sous 5 ms, accuracy d'au moins 0,882, accord d'au moins 0,98), trois variantes passent : `ort-fp32`, `ort-int8-u8` et `ov-int8`. La solution de P11.15 discute le choix.

</details>

---

## Étape J · Nettoyage (5 min)

Le projet PJ3 servira `models/teacher.onnx` et la version int8 que tu as choisie : garde-les. Le reste se régénère :

```bash
du -sh models models_c50 results* students kaggle_upload p11_kaggle.zip
rm -rf models_c50 results_c50 results_t1 results_t6 kaggle_upload p11_kaggle.zip
rm -f models/*_pre.onnx models/teacher_dyn.onnx models/teacher_s8_tensor.onnx
```

`du -sh` affiche la taille de chaque dossier ; `rm -rf` les supprime sans demander (vérifie le chemin : tu es dans `mon_travail/P11_optimiser_inference/lab`). Sur Kaggle, la session est arrêtée (H4) ; tu peux garder le jeu de données privé pour PJ3, ou le supprimer (**Settings → Delete**).
