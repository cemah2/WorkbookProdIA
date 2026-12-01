# P09 · Lab — profiler et accélérer un entraînement, puis la précision mixte sur une T4 (exercices P09.12 à P09.15)

| | |
|---|---|
| **Machines** | 🖥️ la VM `dev` (CPU seulement) pour les étapes A à F ; 🚀 un notebook Kaggle « GPU T4 x2 » pour G et H ; 🚀⁺ facultatif : une L4 sur Colab Pro pour I |
| **Durée** | 3 h 40 environ, en trois séances possibles : A à C (1 h 20, P09.12), D à F (1 h 20, P09.14, P09.15, fin de P09.12), G et H (1 h, P09.13 ; environ 30 min de quota Kaggle) ; I : 30 min de plus, facultatif |
| **Ce qui change** | le compilateur `g++` installé dans la VM `dev` (étape A, si absent) ; `/data/trivision/cache_128x96.pt` (93 Mo) ; un cache de compilation dans `~/p09_compile_cache` (quelques Mo, supprimé à l'étape J) ; le dossier `mon_travail/P09_entrainer_vite/` ; sur Kaggle, une session temporaire (rien ne reste à sa fermeture) |
| **Prérequis** | la fiche (§1 et §2 pour B et C, §5 pour D, §3 pour E et H, §4 et §6 pour F) ; les katas P09.7 à P09.10 réussis avant l'étape F ; le dossier `/data/trivision` du lab de P08 (images et `trivision_split.csv`) ; un compte Kaggle vérifié par téléphone (`00_setup/README.md`) pour G et H |
| **Snapshot conseillé** | aucun : seule l'installation de `g++` touche au système, et elle se défait par `sudo apt remove g++` |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération du module : 2 vCPU d'un Xeon récent (avec les instructions `amx_bf16` et `avx512_fp16`), 8 Gio de mémoire, Python 3.13, PyTorch 2.11.0. Ta VM `dev` a 12 vCPU d'un Xeon E-2378G, **sans** ces instructions : tes **durées** seront différentes, et c'est voulu, les 🔮 portent sur ces différences. Les losses et accuracies doivent se retrouver à quelques millièmes près (P05 §2 : plus de threads, un autre ordre des additions).

> ⚠️ **Une mesure à la fois** — Pendant une mesure, ne lance rien d'autre sur la VM (ni compilation, ni second entraînement, ni JupyterLab qui calcule) : deux programmes qui se partagent les cœurs faussent les durées. Colle les commandes une par une et lis le résultat de chacune.

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille de réponses (`06_mes_reponses.md`) **avant** de lancer la commande. Les résultats de référence sont repliés : ouvre-les **après** ta mesure. Une prédiction fausse n'est pas une faute : c'est elle qui fixe ce que tu as appris.

---

## Étape A · Préparer (15 min)

**A1. Démarrer le module.** Dans la VM `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
python tools/start_module.py P09
```

**Résultat attendu** (extrait) : une ligne `✅ créé` par fichier copié dans `mon_travail/P09_entrainer_vite/` : cinq katas, ta feuille de réponses, et les sept fichiers du kit du lab dans `lab/` (`data.py`, `fast_train.py`, `show_trace.py`, `roofline.py`, `memory_probe.py`, `gpu_bench.py`, `trivision_split.csv`).

**A2. Le cache en 128 × 96.** Le lab de P08 a laissé les images de TriVision dans `/data/trivision`. `data.py` les décode une fois et les range en `uint8` (fiche §2) :

```bash
cd mon_travail/P09_entrainer_vite/lab
ls /data/trivision                 # images/, trashnet-resized.zip, cache_64x48.pt (P08)
python data.py cache --dest /data/trivision --size 128x96
```

**Résultat attendu** :

```text
/data/trivision/cache_128x96.pt: 93.0 MB in 5.0 s; train (1765, 3, 96, 128)
train mean (R, G, B): [0.6718, 0.6392, 0.6049]; std: [0.2044, 0.2045, 0.2271]
```

(La durée dépend de ta machine ; la taille, les formes, moyennes et écarts types, non : ce sont les constantes `MEAN` et `STD` de `data.py`.) Si `/data/trivision` n'existe plus : `python data.py download --dest /data/trivision` (43 Mo, empreinte vérifiée, comme dans P08).

**A3. Le compilateur C++.** `torch.compile` génère du C++ sur CPU et le compile (fiche §5) :

```bash
g++ --version || sudo apt install -y g++
```

`||` (« ou bien ») ne lance la seconde commande que si la première échoue. **Résultat attendu** : une ligne `g++ (Ubuntu …) 13.…` ou équivalent (après l'installation si elle a eu lieu).

**A4. Ce que ton processeur sait calculer.** Rappel de P07 (fiche §2) :

```bash
nproc
grep -o -w -E 'avx512_bf16|amx_bf16|avx512_fp16' /proc/cpuinfo | sort -u
```

**Résultat attendu** : `12`, puis **rien** : le Xeon E-2378G n'a aucune des trois instructions. Note-le dans ta feuille : c'est la base de ton 🔮 de l'étape E.

**A5. Le journal.** Ta feuille contient un tableau « journal des accélérations » : une ligne par mesure de `fast_train.py` (configuration, attente des données, calcul, total, images/s, accuracy). Remplis-le au fil des étapes B à E.

---

## Étape B · 🔮 Mesurer et profiler le point de départ (30 min)

**B1. 🔮 Prédis.** Sur la machine de génération (2 vCPU), le point de départ passe 27 % de chaque pas à attendre les données (fiche §1). Sur ta VM (12 vCPU), cette part sera-t-elle plus petite, à peu près la même, ou plus grande ? Pourquoi ? (Indice de raisonnement : sans worker, sur combien de cœurs se fait le décodage ? Et le calcul ?)

**B2. Le point de départ.** `fast_train.py` entraîne le petit CNN de la fiche (220 254 paramètres) une epoch sur les 1 765 images, en décodant chaque JPEG, sans worker, en float32 :

```bash
python fast_train.py --help        # every option and what it does
python fast_train.py
```

Note la ligne `per step` dans ton journal.

<details>
<summary>Référence (machine de génération, 2 vCPU ; à ouvrir après ta mesure)</summary>

```text
config: data=jpeg workers=0 batch=64 threads=2 precision=fp32 channels_last=False compile=False device=cpu
first step: 0.43 s
epoch 1/1: 28 steps so far, mean loss of the epoch's last 10 steps 1.184
per step (median of 25): data 101.5 ms + compute 278.5 ms = 380.0 ms (data 27%); 168 images/s
whole training: 10.6 s for 28 steps
val accuracy: 0.524
```

Ta VM calcule plusieurs fois plus vite (12 threads au lieu de 2), mais décode à la même vitesse (un seul processus, sans worker) : la part des données y est **plus grande**. Ta loss et ton accuracy doivent être très proches de celles-ci.

</details>

**B3. Le profil.** Même entraînement, avec trois pas enregistrés par `torch.profiler` (fiche §1) :

```bash
python fast_train.py --profile
python show_trace.py trace.json
```

`--profile` affiche le tableau des opérations les plus coûteuses et écrit `trace.json` ; `show_trace.py` résume la trace pas par pas et la dessine dans `trace.png`. Note dans ta feuille les **trois** opérations au plus fort `Self CPU`, et le rapport entre la passe arrière et la passe avant des convolutions.

<details>
<summary>Référence (machine de génération)</summary>

Le tableau est dans la fiche §1 : `aten::convolution_backward` (29,7 %), le chargement des données `enumerate(DataLoader)…` (24,8 %), `aten::mkldnn_convolution` (14,0 %). `show_trace.py`, pour le premier des trois pas :

```text
ProfilerStep#4: 384.9 ms; data 102.8 ms; compute 282.0 ms
     116.8 ms  backward Convolution
      98.0 ms  DataLoader
      53.5 ms  forward conv2d
      30.5 ms  forward batch_norm
      29.0 ms  forward max_pool2d
      19.1 ms  backward NativeBatchNorm
      10.8 ms  backward MaxPool2DWithIndices
      10.1 ms  backward Relu
```

La passe arrière des convolutions coûte environ **2,2 fois** leur passe avant (116,8 / 53,5) : le gradient des poids **et** celui de l'entrée (fiche §6).

</details>

**B4. La trace dans Perfetto.** La VM n'a pas de navigateur : copie la trace sur ton ordinateur. **Sur ton ordinateur** (pas dans la VM) :

```bash
scp dev:~/WorkbookProdIA/mon_travail/P09_entrainer_vite/lab/trace.json .
```

(`scp` copie un fichier par SSH, avec le nom court `dev` de ta configuration SSH, P01.) Ouvre <https://ui.perfetto.dev>, clique **Open trace file** et choisis `trace.json` : la trace est lue dans ton navigateur, rien n'est envoyé. Dans Perfetto : les touches **W** et **S** zooment, **A** et **D** déplacent la vue ; un clic sur un bloc affiche son nom et sa durée exacte en bas de l'écran. Repère : les trois `ProfilerStep#…` (numérotés à partir de 0 : les pas 4, 5 et 6, après l'échauffement), dans chacun le bloc `data` puis le bloc `compute`, et sous `compute` la passe avant (des blocs nommés `aten::conv2d`, `aten::batch_norm`…) puis la passe arrière (des blocs nommés `autograd::engine::evaluate_function: ConvolutionBackward0`, et ainsi de suite). Si tu ne peux pas copier le fichier, regarde `trace.png` (copie-la de la même façon, ou ouvre-la dans VS Code connecté à la VM, P01).

**B5. Conclus.** Dans ta feuille : quelle part de chaque pas passe dans les données sur **ta** VM ? Ta prédiction B1 était-elle juste ? Par quoi commencerais-tu ?

---

## Étape C · 🔮 📏 Supprimer le goulot des données (35 min)

**C1. 🔮 Prédis**, pour ta VM, avant de mesurer (la fiche §2 donne les mesures de la machine de génération, à 2 vCPU ; la question est ce qui change avec 12) :
1. Avec 1, 2, 4 puis 8 workers et le nombre de threads par défaut (12) : que deviennent l'attente des données **et** le calcul ? À partir de combien de workers le calcul ralentit-il ?
2. Avec `--workers 4 --threads 8` (4 + 8 = 12) : mieux ou moins bien que `--workers 4` seul ?
3. Quelle configuration de données sera la meilleure sur ta VM, et quelle part d'attente restera-t-il ?

**C2. Mesure, une option à la fois.** Après chaque commande, une ligne dans ton journal :

```bash
python fast_train.py --draft
python fast_train.py --workers 1
python fast_train.py --workers 2
python fast_train.py --workers 4
python fast_train.py --workers 8
python fast_train.py --draft --workers 2
python fast_train.py --data cache
```

Puis, si les workers ont ralenti le calcul, essaie de leur **laisser** des cœurs : `--threads` fixe le nombre de threads du calcul (`torch.set_num_threads`, P08 §1) ; la ligne `config:` affiche celui qui est utilisé.

```bash
python fast_train.py --workers 4 --threads 8
```

<details>
<summary>Références (machine de génération, 2 vCPU ; à ouvrir après tes mesures)</summary>

| Configuration | Attente des données | Calcul | Total | Images/s | Val. accuracy |
|---|---|---|---|---|---|
| JPEG, 0 worker (départ) | 101,5 ms | 278,5 ms | 380,0 ms | 168 | 0,524 |
| `--draft` | 33,3 ms | 278,3 ms | 311,6 ms | 205 | 0,519 |
| `--workers 1` | 29,0 ms | 317,0 ms | 346,0 ms | 185 | 0,524 |
| `--workers 2` | 11,8 ms | 335,5 ms | 347,3 ms | 184 | 0,524 |
| `--workers 4` | 10,7 ms | 348,4 ms | 359,1 ms | 178 | 0,524 |
| `--workers 8` | 9,1 ms | 306,9 ms | 316,0 ms | 203 | 0,524 |
| `--draft --workers 2` | 13,9 ms | 301,6 ms | 315,6 ms | 203 | 0,519 |
| `--data cache` | 5,9 ms | 268,6 ms | 274,5 ms | 233 | 0,524 |
| `--data cache --threads 1` | 8,0 ms | 497,3 ms | 505,3 ms | 127 | 0,521 |

Sur 2 vCPU, tout worker vole des cœurs au calcul : il cache l'attente mais ralentit le reste, de façon irrégulière (8 workers mesurés un peu mieux que 4 : à cette échelle, les écarts de 10 % sont du bruit). `--workers 4 --threads 8` n'a pas de sens sur 2 vCPU : pas de référence. Sur ta VM, PyTorch prend aussi, par défaut, autant de threads de calcul que de vCPU : les workers n'y ont de cœurs libres que si tu baisses `--threads`. Le cache gagne partout : l'attente qui reste (environ 6 ms) est l'assemblage du batch et sa normalisation.

</details>

**C3. Ta configuration.** Choisis la configuration de données que tu gardes pour la suite, et justifie-la dans ta feuille par **tes** mesures. Ce choix dépend de la machine : le dirais-tu pareil pour un serveur à 2 cœurs et un GPU ?

---

## Étape D · 📏 🔮 Ce que rapporte `torch.compile` (30 min, exercice P09.14)

**D1. 🔮 Prédis**, en partant des mesures de la fiche §5 (machine de génération, 2 vCPU) : sur ta VM, le **premier** pas compilé sera-t-il plus court ou plus long que 27 s ? L'accélération des pas suivants plus grande ou plus petite que ×1,3 ? Et le nombre de pas pour rentabiliser la compilation, plus grand ou plus petit que 464 ? (Pense à ce qui va plus vite avec 12 vCPU, et à ce qui ne va pas plus vite.)

**D2. Mesure.** Le cache de compilation dans un dossier à toi, vidé avant la mesure « à froid » :

```bash
export TORCHINDUCTOR_CACHE_DIR=~/p09_compile_cache
rm -rf ~/p09_compile_cache
python fast_train.py --data cache --epochs 2
TORCH_LOGS=recompiles python fast_train.py --data cache --epochs 2 --compile
python fast_train.py --data cache --epochs 2 --compile
rm -rf ~/p09_compile_cache
python fast_train.py --data cache --epochs 2 --compile --drop-last
```

(`export` fixe une variable d'environnement pour toutes les commandes suivantes du terminal ; `TORCH_LOGS=recompiles python …` la fixe pour une seule commande.) Les quatre lignes : sans compilation ; compilé, cache vide, avec le journal des recompilations ; compilé, cache plein ; compilé, cache vide, sans le dernier batch incomplet. Pour chacune, note le premier pas, la médiane, les pas lents (`slow steps`), la durée totale et l'accuracy.

**D3. Calcule** à partir de **tes** mesures : le temps perdu par la compilation (durée totale compilée moins durée totale sans compilation), le temps gagné par pas, et le nombre de pas au bout duquel la compilation est rentabilisée. Puis `channels_last`, avec et sans compilation :

```bash
python fast_train.py --data cache --channels-last
python fast_train.py --data cache --channels-last --compile
```

<details>
<summary>Références (machine de génération, 2 vCPU)</summary>

| | Premier pas | Médiane (données + calcul) | Pas lents | Durée totale | Val. accuracy |
|---|---|---|---|---|---|
| sans compilation, 2 epochs | 0,35 s | 286,0 ms | aucun | 16,1 s | 0,593 |
| compilé, cache vide | 27,1 s | 216,8 ms | step 27 : 9,35 s | 48,2 s | 0,590 |
| compilé, cache plein | 11,8 s | 217,3 ms | aucun | 24,1 s | 0,590 |
| compilé, cache vide, `--drop-last` | 30,2 s | 219,1 ms | aucun | 42,0 s (54 pas) | 0,574 |
| `--channels-last`, 1 epoch | 0,27 s | 227,4 ms | aucun | 6,4 s | 0,526 |
| `--channels-last --compile`, 1 epoch | 20,0 s | 214,2 ms | step 27 : 8,91 s | 34,6 s | 0,529 |

Le journal du deuxième cas affiche, une seule fois sur les deux epochs (extrait, sans la date et le fichier source en début de ligne) :

```text
[__recompiles] Recompiling function inner in .../torch/_dynamo/external_utils.py:67
[__recompiles]     triggered by the following guard failure(s):
[__recompiles]     - 0/0: tensor 'args[0]' size mismatch at index 0. expected 64, actual 37
```

Rentabilité : (48,2 − 16,1) s / (0,286 − 0,217) s ≈ 464 pas de plus que les 56 déjà faits, soit environ 19 epochs de TriVision en tout. Avec `channels_last`, la compilation n'ajoute presque rien ici (227 → 214 ms) : les gains de deux options ne s'additionnent pas forcément ; on mesure la combinaison, pas chaque option seule.

</details>

**D4. Conclus** (P09.14) : pour un entraînement de 30 epochs de TriVision sur ta VM, compilerais-tu ? Et pour un essai de 2 epochs ?

---

## Étape E · 📏 🔮 bfloat16 sur le Xeon (15 min, exercice P09.15, 1/3)

**E1. 🔮 Prédis.** La fiche §3 donne une **simulation** de ton Xeon (2,4 fois plus lent en bfloat16 qu'en float32). Elle ne copie que son jeu d'instructions, pas ses cœurs ni leurs caches. Sur ta vraie VM, le rapport sera-t-il le même, plus grand ou plus petit ? Et pour float16 (18 fois plus lent en simulation) ?

**E2. Mesure** :

```bash
python fast_train.py --data cache --precision bf16
python fast_train.py --data cache --precision bf16 --channels-last
```

Facultatif, si tu as deux minutes : `python fast_train.py --data cache --precision fp16` (avec `GradScaler`).

<details>
<summary>Références (calcul d'un pas, médiane ; à ouvrir après ta mesure)</summary>

| Précision | Machine de génération (avec `amx_bf16`, `avx512_fp16`) | La même, simulant ton Xeon (ses seules instructions) |
|---|---|---|
| float32 | 268,6 ms | 264,3 ms |
| bfloat16 | 123,4 ms | 642,9 ms |
| bfloat16 + `channels_last` | 90,0 ms | 585,1 ms |
| float16 + `GradScaler` | 123,1 ms | 4 682 ms |

La simulation interdit à oneDNN et à MKL les instructions que ton Xeon n'a pas (fiche §3). Ta VM, avec 12 vCPU, ira plus vite en valeur absolue ; le **rapport** entre bfloat16 et float32 devrait ressembler à celui de la seconde colonne (environ 2,4 fois plus lent), sans garantie : la simulation ne copie ni la fréquence, ni les caches, ni le nombre d'unités de calcul par cœur. Note ton rapport : c'est une validation que le workbook attend (`suivi/PROGRESS.md`).

</details>

**E3. Conclus** : quel type pour entraîner sur ta VM ?

---

## Étape F · 🔮 📏 Roofline et mémoire de ta VM (35 min, fin de P09.12)

**F1. Tes katas d'abord.** `roofline.py` et `memory_probe.py` se servent de **tes** katas P09.7 à P09.10. Depuis la racine du dépôt :

```bash
cd ~/WorkbookProdIA
python -m pytest modules/P09_entrainer_vite/tests/test_timer.py modules/P09_entrainer_vite/tests/test_flops.py modules/P09_entrainer_vite/tests/test_memory.py modules/P09_entrainer_vite/tests/test_accumulation.py -q
cd mon_travail/P09_entrainer_vite/lab
```

**Résultat attendu** : tous les tests réussis.

**F2. 🔮 Prédis.** La machine de génération (2 vCPU) a un plafond de calcul de 333 GFLOP/s et une bande passante de 46 Go/s (fiche §6). Ta VM a six fois plus de vCPU (12 vCPU sur un Xeon de 8 cœurs à 2 threads chacun : les deux threads d'un cœur se partagent ses unités de calcul) : son plafond de calcul sera-t-il environ 6 fois plus haut ? Sa bande passante ? Son point d'équilibre sera-t-il plus grand ou plus petit que 7,2 FLOP/octet ?

**F3. Le roofline de ta VM** (30 s à 1 min chacune ; les figures s'appellent `roofline_12t.png` et `roofline_1t.png`, d'après le nombre de threads) :

```bash
python roofline.py
python roofline.py --threads 1
```

<details>
<summary>Référence (machine de génération, 2 threads ; la sortie complète est dans la fiche §6)</summary>

```text
compute ceiling 333 GFLOP/s; memory ceiling 46.1 GB/s; balance point 7.2 FLOP/byte
```

Avec `--threads 1` : 172 GFLOP/s et 26,6 Go/s. De 1 à 2 threads, le plafond de calcul double presque (×1,94 : chaque cœur a ses unités de calcul), la bande passante moins (×1,73) : un seul cœur ne sature pas la mémoire, quelques-uns oui, et au-delà elle plafonne, car tous les cœurs se partagent les mêmes canaux mémoire (sur ton serveur, deux canaux de DDR4-3200, soit 51,2 Go/s au maximum théorique si les deux sont garnis). Sur ta VM, le point d'équilibre devrait donc être **plus grand** : davantage d'opérations y sont limitées par la mémoire.

</details>

**F4. 🔮 Prédis** pour `memory_probe.py` sur ta VM : les tailles en Mo seront-elles celles de la fiche §4 ? Le surcoût en temps de l'activation checkpointing sera-t-il plus grand ou plus petit que sur la machine de génération ? Et 4 micro-batches de 32 seront-ils plus lents ou plus rapides qu'un batch de 128 ?

**F5. La mémoire** (20 à 40 s chacune) :

```bash
python memory_probe.py
python memory_probe.py --model resnet18 --batch-sizes 16 32 64
```

<details>
<summary>Référence (machine de génération ; le début de la sortie est dans la fiche §4)</summary>

```text
3. Activation checkpointing
   without checkpointing, batch 128: saved   453.1 MB, step (forward + backward)    701 ms
   with    checkpointing, batch 128: saved   122.8 MB, step (forward + backward)   1002 ms
   after one step, a BatchNorm layer of a block has counted 1 batch without checkpointing, 2 with
4. Gradient accumulation
   one batch of 128: 453.1 MB saved; one micro-batch of 32: 113.3 MB
   one batch        of 128 images:    771 ms per optimizer step
   4 micro-batches  of 128 images:    552 ms per optimizer step
```

Les tailles (en Mo) ne dépendent pas de la machine : tu dois retrouver les mêmes. Les durées, si, et elles sont bruitées : les sections 3 et 4 font le même calcul sur le batch de 128 (701 et 771 ms), et le surcoût du checkpointing a varié de 24 à 45 % d'une exécution à l'autre ; ne conclus que sur des écarts plus grands. Surprise de la machine de génération, confirmée à chaque exécution : 4 micro-batches de 32 y sont **plus rapides** qu'un batch de 128. Explication probable, non vérifiée ici : les tenseurs de chaque couche d'un micro-batch (9 Mo pour la sortie de la première convolution, contre 38 Mo pour 128 images) tiennent mieux dans les caches du processeur. Sur un GPU, c'est en général l'inverse : un petit batch occupe mal ses milliers de cœurs. Pour ResNet-18 : 347,8 → 170,0 Mo et 905 → 1 119 ms avec le checkpointing ; 977 contre 931 ms pour l'accumulation (dans le bruit).

</details>

**F6. Conclus** dans ta feuille : (a) ton point d'équilibre ; (b) les opérations du tableau limitées par la mémoire sur ta VM ; (c) ce que l'accumulation et le checkpointing coûtent sur ta VM.

---

## Étape G · 🚀 Préparer un notebook Kaggle (20 min)

> 🚀 **GPU** — Plateforme : **Kaggle** (gratuit). Accélérateur : **GPU T4 x2** (le lab n'en utilise qu'un ; P10 utilisera les deux). Paquets : ceux de Kaggle, **n'installe pas** PyTorch (la version CPU du homelab n'a rien à faire ici). Durée : environ 30 min de session (plus, la première fois). Quota : la session compte entière, même quand le GPU ne calcule pas ; arrête-la à la fin (étape H4). Mise en route du compte : `00_setup/README.md`.

**G1. Le notebook.** Sur <https://www.kaggle.com/code>, **New Notebook**. Panneau de droite : **Settings → Accelerator → GPU T4 x2**, et **Internet → On**. Dans une première cellule :

```python
!nvidia-smi
!nproc && free -g
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

(Dans un notebook, `!` lance une commande du terminal.) **Résultat attendu** : `nvidia-smi` liste deux `Tesla T4` de 15 360 MiB environ ; `nproc` le nombre de cœurs de CPU de la session (4 d'après les annonces de Kaggle, à vérifier) ; la dernière ligne, la version de PyTorch installée par Kaggle, `True` et `Tesla T4`. Note la version de PyTorch dans ta feuille.

**G2. Le code et les données.** Le kit du lab vient du dépôt public du workbook (pas de ta copie : `gpu_bench.py` a son propre chronomètre, celui du kata P09.7) :

```python
!git clone --depth 1 https://github.com/cemah2/workbookprodia
%cd workbookprodia/modules/P09_entrainer_vite/lab/depart
!python data.py download --dest /kaggle/working/trivision
!python data.py cache --dest /kaggle/working/trivision --size 256x192
```

(`git clone --depth 1` ne télécharge que la dernière version du dépôt, sans son historique ; `%cd` change le dossier courant du notebook lui-même, alors qu'un `!cd` ne durerait que le temps de sa ligne.) **Résultat attendu** : `trashnet-resized.zip: SHA-256 OK`, `extracted 2527 images…`, puis `cache_256x192.pt: 371.8 MB in … s; train (1765, 3, 192, 256)`. En 256 × 192, quatre fois plus de pixels qu'en 128 × 96 : de quoi occuper un GPU.

---

## Étape H · 🚀 🔮 📏 La précision mixte float16 sur la T4 (40 min, P09.13 et P09.15, 2/3)

**H1. 🔮 Prédis**, avant d'exécuter (`gpu_bench.py` : ResNet-18, batch 128, AdamW, toutes les images déjà sur le GPU) :
1. La durée d'un pas en float16 + `GradScaler`, par rapport à float32 : la même, 1,5 fois, 3 fois, 8 fois plus court (le rapport des plafonds de la fiche technique) ?
2. En bfloat16, par rapport à float32 ?
3. Ce qu'affichera la colonne `no-sync ms` (la durée lue **sans** synchronisation) par rapport à `ms/step`.
4. La mémoire de pointe (`peak MiB`, en mébioctets) en float16, par rapport à float32. Attention : elle compte aussi les images déjà copiées sur le GPU (environ 300 MiB pour l'entraînement et la validation), les mêmes dans tous les modes.

**H2. Mesure** (les quatre modes, environ 3 min) :

```python
!python gpu_bench.py --dest /kaggle/working/trivision
!python gpu_bench.py --dest /kaggle/working/trivision --modes fp32 fp16 --channels-last
```

La première ligne affichée donne aussi la capacité de calcul du GPU (7.5 pour une T4) et ce que PyTorch dit de bfloat16 : note-la.

**H3. La précision.** Dix epochs complètes en float32 puis en float16 (environ 5 min ; le banc de vitesse est réduit à un mode et 5 pas) :

```python
!python gpu_bench.py --dest /kaggle/working/trivision --modes fp32 --steps 5 --epochs 10
```

Réponds dans ta feuille : (a) le gain de float16 est-il proche du rapport des plafonds (8) ? Explique l'écart avec le roofline (fiche §6) et la loi d'Amdahl ; (b) que mesure vraiment la colonne `no-sync ms`, et que conclurait quelqu'un qui oublie de synchroniser ? (c) les deux accuracies sont-elles dans le bruit (fiche §3 : l'écart type d'une accuracy sur 378 images) ?

<details>
<summary>Références et ordres de grandeur (à ouvrir après ta mesure)</summary>

Le workbook n'a pas encore de mesure validée sur la T4 : elle est « à valider sur Kaggle » dans `suivi/PROGRESS.md`, et ta mesure y contribue. En attendant, voici ce que donne le même script **sur le CPU de la machine de génération** (images en 128 × 96, batch 16, 3 pas : juste pour voir la forme de la sortie) :

```text
torch 2.11.0+cpu, device cpu
train images on the device: (1765, 3, 96, 128) uint8, 62 MiB
mode           ms/step  images/s no-sync ms  peak MiB  zero grads    scale
fp32             259.9        62      259.9       nan    0.00e+00        -
fp16             164.4        97      164.4       nan    0.00e+00    32768
fp16-noscale     171.5        93      171.5       nan    6.42e-05        -
bf16             161.4        99      161.4       nan    0.00e+00        -
fp32: 1 epochs in 28.0 s, last loss 1.086, val accuracy 0.508
fp16: 1 epochs in 18.4 s, last loss 0.909, val accuracy 0.534
```

Sur CPU, `no-sync ms` égale `ms/step` (rien d'asynchrone) et la mémoire GPU n'existe pas (`nan`). L'échelle 32 768 dit qu'un pas a été sauté au début (65 536 → 32 768, fiche §3).

Les **ordres de grandeur** attendus sur la T4, d'après des sources publiées et non mesurés par le workbook : un gain de float16 de l'ordre de **2 à 3** sur un modèle entier (NVIDIA : ResNet-50 en inférence sur T4, 428 images/s au mieux en float32, 1 198 en précision mixte) ; bfloat16 **plus lent** que float16, et peut-être que float32 (émulé : pas de Tensor Cores bfloat16 sur Turing) ; `no-sync ms` bien plus petit que `ms/step` en float32 (le temps d'envoyer les kernels), mais proche en float16 (le `GradScaler` synchronise à chaque pas pour vérifier les infinis) ; une mémoire de pointe nettement plus basse en float16 (activations en 16 bits) ; `zero grads` non nul seulement en `fp16-noscale`.

</details>

**H4. Arrête la session** : le bouton d'arrêt de l'éditeur Kaggle (une icône marche/arrêt ; son emplacement change selon les versions de l'interface), puis vérifie dans le panneau de droite que la session n'est plus active. Le quota compte tant que la session est ouverte, même si rien ne calcule.

---

## Étape I · 🚀⁺ Facultatif : bfloat16 natif sur une L4 (30 min, P09.15, 3/3)

> 🚀⁺ **Extension facultative** — Plateforme : **Colab Pro** (payant, sans engagement, BIBLE §4.2), environnement d'exécution avec GPU **L4**. Ce qui change : rien sur ton homelab.

Dans un notebook Colab, **Exécution → Modifier le type d'exécution → L4**, puis les mêmes cellules qu'aux étapes G2 et H2, avec `/content/trivision` à la place de `/kaggle/working/trivision`. **🔮 Avant** : sur une L4 (capacité de calcul 8.9, bfloat16 natif), comment se classeront float32, float16 et bfloat16 ? Note les trois durées et la ligne d'en-tête (`bf16 supported: True, natively: True` attendu).

*Références : pas encore mesurées par le workbook (« à valider sur Colab Pro », `suivi/PROGRESS.md`). Attendu d'après la fiche technique : float16 et bfloat16 au même plafond (121 TFLOPS), quatre fois celui de float32 ; bfloat16 sans pas sauté ni `GradScaler`.*

---

## Étape J · Ranger (5 min)

```bash
cd ~/WorkbookProdIA/mon_travail/P09_entrainer_vite/lab
rm -f trace.json
rm -rf ~/p09_compile_cache
unset TORCHINDUCTOR_CACHE_DIR
```

- **Garde** `/data/trivision/cache_128x96.pt` : le projet PJ2 s'en servira.
- Garde `trace.png` et les figures `roofline_*.png` si tu veux les montrer (portfolio, entretien).
- Sur Kaggle, rien à faire : la session arrêtée efface son disque de travail.

## Bilan

Tu as maintenant :
- ton **journal des accélérations** sur la VM `dev`, chaque gain mesuré et expliqué ;
- une configuration d'entraînement rapide pour TriVision sur ton homelab, justifiée ;
- le coût réel de `torch.compile`, de `channels_last` et de bfloat16 sur ton Xeon ;
- le roofline de ta VM et sa mémoire d'entraînement mesurée ;
- ta première mesure de précision mixte sur un vrai GPU.

Coche les lignes P09.12 à P09.15 de ton tableau de bord (`mon_travail/suivi/tableau_de_bord.md`).
