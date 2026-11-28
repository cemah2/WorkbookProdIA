# P07 · Lab — sous le capot des tenseurs, de la mémoire aux gradients (exercice P07.16)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` (CPU seulement) |
| **Durée** | 2 h 30 environ, en deux séances possibles : A, B et C (1 h 20), puis D, E et F (1 h 10) |
| **Ce qui change** | PyTorch 2.11.0 (version CPU) et six petites dépendances dans l'environnement `.venv` du workbook (environ 750 Mo), et le dossier `mon_travail/P07_pytorch_capot/` |
| **Prérequis** | la fiche §1 et §2 pour les étapes B à D, §3 pour l'étape E, §5 et §6 pour l'étape F ; les katas P07.10 et P07.11 réussis pour l'étape F |
| **Snapshot conseillé** | aucun : rien ne touche au système |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération du module : 2 vCPU d'un Xeon récent (génération Sapphire Rapids), 8 Gio de mémoire, Python 3.13, PyTorch 2.11.0. Ta VM `dev` a 12 vCPU d'un Xeon E-2378G : les durées seront différentes (souvent plus courtes), mais les **rapports** entre deux mesures doivent se retrouver, sauf à l'étape D. Là, le processeur décide de tout : celui de la génération sait calculer en bfloat16 et en float16 (instructions `avx512_bf16`, `amx_bf16`, `avx512_fp16`), le tien ne le sait pas. L'étape D donne donc aussi les mesures de la génération quand on lui interdit ces instructions, la meilleure prévision de ce que tu vas voir.

> ⚠️ **Une commande à la fois** — Colle les commandes une par une et lis le résultat de chacune. Si une commande affiche une erreur, arrête-toi et corrige avant de continuer.

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille de réponses (`06_mes_reponses.md`, exercice P07.16) **avant** de lancer la commande. Une prédiction fausse n'est pas une faute : c'est elle qui fixe ce que tu as appris.

---

## Étape A · Installer PyTorch et démarrer le module (15 min)

**A1. PyTorch, version CPU.** Dans la VM `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

`--index-url` remplace le dépôt de paquets par défaut (PyPI) par celui de PyTorch, rubrique `cpu` : sur Linux, le paquet `torch` de PyPI embarque les bibliothèques de calcul sur GPU NVIDIA (CUDA), plusieurs gigaoctets inutiles sur une VM sans GPU. L'ordre compte : `requirements.txt` demande `torch==2.11.0`, que la version CPU, déjà installée, satisfait ; dans l'ordre inverse, uv irait chercher la version CUDA sur PyPI. **Résultat attendu** (extrait) :

```text
Uninstalled 1 package in 9ms
Installed 7 packages in 157ms
 + filelock==4.2.4
 + fsspec==2026.9.0
 + mpmath==1.3.0
 + networkx==3.7
 - setuptools==84.2.1
 + setuptools==78.1.0
 + sympy==1.14.0
 + torch==2.11.0+cpu
```

La ligne `- setuptools==84.2.1` (ou une autre version) n'est pas une erreur : avec `--index-url`, uv ne cherche **que** dans le dépôt de PyTorch, qui propose une version plus ancienne de setuptools (un outil d'installation de paquets dont torch dépend) ; uv la remplace. Rien d'autre n'en dépend dans le workbook.

`+cpu` est une **étiquette locale** de version : la même version 2.11.0, construite sans CUDA. (PyTorch 2.14 est sortie le 2 septembre 2026 ; le workbook garde la version de workbookIA, pour qu'un seul environnement serve aux deux.) Les autres paquets sont des dépendances de PyTorch (sympy et networkx servent à son compilateur, `torch.compile`, vu en P09). La seconde commande répond seulement `Checked … packages` : tout le reste était déjà installé.

**A2. Démarrer le module et vérifier.**

```bash
python tools/start_module.py P07
python -c "import torch; print(torch.__version__, torch.get_num_threads(), torch.backends.cpu.get_cpu_capability())"
```

**Résultat attendu** : la liste des fichiers copiés dans `mon_travail/P07_pytorch_capot/` (huit katas, la feuille de réponses, le dossier `lab/` et ses six scripts), puis `2.11.0+cpu 12 AVX512` sur ta VM (`2.11.0+cpu 2 AVX512` sur la machine de génération) : la version, le nombre de threads de calcul que PyTorch utilisera (un par vCPU), et le meilleur jeu d'instructions vectorielles qu'il a trouvé (l'AVX-512 de P01, grâce au type de CPU `host`). Si tu lis `AVX2`, le type de CPU de la VM n'est pas `host` (P01, étape B).

Pour toutes les étapes suivantes :

```bash
cd ~/WorkbookProdIA/mon_travail/P07_pytorch_capot/lab
```

---

## Étape B · 🔮 Vues et copies (30 min)

*Fiche §1.*

**B1. L'anatomie d'un tenseur.** Lis `anatomy.py` : la fonction `describe` affiche la forme, les pas (*strides*), le décalage, la contiguïté, et si le tenseur partage le stockage de `x` (en comparant l'adresse du début des deux stockages, `untyped_storage().data_ptr()`). Puis :

```bash
python anatomy.py
```

**Résultat attendu** (sortie réelle) :

```text
tensor([[ 0.,  1.,  2.,  3.],
        [ 4.,  5.,  6.,  7.],
        [ 8.,  9., 10., 11.]])
storage: 48 bytes = 12 elements x 4 bytes (torch.float32)

x                  shape=(3, 4)     stride=(4, 1)    offset=0   contiguous=True  shares x's storage=True
x.t()              shape=(4, 3)     stride=(1, 4)    offset=0   contiguous=False shares x's storage=True
x[1]               shape=(4,)       stride=(1,)      offset=4   contiguous=True  shares x's storage=True
x[:, 1]            shape=(3,)       stride=(4,)      offset=1   contiguous=False shares x's storage=True
x[1:, 2:]          shape=(2, 2)     stride=(4, 1)    offset=6   contiguous=False shares x's storage=True
x[::2]             shape=(2, 4)     stride=(8, 1)    offset=0   contiguous=False shares x's storage=True
x.view(4, 3)       shape=(4, 3)     stride=(3, 1)    offset=0   contiguous=True  shares x's storage=True
x.unsqueeze(0)     shape=(1, 3, 4)  stride=(12, 4, 1) offset=0   contiguous=True  shares x's storage=True
x[1].expand(5, 4)  shape=(5, 4)     stride=(0, 1)    offset=4   contiguous=False shares x's storage=True
x.t().reshape(12)  shape=(12,)      stride=(1,)      offset=0   contiguous=True  shares x's storage=False
x.t().contiguous() shape=(4, 3)     stride=(3, 1)    offset=0   contiguous=True  shares x's storage=False
x[[0, 2]]          shape=(2, 4)     stride=(4, 1)    offset=0   contiguous=True  shares x's storage=False
```

Vérifie trois lignes à la main avec la règle de la fiche (§1 : position = décalage + Σ indice × pas) : où se trouve `x[:, 1][2]` dans le stockage ? et `x[1:, 2:][1, 0]` ? Pourquoi le pas 0 de `expand` ? Écris tes trois réponses dans ta feuille.

**B2. 🔮 Écrire dans le résultat modifie-t-il `x` ?** `views_quiz.py` part, pour chaque cas, d'un `x = torch.arange(6.0).reshape(2, 3)` neuf, construit `y`, écrit 100 dans le premier élément de `y`, puis regarde si `x` a changé. Pour les cas k et l, c'est un tableau NumPy `a` et un tenseur `t`. **Avant de lancer**, remplis la colonne « prédiction » (oui ou non) du tableau de ta feuille :

| | Code | | | Code |
|---|---|---|---|---|
| a | `y = x[0]` | | g | `y = x.detach()` |
| b | `y = x.t()` | | h | `y = x.clone()` |
| c | `y = x.reshape(3, 2)` | | i | `y = x.flatten()` |
| d | `y = x.t().reshape(6)` | | j | `y = x.to(torch.float32)` |
| e | `y = x[:, [0, 2]]` | | k | `t = torch.from_numpy(a)` |
| f | `y = x[x > 2]` | | l | `t = torch.tensor(a)` |

Puis :

```bash
python views_quiz.py
```

Compare avec tes prédictions, et, pour chaque erreur, écris en une ligne la règle qui t'a manqué. Les résultats et leur explication sont dans `05_solutions.md` (P07.16) : ne les lis qu'après.

---

## Étape C · 📏 Ce que coûte la disposition en mémoire (25 min)

*Fiche §1.*

**C1. 🔮 Deux prédictions.** `bench_layout.py` mesure, sur des matrices de 4096 × 4096 réels (64 Mio chacune), la médiane de 15 exécutions de quelques opérations. Deux lignes refont les additions avec `torch.add(…, out=buf)` : le résultat est écrit dans un tenseur `buf` alloué une fois pour toutes, au lieu d'un tenseur neuf à chaque appel. Avant de lancer le script, note dans ta feuille :

1. le rapport des durées `x + x.t()` / `x + x` (1, 2, 5, ou 20 ?) ;
2. le rapport `a @ b.t()` / `a @ b` (un produit de matrices dont un opérande est transposé) : plus ou moins de 1,5 ?

**C2. La mesure.**

```bash
python bench_layout.py
```

Le script dure une vingtaine de secondes (moins sur ta VM). **Mesures de référence** (machine de génération, 2 vCPU, médiane de trois lancements du script) :

| Opération | Durée | Ta mesure |
|---|---|---|
| `x + x` (deux tenseurs contigus) | 22,9 ms | |
| `x + x.t()` (deux dispositions mélangées) | 121,4 ms | |
| `x + x`, résultat déjà alloué (`out=`) | 3,6 ms | |
| `x + x.t()`, résultat déjà alloué (`out=`) | 106,5 ms | |
| `x.clone()` (copie contiguë) | 21,5 ms | |
| `x.t().contiguous()` (copie qui transpose) | 56,6 ms | |
| `x.contiguous()` (déjà contigu) | 0,12 µs | |
| `x.sum(dim=1)` (le long des lignes) | 1,59 ms | |
| `x.sum(dim=0)` (en travers des lignes) | 2,54 ms | |
| `a @ b` (2048 × 2048) | 69,1 ms | |
| `a @ b.t()` | 66,5 ms | |

**C3. Conclure.** Réponds dans ta feuille : (a) pourquoi `x + x.t()` est-il bien plus lent que `x + x`, alors qu'il fait exactement les mêmes additions ? (b) pourquoi `x.contiguous()` ne coûte-t-il presque rien ici ? (c) pourquoi la transposition ne ralentit-elle pas le produit de matrices ? (d) que mesurent vraiment les 22,9 ms de `x + x`, d'après les lignes `out=` ? La fiche (§1, « Ce que coûte un tenseur non contigu », et ses mesures repliées, à ouvrir maintenant) donne les éléments.

---

## Étape D · 📏 🔮 Les types numériques sur ton processeur (25 min)

*Fiche §2.*

**D1. 🔮 Ta prédiction.** `bench_dtypes.py` multiplie deux matrices de 1024 × 1024 dans chaque type (float64, float32, bfloat16, float16), et mesure la durée, le débit en GFLOP/s (milliards d'opérations en virgule flottante par seconde : un produit de matrices $n \times n$ en fait $2n^3$) et l'erreur relative par rapport au calcul en float64. **Avant de lancer** : sur **ta** VM, le produit en bfloat16 sera-t-il plus rapide ou plus lent qu'en float32 ? Et en float16 ?

**D2. La mesure.**

```bash
python bench_dtypes.py
```

Le script commence par afficher les jeux d'instructions de ton processeur (lus dans `/proc/cpuinfo`). **Mesures de référence** (machine de génération, 2 vCPU) :

```text
instruction sets: avx2=yes, avx512f=yes, avx512_vnni=yes, avx512_bf16=yes, amx_bf16=yes, avx512_fp16=yes

dtype           bytes/elem    matrix   time (ms)   GFLOP/s  rel. error
torch.float64            8     8.0 M        22.5      95.2     0.0e+00
torch.float32            4     4.0 M        10.0     215.7     5.5e-07
torch.bfloat16           2     2.0 M         2.0    1072.0     3.6e-03
torch.float16            2     2.0 M         8.1     263.6     5.1e-04

Adding 0.1 ten thousand times, one addition at a time (exact result: 1000):
  torch.float32    999.903
  torch.bfloat16   32
  torch.float16    256
```

Et la même machine **sans** ses instructions bfloat16 et float16. Les variables d'environnement `ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI` et `MKL_ENABLE_INSTRUCTIONS=AVX512` interdisent aux deux bibliothèques de calcul de PyTorch sur CPU, oneDNN (la bibliothèque d'Intel pour les réseaux de neurones) et MKL (§1), d'utiliser des instructions plus récentes que celles d'un processeur AVX-512 avec VNNI (des instructions de produits d'entiers, fiche §2), comme le tien ; ISA (*Instruction Set Architecture*) désigne le jeu d'instructions d'un processeur :

```text
dtype           bytes/elem    matrix   time (ms)   GFLOP/s  rel. error
torch.float64            8     8.0 M        16.2     133.0     0.0e+00
torch.float32            4     4.0 M         8.1     263.8     5.5e-07
torch.bfloat16           2     2.0 M        38.8      55.3     3.6e-03
torch.float16            2     2.0 M      3435.5       0.6     5.1e-04
```

Sur ta VM, la ligne float16 peut prendre plusieurs secondes par produit : c'est normal, et c'est la mesure la plus instructive du lab. Recopie tes chiffres dans le tableau de ta feuille.

**D3. Conclure.** Réponds dans ta feuille : (a) qu'est-ce qui décide de la vitesse d'un type numérique sur un CPU ? (b) Pourquoi l'addition répétée de 0,1 s'arrête-t-elle à 256 en float16 et à 32 en bfloat16 ? (c) Quel type choisirais-tu pour **servir** un modèle sur ta VM, et pour l'**entraîner** sur la T4 de Kaggle (fiche §2, 🚀) ?

---

## Étape E · 📏 🔮 Ce que garde l'autograd (15 min)

*Fiche §3.*

**E1. 🔮 Ta prédiction.** `bench_inference.py` fait passer un lot (*batch*) dans un réseau dense de 6,3 millions de paramètres de trois façons : avec l'autograd actif, sous `torch.no_grad()`, sous `torch.inference_mode()`. Il mesure la durée et la taille des activations que l'autograd garde pour une éventuelle passe arrière (avec un outil fourni, `saved_activation_bytes`, qui additionne les tenseurs que chaque opération met de côté). **Avant de lancer** : (1) laquelle des trois façons est la plus rapide, et de combien ? (2) Combien de Mio d'activations sont gardés avec l'autograd actif, pour un lot de 256, puis de 1024 exemples ?

**E2. La mesure.**

```bash
python bench_inference.py
```

**Mesures de référence** (machine de génération) :

```text
MLP with 6,316,042 parameters (24.1 MiB in float32)

 batch  forward pass             time (ms)   activations kept
   256  autograd on                  16.06            9.0 MiB
   256  torch.no_grad()              14.51            0.0 MiB
   256  torch.inference_mode()       14.91            0.0 MiB
  1024  autograd on                  53.56           36.0 MiB
  1024  torch.no_grad()              56.21            0.0 MiB
  1024  torch.inference_mode()       54.24            0.0 MiB
```

**E3. Conclure.** Réponds dans ta feuille : (a) que gagne-t-on vraiment avec `no_grad` sur ce réseau, la vitesse ou la mémoire ? (b) Retrouve les 9,0 Mio par le calcul : quelles activations l'autograd garde-t-il (indice : une `Linear` garde son entrée, une `GELU` aussi) ? Pourquoi l'entrée du réseau en fait-elle partie, alors qu'elle n'a pas besoin de gradient ? (c) Pourquoi ces octets sont-ils multipliés par 4 quand le lot passe de 256 à 1024 ?

---

## Étape F · Regarder dans un réseau avec tes hooks (25 min)

*Fiche §5 et §6 · Il te faut les katas P07.10 et P07.11 réussis : `python -m pytest modules/P07_pytorch_capot/tests/test_activations.py modules/P07_pytorch_capot/tests/test_count_params.py -q` (depuis la racine du dépôt).*

**F1. Le script.** Lis `inspect_mlp.py`. Il importe **tes** katas (depuis `../katas`), puis, sur un petit réseau à deux couches cachées et des données synthétiques à trois classes :
- compte ses paramètres et sa taille avec `count_parameters`, `model_size_bytes` et `parameters_by_child` ;
- pose un hook sur chaque matrice de poids (`p.register_hook`) pour noter la norme de son gradient ;
- enregistre les activations après les deux ReLU avec ton `ActivationRecorder`, pendant la passe avant ;
- fait tout cela deux fois : avec l'initialisation par défaut, puis avec le biais de la deuxième couche mis à −2.

**F2. 🔮 Ta prédiction.** Avec un biais de −2 sur la couche `2`, quelle part des sorties de la ReLU `3` sera nulle (environ 0,5 ? 0,9 ? 1,0 ?), et que vaudront les gradients des poids ?

**F3. La mesure.**

```bash
python inspect_mlp.py
```

**Résultat attendu** (sortie réelle, avec les katas de référence) :

```text
5,699 parameters, 22,796 bytes
by child: {'0': 1344, '1': 0, '2': 4160, '3': 0, '4': 195}

--- default initialization
loss 1.084
activations after layer 1: mean 0.232, std 0.353, zero fraction 0.51
activations after layer 3: mean 0.098, std 0.150, zero fraction 0.52
gradient norm of 4.weight  0.1929
gradient norm of 2.weight  0.1270
gradient norm of 0.weight  0.0500

--- bias of layer 2 set to -2
loss 1.098
activations after layer 1: mean 0.232, std 0.353, zero fraction 0.51
activations after layer 3: mean 0.000, std 0.000, zero fraction 1.00
gradient norm of 4.weight  0.0000
gradient norm of 2.weight  0.0000
gradient norm of 0.weight  0.0000
```

**F4. Conclure.** Réponds dans ta feuille : (a) d'où viennent les 22 796 octets (trois nombres suffisent) ? (b) Pourquoi les normes de gradient s'affichent-elles dans l'ordre `4`, `2`, `0` ? (c) Avec le biais à −2, pourquoi **tous** les gradients sont-ils nuls, même ceux de la couche `0`, qui n'a rien de mauvais ? (d) La loss vaut 1,098 : à quel nombre simple correspond-elle, et qu'est-ce que cela dit des prédictions du réseau ?

---

## Nettoyage

Rien à arrêter : le lab ne lance aucun service et ne garde aucun gros fichier. PyTorch reste installé : tous les modules suivants s'en servent.
