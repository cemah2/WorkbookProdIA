# P19 · Lab — Tes kernels Triton, du CPU à une T4 (exercices P19.3, P19.4 et P19.8)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` (étapes A à E, G) ; 🚀 un notebook Kaggle « GPU T4 x2 » (étape F) |
| **Durée** | 1 h 55 de travail : 1 h 10 sur `dev` (le plus long calcul : 30 s pour l'étape B, 30 s pour l'étape C), 40 min sur Kaggle (environ 15 min de GPU, estimation), 5 min de rapport |
| **Ce qui change** | ton environnement Python : le paquet `triton` (3.6.0, environ 640 Mo installé) ; deux caches, que l'étape G montre : celui de Triton (`~/.triton/cache`, quelques dizaines de Mo) et celui de `torch.compile` (`/tmp/torchinductor_<ton nom>`, une centaine de Mo) |
| **Prérequis** | la fiche ; P19.5 réussi avant l'étape B (partie 3), les trois katas réussis avant l'étape D et avant Kaggle |
| **Snapshot conseillé** | non : rien n'est installé hors de ton environnement Python |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération : **2 vCPU** (Xeon à 2,8 GHz), sans GPU. Les étapes A à E tournent sur le CPU : l'interpréteur de Triton exécute tes kernels, et son compilateur les traduit pour une T4 sans en avoir une. Les registres, les instructions et les sorties de l'interpréteur seront identiques chez toi ; les durées de l'étape C dépendent de ta VM (12 vCPU : `torch.get_num_threads()` le dit).

Le chemin du lab :

```mermaid
flowchart LR
  A["A · préparer"] --> B["B · l'interpréteur"]
  B --> C["C · fusionner<br>sur le CPU<br>(P19.3)"]
  C --> D["D · compiler<br>pour une T4,<br>sans T4"]
  D --> E["E · lire<br>du CUDA<br>(P19.4)"]
  E --> F["F · 🚀 Kaggle<br>🔮 P19.8"]
  F --> G["G · rapport,<br>nettoyage"]
```

---

## Étape A · Préparer (10 min)

**A1. Le kit et le paquet.** Depuis la racine du dépôt, sur `dev`, avec ton environnement activé :

```bash
python tools/start_module.py P19                 # katas, feuille de réponses et kit du lab
uv pip install -r requirements.txt               # nouveau : triton 3.6.0 (P19)
python -c "import triton; print(triton.__version__)"
```

`triton` est le langage et le compilateur de la fiche (§3). La roue de PyTorch pour GPU l'installe d'office ; la roue pour CPU de ta VM, non : `requirements.txt` ajoute la version que PyTorch 2.11 attend (3.6.0, sous licence MIT, sans dépendance). Elle contient aussi deux outils de NVIDIA dont l'étape D se sert : `ptxas` (du PTX au binaire du GPU) et `cuobjdump` (qui affiche ce binaire).

```text
3.6.0
```

**A2. Tes katas.** Le kit les importe ; leurs tests doivent passer, dans l'interpréteur :

```bash
python -m pytest modules/P19_kernels_gpu/tests -q
```

Résultat attendu, une fois les trois katas faits : `67 passed` en quelques secondes. Tant qu'il reste des ⏳, fais au moins P19.5 avant l'étape B.

**A3. Le dossier du lab.** Toutes les commandes suivantes se lancent depuis `mon_travail/P19_kernels_gpu/lab/` (`ls -1` liste un nom par ligne) :

```bash
cd mon_travail/P19_kernels_gpu/lab
ls -1
```

```text
RAPPORT_KAGGLE.md
bench_matmul.py
bench_softmax.py
cuda
fusion.py
inspect_kernel.py
interpreter_demo.py
run_cuda.py
```

---

## Étape B · L'interpréteur : qui calcule quoi (10 min, plus 30 s de calcul)

```bash
python interpreter_demo.py
```

Le script pose `TRITON_INTERPRET=1` avant d'importer Triton, puis : (1) lance un kernel où chaque programme écrit son numéro dans son bloc, en affichant ses indices et son masque ; (2) charge 3 valeurs dans un bloc de 8, avec `other=-1.0` ; (3) chronomètre **ton** `add` (P19.5) sur $2^{20}$ valeurs avec trois tailles de bloc.

<details>
<summary>Référence (machine de génération)</summary>

```text
torch 2.11.0+cpu, triton 3.6.0, TRITON_INTERPRET=1

1. Who computes what: 10 elements, blocks of 4
  grid = (cdiv(10, 4),) = (3,)
  program [0]: offsets [0 1 2 3], mask [ True  True  True  True]
  program [1]: offsets [4 5 6 7], mask [ True  True  True  True]
  program [2]: offsets [ 8  9 10 11], mask [ True  True False False]
  out = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2]

2. A masked load: 3 values, a block of 8
  out = [10.0, 20.0, 30.0, -1.0, -1.0, -1.0, -1.0, -1.0]

3. Speed: YOUR add (P19.5) on 2**20 float32 values, interpreted
  torch x + y :     0.44 ms
  add, block_size=   64 : 16384 programs,   7081.2 ms,  15950 x torch
  add, block_size= 1024 :  1024 programs,    496.3 ms,   1118 x torch
  add, block_size=16384 :    64 programs,     82.6 ms,    186 x torch
```

</details>

**Comment vérifier** : le programme 2 a un masque `[True True False False]`, et `out` vaut `[0, 0, 0, 0, 1, 1, 1, 1, 2, 2]` ; dans la partie 2, les cinq places masquées valent `-1.0`. Dans la partie 3, le temps croît avec le nombre de programmes : l'interpréteur les exécute un par un, en Python. Si ton `add` diffère de `x + y`, le script le dit et s'arrête : refais passer les tests de P19.5.

---

## Étape C · Fusionner sur le CPU (15 min, plus 30 s de calcul ; P19.3)

**C1. Qui est limité par quoi, ici ?**

```bash
python fusion.py --bound
```

Quatre opérations d'un seul tenseur (la copie, `x + 1`, l'exponentielle, la GELU), sur $2^{16}$ valeurs (256 Ko, dans les caches du processeur) puis sur $2^{26}$ (256 Mo, en mémoire) ; nanosecondes par valeur et débit (4 octets lus et 4 écrits par valeur), la meilleure de nombreuses mesures.

<details>
<summary>Référence (machine de génération, 2 threads)</summary>

```text
torch 2.11.0+cpu, CPU (2 CPU threads), float32
operation               n = 2**16              n = 2**26
                   ns/value  GB/s         ns/value  GB/s
copy                 0.07   121.8           0.24    33.1
x + 1                0.08    97.7           0.26    31.0
exp                  0.09    85.3           0.24    33.8
gelu                 0.80     9.9           0.82     9.8
```

</details>

**Comment vérifier** : la copie, `x + 1` et l'exponentielle sont environ trois fois plus lentes par valeur sur le grand tenseur (limitées par la mémoire) ; la GELU coûte la même chose aux deux tailles (limitée par le calcul, sur ce CPU). Avec 12 vCPU, tes débits seront plus hauts, et la GELU peut devenir limitée par la mémoire ; regarde le **rapport** entre les deux colonnes. Si une ligne est aberrante (une valeur dix fois plus grande que les autres), un autre programme occupait le CPU : relance.

**C2. Eager contre `torch.compile`.**

```bash
python fusion.py
```

Trois fonctions d'un tenseur de 4 096 × 4 096 en float32 : `bias_gelu` (deux opérations en eager), `softmax_naive` (cinq opérations), `softmax` (`torch.softmax`, une seule). Chacune est compilée (la première compilation prend une quinzaine de secondes), vérifiée (`max gap` : l'écart avec la version eager), puis chronométrée.

<details>
<summary>Référence (machine de génération, 2 threads)</summary>

```text
torch 2.11.0+cpu, CPU (2 CPU threads), x (4096, 4096) torch.float32
useful traffic: 134 MB per call

function       eager (ms) compiled (ms) speed-up useful GB/s eager compiled
bias_gelu           47.17         44.66     1.1x               2.8      3.0   (compiled in 14 s, max gap 2.4e-07)
softmax_naive       56.79         21.11     2.7x               2.4      6.4   (compiled in 0 s, max gap 3.7e-09)
softmax             20.64         22.96     0.9x               6.5      5.8   (compiled in 0 s, max gap 9.3e-10)
```

Une première exécution avait donné 35 ms compilé pour `bias_gelu` (1,3x) : sur une machine virtuelle partagée, deux mesures diffèrent facilement de 20 % (P09 §6). La première fonction compilée paie l'initialisation de `torch.compile` (une quinzaine de secondes à chaque lancement du script) ; les suivantes compilent en moins d'une seconde.

</details>

**C3. Le code généré.** Le C++ que TorchInductor a écrit pour chacune des deux premières fonctions :

```bash
python fusion.py --show-code bias_gelu
python fusion.py --show-code softmax_naive
```

Pour `bias_gelu`, la fiche (§6) commente la boucle : un chargement de `x` et de `bias`, toute la GELU dans des variables locales, un seul `store`. En tête de chaque fonction, `#pragma omp parallel` et `#pragma omp for` sont des directives d'**OpenMP**, la bibliothèque qui répartit une boucle sur les cœurs du CPU (ici, les lignes sur 2 threads). Pour `softmax_naive`, réponds à la question 3 de P19.3 : cherche les `loadu(in_ptr0 …` (les lectures de `x`) et la variable qui garde les exponentielles d'une ligne.

<details>
<summary>Référence (machine de génération) : les lignes à trouver</summary>

```text
            std::unique_ptr<float []> buf_local_buffer_data_0 = std::make_unique<float []>(4096L);
            float* local_buffer_data_0 = buf_local_buffer_data_0.get();
            for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(4096L); x0+=static_cast<int64_t>(1L))
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 4096L*x0), static_cast<int64_t>(16));
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 4096L*x0), static_cast<int64_t>(16));
                                tmp4.store(local_buffer_data_0 + static_cast<int64_t>(x1));
                            auto tmp0 = at::vec::Vectorized<float>::loadu(local_buffer_data_0 + static_cast<int64_t>(x1), static_cast<int64_t>(16));
```

(Ces lignes sont extraites, dans l'ordre, des 73 lignes affichées.)

</details>

---

## Étape D · Compiler pour une T4, sans T4 (20 min)

`inspect_kernel.py` compile **tes** kernels pour une T4 (sm75) avec le compilateur de Triton, qui tourne sur le CPU, puis lit le rapport de `ptxas` et le binaire. Il suppose ce que le lanceur verrait d'ordinaire sur un GPU : des tenseurs alignés, des tailles multiples de 16, des matrices contiguës (fiche §3).

**D1. Le bilan de tes cinq kernels.**

```bash
python inspect_kernel.py
```

<details>
<summary>Référence (machine de génération, kernels de référence)</summary>

```text
Triton 3.6.0, target sm_75, float32
kernel           constexprs                           warps threads registers spills shared (bytes)
add              BLOCK_SIZE=1024                          4     128        26      0              0
bias_gelu        BLOCK_SIZE=1024                          4     128        28      0              0
softmax          BLOCK_SIZE=1024                          4     128        23      0             16
online_softmax   BLOCK_SIZE=1024                          4     128        30      0             16
matmul           BLOCK_M=32, BLOCK_N=32, BLOCK_K=32       4     128        64      0           8192
```

Tes kernels peuvent prendre quelques registres de plus ou de moins s'ils sont écrits autrement ; aucun ne doit déverser (`spills` à 0).

</details>

**Comment vérifier** : cinq lignes, sans erreur de compilation. Une erreur ici, alors que les tests passent dans l'interpréteur, vient souvent d'une variable globale ordinaire ou d'un `if` sur un bloc (fiche §3, pièges).

**D2. De Python au SASS, pour ton `add_kernel`.** Les trois étages de la chaîne de compilation (fiche §3) :

```bash
python inspect_kernel.py add --show ttir
python inspect_kernel.py add --show ptx --lines 60
python inspect_kernel.py add --show sass
```

Dans la TTIR, retrouve chaque ligne de ton kernel (`tt.get_program_id`, `tt.make_range`, `tt.load`, `arith.addf`, `tt.store`). Dans le SASS, ce qu'exécute un thread de la T4 :

<details>
<summary>Référence (machine de génération) : le SASS de add, 44 lignes</summary>

```text
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0050*/                   S2R R3, SR_CTAID.X ;
        /*0110*/                   ISETP.GE.AND P0, PT, R0, c[0x0][0x178], PT ;
        /*0120*/                   ISETP.GE.AND P1, PT, R2, c[0x0][0x178], PT ;
        /*0140*/              @!P0 LDG.E.128.SYS R8, [R2] ;
        /*0150*/              @!P0 LDG.E.128.SYS R16, [R4] ;
        /*0160*/              @!P1 LDG.E.128.SYS R12, [R2+0x800] ;
        /*0170*/              @!P1 LDG.E.128.SYS R20, [R4+0x800] ;
        /*0190*/                   FADD R8, R16, R8 ;
        /*0200*/              @!P0 STG.E.128.SYS [R6], R8 ;
        /*0230*/                   STG.E.128.SYS [R6+0x800], R12 ;
        /*0240*/                   EXIT ;
```

(Lignes choisies.) `SR_TID.X` est le numéro du thread dans son bloc, `SR_CTAID.X` celui du bloc, c'est-à-dire ton `tl.program_id(0)`. `ISETP.GE.AND` compare un indice à `n_elements` (le paramètre rangé en `c[0x0][0x178]`) et met le résultat dans un prédicat `P0` ou `P1`, vrai quand l'indice **dépasse** : c'est l'inverse de ton masque, d'où le `!` de `@!P0 LDG.E.128`, qui charge 16 octets (4 float32) seulement si le prédicat est faux, c'est-à-dire si ton masque est vrai ; chaque thread fait 2 chargements de 4 valeurs par tenseur ($1\,024 / 128 = 8$ valeurs par thread), 8 additions (`FADD`), 2 écritures de 16 octets (`STG.E.128`).

</details>

**D3. Ce que change l'alignement.** Sans les indications du lanceur, le même kernel :

```bash
python inspect_kernel.py add --count
python inspect_kernel.py add --unaligned --count
```

<details>
<summary>Référence (machine de génération)</summary>

```text
add              BLOCK_SIZE=1024                          4     128        26      0              0
  SASS: CS2R x8, FADD x8, LDG.E.128.SYS x4, IMAD.WIDE x3, MOV x2, S2R x2, ISETP.GE.AND x2, STG.E.128.SYS x2
  arithmetic: FADD x8
add              BLOCK_SIZE=1024                          4     128        30      0              0
  SASS: LDG.E.SYS x16, ISETP.GE.AND x9, FADD x8, STG.E.SYS x8, CS2R x7, LOP3.LUT x7, IMAD.WIDE x6, NOP x6
  arithmetic: FADD x8
```

Seize chargements de 4 octets au lieu de quatre de 16 : la même quantité de données, en quatre fois plus d'instructions et de requêtes à la mémoire.

</details>

**D4. Le produit de matrices : Tensor Cores ou pas ?** Compte les instructions de calcul de ton `matmul_kernel`, en float32 et en float16 pour une T4, puis en float16 pour une A100 (sm80) :

```bash
python inspect_kernel.py matmul --count
python inspect_kernel.py matmul --fp16 --count
python inspect_kernel.py matmul --fp16 --arch 80 --count
```

<details>
<summary>Référence (machine de génération)</summary>

```text
matmul           BLOCK_M=32, BLOCK_N=32, BLOCK_K=32       4     128        64      0           8192
  SASS: FFMA x256, LDS.U.64 x32, LDS.U.128 x32, CS2R x16, LOP3.LUT x10, FSEL x8, SHFL.IDX x8, SEL x8
  arithmetic: FFMA x256
matmul           BLOCK_M=32, BLOCK_N=32, BLOCK_K=32       4     128       166      0           4096
  SASS: FFMA x256, LDS.U.128 x32, LDS.U.64 x32, LOP3.LUT x17, HADD2.F32 x16, MOV x9, SHF.L.U32 x9, F2F.F16.F32 x8
  arithmetic: FFMA x256, HADD2.F32 x16
matmul           BLOCK_M=32, BLOCK_N=32, BLOCK_K=32       4     128        46      0           8192
  SASS: LOP3.LUT x29, SEL x18, NOP x14, IMAD x12, ISETP.GE.AND x11, IMAD.MOV.U32 x10, LDS x10, LEA x9
  arithmetic: HMMA.16816.F32 x4
```

Pour la T4, en float32 comme en float16 : 256 `FFMA` par thread et par tuile ($32 \times 32 \times 32 / 128$), sur les cœurs CUDA ; les `LDS` lisent les tuiles dans la mémoire partagée. Pour l'A100 : 4 `HMMA.16816` par warp, sur les Tensor Cores (fiche §5).

</details>

Note dans ta feuille (P19.7) ce que tu vois, et ce que tu en prédis pour `bench_matmul.py` à l'étape F.

**D5. Registres et taille des tuiles.** Essaie des tuiles plus grandes, puis plus de warps :

```bash
python inspect_kernel.py matmul --fp16 --block 64 64 32
python inspect_kernel.py matmul --fp16 --block 128 128 32
python inspect_kernel.py matmul --fp16 --block 64 64 32 --warps 8
python inspect_kernel.py softmax --block 16384
python inspect_kernel.py softmax --block 65536
python inspect_kernel.py softmax --block 65536 --warps 16
```

<details>
<summary>Référence (machine de génération) : les dernières lignes</summary>

```text
matmul           BLOCK_M=64, BLOCK_N=64, BLOCK_K=32       4     128       255    456           8192
matmul           BLOCK_M=128, BLOCK_N=128, BLOCK_K=32     4     128        64  16120          16384
matmul           BLOCK_M=64, BLOCK_N=64, BLOCK_K=32       8     256       190      0           8192
softmax          BLOCK_SIZE=16384                         4     128       168      0             16
softmax          BLOCK_SIZE=65536                         4     128        64   5996             16
softmax          BLOCK_SIZE=65536                        16     512       128    304             64
```

</details>

**Comment vérifier** : tu sais dire, pour chaque ligne, si le kernel déverse, et ce qui l'éviterait (fiche §1 et §4). Ces nombres servent à P19.1.

---

## Étape E · Lire du CUDA (15 min ; P19.4)

Les trois fichiers de `cuda/` sont des kernels CUDA courts et commentés, les équivalents de tes trois katas : `vector_add.cu`, `softmax_rows.cu`, `matmul_tiled.cu`. Ta VM n'a ni GPU ni `nvcc` : ici, on les **lit** ; l'étape F les compile et les exécute sur Kaggle. Pour repérer la mémoire partagée et les barrières :

```bash
grep -n "__syncthreads\|__shared__" cuda/*.cu
```

```text
cuda/matmul_tiled.cu:14:    __shared__ float As[TILE][TILE];  // a tile of A, shared by the 256 threads of the block
cuda/matmul_tiled.cu:15:    __shared__ float Bs[TILE][TILE];  // a tile of B
cuda/matmul_tiled.cu:25:        __syncthreads();  // the two tiles are complete
cuda/matmul_tiled.cu:27:        __syncthreads();  // everyone is done with these tiles before the next ones are copied
cuda/softmax_rows.cu:3:// The 256 threads of a block share a small array in shared memory (__shared__) to combine
cuda/softmax_rows.cu:4:// their partial results; __syncthreads() waits until every thread of the block has arrived.
cuda/softmax_rows.cu:14:    __shared__ float scratch[THREADS];  // one value per thread, shared by the block
cuda/softmax_rows.cu:23:    __syncthreads();
cuda/softmax_rows.cu:27:        __syncthreads();
cuda/softmax_rows.cu:30:    __syncthreads();  // every thread has read scratch[0] before it is overwritten
cuda/softmax_rows.cu:36:    __syncthreads();
cuda/softmax_rows.cu:39:        __syncthreads();
```

Ouvre les trois fichiers (`less cuda/softmax_rows.cu`, ou ton éditeur) et réponds à P19.4 dans ta feuille. Chaque fichier se termine par une fonction `launch_…` marquée `extern "C"` : c'est elle que `run_cuda.py` appellera depuis Python, avec les adresses des tenseurs de PyTorch.

**Comment vérifier** : pour chaque `__syncthreads()` de `matmul_tiled.cu`, tu sais dire quel thread pourrait lire ou écrire trop tôt sans lui.

---

## Étape F · 🚀 Sur une T4 de Kaggle (40 min ; 🔮 P19.8)

> 🚀 **GPU** — Un notebook Kaggle, réglage *Accelerator* : « GPU T4 x2 » (les scripts n'en utilisent qu'une), *Internet* : activé (pour cloner le dépôt). Quota : environ 30 h de GPU par semaine. Le GPU et Internet demandent un compte vérifié par téléphone. Résultats : **à valider sur Kaggle** (la machine de génération n'a pas de GPU : aucune mesure de référence).

**F1. Le dépôt et tes katas.** Dans une cellule (`!` lance une commande du système ; `%cd` change de dossier) :

```text
!git clone --depth 1 https://github.com/cemah2/WorkbookProdIA.git
%cd WorkbookProdIA
!python tools/start_module.py P19
!python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name())"
```

N'installe **pas** `triton` sur Kaggle : celui de son PyTorch pour GPU est le bon (sa version s'affiche ; une autre que 3.6 convient pour ce lab). Puis remplace les squelettes par **tes** katas, une cellule par fichier, qui commence par la commande magique `%%writefile` (elle écrit la suite de la cellule dans un fichier), suivie du contenu de ton fichier :

```text
%%writefile mon_travail/P19_kernels_gpu/katas/elementwise.py
(colle ici ton fichier)
```

Même chose pour `softmax.py` et `matmul.py`. Sur le GPU, tes kernels sont **compilés** (plus d'interpréteur) :

```text
!python -m pytest modules/P19_kernels_gpu/tests -q -p no:cacheprovider
```

Si `pytest` manque, ou si une erreur parle de `hookimpl` ou de `wrapper` (un pytest plus ancien que la version 8), installe-le d'abord : `!pip install -U pytest`.

**Comment vérifier** : `67 passed`. Un test qui passait dans l'interpréteur et échoue ici : note-le dans `RAPPORT_KAGGLE.md` (souvent un masque oublié, que l'interpréteur ne signalait pas toujours).

**F2. Les kernels CUDA.**

```text
%cd mon_travail/P19_kernels_gpu/lab
!python run_cuda.py
```

`run_cuda.py` compile chaque fichier de `cuda/` avec `nvcc` pour le GPU présent (`-arch=sm_75`), affiche les registres et la mémoire partagée, compare au résultat de PyTorch (`OK`), puis chronomètre. Compare les registres de `ptxas` avec ceux de tes kernels Triton (étape D).

**F3. 🔮 P19.8 : ton softmax contre PyTorch.** **Avant de lancer**, tes quatre prédictions (P19.8) doivent être écrites : fais-le sur `dev`, dans ta feuille (`06_mes_reponses.md`) et dans `RAPPORT_KAGGLE.md`, avant d'ouvrir Kaggle ; recopie-les aussi dans une cellule de texte du notebook (*+ Markdown*), au-dessus de la commande. Puis :

```text
!python bench_softmax.py
!python bench_softmax.py --dtype float16
```

Six méthodes, de 256 à 16 384 colonnes : `naive`, `compiled`, `torch`, ton `fused`, ton `softmax_kernel` lancé avec plus de warps pour les longues lignes (`fused_w`), ton `online`. Deux tableaux : le temps en microsecondes et la bande passante utile en Go/s. Sans GPU, `python bench_softmax.py --smoke` vérifie seulement le script sur `dev`, avec l'interpréteur.

**F4. Le produit de matrices contre cuBLAS.**

```text
!python bench_matmul.py
!python bench_matmul.py --dtype float32
```

`torch.matmul` (cuBLAS) et ton `matmul_kernel` avec cinq configurations (tuiles et warps), en TFLOPS, pour des matrices de 1 024, 2 048 et 4 096. Compare à ta prédiction de l'étape D : d'après le P19.2, ton kernel reste sous les 8,1 TFLOPS des cœurs CUDA dans les deux types, et cuBLAS en float16 doit les dépasser nettement grâce aux Tensor Cores.

**F5. Le code Triton de `torch.compile`.**

```text
!python fusion.py
!python fusion.py --show-code softmax_naive
```

Les mêmes trois fonctions qu'à l'étape C, sur la T4 ; puis le kernel Triton que TorchInductor a écrit pour le softmax en cinq opérations. Retrouve-y ce que décrit la fiche (§6) : `@triton.jit`, `tl.program_id`, un masque, des réductions.

**F6. Garder les sorties.** Le dossier de travail se vide à la fin de la session : avant de fermer le notebook, copie les sorties de F1 à F5 (sélectionne-les dans les cellules) dans un fichier texte sur ton poste, ou télécharge le notebook entier (*File*, *Download notebook*). Le rapport se remplit ensuite sur `dev` (étape G).

---

## Étape G · Le rapport, puis le nettoyage (5 min)

Sur `dev`, remplis `mon_travail/P19_kernels_gpu/lab/RAPPORT_KAGGLE.md` (modèle fourni, où tes prédictions sont déjà écrites) avec les sorties gardées à l'étape F6, et réponds dans ta feuille aux questions de P19.8.

Les deux caches de ta VM :

```bash
du -sh ~/.triton/cache /tmp/torchinductor_$(whoami)
```

Ils se reconstruisent seuls (au prix de quelques secondes de compilation) ; si tu manques de place, `rm -rf ~/.triton/cache /tmp/torchinductor_$(whoami)` les efface. Le paquet `triton` peut rester installé : il ne coûte que de la place sur le disque.

> ⚠️ **Suppression** — `rm -rf` efface sans corbeille ni confirmation : vérifie les deux chemins avant d'appuyer sur Entrée (pas d'espace parasite, pas de `/` seul).
