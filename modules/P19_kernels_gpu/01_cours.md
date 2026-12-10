# P19 · Écrire des kernels GPU — fiche de cours

| | |
|---|---|
| **Durée** | 6 h : lecture 1 h 15, questions 1 h 10, katas 1 h 30, lab 1 h 55 (dont 45 min sur Kaggle et le 🔮), entretiens 10 min |
| **Métiers** | AI Research Engineer (R&D), ML Engineer orienté performance |
| **Quand** | après le chapitre **B4** de workbookIA (les LLM, LoRA), et après P09 et P17 |
| **Prérequis** | workbookIA ch. 17 (§17.8 : la softmax ; §17.9 : calculer sans débordement), ch. 24 (§24.7 : précision mixte et compilation), B3 (§203.10 : FlashAttention et la softmax en ligne), B4 (§204.8 : LoRA) ; workbookMaths M05a (§6 : les nombres flottants ; §8 : overflow et log-sum-exp), M04 (§7 : log-sum-exp), M09a (§3 : le produit matriciel), MB3 (§8 : la softmax en ligne ; §9 : calculer par blocs), MB4 (§2 : l'ordre des produits) ; P07 (§1 : stockage et pas d'un tenseur ; §2 : types et appareils), P09 (§1 : les kernels et l'asynchronisme du GPU ; §5 : `torch.compile` ; §6 : le roofline), P14 (§2 : compiler ; §3 : lire du C++), P17 (§4 : FlashAttention) |
| **Matériel** | 🖥️ la VM `dev` (CPU : l'interpréteur de Triton fait tourner tes kernels, et son compilateur les traduit pour une T4 sans GPU) ; 🚀 un notebook Kaggle (GPU T4) pour les mesures |

## Ce que tu sauras faire

1. **Décrire** ce qu'il y a dans un GPU NVIDIA (multiprocesseurs, warps, registres, mémoire partagée, cache L2, mémoire globale) et **calculer** combien de warps un kernel laisse tourner à la fois (§1).
2. **Dire** si une opération est limitée par la mémoire ou par le calcul, et **prévoir** ce qu'une fusion fera gagner, avant d'écrire une ligne de kernel (§2).
3. **Écrire** des kernels Triton (programmes, blocs, masques, `tl.load`, `tl.store`), les **tester** sur le CPU avec l'interpréteur, puis les **compiler** pour une T4 et lire ce que le compilateur en a fait (§3).
4. **Fusionner** une réduction : le softmax d'une ligne en un seul passage, puis le softmax en ligne, tuile par tuile, le cœur de FlashAttention ; le **mesurer** contre PyTorch sur une T4 (§4).
5. **Écrire** le produit de matrices par tuiles, **calculer** son trafic mémoire, et **expliquer** pourquoi il ne bat pas cuBLAS sur une T4 (§5).
6. **Lire** un kernel CUDA (threads, mémoire partagée, barrières) et le code qu'écrit `torch.compile` (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Un GPU est fait de dizaines de multiprocesseurs (40 sur une T4) ; chacun exécute des **warps**, des groupes de 32 threads qui font la même instruction en même temps, et passe d'un warp à l'autre pour cacher l'attente de la mémoire (§1).
2. Les mémoires vont de la plus rapide et petite (registres, mémoire partagée) à la plus lente et grande (mémoire globale, 16 Go à 320 Go/s sur une T4) ; un kernel rapide lit chaque octet de la mémoire globale le moins souvent possible (§1).
3. Une opération qui fait peu de calcul par octet lu (une addition, une GELU, un softmax) est **limitée par la mémoire** : seul un trafic plus petit l'accélère (§2).
4. **Fusionner**, c'est enchaîner plusieurs opérations dans un seul kernel sans écrire les résultats intermédiaires en mémoire globale ; le gain maximal se calcule en comptant les passages en mémoire (§2).
5. **Triton** écrit un kernel pour un **programme** qui traite un **bloc** de valeurs ; la grille dit combien de programmes, un **masque** protège les bords, `tl.load` et `tl.store` lisent et écrivent un bloc entier (§3).
6. Sans GPU, l'interpréteur de Triton (`TRITON_INTERPRET=1`) exécute les kernels sur le CPU, exacts mais des centaines à des milliers de fois plus lents ; le compilateur, lui, tourne sur le CPU et montre registres, mémoire partagée et instructions (§3).
7. Le softmax fusionné lit chaque ligne une fois et l'écrit une fois ; le softmax **en ligne** lit une ligne trop longue par tuiles en corrigeant une somme courante : c'est la brique de FlashAttention (§4).
8. Le produit de matrices **par tuiles** réutilise chaque tuile chargée pour beaucoup de multiplications : de plus grandes tuiles font moins de trafic, jusqu'à manquer de registres (§5).
9. Triton 3.6 n'emploie pas les Tensor Cores de la T4 (il le fait à partir des GPU Ampere) : sur une T4, cuBLAS gagne largement en float16 ; on écrit son propre produit de matrices pour le fusionner avec autre chose, pas pour battre cuBLAS (§5).
10. CUDA décrit **un thread**, Triton **un bloc** ; savoir lire les deux, et le code Triton que génère `torch.compile`, c'est savoir où passe le temps d'un modèle (§6).

Le chemin de ce module :

```mermaid
flowchart LR
  A["le GPU<br>SM, warps, mémoires<br>(§1)"] --> B["mémoire<br>ou calcul ?<br>fusionner (§2)"]
  B --> C["Triton<br>programmes, blocs,<br>masques (§3)"]
  C --> D["softmax fusionné,<br>puis en ligne<br>(§4)"]
  C --> E["produit de matrices<br>par tuiles<br>(§5)"]
  D --> F["lire CUDA et<br>torch.compile<br>(§6)"]
  E --> F
```

> 💡 **Lire les exemples qui tournent** — Les exemples de la fiche tournent sur le CPU de la VM `dev` : l'interpréteur de Triton exécute les kernels, et le compilateur de Triton produit le code d'une T4 sans en avoir une. Les sorties citées viennent de la machine de génération (2 vCPU, sans GPU) ; les mesures sur GPU, tu les feras toi-même sur Kaggle (lab, étape F), et c'est pour cela qu'aucune n'est citée ici.

---

## §1 · Ce qu'il y a dans un GPU : multiprocesseurs, warps, registres, mémoires

*Exercice : P19.1.*

**Pourquoi.** Un kernel n'est rapide que s'il occupe les milliers d'unités de calcul d'un GPU **et** s'il ne les fait pas attendre la mémoire. Pour écrire un kernel, ou seulement comprendre pourquoi l'un est lent, il faut savoir où tournent les threads, combien peuvent tourner à la fois, et d'où viennent les données.

> 🔗 **Pont** — P09 §1 : un **kernel** est une fonction exécutée sur le GPU par des milliers de threads, et le GPU est **asynchrone** (le CPU lui envoie des kernels sans attendre leur fin ; pour chronométrer, `torch.cuda.synchronize()`) ; P09 §3 : les générations de GPU (Turing pour la T4, Ampere pour l'A100) et la capacité de calcul ; P17 §4 : la mémoire principale (HBM ou GDDR6) et la mémoire rapide de chaque multiprocesseur (SRAM) ; P07 §2 : les Tensor Cores.

> 💡 **Intuition** — Une usine de 40 ateliers. Dans chaque atelier, des **équipes de 32 ouvriers** font toujours le même geste au même moment, chacun sur sa pièce. Chaque ouvrier a un petit établi personnel (ses **registres**) ; chaque atelier a une table commune (la **mémoire partagée**) ; toutes les pièces viennent d'un entrepôt lointain (la **mémoire globale**). Quand une équipe attend des pièces de l'entrepôt, le chef d'atelier fait travailler une autre équipe à sa place, sans perte de temps : plus il y a d'équipes prêtes, mieux l'attente est cachée. L'analogie a sa limite : dans une équipe, si la moitié des ouvriers doit faire un geste et l'autre moitié un autre (un `if`), l'équipe fait les deux gestes l'un après l'autre, chaque moitié attendant l'autre.

> 📖 **Définitions**
> - **Thread** : un fil d'exécution du kernel, avec ses propres registres. **Warp** : un groupe de 32 threads qui exécutent la même instruction en même temps, chacun sur ses données (le modèle **SIMT**, *single instruction, multiple threads*). Si les threads d'un warp prennent des branches différentes d'un `if`, le warp exécute les deux branches l'une après l'autre : c'est la **divergence**.
> - **Bloc de threads** (*thread block*, ou **CTA**, *cooperative thread array*) : un groupe de threads (jusqu'à 1 024) qui tournent sur un même multiprocesseur et peuvent partager sa mémoire partagée et se synchroniser. La **grille** : l'ensemble des blocs d'un lancement de kernel.
> - **Multiprocesseur** (**SM**, *streaming multiprocessor*) : une unité du GPU qui exécute des blocs ; elle contient des cœurs de calcul (64 cœurs float32 par SM sur une T4, les « cœurs CUDA »), des Tensor Cores (8 par SM sur une T4), des **registres** et la mémoire partagée. Un bloc reste sur son SM du début à la fin ; plusieurs blocs peuvent y tourner en même temps si les ressources suffisent.
> - **Registres** : la mémoire privée de chaque thread, la plus rapide ; une T4 a 65 536 registres de 32 bits par SM, et un thread en utilise au plus 255. Si un thread en demande plus, le compilateur en **déverse** (*spill*) une partie dans la mémoire locale, qui vit en réalité dans la lente mémoire globale.
> - **Mémoire partagée** (*shared memory*) : une petite mémoire rapide de chaque SM (jusqu'à 64 Ko sur une T4), partagée par les threads d'un bloc ; elle forme avec le **cache L1** un bloc de 96 Ko par SM.
> - **Cache L2** : 4 Mo sur une T4, partagés par tous les SM ; il garde les données lues récemment.
> - **Mémoire globale** : la mémoire principale du GPU (16 Go de GDDR6 sur une T4, 320 Go/s au plus), où vivent les tenseurs de PyTorch.
> - **Occupation** (*occupancy*) : le nombre de warps actifs sur un SM, divisé par le maximum (32 warps, soit 1 024 threads, par SM sur Turing). Plus il y a de warps prêts, mieux un SM cache l'attente de la mémoire ; mais un kernel qui fait beaucoup de travail par thread peut être rapide avec une occupation faible.

```mermaid
flowchart TB
  subgraph GPU["T4 : 40 SM, cache L2 de 4 Mo, mémoire globale de 16 Go (320 Go/s)"]
    subgraph SM1["un SM (×40)"]
      W["jusqu'à 32 warps de 32 threads<br>64 cœurs float32, 8 Tensor Cores"]
      R["65 536 registres de 32 bits<br>(au plus 255 par thread)"]
      S["L1 + mémoire partagée : 96 Ko<br>(partagée : 64 Ko au plus)"]
    end
    L2["cache L2 (4 Mo), partagé par les 40 SM"]
    G["mémoire globale GDDR6 : 16 Go, 320 Go/s"]
    SM1 --> L2 --> G
  end
```

Les chiffres de la T4, et d'où ils viennent :

| | T4 (Turing, capacité de calcul 7.5, notée sm75 ; puce TU104) | source |
|---|---|---|
| SM ; cœurs float32 ; Tensor Cores | 40 ; 2 560 ; 320 | fiche technique NVIDIA |
| fréquence maximale | 1 590 MHz | fiche produit NVIDIA |
| calcul float32 ; float16 (Tensor Cores) | 8,1 TFLOPS ; 65 TFLOPS | fiche technique NVIDIA |
| mémoire globale ; bande passante | 16 Go GDDR6 ; 320 Go/s | fiche technique NVIDIA |
| registres par SM ; par thread au plus | 65 536 ; 255 | guide de réglage Turing (NVIDIA) |
| warps par SM au plus ; blocs par SM au plus | 32 ; 16 | guide de réglage Turing |
| L1 + mémoire partagée par SM | 96 Ko, dont 64 Ko de partagée au plus | guide de réglage Turing |
| cache L2 | 4 Mo | puce TU104 |

Le compte se vérifie : 2 560 cœurs × 2 opérations (une multiplication et une addition par instruction FMA, *fused multiply-add*) × 1,59 GHz = 8,1 TFLOPS.

**Un exemple qui tourne : les registres d'un kernel, sans GPU.** Le compilateur de Triton tourne sur le CPU ; `inspect_kernel.py` (lab, étape D) compile **tes** kernels pour une T4 et lit le rapport de `ptxas`, l'outil de NVIDIA qui produit le binaire du GPU (machine de génération, avec les kernels de référence) :

```text
Triton 3.6.0, target sm_75, float32
kernel           constexprs                           warps threads registers spills shared (bytes)
add              BLOCK_SIZE=1024                          4     128        26      0              0
bias_gelu        BLOCK_SIZE=1024                          4     128        28      0              0
softmax          BLOCK_SIZE=1024                          4     128        23      0             16
online_softmax   BLOCK_SIZE=1024                          4     128        30      0             16
matmul           BLOCK_M=32, BLOCK_N=32, BLOCK_K=32       4     128        64      0           8192
```

Chaque ligne est un kernel : ses constantes de compilation (`constexprs`, les tailles de blocs, §3), 4 warps par programme (128 threads), les **registres par thread**, les octets **déversés** (*spills*), la mémoire partagée par bloc. Le même produit de matrices en float16, puis avec des tuiles plus grandes :

```text
matmul           BLOCK_M=32, BLOCK_N=32, BLOCK_K=32       4     128       166      0           4096
matmul           BLOCK_M=64, BLOCK_N=64, BLOCK_K=32       4     128       255    456           8192
matmul           BLOCK_M=128, BLOCK_N=128, BLOCK_K=32     4     128        64  16120          16384
matmul           BLOCK_M=64, BLOCK_N=64, BLOCK_K=32       8     256       190      0           8192
```

En float16, la même tuile de 32 × 32 prend 166 registres au lieu de 64 : sur une T4, Triton convertit les valeurs en float32 avant de les multiplier (§5), et ces conversions occupent des registres. Avec des tuiles de 64 × 64 et 4 warps, chaque thread voudrait plus de 255 registres : `ptxas` en déverse 456 octets. Avec 8 warps, la même tuile se répartit sur deux fois plus de threads, et tient en 190 registres. Avec 128 × 128 et 4 warps, le compilateur abandonne les registres et déverse 16 Ko par thread : un kernel lent à coup sûr.

**L'occupation, à la main.** Le premier produit de matrices en float16 : 166 registres × 128 threads = 21 248 registres par bloc ; un SM en a 65 536, il loge donc 3 blocs (3 × 21 248 = 63 744), soit 12 warps sur 32 : 37,5 % d'occupation. Pour `add` : 26 × 128 = 3 328 registres par bloc ; ce ne sont plus les registres qui limitent, mais le plafond de 32 warps par SM : 8 blocs de 4 warps, 100 %. Le vrai calcul arrondit les registres par paquets (le guide de NVIDIA et son calculateur d'occupation le détaillent) ; l'ordre de grandeur suffit pour raisonner.

> ✅ **Comment vérifier** — Sans GPU : `inspect_kernel.py` (registres, déversements, mémoire partagée de tes kernels). Sur un GPU : `torch.cuda.get_device_properties(0)` donne le nombre de SM (`multi_processor_count`) et la mémoire ; **Nsight Compute** (`ncu`, le profileur de kernels de NVIDIA) mesure l'occupation atteinte, la bande passante et le débit de calcul de chaque kernel.

> ⚠️ **Pièges**
> - **Des blocs qui ne sont pas des multiples de 32 threads** : un bloc de 100 threads occupe 4 warps, dont le dernier n'a que 4 threads utiles.
> - **Des déversements** (`spills` non nul) : chaque accès à une valeur déversée part en mémoire globale. Remède : de plus petites tuiles, ou plus de warps par programme (le travail se répartit sur plus de threads).
> - **Viser 100 % d'occupation à tout prix** : l'occupation cache l'attente de la mémoire, elle ne crée pas de calcul. Les produits de matrices rapides tournent souvent à 25 ou 50 %, avec beaucoup de travail par thread.
> - **La divergence** : un `if` qui sépare les threads d'un même warp les fait travailler chacun son tour ; un `if` qui coupe entre deux warps ne coûte rien.

> 🏭 **En entreprise** — Le profileur d'abord : **Nsight Systems** (`nsys`, la chronologie de tout un programme : quels kernels, combien de temps, les trous) dit quel kernel compte ; **Nsight Compute** dit pourquoi il est lent. Un entretien R&D demande souvent de dessiner cette hiérarchie et de dire « limité par la mémoire ou par le calcul ? » pour un kernel donné (§2) ; les chiffres d'une H100 ou d'une B200 changent, la hiérarchie reste.

---

## §2 · Limité par la mémoire ou par le calcul ; ce que rapporte une fusion

*Exercices : P19.2, P19.3, P19.9.*

**Pourquoi.** Avant d'écrire un kernel, il faut savoir ce qui le limitera. Une addition de deux tenseurs fait une opération pour 12 octets lus et écrits : aucune astuce de calcul ne l'accélérera, seule une **réduction du trafic** le peut. Et le moyen le plus courant de réduire le trafic, c'est de **fusionner** des opérations.

> 🔗 **Pont** — P09 §6 : l'**intensité arithmétique** (FLOP par octet) et le roofline ; sur la machine de génération (2 threads), le **point d'équilibre** mesuré était 7,2 FLOP/octet ; P09 §5 : `torch.compile` fusionne les opérations élément par élément ; workbookIA B4, §204.8 et workbookMaths MB4, §2 : la branche de LoRA, $\mathbf{B}(\mathbf{A}\mathbf{x})$, calculée dans cet ordre.

> 💡 **Intuition** — Un cuisinier très rapide, et un frigo au sous-sol. Si la recette lui fait remonter un ingrédient, faire un geste, redescendre le ranger, puis remonter le chercher pour le geste suivant, il passe son temps dans l'escalier : la cuisine est **limitée par la mémoire**. Fusionner, c'est remonter les ingrédients une fois et enchaîner tous les gestes sur le plan de travail (les registres). L'analogie a sa limite : le plan de travail est petit. Fusionner trop d'étapes qui gardent chacune beaucoup de valeurs déborde les registres, et les déversements renvoient à l'escalier (§1).

> 📖 **Définitions**
> - **Intensité arithmétique** $I$ : les opérations (FLOP) d'un kernel divisées par les octets qu'il lit et écrit en mémoire globale. Le **point d'équilibre** d'une machine, $P / B$ (plafond de calcul sur bande passante) : en dessous, l'opération est **limitée par la mémoire** ; au-dessus, **par le calcul**. Pour une T4 : $8{,}1 \times 10^{12} / 320 \times 10^{9} \approx 25$ FLOP/octet en float32 sur les cœurs CUDA ; $65 \times 10^{12} / 320 \times 10^9 \approx 200$ en float16 sur les Tensor Cores.
> - **Kernel élément par élément** (*elementwise*, ou *pointwise*) : chaque valeur de sortie ne dépend que des valeurs d'entrée à la même position (addition, GELU). La **GELU** dans son approximation par la tangente hyperbolique, celle de `F.gelu(z, approximate="tanh")` (workbookIA ch. 17) : $\mathrm{GELU}(z) \approx 0{,}5\, z\, \big(1 + \tanh\big(\sqrt{2/\pi}\,(z + 0{,}044715\, z^3)\big)\big)$. **Réduction** : une sortie combine beaucoup d'entrées (somme, maximum d'une ligne).
> - **Fusion** : un seul kernel qui enchaîne plusieurs opérations en gardant les résultats intermédiaires dans les registres, sans les écrire en mémoire globale.
> - **Passage en mémoire** : une lecture ou une écriture complète d'un tenseur. **Trafic utile** : le minimum qu'aucune version ne peut éviter (en général, lire les entrées une fois et écrire la sortie une fois). **Bande passante utile** : trafic utile divisé par le temps ; proche du maximum du matériel, elle dit qu'un kernel limité par la mémoire ne peut plus guère gagner.

Quelques intensités, en float32 (4 octets par valeur) :

| opération | FLOP par valeur | octets par valeur | intensité | sur une T4 |
|---|---|---|---|---|
| addition $x + y$ | 1 | 12 (deux lectures, une écriture) | 0,08 | mémoire |
| GELU (approximation tanh) | une vingtaine, dont une exponentielle | 8 | ≈ 2 à 3 | mémoire |
| softmax d'une ligne | ≈ 5 (max, soustraction, exp, somme, division) | 8 | ≈ 0,6 | mémoire |
| produit de matrices 4 096³, sans réutilisation | 2 par terme | 8 par terme | 0,25 | mémoire |
| produit de matrices 4 096³, par tuiles de 64 | | | ≈ 16 (§5) | presque l'équilibre |

La branche de LoRA, $\mathbf{A}\mathbf{x}$ pour $n$ tokens de dimension $d$ et un rang $r = 16$, en float16 : $2ndr$ opérations pour environ $2nd$ octets lus, soit $r = 16$ FLOP/octet, bien sous les 200 de la T4 : limitée par la lecture de $\mathbf{x}$. C'est pourquoi on fusionne cette branche avec la couche gelée (lire $\mathbf{x}$ une fois pour les deux), ou on **fusionne les poids** une fois pour toutes ($\mathbf{W}' = \mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$) avant de servir le modèle.

**Compter ce que rapporte une fusion.** En mode *eager* (immédiat, P09 §5), `F.gelu(x + bias)` lance deux kernels : l'addition lit `x` et écrit un tenseur temporaire, la GELU le relit et écrit le résultat. Quatre passages ; fusionnée, deux (lire `x`, écrire le résultat ; `bias` est petit et reste en cache). Si l'opération est limitée par la mémoire, la fusion la rend au mieux **deux fois** plus rapide. Le softmax écrit en cinq opérations PyTorch (`amax`, soustraction, `exp`, `sum`, division) fait huit passages : lire pour le maximum ; lire et écrire pour la soustraction ; lire et écrire pour l'exponentielle ; lire pour la somme ; lire et écrire pour la division. Fusionné, deux : un gain d'au plus **quatre**.

**Un exemple qui tourne : qui est limité par quoi, sur ce CPU.** `fusion.py --bound` (lab, étape C) chronomètre quatre opérations d'un seul tenseur (une lecture et une écriture par valeur : la copie, `x + 1`, l'exponentielle, la GELU) sur un petit tenseur de $2^{16}$ valeurs (256 Ko), qui tient dans les caches du processeur, puis sur un grand de $2^{26}$ valeurs (256 Mo), qui doit venir de la mémoire ; il garde la meilleure de nombreuses mesures (machine de génération, 2 threads, float32) :

```text
torch 2.11.0+cpu, CPU (2 CPU threads), float32
operation               n = 2**16              n = 2**26
                   ns/value  GB/s         ns/value  GB/s
copy                 0.07   121.8           0.24    33.1
x + 1                0.08    97.7           0.26    31.0
exp                  0.09    85.3           0.24    33.8
gelu                 0.80     9.9           0.82     9.8
```

La copie, `x + 1` et l'exponentielle coûtent environ trois fois plus par valeur quand les données viennent de la mémoire : elles sont **limitées par la mémoire** (environ 32 Go/s, dans la fourchette de 20 à 46 Go/s mesurée en P09 §6). La GELU coûte 0,8 ns par valeur dans les deux cas : sur 2 cœurs de CPU, sa tangente hyperbolique (des dizaines d'instructions par valeur) la rend **limitée par le calcul**. Puis `fusion.py` compare le mode eager et `torch.compile` sur un tenseur de 4 096 × 4 096 :

```text
torch 2.11.0+cpu, CPU (2 CPU threads), x (4096, 4096) torch.float32
useful traffic: 134 MB per call

function       eager (ms) compiled (ms) speed-up useful GB/s eager compiled
bias_gelu           47.17         44.66     1.1x               2.8      3.0   (compiled in 14 s, max gap 2.4e-07)
softmax_naive       56.79         21.11     2.7x               2.4      6.4   (compiled in 0 s, max gap 3.7e-09)
softmax             20.64         22.96     0.9x               6.5      5.8   (compiled in 0 s, max gap 9.3e-10)
```

Le softmax en cinq opérations gagne 2,7 fois (sur un maximum de 4) une fois fusionné ; `bias_gelu` ne gagne presque rien, parce que sur ce CPU la GELU est limitée par le calcul : supprimer deux passages en mémoire ne change rien à un kernel qui attend ses unités de calcul. `torch.softmax` est déjà un seul kernel écrit à la main dans PyTorch : `torch.compile` n'a rien à fusionner. La première fonction compilée prend une quinzaine de secondes, les suivantes presque rien : chaque lancement d'un programme paie une fois l'initialisation de `torch.compile`. Sur une T4, les unités de calcul sont bien plus nombreuses par octet de bande passante, et la GELU redevient limitée par la mémoire : à mesurer à l'étape F.

> ✅ **Comment vérifier** — Calculer le trafic utile et la bande passante utile d'un kernel ; la comparer au maximum (320 Go/s sur une T4). Un kernel limité par la mémoire et bien écrit atteint souvent 70 à 90 % du maximum ; s'il est à 20 %, il gaspille du trafic ou n'occupe pas le GPU. Et le test de P09 §6 : un kernel limité par la mémoire coûte la même chose par octet qu'une copie.

> ⚠️ **Pièges**
> - **Mesurer sur des données qui tiennent dans un cache** : on mesure le cache, pas la mémoire (les 122 Go/s de la copie sur $2^{16}$ valeurs ci-dessus) ; le L2 de la T4 garde 4 Mo. `triton.testing.do_bench`, le chronomètre de Triton pour les kernels GPU (celui du lab, étape F), vide le L2 avant chaque mesure.
> - **Compter une exponentielle comme une opération** : sur GPU, elle passe par une unité spéciale (instruction `MUFU.EX2`), moins nombreuse que les cœurs ; sur CPU, c'est une suite d'instructions. L'intensité « en FLOP » sous-estime alors le calcul.
> - **Vouloir tout fusionner** : une réduction a besoin de toute sa ligne avant de pouvoir continuer (le softmax a besoin du maximum avant l'exponentielle), et chaque valeur gardée en vol coûte des registres (§4).
> - **Chronométrer un GPU sans synchroniser** (P09 §1) : on mesure le temps d'**envoyer** le kernel, pas de l'exécuter.

> 🏭 **En entreprise** — `torch.compile` fait déjà la plupart des fusions élément par élément ; on écrit un kernel à la main pour ce qu'il ne fusionne pas bien : l'attention (FlashAttention), les losses sur un très grand vocabulaire, les optimiseurs, les formats quantifiés. Liger Kernel (LinkedIn, 2024), une bibliothèque de kernels Triton pour entraîner des LLM, fusionne par exemple la dernière couche linéaire avec la cross-entropy pour ne jamais écrire les logits d'un vocabulaire de 150 000 mots ; ses auteurs annoncent 20 % de débit en plus et 60 % de mémoire en moins sur des LLM courants.

---

## §3 · Triton : programmes, blocs, masques

*Exercice : P19.5.*

**Pourquoi.** En CUDA (§6), on écrit le programme d'**un seul thread** : son numéro, ses indices, la mémoire partagée à gérer et les barrières où les threads s'attendent. C'est précis et long. **Triton** (P. Tillet, à Harvard puis chez OpenAI ; premier article en 2019) fait écrire le programme d'**un bloc** de valeurs, en Python : le compilateur répartit le bloc sur les threads, choisit les instructions de chargement, gère la mémoire partagée. C'est le langage des kernels GPU que génère `torch.compile`, et celui de beaucoup de bibliothèques de 2026.

> 🔗 **Pont** — P07 §1 : un tenseur est un **stockage** (une suite de valeurs en mémoire) et des **pas** (*strides*, combien de valeurs sauter pour avancer d'un cran dans chaque dimension) ; un kernel Triton reçoit l'adresse du stockage et calcule lui-même les adresses avec les pas ; P14 §2 : compiler, de la source au binaire.

> 💡 **Intuition** — Au lieu de donner des ordres à chacun des 128 ouvriers d'un atelier (« toi, la pièce 37 »), tu donnes un ordre au chef d'équipe pour une caisse entière : « additionne ces deux caisses de 1 024 pièces ». Il répartit le travail entre ses ouvriers. L'analogie a sa limite : c'est toi qui choisis la taille des caisses (`BLOCK_SIZE`, une puissance de 2) et le nombre d'ouvriers (`num_warps`), et les choix du chef (le compilateur) doivent parfois être vérifiés : au §5, il renonce aux Tensor Cores de la T4.

> 📖 **Définitions**
> - **Triton** : un langage (des fonctions Python décorées par `@triton.jit`) et un compilateur de kernels GPU ; version 3.6.0 avec PyTorch 2.11 (celle du workbook), sous licence MIT. Il vise officiellement les GPU NVIDIA de capacité de calcul 8.0 ou plus (Ampere et suivants) et des GPU AMD ; il compile aussi pour une T4 (7.5 : `torch.compile` l'y emploie, PyTorch exige au moins 7.0), mais sans ses Tensor Cores (§5).
> - **Programme** : une exécution du kernel, qui traite un bloc de valeurs (sur le GPU, un bloc de threads). **Grille** : le tuple du nombre de programmes par axe, donné au lancement : `kernel[grid](arguments)`. `tl.program_id(axis=0)` : le numéro du programme sur l'axe 0.
> - **Bloc** : un tenseur de valeurs de Triton, de taille fixée à la compilation. `tl.arange(0, BLOCK_SIZE)` : le bloc des entiers de 0 à `BLOCK_SIZE − 1` ; sa taille doit être une puissance de 2.
> - **Pointeur** : un tenseur de PyTorch passé à un kernel devient l'adresse de sa première valeur ; `x_ptr + offsets` est un bloc d'adresses (Triton compte en valeurs, pas en octets).
> - **Masque** : un bloc de booléens ; `tl.load(ptrs, mask=mask, other=v)` ne lit que là où le masque vaut `True` et met `v` ailleurs (en pratique 0 si `other` manque ; écris-le quand sa valeur compte) ; `tl.store(ptrs, values, mask=mask)` n'écrit que là où il vaut `True`. Sans masque, le dernier programme lirait et écrirait au-delà du tenseur.
> - **`tl.constexpr`** : un argument connu à la compilation (une taille de bloc) ; chaque valeur différente produit une version compilée du kernel. **`num_warps`** : le nombre de warps par programme (4 par défaut), un argument du lancement.
> - **Interpréteur** : avec la variable d'environnement `TRITON_INTERPRET=1`, définie **avant** que les kernels soient décorés, Triton exécute les kernels en Python avec NumPy, programme après programme, sur des tenseurs du CPU. Exact, mais des centaines à des milliers de fois plus lent : il sert aux tests et au débogage.

**Un exemple qui tourne : multiplier un tenseur par un nombre.** Dix valeurs, des blocs de 4, donc trois programmes ; le dernier n'a que deux valeurs utiles, et son masque protège les deux autres places (machine de génération, interpréteur) :

```python
import os

os.environ["TRITON_INTERPRET"] = "1"  # pas de GPU : l'interpréteur exécute le kernel sur le CPU

import torch
import triton
import triton.language as tl


@triton.jit
def scale_kernel(x_ptr, out_ptr, alpha, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)  # le numéro de ce programme
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)  # les indices de son bloc
    mask = offsets < n_elements  # False hors du tenseur
    x = tl.load(x_ptr + offsets, mask=mask)  # un bloc de valeurs
    tl.store(out_ptr + offsets, alpha * x, mask=mask)  # un bloc de résultats


x = torch.arange(10, dtype=torch.float32)
out = torch.empty_like(x)
grid = (triton.cdiv(x.numel(), 4),)  # 3 programmes de 4 valeurs
scale_kernel[grid](x, out, 2.5, x.numel(), BLOCK_SIZE=4)
print(grid, out.tolist())
```

```text
(3,) [0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0, 22.5]
```

`triton.cdiv(a, b)` est la division arrondie au-dessus, $\lceil a/b \rceil$ : assez de programmes pour couvrir tout le tenseur. Le kernel ne contient **aucune boucle** sur les valeurs : chaque ligne agit sur un bloc entier. Le lanceur (la fonction Python autour, qui vérifie les entrées, alloue la sortie et choisit la grille) fait partie du travail : dans ton kata P19.5, `add` et `bias_gelu` vérifient formes, types et appareils avant de lancer leur kernel.

`interpreter_demo.py` (lab, étape B) montre qui fait quoi, en affichant depuis le kernel, avec un `print` ordinaire, possible dans l'interpréteur seulement :

```text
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

L'interpréteur exécute les programmes l'un après l'autre, en Python : plus il y en a, plus c'est lent. Ces chiffres ne disent **rien** de la vitesse sur un GPU, où les 1 024 programmes tournent en parallèle sur les 40 SM.

**De Python au GPU : la chaîne de compilation.** Le compilateur de Triton tourne sur le CPU, même sans GPU :

```mermaid
flowchart LR
  P["Python<br>@triton.jit"] --> T["TTIR<br>opérations<br>sur des blocs"]
  T --> G["TTGIR<br>+ répartition<br>sur threads et warps"]
  G --> L["LLVM IR"]
  L --> X["PTX<br>assembleur<br>virtuel de NVIDIA"]
  X --> C["cubin (SASS)<br>le binaire<br>de la T4"]
```

**TTIR** (*Triton IR*, une **représentation intermédiaire** : le programme réécrit dans un langage interne du compilateur) garde les opérations sur des blocs ; **TTGIR** (*TritonGPU IR*) y ajoute la répartition des valeurs sur les threads ; **LLVM IR** est la représentation de LLVM, la boîte à outils de compilateurs ; **PTX** est l'assembleur virtuel de NVIDIA, et `ptxas` le traduit en **SASS**, les instructions réelles du GPU, rangées dans un **cubin** (le binaire). `inspect_kernel.py add --show ttir` affiche la TTIR de ton `add_kernel` (extrait, machine de génération) :

```text
    %offsets_2 = arith.addi %offsets_1, %offsets_0 : tensor<1024xi32>
    %mask_3 = arith.cmpi slt, %offsets_2, %mask : tensor<1024xi32>
    %x_5 = tt.load %x_4, %mask_3 : tensor<1024x!tt.ptr<f32>>
    %2 = arith.addf %x_5, %y_7 : tensor<1024xf32>
    tt.store %1, %2, %mask_3 : tensor<1024x!tt.ptr<f32>>
```

Puis le PTX (`--show ptx`) montre ce que le compilateur a fait d'un bloc de 1 024 valeurs sur 128 threads : chaque thread charge 4 valeurs voisines d'un coup (`ld.global.v4.b32`, un chargement de 16 octets), deux fois par tenseur, et le masque est devenu un **prédicat** (`@%p1` : l'instruction ne s'exécute que si le prédicat est vrai) :

```text
	@%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
	@%p2 ld.global.v4.b32 { %r5, %r6, %r7, %r8 }, [ %rd2 + 0 ];
```

Ces chargements de 16 octets supposent des adresses multiples de 16 octets. Le **lanceur** de Triton (le code qui compile et lance un kernel quand tu l'appelles) regarde les arguments : une adresse multiple de 16 octets ou un entier multiple de 16 sont marqués « divisibles par 16 », et un entier égal à 1 devient une constante ; il compile une version du kernel pour ce cas. `inspect_kernel.py` suppose ce cas courant ; avec `--unaligned`, sans ces indications, le même kernel charge valeur par valeur : dans le SASS, `LDG` (*load global*, un chargement depuis la mémoire globale ; `STG` pour une écriture) apparaît 16 fois en 4 octets (`LDG.E.SYS`) au lieu de 4 fois en 16 octets (`LDG.E.128.SYS`).

> ✅ **Comment vérifier** — Trois étages : (1) les tests du kata contre PyTorch, dans l'interpréteur (`python -m pytest modules/P19_kernels_gpu -q`) ; (2) la compilation pour une T4, sans GPU (`inspect_kernel.py`), qui attrape ce que l'interpréteur laisse passer ; (3) les mêmes tests sur un GPU (lab, étape F).

> ⚠️ **Pièges**
> - **Une taille de bloc qui n'est pas une puissance de 2** : `arange's range must be a power of 2` (dans l'interpréteur, enveloppé dans une `InterpreterError`). Remède : `triton.next_power_of_2(n)` et un masque.
> - **Oublier le masque** : dans l'interpréteur, le kernel écrit au-delà du tenseur, dans la mémoire du processus Python, qui peut planter sans message ; sur un GPU, `CUDA error: an illegal memory access was encountered`, ou des valeurs corrompues sans erreur. Les tests de P19 donnent de la place libre derrière les tenseurs et ont des tests `*_stays_inside` qui le détectent.
> - **Une variable globale ordinaire dans un kernel** : l'interpréteur l'accepte, le compilateur refuse : `NameError("Cannot access global variable SCALE from within @jit'ed function. Triton kernels can only access global variables that are instanstiated as constexpr (...)")`. Remède : `SCALE = tl.constexpr(0.5)`, ou un argument.
> - **Un `if` sur un bloc** (`if x > 0:` où `x` est un bloc de valeurs) : l'interpréteur l'exécute sans erreur, le compilateur répond `Boolean value of Tensor with more than one value is ambiguous`. Remède : `tl.where(x > 0, a, b)`, qui choisit valeur par valeur.
> - **Définir `TRITON_INTERPRET` trop tard** : la variable est lue quand `@triton.jit` décore une fonction, y compris les fonctions de Triton lui-même (`tl.sigmoid`, `tl.max`…), décorées quand `triton.language` est importé. Si un autre module l'a importé avant (`torch._dynamo` ou `torch.utils.flop_counter` le font), l'interpréteur échoue avec `Cannot call @triton.jit'd outside of the scope of a kernel`. Tes katas posent la variable avant d'importer Triton (et seulement s'il n'y a pas de GPU) ; le `conftest.py` du dépôt la pose dès le début de pytest quand aucun GPU NVIDIA n'est visible.

> 🏭 **En entreprise** — Triton est le langage des kernels GPU de `torch.compile`, de Liger Kernel, de beaucoup des kernels de vLLM et d'Unsloth. Un candidat R&D qui sait écrire, tester et mesurer un kernel Triton, et dire quand il ne faut pas en écrire (§5), montre exactement ce qu'on attend d'un profil « performance ».

---

## §4 · Fusionner une réduction : le softmax en un passage, puis en ligne

*Exercices : P19.6, P19.8, P19.10.*

**Pourquoi.** Le softmax est partout (attention, classification, échantillonnage) et limité par la mémoire. Écrit en cinq opérations, il fait huit passages en mémoire ; un kernel fusionné en fait deux. Et quand une ligne est trop longue pour tenir dans un programme, le softmax **en ligne** la lit par morceaux : c'est l'idée qui permet à FlashAttention de fusionner toute l'attention.

> 🔗 **Pont** — workbookIA ch. 17, §17.8 : la softmax ; §17.9 : soustraire le maximum pour ne pas déborder ; B3, §203.10 et son encadré sur la softmax en ligne ; workbookMaths M05a, §8 et M04, §7 : overflow et log-sum-exp ; MB3, §8 : l'état de la softmax en ligne et son invariant ; P17 §4 : FlashAttention, par tuiles.

> 💡 **Intuition** — Calculer des parts d'un gâteau à partir de scores : chaque score devient un poids $e^{x}$, et chaque part est son poids divisé par la somme des poids. Pour ne pas manipuler des nombres immenses, on mesure tous les scores par rapport au plus grand. Si on découvre les scores par paquets, on tient deux nombres à jour : le plus grand score vu, et la somme des poids mesurés par rapport à lui ; quand un paquet apporte un score plus grand, on **rééchelonne** la somme déjà faite. L'analogie a sa limite : pour écrire les parts, il faut connaître la somme finale, donc relire les scores une seconde fois (ou garder toute la ligne, si elle tient).

> 📖 **Définitions**
> - **Softmax stable** d'une ligne $x_1 \dots x_n$ : $m = \max_i x_i$, puis $p_i = e^{x_i - m} / \sum_j e^{x_j - m}$. Soustraire $m$ ne change pas le résultat et évite le débordement ($e^{89}$ dépasse le plus grand float32, $3{,}4 \times 10^{38}$ ; $e^{12}$ dépasse le plus grand float16, 65 504).
> - **Réduction dans un bloc** : `tl.max(x, axis=0)` et `tl.sum(x, axis=0)` combinent les valeurs d'un bloc en une seule ; le compilateur les fait avec des échanges entre threads (`SHFL.BFLY` dans le SASS) et un peu de mémoire partagée (les 16 octets de `softmax` au §1).
> - **Softmax fusionné** : un programme par ligne, un bloc de `triton.next_power_of_2(n)` valeurs ; les places au-delà de la ligne sont chargées avec `other=-inf`, qui ne compte pas dans le maximum et donne $e^{-\infty} = 0$ dans la somme. La ligne est lue une fois et écrite une fois.
> - **Softmax en ligne** (*online softmax*, M. Milakov et N. Gimelshein, NVIDIA, 2018) : un maximum courant $m$ et une somme courante $d$. Pour chaque tuile $t$ : $m' = \max(m, \max t)$, puis $d \leftarrow d\, e^{m - m'} + \sum_{v \in t} e^{v - m'}$, puis $m \leftarrow m'$. Un second passage écrit $e^{x_i - m}/d$. La ligne est lue deux fois et écrite une fois, quelle que soit sa longueur.

**Un exemple qui tourne : le softmax en ligne, à la main.** Une ligne de six scores, par tuiles de deux (Python et PyTorch, machine de génération) :

```python
import math
import torch

row = [1.0, 3.0, 2.0, 5.0, 0.0, 4.0]
m, d = -math.inf, 0.0  # maximum courant, somme courante de exp(x - m)
for start in range(0, len(row), 2):  # des tuiles de 2 valeurs
    tile = row[start : start + 2]
    m_new = max(m, max(tile))
    d = d * math.exp(m - m_new) + sum(math.exp(v - m_new) for v in tile)
    m = m_new
    print(f"tuile {tile}: m = {m}, d = {d:.4f}")
online = [math.exp(v - m) / d for v in row]
print([round(p, 4) for p in online])
print([round(p, 4) for p in torch.softmax(torch.tensor(row), dim=0).tolist()])
```

```text
tuile [1.0, 3.0]: m = 3.0, d = 1.1353
tuile [2.0, 5.0]: m = 5.0, d = 1.2034
tuile [0.0, 4.0]: m = 5.0, d = 1.5781
[0.0116, 0.0858, 0.0315, 0.6337, 0.0043, 0.2331]
[0.0116, 0.0858, 0.0315, 0.6337, 0.0043, 0.2331]
```

À la deuxième tuile, le maximum passe de 3 à 5 : la somme de la première tuile, $e^{-2} + e^{0} = 1{,}1353$, est multipliée par $e^{3 - 5}$ avant qu'on y ajoute $e^{-3} + e^{0}$. Le résultat est exactement le softmax. Dans ton kata P19.6, `online_softmax_kernel` fait la même chose, une tuile de `BLOCK_SIZE` valeurs à la fois, avec `m` et `d` dans deux registres.

**Combien de valeurs un programme peut-il garder ?** Le softmax fusionné garde toute la ligne dans les registres de ses 128 threads. `inspect_kernel.py softmax --block …` (machine de génération, float32) :

```text
softmax          BLOCK_SIZE=4096                          4     128        51      0             16
softmax          BLOCK_SIZE=16384                         4     128       168      0             16
softmax          BLOCK_SIZE=65536                         4     128        64   5996             16
softmax          BLOCK_SIZE=65536                        16     512       128    304             64
```

À 16 384 colonnes, 128 valeurs par thread tiennent encore (168 registres, peu de warps par SM) ; à 65 536, le compilateur déverse 6 Ko par thread, et même 16 warps n'y suffisent pas. D'où les deux réglages du kata : `softmax` refuse plus de `MAX_FUSED_COLS = 65536` colonnes (un garde-fou : à cette taille, le kernel déverse déjà ; sans déversement, la limite est entre 16 384 et 65 536 colonnes à 4 warps), et `online_softmax` lit n'importe quelle longueur par tuiles. Plus de warps par programme pour les longues lignes réduit les registres (16 warps à 16 384 colonnes : 53 registres) : le lab compare les deux réglages sur la T4.

> ✅ **Comment vérifier** — Contre `torch.softmax` (les tests de P19.6), avec des cas faits pour piéger : des valeurs jusqu'à ±600 (débordement), des lignes de 300 colonnes dans des blocs de 512 (le remplissage doit compter pour rien), des lignes espacées en mémoire (`y[:, :300]`, le pas des lignes), une ligne croissante (le rééchelonnement). Puis la bande passante utile sur une T4 (P19.8).

> ⚠️ **Pièges**
> - **`other=0` au lieu de `-inf`** : chaque place vide ajoute $e^{0 - m}$ à la somme ; pour une ligne de 300 zéros dans un bloc de 512, chaque valeur vaut $1/512$ au lieu de $1/300$.
> - **Oublier de soustraire le maximum** : `inf` puis `nan` dès qu'un score dépasse 88 en float32.
> - **Calculer en float16** : `.to(tl.float32)` après le chargement, puis l'écriture dans le type de la sortie (`out.to(out_ptr.dtype.element_ty)`).
> - **Oublier le rééchelonnement** dans le softmax en ligne : les tuiles anciennes gardent des poids mesurés par rapport à un maximum dépassé ; le test de la ligne croissante échoue.
> - **Supposer les lignes contiguës** : la ligne $r$ commence à `in_ptr + r * stride`, pas `r * n_cols` ; les 300 premières colonnes `y[:, :300]` d'un tenseur `y` de 500 colonnes forment des lignes de 300 valeurs, distantes de 500 en mémoire.

> 🏭 **En entreprise** — Personne ne remplace `torch.softmax` par le sien : c'est déjà un kernel fusionné. Le softmax fusionné sert d'exercice classique (c'est le deuxième tutoriel de Triton) et de brique : le vrai gain vient de fusionner le softmax **avec ce qui l'entoure**. FlashAttention fusionne $\mathbf{Q}\mathbf{K}^\top$, le softmax en ligne et le produit par $\mathbf{V}$, sans jamais écrire la matrice des scores ; les losses fusionnées font de même avec la cross-entropy. « Expliquez FlashAttention » est une question d'entretien R&D fréquente (P19.10).

---

## §5 · Le produit de matrices par tuiles

*Exercice : P19.7.*

**Pourquoi.** Le produit de matrices fait l'essentiel des opérations d'un réseau. Calculé naïvement, chaque terme de $\mathbf{C}$ relit une ligne de $\mathbf{A}$ et une colonne de $\mathbf{B}$ depuis la mémoire globale : 0,25 FLOP/octet en float32, cent fois sous le point d'équilibre de la T4. En découpant les matrices en **tuiles**, chaque valeur chargée sert à beaucoup de multiplications, et le produit devient limité par le calcul.

> 🔗 **Pont** — workbookMaths M09a, §3 : le produit matriciel, $c_{ij} = \sum_k a_{ik} b_{kj}$, et son coût de $2MNK$ opérations ; MB3, §9 : calculer par blocs ; P09 §6 : le roofline ; P07 §1 : les pas d'un tenseur (une transposée a des pas inversés, sans copie).

> 💡 **Intuition** — Plutôt que d'aller à l'entrepôt pour chaque multiplication, on rapporte une caisse de $\mathbf{A}$ et une caisse de $\mathbf{B}$ à l'établi et on fait toutes les multiplications qu'elles permettent avant d'aller chercher les suivantes. Plus les caisses sont grandes, moins on fait de voyages. L'analogie a sa limite : l'établi (les registres et la mémoire partagée d'un SM) est petit ; des caisses trop grandes débordent (§1 : 16 Ko déversés par thread avec des tuiles de 128 × 128 et 4 warps).

> 📖 **Définitions**
> - **Tuile** : un bloc de la matrice. Le programme $(i, j)$ calcule la tuile $\mathbf{C}_{ij}$ de `BLOCK_M` × `BLOCK_N` valeurs ; il parcourt $K$ par pas de `BLOCK_K`, charge une tuile de $\mathbf{A}$ (`BLOCK_M` × `BLOCK_K`) et une de $\mathbf{B}$ (`BLOCK_K` × `BLOCK_N`), et ajoute leur produit à un **accumulateur** gardé dans les registres, en float32 même si les entrées sont en float16.
> - **`tl.dot(a, b)`** : le produit de deux blocs 2D (au moins 16 × 16) ; le compilateur choisit les instructions : des FMA sur les cœurs CUDA, ou les instructions des Tensor Cores (`HMMA` dans le SASS) quand il sait les employer.
> - **Grille 2D** : `grid = (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))` ; `tl.program_id(0)` et `tl.program_id(1)` donnent la tuile.
> - **Indices 2D** : `rows[:, None] * stride_am + k[None, :] * stride_ak` forme un bloc 2D d'adresses (`[:, None]` ajoute un axe, comme en NumPy). Passer les pas (*strides*) au kernel lui fait accepter une transposée ou une tranche sans copie.
> - **Trafic d'un produit par tuiles** (sans cache entre programmes) : $\mathbf{A}$ est relue $\lceil N / b_n \rceil$ fois, $\mathbf{B}$ relue $\lceil M / b_m \rceil$ fois, $\mathbf{C}$ écrite une fois. Pour de grandes matrices, l'intensité vaut environ $2\, b_m b_n / (\text{octets} \times (b_m + b_n))$ : elle grandit avec la taille des tuiles.

**Un exemple qui tourne : le trafic selon la taille des tuiles.** La formule de ton kata `tiled_traffic` (P19.7), pour $M = N = K = 4\,096$, écrite ici à part (machine de génération) :

```python
n = 4096
flops = 2 * n**3
for bytes_per, label in ((4, "float32"), (2, "float16")):
    for tile in (16, 32, 64, 128):
        tiles = n // tile
        traffic = bytes_per * (tiles * n * n + tiles * n * n + n * n)  # A, B relus ; C écrit
        print(
            f"{label}  tuiles {tile:3d} x {tile:3d} : {traffic / 1e9:6.2f} Go, "
            f"{flops / traffic:6.1f} FLOP/octet, au moins {traffic / 320e9 * 1e3:6.1f} ms à 320 Go/s"
        )
```

```text
float32  tuiles  16 x  16 :  34.43 Go,    4.0 FLOP/octet, au moins  107.6 ms à 320 Go/s
float32  tuiles  32 x  32 :  17.25 Go,    8.0 FLOP/octet, au moins   53.9 ms à 320 Go/s
float32  tuiles  64 x  64 :   8.66 Go,   15.9 FLOP/octet, au moins   27.1 ms à 320 Go/s
float32  tuiles 128 x 128 :   4.36 Go,   31.5 FLOP/octet, au moins   13.6 ms à 320 Go/s
float16  tuiles  16 x  16 :  17.21 Go,    8.0 FLOP/octet, au moins   53.8 ms à 320 Go/s
float16  tuiles  32 x  32 :   8.62 Go,   15.9 FLOP/octet, au moins   26.9 ms à 320 Go/s
float16  tuiles  64 x  64 :   4.33 Go,   31.8 FLOP/octet, au moins   13.5 ms à 320 Go/s
float16  tuiles 128 x 128 :   2.18 Go,   63.0 FLOP/octet, au moins    6.8 ms à 320 Go/s
```

Le calcul, lui, demande $2 \times 4\,096^3 = 137$ milliards d'opérations : 17 ms au moins à 8,1 TFLOPS (float32), 2,1 ms à 65 TFLOPS (Tensor Cores). En float32, des tuiles de 128 × 128 rendent le produit limité par le calcul. Le cache L2 réduit encore le trafic réel : deux programmes voisins relisent les mêmes tuiles, et la seconde lecture vient souvent du L2.

**Ce que le compilateur a fait de `tl.dot`.** `inspect_kernel.py matmul --fp16 --count` compte les instructions de calcul du SASS ; `--arch 80` compile le même kernel pour une A100 (machine de génération, Triton 3.6.0, tuiles 32 × 32 × 32 ; la ligne `arithmetic` de chaque sortie) :

```text
$ python inspect_kernel.py matmul --fp16 --count
  arithmetic: FFMA x256, HADD2.F32 x16
$ python inspect_kernel.py matmul --fp16 --arch 80 --count
  arithmetic: HMMA.16816.F32 x4
```

Pour une T4, Triton 3.6 traduit le produit de blocs float16 en 256 **FFMA** par thread et par tuile (des multiplications-additions float32 sur les cœurs CUDA, après conversion des float16 : `HADD2.F32`). Pour une A100 (`--arch 80`), le même kernel devient 4 instructions **`HMMA.16816`** par warp, chacune un produit de matrices $16 \times 8 \times 16$ sur les Tensor Cores ($4 \times 2\,048$ = 8 192 multiplications-additions par warp, autant que les 256 FFMA de chacun des 32 threads). Les Tensor Cores de la T4 (Turing) ont des instructions d'une autre forme ($16 \times 8 \times 8$), que Triton 3.6 n'emploie pas : sur une T4, ton produit en float16 plafonne vers les 8 TFLOPS des cœurs CUDA, quand cuBLAS (la bibliothèque d'algèbre linéaire de NVIDIA, que `torch.matmul` appelle) emploie les Tensor Cores. Le lab mesure l'écart (étape F).

> ✅ **Comment vérifier** — Contre `a.double() @ b.double()`, avec un écart relatif à la plus grande valeur (les tests de P19.7) ; des tailles qui ne sont pas des multiples des tuiles ; des vues non contiguës ; des matrices suivies de NaN en mémoire (un masque oublié sur $K$ les fait entrer dans la somme). Puis les TFLOPS contre cuBLAS (`bench_matmul.py`).

> ⚠️ **Pièges**
> - **Pas de masque sur $K$** : quand $K$ n'est pas un multiple de `BLOCK_K`, la dernière tuile lit au-delà de chaque ligne de $\mathbf{A}$ et de la fin de $\mathbf{B}$ ; `other=0.0` rend ces termes nuls.
> - **Ignorer les pas** : `rows * K + k` suppose $\mathbf{A}$ contiguë ; `a.t()` donne alors un résultat faux sans erreur.
> - **Des tuiles trop grandes pour le nombre de warps** : des déversements (§1) ; la bonne taille dépend du GPU, d'où l'**autotuning** de Triton (`@triton.autotune`, qui chronomètre plusieurs configurations au premier appel et garde la meilleure).
> - **Le float32 sur un GPU Ampere ou plus récent** : par défaut, `tl.dot` y calcule en **TF32** (un float32 tronqué à 10 bits de mantisse, sur les Tensor Cores) ; les résultats diffèrent d'environ $10^{-3}$ en relatif. `tl.dot(a, b, input_precision="ieee")` impose le vrai float32. La T4 n'a pas de TF32.
> - **Espérer battre cuBLAS** : sur une T4, avec Triton 3.6, c'est perdu d'avance en float16 ; même sur les GPU où Triton emploie les Tensor Cores, l'égaler demande l'autotuning, l'ordre des programmes et le pipeline des chargements (le tutoriel de Triton sur le produit de matrices).

> 🏭 **En entreprise** — On n'écrit pas son produit de matrices pour remplacer cuBLAS ou CUTLASS (la bibliothèque C++ de NVIDIA pour écrire des produits de matrices rapides) ; on l'écrit pour y **fusionner** autre chose : un biais et une activation à la sortie (l'**épilogue**), des poids quantifiés en 4 bits décompressés à la volée, les produits groupés d'un mélange d'experts (P17 §5). `torch.compile(mode="max-autotune")` génère lui-même des produits de matrices Triton, les chronomètre contre cuBLAS et garde le plus rapide.

---

## §6 · Lire un kernel CUDA, et le code de `torch.compile`

*Exercice : P19.4.*

**Pourquoi.** Les kernels les plus rapides de 2026 (FlashAttention, ceux de PyTorch, de cuBLAS, de llama.cpp) sont écrits en CUDA C++, et `torch.compile` écrit du code Triton (sur GPU) ou C++ (sur CPU) qu'il faut savoir lire quand un modèle compilé est lent. Lire n'est pas écrire : il suffit de reconnaître les quelques idées de CUDA et de les relier à Triton.

> 🔗 **Pont** — P14 §3 : lire du C++ (pointeurs, `const`, boucles) ; P14 §2 : compiler et lier une bibliothèque partagée ; P14 §6 : pybind11 (ici, un appel plus simple par `ctypes`) ; P09 §5 et workbookIA ch. 24, §24.7 : `torch.compile`.

> 💡 **Intuition** — Triton décrit le travail **d'une équipe** sur une caisse ; CUDA décrit le travail **d'un ouvrier**, qui connaît son numéro dans l'équipe et celui de son équipe, et doit se coordonner lui-même avec les autres (attendre que la table commune soit remplie avant de s'en servir). L'analogie a sa limite : CUDA permet de tout contrôler (où vont les données, quelle instruction des Tensor Cores), et c'est pour cela que les kernels les plus rapides y sont encore écrits.

> 📖 **Définitions**
> - **CUDA** : l'extension de C++ de NVIDIA pour écrire des kernels ; **`nvcc`** : son compilateur. `__global__` marque un kernel ; `kernel<<<blocs, threads>>>(arguments)` le lance sur une grille de `blocs` blocs de `threads` threads.
> - **`threadIdx.x`**, **`blockIdx.x`**, **`blockDim.x`** : le numéro du thread dans son bloc, le numéro du bloc, le nombre de threads par bloc (`.y` et `.z` pour les grilles 2D et 3D). L'indice global d'un thread : `blockIdx.x * blockDim.x + threadIdx.x`.
> - **`__shared__`** : un tableau en mémoire partagée, un par bloc. **`__syncthreads()`** : une **barrière** ; chaque thread du bloc attend que tous y soient arrivés.
> - **`extern "C"`** : garde le nom d'une fonction tel quel dans la bibliothèque compilée, pour l'appeler depuis Python avec **`ctypes`** (le module standard qui appelle des fonctions C).
> - Trois éléments de C++ des fichiers du lab : **`dim3`**, un triplet de tailles (x, y, z) pour une grille ou un bloc en 2D ou 3D ; **`size_t`**, un entier non signé de 64 bits, pour calculer les indices de grands tableaux sans débordement ; **`c ? a : b`**, qui vaut `a` si `c` est vrai et `b` sinon.

| Triton | CUDA |
|---|---|
| un programme, `tl.program_id(0)` | un bloc, `blockIdx.x` |
| les threads d'un programme : cachés | `threadIdx.x`, à gérer soi-même |
| `offsets = pid * BLOCK + tl.arange(0, BLOCK)` | `i = blockIdx.x * blockDim.x + threadIdx.x` |
| `mask=offsets < n` | `if (i < n)` |
| `tl.sum(x, axis=0)` | une réduction en mémoire partagée, avec des `__syncthreads()` |
| `tl.dot(a, b)` | tuiles copiées en `__shared__`, boucle de FMA ou instructions des Tensor Cores |
| `num_warps=4` | `<<<blocs, 128>>>` |

**Un exemple qui se lit : `cuda/vector_add.cu`** (lab, étape E) :

```cpp
__global__ void vector_add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // the global number of this thread
    if (i < n) {                                     // the mask of CUDA: a plain if
        out[i] = x[i] + y[i];
    }
}

extern "C" int launch_vector_add(const float* x, const float* y, float* out, int n) {
    int threads = 256;                          // threads per block (a multiple of 32: warps)
    int blocks = (n + threads - 1) / threads;   // ceil(n / 256) blocks: the grid
    vector_add<<<blocks, threads>>>(x, y, out, n);
    return (int)cudaGetLastError();             // 0 if the launch went well
}
```

Chaque thread traite **une** valeur : c'est le `add_kernel` de ton kata, écrit du point de vue d'un thread. `cuda/softmax_rows.cu` confie une ligne à un bloc de 256 threads : chacun prend le maximum de ses colonnes ($t$, $t + 256$, $t + 512$…), puis le bloc combine les 256 maximums en **arbre** dans un tableau `__shared__` (256 valeurs, puis 128, 64… 1), avec un `__syncthreads()` à chaque étage ; même chose pour la somme ; la ligne est lue trois fois. `cuda/matmul_tiled.cu` fait le produit par tuiles de 16 × 16 : chaque thread copie **une** valeur de la tuile de $\mathbf{A}$ et une de $\mathbf{B}$ en mémoire partagée, le bloc attend (`__syncthreads()`), chaque thread fait 16 multiplications-additions, le bloc attend encore avant de copier les tuiles suivantes. Ces trois fichiers ont été compilés pour sm75 et exécutés sur le CPU par une émulation des threads à la génération (résultats justes) ; tu les compiles avec `nvcc` et les mesures sur Kaggle (étape F).

**Le code de `torch.compile`.** Sur CPU, TorchInductor (le compilateur de `torch.compile`, P09 §5) écrit du C++ ; `fusion.py --show-code bias_gelu` l'affiche. Dans deux boucles (sur les lignes `x0`, puis sur les colonnes `x1`, par pas de 16), le corps est (extrait, machine de génération ; `// …` marque les lignes omises) :

```cpp
auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 4096L*x0), static_cast<int64_t>(16));
auto tmp1 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x1), static_cast<int64_t>(16));
auto tmp2 = tmp0 + tmp1;
// … tmp3 à tmp14 : 0.5 * z, z * z * z, 0.044715, 0.7978845608028654…
auto tmp15 = tmp14.tanh();
// … tmp16 à tmp18 : 1 + tanh
auto tmp19 = tmp5 * tmp18;
tmp19.store(out_ptr0 + static_cast<int64_t>(x1 + 4096L*x0));
```

C'est la fusion du §2, écrite : un chargement de 16 valeurs de `x` (`in_ptr0`) et de `bias` (`in_ptr1`), l'addition et toute la GELU dans des variables locales (`tmp2` à `tmp19`), un seul `store`. Sur un GPU, la même fonction devient un kernel Triton (étape F, avec `fusion.py --show-code` sur Kaggle) : tu y retrouveras un `@triton.jit`, `tl.program_id`, un bloc d'indices `xindex`, son masque `xmask`, des `tl.load` et un `tl.store`. Ses noms disent sa nature : `triton_poi_…` pour un kernel élément par élément (*pointwise*), `triton_red_…` ou `triton_per_…` pour une réduction.

> ✅ **Comment vérifier** — `run_cuda.py` (Kaggle) compile chaque fichier avec `nvcc`, affiche registres et mémoire partagée (`--ptxas-options=-v`), et compare au résultat de PyTorch ; pour `torch.compile`, `TORCH_LOGS=output_code python …` affiche tout le code généré, et `fusion.py` compare les résultats (`max gap`).

> ⚠️ **Pièges**
> - **Oublier un `__syncthreads()`** : un thread lit la mémoire partagée avant qu'un autre ait fini d'y écrire ; le résultat est faux **parfois** (une **course**, *race condition*), selon l'ordre des warps.
> - **Un `__syncthreads()` dans un `if`** que certains threads ne prennent pas : ils n'y arrivent jamais, et le comportement est indéfini (souvent un blocage).
> - **Une erreur de lancement silencieuse** : un `<<<…>>>` mal formé ne lève rien ; il faut lire `cudaGetLastError()`. Et les erreurs d'exécution sont **asynchrones** : `CUDA error: an illegal memory access was encountered` sort à l'appel suivant qui synchronise, loin de la ligne fautive ; `CUDA_LAUNCH_BLOCKING=1` rend les lancements synchrones pour trouver le coupable.
> - **Des indices en `int`** : au-delà de $2^{31}$ valeurs, `row * K` déborde ; les kernels du lab passent par `(size_t)`.

> 🏭 **En entreprise** — CUDA C++ reste la langue des kernels de pointe (FlashAttention 3 sur H100, CUTLASS) ; Triton celle de la plupart des kernels écrits pour un modèle ; et de nouveaux langages « par tuiles » arrivent (encadré ci-dessous). Dans un poste R&D, on lit les trois, on écrit surtout du Triton, et on profile avant tout.

> 🕰️ **Mise à jour (2026) — écrire des kernels par tuiles** — **Avant :** CUDA C++, thread par thread ; Triton (2021, version 1.0) a popularisé l'écriture par blocs en Python. · **Aujourd'hui :** NVIDIA a ajouté à CUDA un modèle par tuiles : **CUDA Tile** et **cuTile Python** (version 1.0.0 le 2 décembre 2025, avec CUDA 13.1, sous licence Apache 2.0 ; d'abord pour les GPU Blackwell, puis Ampere et Ada avec CUDA 13.2) ; PyTorch propose **Helion** (bêta en octobre 2025), un langage de plus haut niveau qui se compile en Triton et choisit seul ses tailles de tuiles, projet de la PyTorch Foundation depuis avril 2026 (version 1.1.0 en mai 2026). · **Faut-il quand même apprendre Triton ?** Oui : programmes, blocs, masques, réductions et tuiles sont les mêmes idées dans les trois, et c'est Triton que `torch.compile` génère. · *Sources :* [cuTile Python](https://github.com/NVIDIA/cutile-python) ; [Helion](https://github.com/pytorch/helion).

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| `arange's range must be a power of 2` | `BLOCK_SIZE` quelconque | `triton.next_power_of_2(n)` et un masque (§3) |
| plantage sans message dans l'interpréteur ; `illegal memory access` sur GPU | masque oublié sur un `tl.store` | `mask=offsets < n` à chaque `tl.load` et `tl.store` (§3) |
| `NameError("Cannot access global variable …")` à la compilation | variable globale ordinaire lue par un kernel | `tl.constexpr(valeur)`, ou un argument (§3) |
| `Boolean value of Tensor with more than one value is ambiguous` | `if` sur un bloc | `tl.where` (§3) |
| ça passe dans l'interpréteur, pas à la compilation | l'interpréteur est plus permissif | `inspect_kernel.py` avant Kaggle (§3) |
| `Expected dtype ['fp32', 'fp64'] but got fp16` à la compilation | `tl.exp` ou `tl.sigmoid` sur un bloc float16 | `.to(tl.float32)` après le chargement (§4) |
| `Loop-carried variable acc has initial type … fp16 but is re-assigned to … fp32` à la compilation | accumulateur créé dans le type de C (l'interpréteur l'accepte) | `tl.zeros(..., dtype=tl.float32)` (§5) |
| `Cannot call @triton.jit'd outside of the scope of a kernel` dans l'interpréteur | `TRITON_INTERPRET` posé après l'import de `triton.language` | poser la variable avant tout import de Triton ou de `torch._dynamo` (§3) |
| `spills` non nul dans `inspect_kernel.py` | trop de valeurs par thread | plus petites tuiles ou plus de warps (§1, §5) |
| softmax faux quand la ligne n'est pas une puissance de 2 | `other=0` au lieu de `-inf` | `other=-float("inf")` (§4) |
| `inf` ou `nan` dans un softmax | maximum non soustrait, ou calcul en float16 | softmax stable, calcul en float32 (§4) |
| softmax en ligne faux sur une ligne croissante | somme non rééchelonnée | $d \leftarrow d\,e^{m-m'} + \dots$ (§4) |
| produit faux pour `a.t()` ou une tranche | pas (*strides*) ignorés | passer et utiliser les pas (§5) |
| produit faux quand $K$ n'est pas un multiple de `BLOCK_K` | pas de masque sur $K$ | masque et `other=0.0` (§5) |
| produit float16 lent sur une T4 | Triton 3.6 n'emploie pas les Tensor Cores de Turing | cuBLAS, ou un GPU Ampere et plus (§5) |
| écarts de $10^{-3}$ en float32 sur un GPU récent | TF32 par défaut dans `tl.dot` | `input_precision="ieee"` (§5) |
| kernel CUDA faux de temps en temps | `__syncthreads()` oublié (course) | une barrière après chaque écriture partagée (§6) |
| erreur CUDA signalée loin de sa cause | erreurs asynchrones | `CUDA_LAUNCH_BLOCKING=1` (§6) |
| bande passante « trop belle » | données dans un cache | grands tenseurs, `do_bench` qui vide le L2 (§2) |

## Auto-évaluation

- [ ] Je sais dessiner la hiérarchie d'un GPU (SM, warps, registres, mémoire partagée, L2, mémoire globale) et calculer une occupation à partir des registres d'un kernel (§1).
- [ ] Je sais dire si une opération est limitée par la mémoire ou par le calcul, et calculer le gain maximal d'une fusion en comptant les passages en mémoire (§2).
- [ ] Je sais écrire un kernel Triton élément par élément avec son lanceur, le tester dans l'interpréteur et le compiler pour une T4 (§3).
- [ ] Je sais écrire le softmax fusionné et le softmax en ligne, et expliquer le rééchelonnement (§4).
- [ ] Je sais écrire le produit de matrices par tuiles, calculer son trafic, et dire pourquoi il ne bat pas cuBLAS sur une T4 (§5).
- [ ] Je sais lire un kernel CUDA (indices, mémoire partagée, barrières) et le code généré par `torch.compile` (§6).

## Pour aller plus loin

- **Triton** : la [documentation et les tutoriels](https://triton-lang.org/main/getting-started/tutorials/index.html) (addition de vecteurs, softmax fusionné, produit de matrices : ce module en suit l'ordre) ; P. Tillet, H. T. Kung, D. Cox, [« Triton: an intermediate language and compiler for tiled neural network computations »](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf), MAPL 2019.
- **CUDA** : le [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) (modèle de programmation, hiérarchie mémoire) ; le [guide de réglage de Turing](https://docs.nvidia.com/cuda/turing-tuning-guide/) (les chiffres du §1).
- **Le softmax en ligne et FlashAttention** : M. Milakov, N. Gimelshein, [« Online normalizer calculation for softmax », arXiv:1805.02867](https://arxiv.org/abs/1805.02867) ; T. Dao et coll., [FlashAttention, arXiv:2205.14135](https://arxiv.org/abs/2205.14135).
- **Des kernels Triton en production** : [Liger Kernel, arXiv:2410.10989](https://arxiv.org/abs/2410.10989), et son [code](https://github.com/linkedin/Liger-Kernel), lisible après ce module.
- **Une communauté** : [GPU MODE](https://github.com/gpu-mode/lectures), des cours gratuits en vidéo sur l'écriture de kernels (CUDA, Triton, profilage).
