# P10 · Entraîner à plusieurs — fiche de cours

| | |
|---|---|
| **Durée** | 12 h 15 : lecture 2 h 45, questions 1 h 20, katas 3 h 15, lab 4 h 40 (dont 2 h pour les deux VM et 50 min sur Kaggle), entretiens 15 min |
| **Métiers** | ML Engineer, AI Research Engineer |
| **Quand** | après P09, donc après le chapitre 24 de workbookIA |
| **Prérequis** | workbookIA ch. 18 (§18.12.5 : le gradient d'un mini-batch est la moyenne des gradients de ses exemples), ch. 19 (§19.4.3 : la descente par mini-batches ; §19.5.5 : Adam ; §19.8 : le warmup, et Goyal et coll.) ; P01 (adresses IP, ports, pare-feu `ufw`, configuration SSH), P03 (étape G : créer une VM depuis le modèle 9000), P05 (§2 : l'ordre des additions), P07 (§3 : l'autograd et `.grad` ; §5 : les hooks), P08 (§1 : `DataLoader` et *samplers* ; §3 : le checkpoint atomique), P09 (§1 : mesurer ; §4 : 16 octets par paramètre, l'accumulation de gradient) |
| **Matériel** | 🖥️ la VM `dev` (12 vCPU) ; deux nouvelles VM, `worker-1` et `worker-2` (4 vCPU et 8 Go chacune, créées à l'étape F du lab) ; 🚀 un notebook Kaggle avec « GPU T4 x2 » (environ 40 min de quota) |

## Ce que tu sauras faire

1. **Choisir** comment répartir un entraînement (données, pipeline, tenseurs, découpage des états) selon la taille du modèle et le matériel (§1).
2. **Expliquer** les communications collectives (*all-reduce*, *broadcast*, *all-gather*, *reduce-scatter*), ce que coûte un *all-reduce* en anneau, et **mesurer** la vitesse d'échange de tes machines (§2).
3. **Lancer** un entraînement DDP avec `torchrun`, **partager** les données avec `DistributedSampler` et `set_epoch`, **régler** le batch effectif et le learning rate, et **sauvegarder** sans corrompre le checkpoint (§3).
4. **Faire coopérer** deux machines : rendez-vous, adresse et port du maître, pare-feu, interface réseau, et ce qui se passe quand une machine tombe (§4).
5. **Dire** ce que FSDP et ZeRO découpent, ce qu'ils économisent et ce qu'ils coûtent, et **reconnaître** les surcouches Accelerate et Lightning (§5).
6. **Entraîner** sur deux GPU avec NCCL et **calculer** l'efficacité du passage à l'échelle (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Le **parallélisme de données** donne à chaque processus une copie du modèle et une part du batch ; c'est le premier essayé. Quand le modèle ne tient plus, on découpe ses états (FSDP, ZeRO), puis ses couches (**pipeline**) ou ses matrices (**tenseurs**) (§1).
2. Les processus forment un **groupe** ; chacun a un **rang** (0 à N − 1) ; N est le *world size*. Le backend **gloo** échange des tenseurs de CPU, **NCCL** des tenseurs de GPU NVIDIA (§2).
3. Un **all-reduce** donne à chaque rang la somme des tenseurs de tous ; en **anneau**, chaque rang envoie environ deux fois la taille du tenseur, quel que soit N (§2).
4. **DDP** copie les poids du rang 0 à la construction, puis fait la **moyenne des gradients** pendant `backward()` : tous les rangs font le même pas et gardent les mêmes poids (§3).
5. **`torchrun`** lance un processus par cœur de calcul choisi ou par GPU et leur donne leur identité dans des variables d'environnement ; sur CPU, il met **un seul thread** par processus si tu ne dis rien (§3).
6. **`DistributedSampler`** donne à chaque rang une part disjointe de l'epoch ; sans **`set_epoch(epoch)`**, chaque epoch revoit le même ordre (§3).
7. **Batch effectif** = batch par rang × nombre de rangs (× pas d'accumulation). Le learning rate se retouche : règle linéaire pour SGD, racine carrée pour Adam ; c'est un point de départ, à vérifier (§3).
8. **Un seul rang écrit** le checkpoint (le 0), sans le préfixe `module.`, en écriture atomique, puis tous attendent à une **barrière** (§3).
9. Sur plusieurs machines : même commande partout sauf `--node-rank`, le port du maître **et** les connexions entre machines ouverts, la bonne **interface réseau** ; une machine qui manque, et les autres attendent en silence (§4).
10. **FSDP** (ZeRO-3) garde sur chaque rang 1/N des paramètres, des gradients et des états de l'optimiseur, contre un peu plus de communications ; l'**efficacité** du passage à l'échelle se mesure : débit à N rangs / (N × débit à 1 rang) (§5, §6).

---

## §1 · Pourquoi et comment répartir un entraînement

*Exercices : P10.1, P10.17.*

**Pourquoi.** Deux murs arrêtent un entraînement sur une seule machine. Le **temps** : chaque idée à tester coûte des heures, puis des jours. La **mémoire** : P09 §4 a compté 16 octets par paramètre avec AdamW en float32, donc 112 Go pour un modèle de 7 milliards de paramètres, avant les activations ; une T4 a 16 Go. Les grands modèles d'aujourd'hui s'entraînent sur des milliers de GPU : Llama 3 405B (Meta, 2024), sur jusqu'à 16 384 GPU H100 (le GPU de NVIDIA pour centres de calcul, sorti en 2022), en combinant **quatre** façons de répartir le travail.

> 🔗 **Pont** — workbookIA ch. 18, §18.12.5 : si la loss d'un batch est la **moyenne** des losses de ses exemples, son gradient est la **moyenne** de leurs gradients. Couper le batch en deux moitiés égales, calculer le gradient de chaque moitié, puis faire la moyenne des deux, donne donc le gradient du batch entier. P09 §4 l'a déjà exploité dans le temps (l'accumulation de gradient : les morceaux l'un après l'autre) ; ce module l'exploite dans l'espace (les morceaux en même temps, sur plusieurs processeurs).

> 💡 **Intuition** — La correction d'un examen. Avec le parallélisme de **données**, chaque correcteur a le barème complet (le modèle) et une pile de copies différente (une part du batch) ; à la fin de chaque pile, ils mettent leurs remarques en commun (la moyenne des gradients) et modifient tous le barème de la même façon. Si le barème est trop gros pour un seul bureau, on peut aussi donner à chacun **un exercice** de toutes les copies (le pipeline), ou couper chaque exercice entre plusieurs correcteurs (les tenseurs). L'analogie s'arrête là : de vrais correcteurs pourraient avancer à leur rythme, alors qu'ici personne ne commence la pile suivante avant la mise en commun ; le plus lent fixe la cadence de tous.

> 📖 **Définitions**
> - **Parallélisme de données** (*data parallelism*) : chaque processus garde une **copie complète** du modèle et traite une part différente de chaque batch ; on fait la moyenne des gradients avant chaque pas de l'optimiseur, si bien que toutes les copies restent identiques. La mémoire par processus ne baisse pas.
> - **Parallélisme de modèle** (*model parallelism*) : le modèle lui-même est coupé entre plusieurs processeurs. Deux formes :
>   - **en pipeline** (*pipeline parallelism*) : par **couches** (les couches 1 à 12 sur un GPU, 13 à 24 sur un autre). Pour que tous travaillent en même temps, on coupe le batch en *m* **micro-batches** qui avancent à la file d'un **étage** à l'autre (un étage : un GPU et ses couches) ; il reste une **bulle** (*bubble*), le temps où certains étages attendent, d'environ $(p - 1)/(m + p - 1)$ du total pour $p$ étages (Huang et coll., GPipe, 2019) ;
>   - **de tenseurs** (*tensor parallelism*) : **à l'intérieur** de chaque couche, ses matrices de poids sont coupées en blocs, et chaque GPU calcule une partie de chaque produit de matrices (Shoeybi et coll., Megatron-LM, 2019). Il faut alors échanger des résultats **dans chaque couche**, donc des liens très rapides, comme le **NVLink** de NVIDIA entre les GPU d'un même serveur (bien plus rapide que le **PCIe**, *PCI Express*, le bus par lequel une carte, GPU ou carte réseau, est reliée au reste de la machine).
> - **Parallélisme de données à états découpés** (*sharded data parallelism*) : du parallélisme de données où chaque processus ne garde que **1/N** des paramètres, des gradients et des états de l'optimiseur ; c'est ZeRO et FSDP (§5).
> - Les plus grands entraînements **combinent** ces formes (on parle de parallélisme 3D ; 4D avec une quatrième forme, qui coupe les très longues séquences de texte d'un modèle de langage).

```mermaid
flowchart LR
  subgraph D["Données : une copie du modèle par GPU"]
    B1["batch, moitié 1"] --> G0["GPU 0 : modèle entier"]
    B2["batch, moitié 2"] --> G1["GPU 1 : modèle entier"]
    G0 <-->|moyenne des gradients| G1
  end
  subgraph P["Pipeline : les couches réparties"]
    X["micro-batches"] --> S0["GPU 0 : couches 1 à 12"] -->|activations| S1["GPU 1 : couches 13 à 24"]
  end
  subgraph T["Tenseurs : chaque couche coupée"]
    Y["entrée"] --> T0["GPU 0 : moitié des colonnes de W"]
    Y --> T1["GPU 1 : autre moitié"]
    T0 <-->|échange dans chaque couche| T1
  end
```

**Exemple réel.** Le CNN de TriVision (P09) a 220 254 paramètres : 0,88 Mo de poids, 3,5 Mo avec gradients et états d'AdamW. Il tient partout : seul le parallélisme de données a un sens pour lui, et c'est le sujet des §2 à §4. Un modèle de 7 milliards de paramètres ne tient pas sur une T4, même pour une inférence en float32 (28 Go) : il faut découper (§5). Pour Llama 3 405B, Meta combine des tenseurs coupés en 8 (les 8 GPU d'un serveur, reliés par NVLink), un pipeline, le découpage des séquences et le parallélisme de données à états découpés.

**Comment vérifier.** Avant de choisir, fais le compte de P09 §4 : paramètres + gradients + états de l'optimiseur + activations d'un batch. S'il tient sur un GPU, le parallélisme de données suffit ; sinon, commence par découper les états (§5), et ne passe aux tenseurs ou au pipeline qu'avec un framework fait pour (Megatron-LM de NVIDIA, DeepSpeed de Microsoft, torchtitan de PyTorch).

> ⚠️ **Pièges**
> - **« Deux GPU, deux fois plus vite. »** Il faut ajouter le temps des échanges et celui de l'attente du plus lent : on mesure le gain (§6), on ne le suppose pas.
> - **Croire que le parallélisme de données économise la mémoire** : chaque processus garde tout. C'est le découpage des états (§5) qui l'économise.
> - **Un pipeline sans micro-batches** : les couches 13 à 24 attendent que les couches 1 à 12 aient fini, puis l'inverse pendant la passe arrière ; un seul GPU travaille à la fois.

> 🏭 **En entreprise** — La plupart des équipes font du parallélisme de données (DDP) sur un à quelques serveurs, et passent à FSDP quand le modèle dépasse ce que tient un GPU. Les tenseurs et le pipeline sont l'affaire des équipes qui entraînent de très grands modèles, avec des frameworks dédiés.

## §2 · Les communications collectives

*Exercices : P10.2, P10.7, P10.13 (étape B), P10.16 (étape D).*

**Pourquoi.** Pour faire la moyenne de leurs gradients, les processus doivent s'envoyer des tenseurs à chaque pas. Ces échanges suivent quelques schémas toujours les mêmes, les **communications collectives**, hérités du calcul scientifique (la norme MPI, *Message Passing Interface*, 1994). Savoir ce qu'ils font et ce qu'ils coûtent permet de prévoir si un entraînement distribué ira plus vite.

> 🔗 **Pont** — P01 : une machine du réseau a une **adresse IP**, un programme y écoute sur un **port** (un numéro de 0 à 65 535). P05 §2 : l'addition des nombres à virgule flottante n'est pas associative ; additionner dans un autre ordre change les derniers chiffres. Un all-reduce additionne dans l'ordre que choisit son algorithme.

> 📖 **Définitions**
> - **Processus** : un programme en cours d'exécution, avec sa propre mémoire ; deux processus ne partagent rien, sauf ce qu'ils s'envoient.
> - **Groupe de processus** (*process group*) : les processus qui coopèrent ; `torch.distributed.init_process_group()` y fait entrer le processus courant.
> - **Rang** (*rank*) : le numéro d'un processus dans le groupe, de 0 à N − 1 ; le rang 0 a souvent un rôle de plus (afficher, évaluer, sauvegarder).
> - **World size** : N, le nombre de processus du groupe.
> - **Nœud** (*node*) : une machine (physique ou virtuelle) ; le **rang local** (*local rank*) numérote les processus **d'un même nœud**, à partir de 0. Avec deux nœuds de deux processus, les rangs vont de 0 à 3, les rangs locaux de 0 à 1 sur chaque nœud.
> - **Backend** : la bibliothèque qui transporte les tenseurs. **gloo** (de Meta) échange des tenseurs de CPU par le réseau (TCP) ; **NCCL** (*NVIDIA Collective Communications Library*, prononcé « nickel ») échange des tenseurs de GPU NVIDIA, par NVLink, PCIe ou le réseau. Règle : gloo pour le CPU, NCCL pour les GPU NVIDIA.
> - **Collective** : une opération que **tous** les rangs du groupe appellent, dans le même ordre :
>
> | Opération | Avant (3 rangs) | Après |
> |---|---|---|
> | **broadcast** (depuis le rang 0) | `a`, `b`, `c` | `a`, `a`, `a` |
> | **reduce** (somme, vers le rang 0) | `a`, `b`, `c` | `a+b+c`, `b`, `c` |
> | **all-reduce** (somme) | `a`, `b`, `c` | `a+b+c` sur les trois |
> | **all-gather** | `a`, `b`, `c` | `[a, b, c]` sur les trois |
> | **reduce-scatter** (somme) | `[a0, a1, a2]`, `[b0, b1, b2]`, `[c0, c1, c2]` | `a0+b0+c0`, `a1+b1+c1`, `a2+b2+c2` (un morceau par rang) |
> | **barrière** (*barrier*) | | chacun attend que tous soient arrivés |

En PyTorch (`import torch.distributed as dist`, l'alias habituel), `dist.all_reduce(t)` remplace `t` **sur place** par la somme des `t` de tous les rangs (l'opération par défaut est `ReduceOp.SUM`). La moyenne s'obtient en divisant par N ; c'est le kata P10.7, testé avec trois vrais processus.

**L'all-reduce en anneau.** La façon naïve : tout le monde envoie son tenseur (de taille M) au rang 0, qui additionne et renvoie le résultat. Le rang 0 reçoit alors (N − 1) M et en envoie autant : avec 64 GPU, il est 63 fois plus chargé que les autres. L'**anneau** (*ring all-reduce*) range les rangs en cercle, chacun n'envoyant qu'à son voisin, et coupe chaque tenseur en N **morceaux**. Il a deux phases de N − 1 pas chacune : un **reduce-scatter** (à chaque pas, chacun envoie un morceau à son voisin, qui l'additionne au sien ; à la fin, chaque rang a la somme complète d'un morceau), puis un **all-gather** (chacun fait passer ses morceaux complets, qui remplacent les anciens). Avec 3 rangs et des tenseurs de 3 nombres :

| Après | rang 0 | rang 1 | rang 2 |
|---|---|---|---|
| départ | [1, 2, 3] | [10, 20, 30] | [100, 200, 300] |
| reduce-scatter, pas 1 | [1, 2, **303**] | [**11**, 20, 30] | [100, **220**, 300] |
| reduce-scatter, pas 2 | [1, **222**, 303] | [11, 20, **333**] | [**111**, 220, 300] |
| all-gather, pas 1 | [**111**, 222, 303] | [11, **222**, 333] | [111, 220, **333**] |
| all-gather, pas 2 | [111, 222, **333**] | [**111**, 222, 333] | [111, **222**, 333] |

Au pas 1, le rang 0 envoie son morceau 0 (1) au rang 1, qui en fait 11 ; le rang 1 envoie son morceau 1 (20) au rang 2 ; le rang 2 envoie son morceau 2 (300) au rang 0. Chaque rang envoie à chaque pas un morceau de taille M/N, pendant 2 (N − 1) pas : en tout $2\,\frac{N-1}{N}\,M$, soit **moins de 2 M quel que soit N**. C'est ce qui rend le parallélisme de données possible à grande échelle. Le prix : 2 (N − 1) pas, chacun avec sa **latence** (le délai fixe d'un message, même minuscule). Le temps d'un message de taille M se modélise par $t \approx \alpha + M/\beta$ : $\alpha$ la latence, $\beta$ la **bande passante** (le débit, en octets par seconde). NCCL choisit entre des anneaux et des arbres selon la taille et le nombre de GPU.

> 💡 **Intuition** — Une tablée où chacun a noté ses dépenses par poste (courses, essence, loyer) et où l'on veut que chacun connaisse les totaux. Plutôt que tout dicter à une seule personne, chacun passe une fiche à son voisin de droite, qui y ajoute ses chiffres ; après un tour, chaque fiche est complète ; un second tour les fait circuler pour que tout le monde les recopie. Personne ne parle plus que les autres. L'analogie ne dit pas le prix des tours : à table, ils sont gratuits ; sur un réseau, chacun coûte au moins une latence.

**Exemple réel.** `hello_dist.py` (lab, étape B) lance quatre processus ; chacun apporte son rang + 1 à un all-reduce et reçoit 1 + 2 + 3 + 4 = 10 :

```text
$ torchrun --standalone --nproc-per-node 4 --tee 3 hello_dist.py
[default2]:[vm] rank 2/4 (gloo, cpu): RANK=2 LOCAL_RANK=2 WORLD_SIZE=4 MASTER_ADDR=localhost MASTER_PORT=46393 OMP_NUM_THREADS=1; all_reduce -> 10
[default1]:[vm] rank 1/4 (gloo, cpu): RANK=1 LOCAL_RANK=1 WORLD_SIZE=4 MASTER_ADDR=localhost MASTER_PORT=46393 OMP_NUM_THREADS=1; all_reduce -> 10
[default0]:[vm] rank 0/4 (gloo, cpu): RANK=0 LOCAL_RANK=0 WORLD_SIZE=4 MASTER_ADDR=localhost MASTER_PORT=46393 OMP_NUM_THREADS=1; all_reduce -> 10
[default3]:[vm] rank 3/4 (gloo, cpu): RANK=3 LOCAL_RANK=3 WORLD_SIZE=4 MASTER_ADDR=localhost MASTER_PORT=46393 OMP_NUM_THREADS=1; all_reduce -> 10
```

`--tee 3` préfixe chaque ligne par le rang local du processus qui l'écrit (`[default2]:`) ; `[vm]` est le nom de la machine de génération (le tien sera `[dev]`). Les lignes arrivent dans le désordre : quatre processus écrivent en même temps. `allreduce_bench.py` chronomètre un all-reduce pour des tailles croissantes (médiane de 30, après deux appels d'échauffement) ; sur la machine de génération (2 vCPU), deux rangs gloo sur la même machine :

```text
$ torchrun --standalone --nproc-per-node 2 allreduce_bench.py
2 ranks, backend gloo, device cpu
      size       time       algbw       busbw
     1 KiB     0.37 ms    0.00 GB/s    0.00 GB/s
     4 KiB     0.43 ms    0.01 GB/s    0.01 GB/s
    16 KiB     0.45 ms    0.04 GB/s    0.04 GB/s
    64 KiB     1.40 ms    0.05 GB/s    0.05 GB/s
   256 KiB     0.43 ms    0.61 GB/s    0.61 GB/s
     1 MiB     1.29 ms    0.81 GB/s    0.81 GB/s
     4 MiB     4.18 ms    1.00 GB/s    1.00 GB/s
    16 MiB    16.74 ms    1.00 GB/s    1.00 GB/s
    64 MiB    69.11 ms    0.97 GB/s    0.97 GB/s
```

`algbw` (*algorithm bandwidth*) est la taille divisée par le temps ; `busbw` (*bus bandwidth*) la multiplie par $2(N-1)/N$, ce que chaque lien transporte vraiment dans un anneau, comparable au matériel (les outils de mesure de NVIDIA, *nccl-tests*, affichent les deux). Avec 2 rangs, les deux sont égales. On lit les deux régimes du modèle : jusqu'à 256 Kio, la **latence** domine (quelques dixièmes de milliseconde, parfois plus d'une milliseconde : sur 2 vCPU, un des deux processus attend souvent son tour sur le processeur ; sur six exécutions, la ligne de 64 Kio est allée de 0,36 à 3,46 ms), puis le débit se stabilise vers **1 Go/s** (de 0,93 à 1,14 Go/s pour 64 Mio sur ces six exécutions). Les gradients du CNN de TriVision (0,88 Mo) passent donc en 1 ms environ ; ceux de ResNet-18 (11 179 590 paramètres, 44,7 Mo), en 45 ms environ.

**Comment vérifier.** Le résultat d'un all-reduce se compare à une somme calculée par un seul processus (c'est l'oracle des tests du kata P10.7). Pour la vitesse, `allreduce_bench.py` sur ta machine : la bande passante des grandes tailles se compare à celle du matériel (le réseau entre deux machines, le PCIe ou le NVLink entre deux GPU).

> ⚠️ **Pièges**
> - **Une collective que tous les rangs n'appellent pas** (`if rank == 0: dist.all_reduce(t)`) : les autres ne la font pas, le rang 0 attend des messages qui ne viendront jamais ; le programme est bloqué (un **interblocage**, *deadlock*), ou bien, si les autres rangs appellent ensuite une **autre** collective (celle de DDP, par exemple), les deux s'apparient dans l'ordre des appels : une erreur, ou des valeurs fausses. Un blocage dure jusqu'au délai d'expiration du groupe : 30 minutes par défaut pour gloo (`torch.distributed.constants.default_pg_timeout` dans PyTorch 2.11), 10 minutes pour NCCL d'après sa documentation.
> - **Oublier que l'all-reduce est sur place et fait une somme** : sans division par N, les gradients sont N fois trop grands. PyTorch 2.11 a aussi `ReduceOp.AVG` (avec NCCL, et avec gloo dans cette version), mais un code qui divise lui-même marche partout.
> - **Comparer des résultats distribués au bit près** : l'ordre des additions dépend de l'algorithme et du nombre de rangs ; on compare avec une tolérance (P05 §2).
> - **Mesurer un all-reduce sans barrière ni échauffement** : on chronomètre surtout l'attente du rang le plus en retard, ou la mise en place des connexions au premier appel.

> 🏭 **En entreprise** — Un ML Engineer qui diagnostique un entraînement multi-GPU lent mesure d'abord la bande passante des collectives (les *nccl-tests* de NVIDIA sur GPU, un banc comme `allreduce_bench.py` ailleurs) et la compare à ce que le matériel promet : un écart signale un mauvais chemin (le réseau au lieu du NVLink, un pilote mal configuré). « Pourquoi l'all-reduce en anneau passe-t-il à l'échelle ? » est une question d'entretien classique : chaque rang envoie moins de 2 M, quel que soit N.

## §3 · DDP : le parallélisme de données de PyTorch

*Exercices : P10.3, P10.4, P10.8 à P10.12, P10.13 (étapes B et C), P10.18.*

**Pourquoi.** `torch.nn.parallel.DistributedDataParallel` (**DDP**) met en œuvre le parallélisme de données : un processus par GPU (ou par groupe de cœurs de CPU), une copie du modèle dans chacun, la moyenne des gradients faite pendant la passe arrière. C'est l'outil de base de l'entraînement à plusieurs, et la plupart des bugs du distribué viennent de ce qui l'entoure : le lancement, les données, la sauvegarde.

> 🔗 **Pont** — P07 §3 : `backward()` **additionne** les gradients dans le `.grad` de chaque paramètre ; P07 §5 : on peut accrocher à un tenseur des fonctions (*hooks*) que l'autograd appelle quand son gradient est prêt. DDP s'en sert pour savoir quand lancer ses échanges. P08 §1 : un `DataLoader` demande à son *sampler* les indices des exemples de chaque epoch. P09 §1 : on mesure la médiane, après échauffement.

> 💡 **Intuition** — Une chorale qui chante en canon serré : chaque choriste a toute la partition (le modèle), mais chante un couplet différent (sa part du batch) ; à la fin de chaque mesure, le chef fait la moyenne de ce qu'ils ont entendu (les gradients) et tous corrigent leur partition de la même façon. La chorale ne commence la mesure suivante que quand tous ont fini : un choriste lent ralentit tout le monde. Limite : dans DDP, la mise en commun commence **avant** la fin de la mesure (pendant la passe arrière), ce que l'image ne montre pas.

> 📖 **Définitions**
> - **`torchrun`** : le lanceur de PyTorch. `torchrun --standalone --nproc-per-node N train.py [options de train.py]` démarre N processus qui exécutent `train.py` sur cette machine, et donne à chacun son identité dans des **variables d'environnement** (P01 : des valeurs nommées qu'un programme peut lire) : `RANK` (son rang), `LOCAL_RANK` (son rang local), `WORLD_SIZE` (N), `LOCAL_WORLD_SIZE` (le nombre de processus de **sa** machine), `MASTER_ADDR` et `MASTER_PORT` (l'adresse et le port du **rendez-vous**, où les processus se retrouvent ; avec `--standalone`, la machine elle-même et un port libre). `dist.init_process_group("gloo")` lit ces variables.
> - **`DistributedDataParallel(model)`** (DDP) : enveloppe le modèle. À la **construction**, accroche un hook à chaque paramètre, et copie les paramètres et les *buffers* (les tenseurs du modèle qui ne s'apprennent pas, comme les moyennes courantes de la BatchNorm) du rang 0 vers tous les autres (un broadcast). Pendant **`backward()`**, range les gradients dans des **seaux** (*buckets*, 25 Mo par défaut) et lance l'all-reduce de chaque seau **dès qu'il est plein**, pendant que la passe arrière continue sur les couches précédentes : l'échange **recouvre** le calcul. À la fin de `backward()`, chaque `.grad` contient la **moyenne** des gradients des rangs. `optimizer.step()` fait alors le même pas partout : les poids ne sont jamais échangés, ils restent identiques parce que tout le monde applique la même mise à jour aux mêmes valeurs.
> - **`DistributedSampler(dataset, num_replicas=N, rank=r, seed=s)`** : le sampler qui donne au rang r sa part de chaque epoch. Il mélange **tous** les indices avec un générateur initialisé à `seed + epoch` (le même sur tous les rangs), complète la liste mélangée en répétant ses premiers éléments pour que sa longueur soit un multiple de N, puis donne au rang r les éléments placés aux **positions** r, r + N, r + 2N… de cette liste. Les parts sont disjointes, de même taille, et couvrent l'epoch (avec quelques doublons). Son option `drop_last=True` **coupe** la liste au lieu de la compléter (quelques exemples ignorés à chaque epoch, aucun doublon) ; à ne pas confondre avec le `drop_last` du `DataLoader`, qui jette le dernier batch incomplet. **`sampler.set_epoch(epoch)`**, à appeler au début de chaque epoch, change ce mélange d'une epoch à l'autre.
> - **Batch effectif** (ou global) : le nombre d'exemples qui contribuent à **un** pas de l'optimiseur : batch par rang × N (× le nombre de micro-batches si l'on accumule, P09 §4).

```mermaid
sequenceDiagram
  participant R0 as rang 0
  participant R1 as rang 1
  Note over R0,R1: construction de DDP, broadcast des poids du rang 0
  R0->>R0: passe avant sur sa part du batch
  R1->>R1: passe avant sur sa part du batch
  R0->>R0: backward, couches de la fin
  R1->>R1: backward, couches de la fin
  R0-->>R1: all-reduce du seau 1 (pendant la suite du backward)
  R0->>R0: backward, couches du début
  R1->>R1: backward, couches du début
  R0-->>R1: all-reduce du seau 2
  Note over R0,R1: .grad = moyenne sur les 2 rangs, puis le même optimizer.step() partout
```

**Exemple réel : DDP vu de l'intérieur.** `ddp_inside.py` (lab, étape B) donne volontairement des poids **différents** aux deux rangs, puis un batch différent à chacun :

```text
$ torchrun --standalone --nproc-per-node 2 ddp_inside.py
rank 0: weight before DDP -0.0037, after -0.0037
rank 1: weight before DDP +0.2576, after -0.0037
rank 0: gradient without DDP -0.4297, with DDP +0.0720 (mean over the 2 ranks)
rank 1: gradient without DDP +0.5737, with DDP +0.0720 (mean over the 2 ranks)
keys of the DDP state_dict: ['module.weight', 'module.bias']
RuntimeError: Error(s) in loading state_dict for Linear: 	Missing key(s) in state_dict: "weight", "bias".  	Unexpected key(s) in state_dict: "module.weight", "module.bias". 
ddp.module.state_dict() loads into a plain model: OK
```

Le rang 1 a reçu le poids du rang 0 ; le gradient final est bien $(-0{,}4297 + 0{,}5737)/2 = 0{,}0720$ sur les deux rangs ; et le modèle enveloppé range ses poids sous le préfixe `module.`, qu'un modèle ordinaire ne reconnaît pas.

**Lancer, et le piège des threads.** Au démarrage de plusieurs processus, `torchrun` affiche :

```text
Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed.
```

`OMP` désigne OpenMP, la bibliothèque qui répartit les calculs d'un processus entre ses threads ; `OMP_NUM_THREADS=1` : un seul thread de calcul par processus. Sur la VM `dev` (12 vCPU), deux processus n'utiliseraient que 2 cœurs. À l'inverse, trop de threads se battent pour les cœurs. `train_ddp.py` règle donc lui-même `torch.set_num_threads(cœurs // processus de la machine)` (option `--threads` pour forcer une valeur). Mesures sur la machine de génération (2 vCPU ; TriVision en 128 × 96, le CNN de P09, AdamW, 3 epochs, batch de 64 par rang) :

| Configuration | Batch effectif | Pas (médiane) | Images/s | Accuracy (val) |
|---|---|---|---|---|
| 1 processus, 1 thread | 64 | 537,0 ms | 119 | 0,622 |
| 1 processus, 2 threads | 64 | 289,5 ms | 221 | 0,616 |
| 2 processus DDP, 1 thread chacun | 128 | 604,8 ms | 212 | 0,598 |
| 2 processus DDP, 2 threads chacun (4 threads pour 2 vCPU) | 128 | 939,7 ms | 136 | 0,598 |

Trois leçons. DDP sur deux processus traite 212 images/s, 1,78 fois plus qu'un processus d'un thread : le pas dure un peu plus longtemps (604,8 ms au lieu de 537,0 : l'échange et le partage du processeur), mais il traite deux fois plus d'images. Sur **une** machine à CPU, deux threads dans un seul processus font aussi bien (221 images/s) : les threads savent déjà occuper les cœurs, et DDP n'y apporte rien. Enfin, **4 threads pour 2 vCPU** coûtent 36 % du débit : c'est la surcharge (*oversubscription*) que l'avertissement de `torchrun` veut éviter. DDP devient indispensable dès qu'il y a **plusieurs GPU** (un processus ne pilote bien qu'un GPU) ou **plusieurs machines** (§4).

**Les données : `DistributedSampler` et `set_epoch`.** Sans sampler distribué, chaque rang parcourrait **tout** le jeu de données, dans le même ordre : N fois le même travail, et un gradient moyen qui n'apprend rien de plus. Avec 1 765 images sur 4 rangs, le sampler donne 442 indices à chacun (1 768 en tout : 3 images vues deux fois par epoch) ; c'est le kata P10.8, testé contre le vrai `DistributedSampler`. Le `DataLoader` reçoit `sampler=sampler` (et alors pas `shuffle=True`, c'est le sampler qui mélange). Oublier `set_epoch` (le kata P10.11) ne fait aucune erreur : chaque epoch revoit exactement le même ordre, et chaque rang les mêmes images, ce qui affaiblit un peu le mélange.

**Le batch effectif et le learning rate.** Avec 64 images par rang et 2 rangs, chaque pas voit 128 images : une epoch a deux fois moins de pas (13 au lieu de 27 : chaque rang reçoit 883 images, soit 13 batches complets de 64, le `DataLoader` de `train_ddp.py` ayant `drop_last=True`). Le gradient d'un plus grand batch est moins bruité ; on peut faire de plus grands pas. Deux règles servent de **point de départ** :
- la **règle linéaire** (Goyal et coll., 2017, pour SGD) : batch multiplié par k, learning rate multiplié par k, avec un **warmup** (workbookIA §19.8) au début pour éviter que les premiers grands pas fassent diverger l'entraînement ; ils ont ainsi entraîné ResNet-50 sur ImageNet avec des batches de 8 192 images sur 256 GPU, en une heure ;
- la **règle de la racine carrée** (Malladi et coll., 2022, pour Adam et RMSprop) : learning rate multiplié par $\sqrt{k}$.

C'est le kata P10.9 (`scaled_learning_rate`) ; `train_ddp.py` l'applique (option `--scale-lr`, racine carrée par défaut, puisqu'il utilise AdamW). Mesuré sur la machine de génération, 2 rangs de 64 (batch effectif 128, contre 64 pour le réglage de départ, `lr = 3e-3`), 3 epochs :

| Règle | Learning rate | Loss de la dernière epoch | Accuracy (val) |
|---|---|---|---|
| aucune | 3,00e-03 | 1,057 | 0,619 |
| racine carrée | 4,24e-03 | 1,096 | 0,598 |
| linéaire | 6,00e-03 | 1,133 | 0,585 |

L'écart type d'une accuracy mesurée sur 378 images, vers 0,6, est d'environ $\sqrt{0{,}6 \times 0{,}4 / 378} \approx 0{,}025$ (P09 §3) : ces trois résultats sont **dans le bruit** (et l'écart type de la **différence** de deux accuracies indépendantes est encore $\sqrt{2}$ fois plus grand, 0,035). Sur un entraînement si court (39 pas), aucune règle ne se distingue ; la règle donne un premier essai, et seule une recherche de learning rate (workbookIA ch. 24) tranche.

**L'équivalence avec un grand batch, et sa limite.** Avec des parts de même taille, la moyenne des gradients de N rangs est **exactement** le gradient du batch entier (le pont du §1) : le kata P10.9 le vérifie sur un petit réseau sans BatchNorm, à $10^{-6}$ près contre un grand batch, à $10^{-5}$ près contre un vrai DDP. Le CNN de TriVision a des **BatchNorm**, qui normalisent avec les statistiques du batch **local** (P09 §4) : 1 rang de 64 images et 2 rangs de 32 voient exactement les mêmes images à chaque pas (le sampler entrelace les indices), mais pas les mêmes statistiques. Mesuré : loss de la dernière epoch 0,986 contre 1,047, accuracy 0,622 contre 0,624. `torch.nn.SyncBatchNorm` calcule ces statistiques sur **tous** les rangs (un all-reduce dans chaque couche de normalisation, donc plus lent), mais seulement sur GPU : sur CPU, DDP refuse avec `ValueError: SyncBatchNorm layers only work with GPU modules`.

**La sauvegarde.** Si tous les rangs écrivent le même fichier en même temps, ils peuvent l'écraser au milieu d'une écriture : au chargement, `RuntimeError: PytorchStreamReader failed reading zip archive: failed finding central directory`, l'erreur d'un fichier tronqué (reproduite sur la machine de génération en coupant un checkpoint en deux). Les règles (les katas P10.10 et P10.12) :
1. **seul le rang 0 écrit** : ses poids sont ceux de tous ;
2. il écrit `model.module.state_dict()`, **sans** le préfixe `module.`, pour qu'un modèle ordinaire (en évaluation, en production) le charge ;
3. il écrit de façon **atomique** (P08 §3) : dans un fichier temporaire du même dossier, puis `os.replace` ;
4. **tous** les rangs passent ensuite une **barrière** (`dist.barrier()`) : personne ne relit le fichier ni ne quitte le programme avant qu'il soit complet.

À la reprise, chaque rang relit le fichier (`map_location` pour le ramener sur son propre appareil) ; pour les poids seuls, charger sur le rang 0 avant d'envelopper suffirait (DDP les diffuse), mais les états de l'optimiseur, eux, doivent être chargés partout.

**Comment vérifier.** Les poids doivent rester identiques sur tous les rangs (compare une somme de contrôle des paramètres, ou un poids, entre deux rangs) ; la loss doit baisser comme sans DDP ; la sortie de `train_ddp.py` affiche le batch effectif, le learning rate retenu et le nombre de pas par epoch ; le checkpoint doit se charger dans un modèle **non** enveloppé, `strict=True`.

> ⚠️ **Pièges**
> - **`set_epoch` oublié** : aucun message, le même ordre à chaque epoch (P10.11).
> - **Des rangs qui n'ont pas le même nombre de batches** (un sampler maison, des parts inégales) : celui qui a fini attend les autres à un all-reduce qui ne viendra pas ; blocage. `DistributedSampler` égalise les parts ; avec un `DataLoader`, `drop_last=True` garde aussi des batches de même taille partout.
> - **Un paramètre qui ne sert pas à la loss** (une tête inutilisée) : son gradient n'arrive jamais, son seau n'est jamais échangé. Mesuré : le premier pas passe, le **second** échoue avec `RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one. This error indicates that your module has parameters that were not used in producing loss.` Remède : supprimer le paramètre inutile, ou `DistributedDataParallel(model, find_unused_parameters=True)`, qui parcourt le graphe à chaque pas (plus lent).
> - **Évaluer avec le `DistributedSampler`** : les doublons ajoutés pour égaliser les parts sont comptés deux fois. On évalue sur le seul rang 0 (comme `train_ddp.py`), ou on additionne bons et totaux entre rangs avec un all-reduce en retirant les doublons.
> - **Imprimer, journaliser (MLflow) ou sauvegarder depuis tous les rangs** : N lignes, N runs, N fichiers. `if rank == 0:` autour de ces actions, mais **jamais** autour d'une collective (§2).
> - **`nn.DataParallel`** : l'ancienne façon (un seul processus, plusieurs threads, un GPU par thread) ; la documentation de PyTorch recommande DDP, même sur une seule machine.

> 🏭 **En entreprise** — Un script DDP de production ressemble à `train_ddp.py` : `torchrun`, un `DistributedSampler` avec `set_epoch`, des journaux, une évaluation et une sauvegarde sur le seul rang 0, un learning rate et un warmup recalés sur le batch effectif, et une reprise depuis le dernier checkpoint (le projet PJ2). `train_ddp.py`, lui, se contente d'un planning en cosinus, sans warmup : 3 epochs, une quarantaine de pas. Les graines aléatoires : la même pour l'initialisation (DDP la diffuse de toute façon), une **différente par rang** (graine + rang) pour l'augmentation des données, sans quoi chaque rang tire les mêmes recadrages.

## §4 · Plusieurs machines

*Exercices : P10.5, P10.14.*

**Pourquoi.** Un serveur porte au plus 8 GPU ; au-delà, il faut plusieurs machines (des **nœuds**) reliées par le réseau. Le code d'entraînement ne change pas : seul le lancement change, et tout ce qui touche au réseau devient une source de panne. Le homelab permet de l'apprendre avec deux VM, `worker-1` et `worker-2`.

> 🔗 **Pont** — P01 : adresse IP fixe d'une VM (cloud-init), pare-feu `ufw` (tout ce qui entre est refusé, sauf ce qu'on autorise), `~/.ssh/config`. P03, étape G : créer une VM depuis le modèle 9000. P07 et P08 : installer la version CPU de PyTorch.

> 📖 **Définitions**
> - **Le lancement multi-nœuds** : la **même** commande sur chaque machine, sauf le numéro de nœud :
>   ```bash
>   torchrun --nnodes 2 --node-rank 0 --nproc-per-node 1 \
>            --master-addr 192.168.1.52 --master-port 29500 train_ddp.py   # sur worker-1
>   torchrun --nnodes 2 --node-rank 1 --nproc-per-node 1 \
>            --master-addr 192.168.1.52 --master-port 29500 train_ddp.py   # sur worker-2
>   ```
>   `--nnodes` : le nombre de machines ; `--node-rank` : le numéro de celle-ci ; `--master-addr` et `--master-port` : l'adresse et le port du rendez-vous, sur le nœud 0.
> - **Le rendez-vous** (*rendezvous*) : sur le nœud 0, `torchrun` ouvre un petit serveur de clés et de valeurs (le **TCPStore** : chaque processus y dépose des informations sous un nom, une clé, et y lit celles des autres) sur le port du maître. Tous les processus s'y présentent, y échangent leurs adresses, puis le backend (gloo ou NCCL) ouvre des **connexions directes entre processus**, sur d'autres ports, choisis par le système. Le pare-feu doit donc laisser passer le port du maître **et** ces connexions.
> - **L'interface réseau** : une carte réseau, réelle ou virtuelle, avec son nom (`eth0`, `ens18`… ; `ip -br addr` les liste avec leurs adresses). `GLOO_SOCKET_IFNAME=eth0` (pour NCCL : `NCCL_SOCKET_IFNAME`) dit au backend laquelle utiliser. Sans elle, gloo prend l'adresse que donne le **nom** de la machine ; si ce nom désigne la boucle locale, l'autre machine ne peut pas joindre ce processus. Pour le savoir : `getent hosts $(hostname)` (`$(hostname)` est remplacé par la sortie de la commande `hostname`, le nom de la machine ; `getent hosts` affiche l'adresse que le système associe à ce nom). Si elle commence par `127` (souvent `127.0.1.1` sur Ubuntu), c'est la boucle locale : toutes les adresses `127.…` désignent la machine elle-même, comme `127.0.0.1` (P01).

```mermaid
flowchart LR
  subgraph PVE["Serveur Proxmox : un pont réseau virtuel, vmbr0"]
    W1["worker-1, 192.168.1.52 : nœud 0, rang 0, rendez-vous sur le port 29500"]
    W2["worker-2, 192.168.1.53 : nœud 1, rang 1"]
    DEV["dev, 192.168.1.50 : prépare et copie le code et les données"]
  end
  W2 -->|"1. rendez-vous (port 29500)"| W1
  W1 <-->|"2. gloo : connexions directes, ports variables"| W2
  DEV -.->|scp| W1
  DEV -.->|scp| W2
```

**Exemple réel.** La machine de génération n'a pas deux VM ; elle simule deux nœuds par deux `torchrun` sur la même machine (`--master-addr 127.0.0.1`, deux terminaux). Le code et les nombres sont ceux d'un vrai lancement à deux nœuds :

```text
$ torchrun --nnodes 2 --node-rank 0 --nproc-per-node 1 --master-addr 127.0.0.1 --master-port 29541 hello_dist.py
[vm] rank 0/2 (gloo, cpu): RANK=0 LOCAL_RANK=0 WORLD_SIZE=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=29541 OMP_NUM_THREADS=None; all_reduce -> 3
$ torchrun --nnodes 2 --node-rank 1 --nproc-per-node 1 --master-addr 127.0.0.1 --master-port 29541 hello_dist.py
[vm] rank 1/2 (gloo, cpu): RANK=1 LOCAL_RANK=0 WORLD_SIZE=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=29541 OMP_NUM_THREADS=None; all_reduce -> 3
```

Le second processus a le rang 1 mais le rang local 0 (le premier de sa machine), et `OMP_NUM_THREADS` n'est pas fixé (un seul processus par nœud : `torchrun` n'avertit pas). `train_ddp.py` lancé ainsi donne **exactement** les mêmes losses (1,406 ; 1,169 ; 1,096) et la même accuracy (0,598) qu'avec `--standalone` : rien ne change pour le calcul. Ce qui change, c'est le comportement en cas de problème :
- **un nœud manque** : le nœud 0 attend son partenaire **sans rien afficher** ; mesuré, pendant 15 minutes, puis `torch.distributed.DistStoreError: Timed out after 901 seconds waiting for clients. 1/2 clients joined.` ;
- **un nœud s'arrête en route** (Ctrl+C sur le nœud 1, 12 s après son départ) : le nœud 0 échoue une seconde plus tard, au all-reduce suivant, avec `RuntimeError: [/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:547] Connection closed by peer [127.0.0.1]:8390`, et `torchrun` arrête tout. Si la machine disparaît **sans** fermer ses connexions (coupure de courant, câble débranché), les autres peuvent rester bloqués jusqu'au délai d'expiration du groupe (30 minutes avec gloo) ;
- **un rang plante** (ici, un dossier de données inexistant) : `torchrun` arrête les autres et résume, avec la cause première :

```text
torch.distributed.elastic.multiprocessing.errors.ChildFailedError: 
============================================================
train_ddp.py FAILED
------------------------------------------------------------
Failures:
[1]:
  time      : 2026-12-01_14:53:43
  host      : localhost
  rank      : 1 (local_rank: 1)
  exitcode  : 1 (pid: 1858)
  error_file: <N/A>
  traceback : To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html
------------------------------------------------------------
Root Cause (first observed failure):
[0]:
  time      : 2026-12-01_14:53:43
  host      : localhost
  rank      : 0 (local_rank: 0)
  exitcode  : 1 (pid: 1857)
  error_file: <N/A>
  traceback : To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html
============================================================
```

La vraie erreur (`FileNotFoundError: [Errno 2] No such file or directory: '/nonexistent/cache_128x96.pt'`) est **plus haut** dans la sortie, préfixée par `[rank0]:` : on remonte toujours jusqu'à la première trace.

**Le réseau du homelab.** Deux VM du même serveur Proxmox communiquent par un **pont virtuel** (`vmbr0`, P01), c'est-à-dire par des copies en mémoire, sans passer par un câble : bien plus vite qu'un réseau Ethernet à 1 Gbit/s. Entre deux machines **physiques** reliées à 1 Gbit/s (125 Mo/s), les 44,7 Mo de gradients de ResNet-18 prendraient au moins 0,36 s par pas ($2\,\frac{N-1}{N} \times 44{,}7 / 125$ avec N = 2) : c'est pourquoi les grappes de GPU utilisent des réseaux de 100 à 400 Gbit/s (InfiniBand, RoCE). Autre réalité du homelab : `worker-1` et `worker-2` partagent les 8 cœurs (16 threads) du même Xeon que `dev`. Ils n'ajoutent **aucun** cœur : à deux, avec 4 vCPU chacun, ils auront moins de puissance que `dev` seule (12 vCPU). Le lab leur sert à apprendre le **mécanisme** (rendez-vous, pare-feu, pannes), pas à gagner du temps.

**Comment vérifier.** D'abord `hello_dist.py` sur les deux nœuds : deux lignes, `all_reduce -> 3`. Puis `allreduce_bench.py` (la bande passante du pont virtuel). Enfin `train_ddp.py`, dont les losses doivent égaler celles d'un lancement `--standalone` à deux processus sur une machine.

> ⚠️ **Pièges**
> - **Le pare-feu** : n'ouvrir que le port 29500 ne suffit pas, gloo ouvre d'autres connexions. Sur chaque worker, on autorise **tout ce qui vient de l'autre worker** (`sudo ufw allow from 192.168.1.53`), et rien d'autre.
> - **Le silence** : un nœud qui attend son partenaire n'affiche rien. Vérifie d'abord que les deux `torchrun` sont lancés, avec la même `--master-addr`, le même port et le même `--nnodes`, et des `--node-rank` différents.
> - **Des versions ou du code différents** sur les nœuds : des erreurs étranges, ou des calculs qui divergent en silence. Même environnement (mêmes versions de Python et de PyTorch), même copie du code (`scp` depuis `dev`), mêmes données.
> - **Le mauvais `--master-addr`** : l'adresse du nœud 0 **vue depuis les autres**, jamais `127.0.0.1` ni `localhost` sur de vraies machines différentes.

> 🏭 **En entreprise** — Sur une grappe, on ne lance pas `torchrun` à la main sur chaque machine : un **ordonnanceur** le fait (Slurm dans le calcul scientifique, Kubernetes et ses opérateurs d'entraînement, P12) et fournit adresses et rangs. La tolérance aux pannes passe par des checkpoints fréquents et la reprise : `torchrun --max-restarts 3` relance le groupe après une panne, et le script repart du dernier checkpoint (PJ2).

## §5 · FSDP et ZeRO : découper les états

*Exercices : P10.6, P10.13 (étape E), P10.19.*

**Pourquoi.** Le parallélisme de données garde sur **chaque** GPU les paramètres, les gradients et les états de l'optimiseur : 16 octets par paramètre avec AdamW en float32 (P09 §4). Pour 7 milliards de paramètres, 112 Go par GPU, quel que soit le nombre de GPU. C'est une **redondance** : N copies de la même chose. ZeRO, puis FSDP, la suppriment.

> 🔗 **Pont** — P09 §4 : les quatre parts de la mémoire d'un entraînement et le compte de 16 octets par paramètre. §2 : le reduce-scatter et l'all-gather, les deux moitiés d'un all-reduce.

> 💡 **Intuition** — Une équipe qui partage une encyclopédie : au lieu que chacun en possède les 20 tomes, chacun garde 5 tomes et emprunte aux autres, juste le temps de la lire, la page dont il a besoin. On gagne de la place sur les étagères, on paie des allers-retours. L'analogie s'arrête là : ici, chaque emprunt est collectif (tout le monde reçoit le même tome au même moment, un all-gather).

> 📖 **Définitions** — **ZeRO** (*Zero Redundancy Optimizer*, Rajbhandari et coll., 2020, réalisé dans DeepSpeed de Microsoft) a trois niveaux, de N rangs chacun :
> - **ZeRO-1** : chaque rang ne garde que 1/N des **états de l'optimiseur**, et ne met à jour que sa part des poids, qu'il diffuse ensuite (all-gather) ;
> - **ZeRO-2** : en plus, 1/N des **gradients** : on fait un reduce-scatter au lieu d'un all-reduce, chaque rang ne recevant que la somme de sa part ;
> - **ZeRO-3** : en plus, 1/N des **paramètres** : avant la passe avant (et la passe arrière) de chaque couche, un all-gather reconstitue ses poids complets, qui sont libérés juste après.
>
> **FSDP** (*Fully Sharded Data Parallel*, Zhao et coll., 2023) est la réalisation de ZeRO-3 dans PyTorch. Sa deuxième version, **FSDP2** (`torch.distributed.fsdp.fully_shard`), s'applique **couche par couche, de bas en haut**, puis au modèle entier ; chaque paramètre devient un **DTensor** (*distributed tensor*, un tenseur dont chaque rang ne stocke qu'un morceau ; `.to_local()` donne ce morceau).
>
> Le coût en communications, d'après l'article de ZeRO : ZeRO-1 et ZeRO-2 échangent **autant** que le parallélisme de données (un reduce-scatter et un all-gather valent un all-reduce) ; ZeRO-3 et FSDP, **1,5 fois** plus (les paramètres circulent en plus des gradients).

Le compte, pour 7 milliards de paramètres en float32 avec AdamW, sur 8 GPU (par GPU, avant les activations) :

| | Paramètres | Gradients | États d'AdamW | Total par GPU |
|---|---|---|---|---|
| DDP | 28 Go | 28 Go | 56 Go | 112 Go |
| ZeRO-1 | 28 Go | 28 Go | 7 Go | 63 Go |
| ZeRO-2 | 28 Go | 3,5 Go | 7 Go | 38,5 Go |
| ZeRO-3, FSDP | 3,5 Go | 3,5 Go | 7 Go | 14 Go |

**Exemple réel.** `fsdp_demo.py` (lab, étape E) entraîne un pas d'un réseau de 4 couches linéaires de 2 048 × 2 048 (16,8 millions de paramètres), enveloppé d'abord dans DDP, puis dans FSDP2, et chaque rang compte les octets qu'il garde vraiment. Sur la machine de génération, avec gloo :

```text
$ torchrun --standalone --nproc-per-node 2 --tee 3 fsdp_demo.py
[default0]:rank 0/2 DDP : parameters   67.1 MB, gradients   67.1 MB, AdamW states  134.3 MB, total  268.6 MB; loss 0.012758
[default0]:rank 0/2 FSDP: parameters   33.6 MB, gradients   33.6 MB, AdamW states   67.1 MB, total  134.3 MB; loss 0.012758
$ torchrun --standalone --nproc-per-node 4 --tee 3 fsdp_demo.py
[default0]:rank 0/4 DDP : parameters   67.1 MB, gradients   67.1 MB, AdamW states  134.3 MB, total  268.6 MB; loss 0.012758
[default0]:rank 0/4 FSDP: parameters   16.8 MB, gradients   16.8 MB, AdamW states   33.6 MB, total   67.1 MB; loss 0.012758
```

(Seules les lignes du rang 0 sont recopiées ; les autres rangs affichent les mêmes nombres.) 16 octets par paramètre avec DDP, 16/N avec FSDP, et la **même loss** : FSDP calcule la même chose, il range autrement.

**Les surcouches.** Écrire le code de DDP ou de FSDP à la main est formateur ; en équipe, on utilise souvent une bibliothèque qui le cache :
- **Accelerate** (Hugging Face, version 1.16.0) : on garde sa boucle, on passe modèle, optimiseur et `DataLoader` à `accelerator.prepare(...)`, on remplace `loss.backward()` par `accelerator.backward(loss)`, et on lance avec `accelerate launch` ; un fichier de configuration choisit DDP, FSDP ou DeepSpeed ;
- **Lightning** (PyTorch Lightning, version 2.6.6) : on range le modèle et son pas d'entraînement dans une classe `LightningModule`, et un `Trainer(accelerator="gpu", devices=2, strategy="ddp")` fait la boucle, le lancement, le sampler distribué et la sauvegarde.

Le workbook ne les installe pas (elles cachent justement ce que ce module veut montrer) : leurs versions ont été vérifiées sur PyPI le 1er décembre 2026, leur code n'est pas exécuté ici.

**Comment vérifier.** La loss d'un pas doit être la même avec DDP et FSDP sur les mêmes données (à la tolérance près) ; la mémoire par rang doit être divisée par N (`fsdp_demo.py` sur CPU ; `torch.cuda.max_memory_allocated()` sur GPU, P09 §4).

> ⚠️ **Pièges**
> - **FSDP sur un petit modèle** : 1,5 fois plus de communications pour économiser une mémoire dont on n'avait pas besoin ; DDP est plus rapide.
> - **`fully_shard` appliqué seulement au modèle entier** : tous les paramètres forment un seul groupe, reconstitué en entier avant la passe avant ; la mémoire de pointe ne baisse presque pas. On l'applique d'abord à chaque bloc (couche ou bloc de transformer), puis à la racine.
> - **Sauvegarder un modèle FSDP avec un simple `state_dict()`** : chaque rang n'a que son morceau. PyTorch a `torch.distributed.checkpoint`, qui écrit un checkpoint **découpé** (chaque rang écrit sa part, en parallèle) ou le rassemble.
> - **Croire que FSDP découpe les activations** : non ; elles restent proportionnelles au batch local (le checkpointing de P09 §4 s'y ajoute).

> 🏭 **En entreprise** — FSDP (ou DeepSpeed ZeRO) est la façon courante d'affiner un modèle de quelques milliards de paramètres sur quelques GPU (P17). En entretien : « Que découpe ZeRO-3, que coûte-t-il ? » → paramètres, gradients et états de l'optimiseur ; 16/N octets par paramètre ; 1,5 fois les communications de DDP.

## §6 · Plusieurs GPU, et ce qu'on y gagne

*Exercices : P10.15, P10.16.*

**Pourquoi.** C'est sur GPU que DDP prend tout son sens : un processus par GPU, NCCL pour les échanges. Kaggle prête deux T4 dans la même session : de quoi faire un vrai DDP multi-GPU, et mesurer son **efficacité**.

> 🔗 **Pont** — P09 §1 et §3 : synchroniser avant de lire l'horloge, la précision mixte float16 sur la T4 (`autocast`, `GradScaler`). P09, lab G : un notebook Kaggle « GPU T4 x2 ».

> 📖 **Définitions**
> - **Un processus par GPU** : le processus de rang local r choisit le GPU r avant tout (`torch.cuda.set_device(local_rank)`), y place le modèle, et passe `device_ids=[local_rank]` à DDP. Deux rangs sur le même GPU font échouer NCCL (message rapporté sur les forums de PyTorch : `Duplicate GPU detected : rank 1 and rank 0 both on CUDA device …`).
> - **Accélération** (*speedup*) : $S(N) = \frac{\text{débit à } N \text{ GPU}}{\text{débit à 1 GPU}}$, en images par seconde. **Efficacité** : $E(N) = S(N)/N$ ; 100 % serait parfait.
> - **Passage à l'échelle faible** (*weak scaling*) : chaque rang garde son batch, le batch effectif grandit avec N (le cas de `train_ddp.py`). **Fort** (*strong scaling*) : le batch effectif reste fixe, chaque rang en traite 1/N. Le second est plus dur : chaque rang a moins de travail pour la même quantité d'échanges.

**Les T4 de Kaggle.** La T4 se branche en **PCIe 3.0 x16** (32 Go/s annoncés par NVIDIA, les deux sens ensemble, soit environ 16 dans chaque sens), **sans** NVLink. Au mieux, un all-reduce des 44,7 Mo de gradients de ResNet-18 entre deux T4 prendrait donc environ 3 ms (44,7 Mo à 16 Go/s ; N = 2), à comparer à la durée d'un pas. Dans une machine virtuelle, l'accès direct d'un GPU à l'autre (*P2P*, *peer-to-peer*) peut être indisponible : NCCL passe alors par la mémoire du CPU, plus lentement. `NCCL_DEBUG=INFO` affiche le chemin choisi. Le lab (étape G) mesure tout cela : le workbook n'a pas de mesure validée sur les T4 (elle est « à valider sur Kaggle » dans `suivi/PROGRESS.md`).

**Exemple réel : l'efficacité sur CPU.** Sur la machine de génération, le débit à 2 rangs (212 images/s) contre 119 à 1 rang : $S = 1{,}78$, $E = 89\,\%$ (passage à l'échelle faible). En fort (batch effectif 64 : 1 rang de 64 contre 2 rangs de 32, un thread par rang dans les deux cas) : 116 contre 211 images/s, $S = 1{,}82$, $E = 91\,\%$. Ici, le fort fait même un peu mieux que le faible, contrairement à la règle : ce CNN échange très peu (0,88 Mo par pas), un batch de 32 tient mieux dans les caches qu'un batch de 64, et l'écart est de l'ordre de la variation d'une exécution à l'autre (le pas d'un processus d'un thread a mesuré 537,0 puis 553,3 ms). Où passent les 11 % ? `train_ddp.py --bench-comm` chronomètre des pas avec, puis sans l'all-reduce (`model.no_sync()`, qui le suspend) :

```text
$ torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /tmp/p08data/tv --bench-comm 15
world 2 (gloo), device cpu, 1 threads per rank; batch 64 per rank, global 128; lr 4.24e-03 (sqrt); 13 steps per epoch
step with the all-reduce 631.0 ms, without 605.1 ms: the gradient exchange costs 26.0 ms per step (4%)
$ torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /tmp/p08data/tv --bench-comm 10 --model resnet18 --batch-size 16
world 2 (gloo), device cpu, 1 threads per rank; batch 16 per rank, global 32; lr 2.12e-03 (sqrt); 55 steps per epoch
step with the all-reduce 566.2 ms, without 480.3 ms: the gradient exchange costs 85.9 ms per step (15%)
```

Pour le CNN de TriVision, l'échange coûte 4 % du pas ; le reste de la perte vient du partage du processeur (deux processus sur 2 vCPU, qui se disputent aussi les caches et la mémoire). Pour ResNet-18, 50 fois plus de paramètres et moins de calcul par image (batch de 16) : l'échange monte à 15 %, plus que les 45 ms d'un all-reduce de 44,7 Mo (§2), parce que sur CPU, l'addition des gradients prend aussi du calcul, sur les mêmes cœurs. La règle générale : **l'efficacité baisse quand le rapport échanges / calcul monte** (plus de paramètres, moins d'images par rang, un réseau plus lent, plus de rangs).

**Comment vérifier.** `nvidia-smi` doit montrer **deux** processus, un par GPU, et les deux GPU occupés ; la sortie de `train_ddp.py` donne le débit ; l'accuracy doit rester comparable à celle d'un GPU (avec le learning rate recalé). Calcule S et E à partir de **tes** mesures, médianes après échauffement.

> ⚠️ **Pièges**
> - **Comparer des débits mesurés différemment** : même nombre d'epochs, mêmes pas d'échauffement exclus, même précision (`--amp` des deux côtés).
> - **Oublier `torch.cuda.set_device(local_rank)`** : les deux processus prennent le GPU 0.
> - **Un démarrage qui bloque sur NCCL** : sur certaines machines, le transport direct entre GPU pose problème ; `NCCL_P2P_DISABLE=1` le désactive (plus lent, mais fiable) ; à n'essayer qu'en cas de blocage.
> - **Laisser tourner la session Kaggle** : le quota compte tant qu'elle est ouverte.

> 🏭 **En entreprise** — L'efficacité du passage à l'échelle est le chiffre qu'on surveille quand on ajoute des GPU : au-delà d'un certain N, chaque GPU ajouté rapporte de moins en moins, et coûte autant. On augmente alors le travail par GPU (batch local plus grand), on recouvre mieux les échanges, ou l'on regroupe les GPU les plus bavards dans un même serveur.

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| plus lent avec 2 processus qu'avec 1 sur CPU | trop de threads (surcharge), ou un seul thread par processus | threads = cœurs / processus de la machine (§3) |
| programme bloqué, sans message | une collective appelée par certains rangs seulement ; des rangs avec plus de batches que d'autres | collectives hors des `if rank == 0` ; `DistributedSampler`, `drop_last=True` (§2, §3) |
| le même ordre des exemples à chaque epoch | `set_epoch` oublié | `sampler.set_epoch(epoch)` au début de chaque epoch (§3) |
| checkpoint illisible (`PytorchStreamReader failed reading zip archive`) | plusieurs rangs écrivent le même fichier | rang 0 seul, écriture atomique, barrière (§3) |
| `Missing key(s)` / `Unexpected key(s) … "module.…"` | état sauvé depuis le modèle enveloppé | `model.module.state_dict()` (§3) |
| `Expected to have finished reduction in the prior iteration…` au 2e pas | un paramètre ne sert pas à la loss | le retirer, ou `find_unused_parameters=True` (§3) |
| `SyncBatchNorm layers only work with GPU modules` | `SyncBatchNorm` sur CPU | BatchNorm ordinaire sur CPU (§3) |
| un nœud qui attend sans rien dire | l'autre nœud n'est pas lancé, ou ne joint pas le rendez-vous | mêmes options partout, pare-feu, interface réseau (§4) |
| `Connection closed by peer` | l'autre nœud s'est arrêté | lire la sortie de l'autre nœud ; reprendre au checkpoint (§4) |
| mémoire par GPU qui ne baisse pas avec N | DDP garde tout sur chaque rang | FSDP ou ZeRO (§5) |
| efficacité faible | échanges trop gros par rapport au calcul | batch local plus grand, réseau plus rapide, moins de rangs (§6) |

## Auto-évaluation

- [ ] Je sais dire, pour un modèle et un matériel donnés, quelle forme de parallélisme essayer d'abord, et pourquoi (§1).
- [ ] Je sais expliquer broadcast, all-reduce, all-gather et reduce-scatter, dérouler un all-reduce en anneau sur 3 rangs et dire ce que chaque rang envoie (§2).
- [ ] Je sais lancer un entraînement avec `torchrun`, régler les threads par processus, et lire les variables d'environnement qu'il fixe (§3).
- [ ] Je sais ce que fait DDP à la construction et pendant `backward()`, et pourquoi les poids restent identiques sans être échangés (§3).
- [ ] Je sais utiliser `DistributedSampler` avec `set_epoch`, calculer un batch effectif et proposer un learning rate pour un nouveau batch (§3).
- [ ] Je sais écrire une sauvegarde sûre en distribué et la relire dans un modèle ordinaire (§3).
- [ ] Je sais lancer un entraînement sur deux machines, ouvrir ce qu'il faut dans le pare-feu, et reconnaître ce qui se passe quand un nœud manque ou tombe (§4).
- [ ] Je sais ce que découpent ZeRO-1, -2, -3 et FSDP, ce qu'ils économisent et ce qu'ils coûtent (§5).
- [ ] Je sais mesurer l'accélération et l'efficacité d'un entraînement distribué et expliquer ce qui les fait baisser (§6).

## Pour aller plus loin

- **La documentation de PyTorch 2.11** : [`torch.distributed`](https://docs.pytorch.org/docs/2.11/distributed.html) (groupes, collectives, backends, délais d'expiration) ; [`DistributedDataParallel`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.parallel.DistributedDataParallel.html) (seaux, `no_sync`, `find_unused_parameters`) ; [`torchrun`](https://docs.pytorch.org/docs/2.11/elastic/run.html) ; [FSDP2, `fully_shard`](https://docs.pytorch.org/docs/2.11/distributed.fsdp.fully_shard.html) ; [le tutoriel de DDP](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html).
- **S. Li et coll., « PyTorch Distributed: Experiences on Accelerating Data Parallel Training »**, VLDB 2020, [arXiv:2006.15704](https://arxiv.org/abs/2006.15704) : comment DDP range les gradients en seaux et recouvre les échanges.
- **P. Goyal et coll., « Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour »**, 2017, [arXiv:1706.02677](https://arxiv.org/abs/1706.02677) : la règle linéaire et le warmup.
- **S. Malladi, K. Lyu, A. Panigrahi, S. Arora, « On the SDEs and Scaling Rules for Adaptive Gradient Algorithms »**, NeurIPS 2022, [arXiv:2205.10287](https://arxiv.org/abs/2205.10287) : la règle de la racine carrée pour Adam.
- **S. Rajbhandari et coll., « ZeRO: Memory Optimizations Toward Training Trillion Parameter Models »**, SC 2020, [arXiv:1910.02054](https://arxiv.org/abs/1910.02054) ; **Y. Zhao et coll., « PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel »**, VLDB 2023, [arXiv:2304.11277](https://arxiv.org/abs/2304.11277).
- **Y. Huang et coll., « GPipe »**, NeurIPS 2019, [arXiv:1811.06965](https://arxiv.org/abs/1811.06965) ; **M. Shoeybi et coll., « Megatron-LM »**, 2019, [arXiv:1909.08053](https://arxiv.org/abs/1909.08053) : le pipeline et les tenseurs.
- **A. Grattafiori et coll. (Meta), « The Llama 3 Herd of Models »**, 2024, [arXiv:2407.21783](https://arxiv.org/abs/2407.21783), §3.3 : quatre formes de parallélisme sur 16 384 GPU, et la fiabilité à cette échelle.
- **[nccl-tests](https://github.com/NVIDIA/nccl-tests)** de NVIDIA, et sa page sur la différence entre `algbw` et `busbw`.
