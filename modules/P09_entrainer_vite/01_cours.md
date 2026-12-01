# P09 · Entraîner vite — fiche de cours

| | |
|---|---|
| **Durée** | 10 h 30 : lecture 2 h 30, questions 1 h 15, katas 2 h 50, lab 3 h 40, entretiens 15 min (+ 30 min pour l'extension facultative 🚀⁺) |
| **Métiers** | ML Engineer, AI Research Engineer |
| **Quand** | après le chapitre 24 de workbookIA (PyTorch en pratique 2 : améliorer, chercher, CNN et RNN) |
| **Prérequis** | workbookIA ch. 18 (§18.12 : ce que la passe avant garde pour la passe arrière ; §18.12.5 : les mini-batches), ch. 19 (§19.5.5 : les deux moyennes d'Adam ; §19.8 : le planning en cosinus), ch. 21 (§21.2.3 : le partage de poids ; §21.7 : la couche de convolution), ch. 23 (§23.3.5 : le *device* ; 🧮 de §23.10.3 : $6 \times P \times N$), ch. 24 (§24.4 : les CNN ; §24.7 : précision mixte et compilation) ; workbookMaths M09a (§3 : le coût d'un produit de matrices) ; P05 (§2 : l'ordre des additions), P07 (§1 : stockage et *strides* ; §2 : types numériques et Tensor Cores ; §3 : l'autograd ; §5 : les hooks), P08 (§1 : `DataLoader` et workers ; §2 : la boucle ; §6 : TriVision) |
| **Matériel** | 🖥️ la VM `dev` (12 vCPU) ; 🚀 un notebook Kaggle avec « GPU T4 x2 » (environ 30 min de quota) ; 🚀⁺ facultatif : une L4 sur Colab Pro |

## Ce que tu sauras faire

1. **Mesurer** honnêtement la durée d'un pas d'entraînement (échauffement, synchronisation, médiane), **profiler** une boucle avec `torch.profiler` et **lire** une trace (§1).
2. **Repérer** et **supprimer** un goulot du chargement des données : décodage, format, workers, transferts (§2).
3. **Entraîner** en précision mixte (`autocast`, `GradScaler`), en sachant pourquoi on met la loss à l'échelle et ce que ton matériel sait calculer vite : le Xeon du homelab, une T4, une L4 (§3).
4. **Estimer** la mémoire d'un entraînement (paramètres, gradients, états de l'optimiseur, activations) et la **réduire** par l'accumulation de gradient et l'*activation checkpointing* (§4).
5. **Accélérer** un modèle avec `torch.compile` et le format `channels_last`, en mesurant le coût de la compilation et des recompilations (§5).
6. **Dire** si une opération est limitée par le calcul ou par la mémoire (le modèle *roofline*), et en déduire quelle optimisation peut aider (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. On n'optimise que ce qu'on a mesuré : un pas d'entraînement = **attente des données** + **calcul** ; on chauffe, on synchronise le GPU, on garde la **médiane** (§1).
2. Le **profileur** dit quelles opérations prennent le temps ; sa **trace** se lit dans Perfetto, une ligne de temps par fil d'exécution (§1).
3. Un GPU qui attend ses données ne sert à rien : décoder moins (ou une seule fois), garder les images en `uint8`, préparer en parallèle (**workers**) sans voler les cœurs du calcul (§2).
4. La **précision mixte** calcule produits de matrices et convolutions en 16 bits, garde le reste et les **poids maîtres** en float32 ; en float16, le **`GradScaler`** multiplie la loss pour que les petits gradients ne s'annulent pas (§3).
5. Un type court n'est rapide que si le matériel le calcule : bfloat16 sur les Xeon récents et les GPU Ampere et suivants (L4), float16 sur la T4 ; ailleurs, il est **émulé**, donc lent (§3).
6. La mémoire d'un entraînement : paramètres + gradients + états de l'optimiseur (**16 octets par paramètre** avec AdamW en float32) + **activations**, qui grandissent avec le batch et dominent souvent (§4).
7. L'**accumulation** de gradient donne le gradient d'un grand batch avec la mémoire d'un petit ; l'**activation checkpointing** échange de la mémoire contre du calcul (§4).
8. **`torch.compile`** capture le modèle en graphe et génère du code fusionné : premier pas très lent, puis plus rapide ; une nouvelle forme d'entrée provoque une **recompilation** (§5).
9. **`channels_last`** range une image pixel par pixel plutôt que canal par canal : les convolutions de oneDNN et cuDNN vont plus vite (§5).
10. **Roofline** : vitesse atteignable = min(plafond de calcul, intensité arithmétique × bande passante) ; une opération à peu de FLOP par octet (ReLU, BatchNorm, addition) est limitée par la mémoire, et aucun calcul plus rapide ne l'aidera (§6).

---

## §1 · Où passe le temps : mesurer, puis profiler

*Exercices : P09.1, P09.7, P09.12 (étapes B et C), P09.13 (étape H).*

**Pourquoi.** Une heure de GPU coûte de quelques dizaines de centimes à plusieurs euros ; un entraînement de modèle de langage en consomme des milliers. Diviser la durée par deux, c'est diviser la facture par deux, ou faire deux fois plus d'expériences. Mais l'intuition se trompe souvent sur ce qui est lent : on accélère le modèle alors que le processeur passe son temps à décoder des JPEG. La règle des ingénieurs de performance : **mesurer d'abord**, changer **une seule chose**, mesurer de nouveau.

> 💡 **Intuition** — Une chaîne d'assemblage : un camion apporte les pièces (les données), une machine les assemble (le calcul). Si la machine attend le camion la moitié du temps, en acheter une deux fois plus rapide ne fera presque rien gagner : il faut d'abord un camion plus rapide, ou un second camion qui charge pendant que la machine travaille. L'analogie s'arrête là : dans un ordinateur, le camion et la machine se partagent souvent les mêmes cœurs, et accélérer l'un peut ralentir l'autre (§2).

> 📖 **Définitions**
> - Le **débit** (*throughput*) d'un entraînement : le nombre d'exemples traités par seconde (ici, des images par seconde). La **durée d'un pas** : le temps d'une mise à jour des poids, du batch reçu jusqu'au pas de l'optimiseur. Débit = taille du batch / durée d'un pas.
> - L'**échauffement** (*warm-up*) : les premiers pas, plus lents (allocation de mémoire, choix des algorithmes de convolution, compilation, fichiers pas encore en cache) ; on ne les compte pas.
> - La **médiane** d'une série de durées : la valeur du milieu une fois triées. Contrairement à la moyenne, un pas exceptionnellement lent (le système qui fait autre chose) ne la déplace presque pas.
> - Un GPU est **asynchrone** : le processeur lui envoie des ordres de calcul, des **kernels** (un *kernel* est une fonction qui s'exécute sur le GPU, en parallèle sur des milliers de cœurs), qui s'empilent dans une file d'attente ; l'appel Python rend la main **avant** que le calcul soit fait. **Synchroniser** (`torch.cuda.synchronize()`), c'est attendre que la file soit vide. Sur CPU, chaque opération est terminée quand elle rend la main : il n'y a rien à attendre.
> - Un **profileur** enregistre, pendant l'exécution, le début et la durée de chaque opération ; le résultat est une **trace**. Celui de PyTorch est `torch.profiler` ; il écrit la trace au format JSON de Chrome, que lit **Perfetto** (<https://ui.perfetto.dev>), un visualiseur qui tourne dans le navigateur : la trace y est lue **localement**, sans être envoyée à un serveur.

Le chronomètre correct a quatre règles, que tu codes dans le kata P09.7 : **chauffer** (quelques appels non comptés), **synchroniser** avant de lire l'horloge (au début et à la fin de chaque mesure), **répéter**, et garder la **médiane**. `time.perf_counter()` est l'horloge à utiliser : la plus précise, et elle ne recule jamais (contrairement à `time.time()`, qu'une mise à l'heure du système peut faire sauter).

> 🔗 **Pont** — workbookIA ch. 24, §24.7, « Mesurer honnêtement » : chauffer, mesurer plusieurs pas, garder la médiane, synchroniser le GPU. Ici on en fait un outil, puis on découpe le pas en morceaux.

**Découper un pas.** Le script du lab, `fast_train.py`, entraîne un petit CNN sur TriVision (P08 §6), en images de 128 × 96, et mesure séparément, à chaque pas, deux durées : l'**attente des données** (le temps que met `next(batches)` à rendre un batch, plus sa préparation : normalisation, retournement aléatoire) et le **calcul** (passe avant, passe arrière, pas de l'optimiseur). Dans sa configuration de départ, celle d'un premier jet (chaque JPEG décodé à chaque epoch, aucun worker, float32), sur la machine de génération (2 vCPU d'un Xeon récent ; ta VM `dev` en a 12) :

```text
$ python fast_train.py
config: data=jpeg workers=0 batch=64 threads=2 precision=fp32 channels_last=False compile=False device=cpu
first step: 0.43 s
epoch 1/1: 28 steps so far, mean loss of the epoch's last 10 steps 1.184
per step (median of 25): data 101.5 ms + compute 278.5 ms = 380.0 ms (data 27%); 168 images/s
whole training: 10.6 s for 28 steps
val accuracy: 0.524
```

Plus d'un quart du temps se passe à **attendre** les images. Sur ta VM, avec ses 12 vCPU, cette proportion changera : dans quel sens, et pourquoi ? C'est le 🔮 de l'étape B du lab.

**Le profileur.** Découper à la main ne dit pas *quelles* opérations coûtent. `torch.profiler` le dit :

```python
from torch.profiler import ProfilerActivity, profile, record_function, schedule

with profile(
    activities=[ProfilerActivity.CPU],  # + ProfilerActivity.CUDA on a GPU
    schedule=schedule(wait=3, warmup=1, active=3),  # skip 3 steps, warm 1, record 3
    on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
) as prof:
    for images, labels in loader:
        with record_function("compute"):  # a named span in the trace
            ...  # forward, backward, optimizer step
        prof.step()  # tells the profiler a step has ended
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))
```

Le `schedule` évite de tout enregistrer : il attend 3 pas (l'échauffement), en enregistre 1 sans le garder (le profileur s'échauffe aussi), puis 3. `record_function` ajoute une étiquette à toi dans la trace. Le tableau, pour les trois pas enregistrés (extrait) :

```text
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls
                             aten::convolution_backward        29.67%     341.970ms        29.69%     342.240ms      28.520ms            12
enumerate(DataLoader)#_SingleProcessDataLoaderIter._...        24.82%     286.102ms        25.59%     295.047ms      98.349ms             3
                               aten::mkldnn_convolution        14.04%     161.803ms        14.05%     162.002ms      13.500ms            12
                          aten::max_pool2d_with_indices         7.66%      88.350ms         7.66%      88.350ms       9.817ms             9
                                aten::native_batch_norm         7.59%      87.497ms         7.60%      87.655ms       7.305ms            12
                       aten::native_batch_norm_backward         4.82%      55.607ms         4.83%      55.725ms       4.644ms            12
Self CPU time total: 1.153s
```

Chaque ligne est une opération de PyTorch (`aten::…` : ATen est la bibliothèque C++ des opérations de PyTorch). **Self CPU** est le temps passé dans l'opération **elle-même** ; **CPU total** y ajoute les opérations qu'elle appelle. `# of Calls` : 12 convolutions pour 3 pas, donc 4 par pas (le modèle en a 4). `mkldnn_convolution` est la convolution de **oneDNN** (anciennement MKL-DNN), la bibliothèque d'Intel qui calcule les opérations de deep learning sur CPU. Deux lectures : le chargement des données (`enumerate(DataLoader)…`, 98 ms par appel) pèse un quart du total ; et la passe **arrière** des convolutions coûte un peu plus du **double** de la passe avant (342 ms contre 162 ms), comme le prévoit le compte des opérations (§6).

La trace, elle, se regarde. Le kit du lab contient `show_trace.py`, qui la résume et la dessine pour une machine sans navigateur ; Perfetto montre la même chose, en interactif (zoom, clic sur une opération pour sa durée exacte) :

![Trois pas d'entraînement côte à côte, de 380 ms chacun. Sur la ligne du milieu, chaque pas commence par un bloc orange d'environ 100 ms (les données) suivi d'un long bloc bleu (le calcul). Sur la ligne du bas, le bloc bleu se décompose en une suite d'opérations vertes (la passe avant, environ 120 ms) puis rouges (la passe arrière, environ 160 ms)](figures/trace_baseline.png)

*À regarder : le premier quart de chaque pas, le processeur ne calcule rien pour le modèle, il prépare des images ; le rouge de la passe arrière est plus long que le vert de la passe avant.*

**Comment vérifier.** La durée d'un pas multipliée par le nombre de pas doit retomber près de la durée totale (0,380 s × 28 = 10,6 s : la ligne `whole training`) ; deux exécutions de suite doivent donner les mêmes médianes à quelques pour cent près (l'exécution avec `--profile`, plus bas, a donné 384,5 ms par pas) ; le profileur ajoute un peu de travail : on mesure les durées **sans** lui, on s'en sert pour savoir **où** regarder.

> ⚠️ **Pièges**
> - **Compter le premier pas** : 0,43 s ici contre 0,38 s ensuite ; avec `torch.compile`, 27 s contre 0,2 s (§5). Toujours chauffer.
> - **Oublier de synchroniser le GPU** : sans `torch.cuda.synchronize()`, on mesure le temps d'**envoyer** les kernels, pas celui de les exécuter. L'étape H du lab te le fait mesurer sur Kaggle : la colonne `no-sync ms` de `gpu_bench.py`.
> - **La synchronisation cachée** : `loss.item()`, `print(tensor)` ou `tensor.cpu()` attendent le GPU. Un `.item()` à chaque pas fige le processeur jusqu'à la fin du calcul et l'empêche de préparer la suite ; on journalise toutes les N étapes, ou l'on accumule la loss dans un tenseur.
> - **Changer deux choses à la fois** : on ne sait plus laquelle a aidé. Un réglage, une mesure, une ligne dans ton journal.
> - **Mesurer sur une machine occupée** : un autre programme qui calcule (une compilation, un second entraînement) fausse tout. Ferme ce qui tourne, et répète la mesure.

> 🏭 **En entreprise** — Le premier réflexe sur GPU est `nvidia-smi` (l'outil de NVIDIA qui affiche l'état des GPU) : une colonne `GPU-Util` loin de 100 % pendant l'entraînement veut dire que le GPU attend, le plus souvent ses données (§2). Ensuite, une trace de quelques pas avec `torch.profiler`. Les équipes gardent un **journal des optimisations** : la configuration, la mesure avant, la mesure après, la machine. En entretien, « comment accélères-tu un entraînement ? » attend « je mesure d'abord où passe le temps », pas une liste d'astuces.

## §2 · Le goulot du `DataLoader`

*Exercices : P09.2, P09.11, P09.12 (étape C).*

**Pourquoi.** Le GPU calcule pendant que le processeur prépare le batch suivant ; si la préparation dure plus longtemps que le calcul, le GPU attend, et chaque accélération du modèle est perdue. Sur un serveur à plusieurs GPU, c'est la première cause de lenteur.

> 🔗 **Pont** — P08 §1 : un `DataLoader` enchaîne échantillonneur, `Dataset` et `collate_fn` ; ses **workers** sont des processus qui préparent les batches en parallèle ; `pin_memory=True` place les batches dans une mémoire « épinglée » que le GPU peut lire directement. L'étape G6 du lab de P08 a mesuré une epoch de **chargement seul** : 2,95 s en décodant les JPEG, 0,05 s en lisant le cache. Ici, on mesure ce que ça change **pendant** un entraînement.

**Ce qui coûte.** Pour chaque image : **lire** le fichier, le **décoder** (transformer le JPEG compressé en tableau de pixels), le **transformer** (réduire, augmenter), puis **assembler** le batch et le **transférer** vers le GPU. Le décodage domine souvent : une photo de 512 × 384 contient 196 608 pixels, et le décodeur JPEG doit tous les reconstruire, même si l'on réduit ensuite l'image à 128 × 96.

**Trois remèdes, mesurés.** Avec `fast_train.py`, sur la machine de génération (médianes par pas) :

| Configuration | Attente des données | Calcul | Total | Images/s |
|---|---|---|---|---|
| JPEG, 0 worker (départ) | 101,5 ms | 278,5 ms | 380,0 ms | 168 |
| JPEG décodé en **mode brouillon** (`--draft`) | 33,3 ms | 278,3 ms | 311,6 ms | 205 |
| JPEG, **1 worker** | 29,0 ms | 317,0 ms | 346,0 ms | 185 |
| JPEG, **2 workers** | 11,8 ms | 335,5 ms | 347,3 ms | 184 |
| brouillon + 1 worker | 13,5 ms | 281,4 ms | 294,9 ms | 217 |
| **cache** `uint8` (`--data cache`) | 5,9 ms | 268,6 ms | 274,5 ms | 233 |

1. **Décoder moins.** Un JPEG est fait de blocs de 8 × 8 pixels, codés par fréquences : le décodeur peut ne reconstruire que les basses fréquences et sortir directement l'image à 1/2, 1/4 ou 1/8 de sa taille. Pillow l'appelle le **mode brouillon** (`image.draft("RGB", (128, 96))`). Ici, 512 × 384 divisé par 4 donne exactement 128 × 96 : `python data.py decode` mesure **1,56 ms** par image en décodage complet, **0,43 ms** en brouillon. Les pixels ne sont pas identiques (le filtre de réduction diffère) : l'accuracy d'une epoch change un peu (0,519 contre 0,524).
2. **Décoder une seule fois.** Le **cache** de P08, refait en 128 × 96 : toutes les images décodées une fois pour toutes, rangées en `uint8` (un octet par valeur de pixel, de 0 à 255) dans un seul fichier de 93 Mo. L'attente tombe à 6 ms (rassembler 64 images et les normaliser). Le prix : la place sur le disque et en mémoire, et l'augmentation de données doit se faire **sur les tenseurs**, après le chargement (ici, un retournement gauche-droite sur le batch entier).
3. **Préparer en parallèle.** Avec des workers, le batch suivant se prépare **pendant** le calcul : c'est le **recouvrement** (*overlap*). L'attente baisse (11,8 ms avec 2 workers), mais le calcul monte de 278 à 335 ms : sur 2 vCPU, les workers **volent** les cœurs du calcul. Le total gagne à peine. Sur ta VM, PyTorch prend par défaut un thread de calcul par vCPU (la ligne `config:` affiche `threads=12`) : des workers en plus s'y partagent aussi les cœurs du calcul, à moins de baisser le nombre de threads du calcul (`--threads`, c'est-à-dire `torch.set_num_threads`, P08 §1). Qu'y gagneras-tu ? C'est le 🔮 de l'étape C.

**Le format.** Garder les images en `uint8` et les convertir en float32 **sur le device, par batch**, plutôt qu'image par image dans le `Dataset`, a trois avantages : quatre fois moins d'octets à lire et à transférer, une seule opération pour tout le batch, et sur GPU, une conversion faite par le GPU. C'est ce que fait `data.normalize` dans le kit.

**Le transfert vers le GPU.** `x.to("cuda", non_blocking=True)` depuis une mémoire épinglée lance la copie **sans attendre** qu'elle soit finie : elle se fait pendant que le GPU calcule autre chose. Sans mémoire épinglée, la copie est synchrone. Le lab Kaggle va plus loin : les 1 765 images d'entraînement (260 Mo en `uint8`, 256 × 192 ; `gpu_bench.py` affiche 248 MiB : un **Mio**, ou mébioctet, vaut $2^{20} = 1\,048\,576$ octets, un peu plus qu'un Mo de $10^6$) tiennent dans les 16 Go de la T4 ; on les y copie **une fois**, et les batches se tirent directement sur le GPU. Plus de `DataLoader` du tout.

> ⚠️ **Pièges**
> - **Relire un gros fichier à chaque exemple** : un `__getitem__` qui ouvre un `.npz` (une archive de tableaux NumPy) et y lit `data["images"][i]` relit et copie **tout** le tableau à chaque appel. Mesuré, pour des images de 3 × 96 × 128 : 0,81 ms par exemple pour un fichier de 100 images, 5,0 ms pour 1 000, 17,7 ms pour 1 765 (31 s par epoch) ; le coût d'une epoch grandit comme le **carré** du nombre d'images. C'est le kata 🐛 P09.11.
> - **Plus de workers que de cœurs libres** : ils se battent avec le calcul (mesuré plus haut).
> - **Des transformations pixel par pixel en Python** : une boucle Python sur 196 608 pixels prend des dizaines de millisecondes ; une opération de tenseur, quelques microsecondes.
> - **Des données sur un disque réseau** (un partage NFS, P01) : chaque lecture paie la latence du réseau ; on copie le dataset sur le disque local avant d'entraîner.

> 🏭 **En entreprise** — Les gros datasets d'images ne sont pas des millions de petits fichiers : on les regroupe en archives séquentielles (des fichiers `tar` de quelques centaines de Mo, lus d'un bout à l'autre, avec la bibliothèque WebDataset par exemple) ou dans des formats prêts à l'emploi. NVIDIA fournit DALI, une bibliothèque qui décode les JPEG **sur le GPU** quand le processeur ne suit plus. Ton réflexe à vendre en entretien : « si le GPU n'est pas à 100 %, je regarde le chargement des données avant le modèle ».

## §3 · La précision mixte : float16, bfloat16, `autocast`, `GradScaler`

*Exercices : P09.3, P09.13, P09.15.*

**Pourquoi.** Une T4 calcule 8,1 TFLOPS (mille milliards d'opérations par seconde, §6) en float32, et **65** en précision mixte float16 grâce à ses *Tensor Cores* (P07 §2 : des unités spécialisées dans les produits de matrices en types courts) ; une L4, 30,3 en float32 et 121 en bfloat16 (fiches techniques de NVIDIA). NVIDIA nomme chaque génération de ses GPU : **Turing** (2018, la T4), **Ampere** (2020, l'A100), **Ada Lovelace** (2022, la L4), **Hopper** (2022, la H100) ; ce qu'un GPU sait calculer vite dépend de sa génération. Les activations gardées pour la passe arrière prennent deux fois moins de place en 16 bits (§4). Sur un GPU récent, la précision mixte est la première accélération, souvent un facteur 2 à 3 sur un entraînement complet.

> 🔗 **Pont** — workbookIA ch. 24, §24.7 : la boucle en précision mixte (`torch.autocast`, `torch.amp.GradScaler`) et la raison de la mise à l'échelle. P07 §2 : la plage et la précision de float16 (débordement au-delà de 65 504, annulation sous $3 \times 10^{-8}$) et de bfloat16 (la plage de float32, environ 3 chiffres significatifs) ; un type court n'est rapide que si le processeur a les **instructions** qui le calculent. Ici : ce que fait vraiment `autocast`, pourquoi et comment le `GradScaler` change d'échelle, et ce que vaut chaque type sur tes trois machines.

> 💡 **Intuition** — Un comptable fait ses brouillons au crayon, vite, avec trois chiffres significatifs, mais recopie chaque total au stylo dans le grand livre, avec tous les chiffres. Les brouillons, ce sont les produits de matrices en 16 bits ; le grand livre, les **poids maîtres** en float32, mis à jour par l'optimiseur. L'analogie s'arrête là : le comptable choisit lui-même ce qui va au crayon ; ici, c'est une liste fixée par PyTorch, et un nombre trop petit pour le crayon devient **zéro** sans prévenir.

> 📖 **Définitions**
> - La **précision mixte** (*mixed precision*) : calculer certaines opérations en 16 bits et les autres en float32 dans le même modèle. Les **poids maîtres** (*master weights*) restent en float32 : c'est sur eux que l'optimiseur fait ses petites mises à jour, qui disparaîtraient en 16 bits (en bfloat16, deux nombres voisins de 1 sont distants de $7{,}8 \times 10^{-3}$, P07 §2 : 1 + 0,001 y vaut 1).
> - **`torch.autocast(device_type, dtype)`** : dans son bloc `with`, PyTorch convertit à la volée les entrées des opérations **listées** : en 16 bits les produits de matrices et convolutions (`matmul`, `linear`, `conv2d`…), en float32 celles qui ont besoin de plage ou de précision : sur GPU, `softmax`, `log_softmax`, `layer_norm`, `sum`, `exp`, `log`, les losses… ; sur CPU, la liste est plus courte (mesuré : `softmax`, `sum`, `exp` et `layer_norm` y restent en 16 bits, `cross_entropy` passe en float32). Les opérations non listées (ReLU, max pooling…) tournent dans le type de leurs entrées. Seule la passe **avant** se met dans le bloc : la passe arrière reprend automatiquement les mêmes types.
> - La **mise à l'échelle de la loss** (*loss scaling*) : multiplier la loss par un grand facteur $s$ avant `backward()`. Par la règle de la chaîne, tous les gradients sont multipliés par $s$ : les petits restent représentables en float16. On les **divise** par $s$ (*unscale*) avant le pas de l'optimiseur.
> - **`torch.amp.GradScaler`** fait cette mise à l'échelle de façon **dynamique** : $s$ commence à $2^{16} = 65\,536$ ; si un gradient devient infini ou NaN (un débordement), le pas est **sauté** et $s$ divisé par 2 ; après 2 000 pas sans incident, $s$ est multiplié par 2. Il cherche ainsi la plus grande échelle qui ne déborde pas.
> - Un type est **émulé** quand le matériel n'a pas d'unités pour le calculer : les bibliothèques convertissent les valeurs ou passent par du code générique ; le résultat est juste, mais lent.

**L'annulation, en vrai.** Un gradient de $10^{-8}$ (fréquent sur les premières couches d'un réseau profond) ne survit pas à float16 ; multiplié par 65 536, si :

```python
>>> g = torch.tensor(1e-8)
>>> g.half(), (g * 65536).half(), (g * 65536).half().float() / 65536
(tensor(0., dtype=torch.float16), tensor(0.0007, dtype=torch.float16), tensor(9.9972e-09))
```

Sur un vrai réseau (**ResNet-18**, un CNN classique de 18 couches à blocs résiduels, ceux de workbookIA §24.4, fourni par torchvision ; ici sur TriVision en 128 × 96, batch 16, sur le CPU de la machine de génération, qui calcule float16), après 4 pas en float16 **sans** `GradScaler`, une fraction $6{,}4 \times 10^{-5}$ des coefficients des gradients des poids vaut exactement zéro, contre 0 avec le `GradScaler` comme en float32 : c'est la colonne `zero grads` de `gpu_bench.py`, que tu mesureras à l'étape H du lab sur la T4.

**Le pas sauté, en vrai.** Une couche à un poids, une échelle de départ de 1 024 (choisie petite pour l'exemple), et une entrée de 300 dont le gradient multiplié par l'échelle, 307 200, dépasse 65 504 :

```python
layer = torch.nn.Linear(1, 1, bias=False)
torch.nn.init.ones_(layer.weight)
opt = torch.optim.SGD(layer.parameters(), lr=0.1)
scaler = torch.amp.GradScaler("cpu", init_scale=1024)
for x in (300.0, 1.0):
    with torch.autocast("cpu", dtype=torch.float16):
        loss = layer(torch.tensor([[x]])).sum()  # the product runs in float16
    opt.zero_grad()
    scaler.scale(loss).backward()  # gradients multiplied by the scale
    scaler.step(opt)  # unscale, check for inf/NaN, step or skip
    scaler.update()  # adjust the scale
```

```text
x = 300.0: gradient inf; weight after the step 1.0000; scale for the next step 512
x = 1.0: gradient 512.0; weight after the step 0.9000; scale for the next step 512
```

Au premier pas, le gradient (multiplié par l'échelle) déborde : le poids ne bouge pas et l'échelle passe à 512. Au second, le gradient vaut 512 (soit 1 une fois divisé par l'échelle), et le poids fait son pas normal : $1 - 0{,}1 \times 1 = 0{,}9$. Avec l'échelle par défaut, 65 536, même $x = 1$ déborderait ici : le gradient qui arrive sur la sortie en float16 vaudrait déjà 65 536. Au début d'un vrai entraînement, un ou quelques pas sont ainsi sautés, le temps que l'échelle se règle : c'est normal.

**bfloat16 n'a pas besoin de `GradScaler`.** Il a la plage de float32 (jusqu'à $3{,}4 \times 10^{38}$, et des nombres normaux jusqu'à $10^{-38}$) : rien ne s'annule ni ne déborde plus qu'en float32. Il perd en précision (3 chiffres), ce que les poids maîtres en float32 compensent. C'est le type de la précision mixte moderne, **là où le matériel le calcule**.

**Ce que tes machines savent calculer.** `fast_train.py --data cache`, durée du **calcul** d'un pas de 64 images (médiane) :

| Précision | Machine de génération (Xeon récent, `amx_bf16`, `avx512_fp16`) | Même machine, **simulant** ton Xeon E-2378G |
|---|---|---|
| float32 | 268,6 ms | 264,3 ms |
| bfloat16 (`autocast`) | 123,4 ms (2,2 fois plus vite) | 642,9 ms (2,4 fois plus lent) |
| bfloat16 + `channels_last` (§5) | 90,0 ms | 585,1 ms |
| float16 (`autocast` + `GradScaler`) | 123,1 ms | 4 682 ms (18 fois plus lent) |

La seconde colonne est mesurée sur la même machine en **interdisant** aux bibliothèques de calcul les instructions que ton Xeon n'a pas (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI` et `MKL_ENABLE_INSTRUCTIONS=AVX512`, deux variables d'environnement lues par oneDNN et par MKL, la bibliothèque de calcul matriciel d'Intel ; ISA, *instruction set architecture*, désigne le **jeu d'instructions** d'un processeur) : c'est une **simulation** de ton homelab. Elle ne copie que le jeu d'instructions, pas le nombre de cœurs, leur fréquence ni leurs caches : à confirmer à l'étape E du lab. Conclusion pour la VM `dev` : on y entraîne en **float32**. Les types courts y ralentissent, comme dans P07 §2.

Sur les GPU :

| GPU | float32 | float16 (Tensor Cores) | bfloat16 | Bande passante mémoire |
|---|---|---|---|---|
| T4 (Turing, 2018 ; Kaggle) | 8,1 TFLOPS | 65 TFLOPS | **émulé** : pas de Tensor Cores bfloat16 | 320 Go/s |
| L4 (Ada Lovelace, 2023 ; Colab Pro) | 30,3 TFLOPS | 121 TFLOPS | 121 TFLOPS | 300 Go/s |

*Valeurs des fiches techniques de NVIDIA ; celles de la L4 sont souvent affichées doublées, « avec parcimonie » (sparsity), un mode particulier que l'entraînement ordinaire n'utilise pas : 242 TFLOPS dans la fiche, 121 sans.*

Ce sont des plafonds, jamais atteints en entier (§6). Sur un modèle réel, NVIDIA publie pour ResNet-50 (la version à 50 couches de ResNet) sur une T4 (en inférence, conteneur PyTorch 21.03) au mieux **428 images/s** en float32 et **1 198 images/s** en précision mixte : un facteur 2,8. Sur la T4, `torch.cuda.is_bf16_supported()` répond `True` : le type existe, ses calculs sont faits par émulation, plusieurs fois plus lents que float16 (un facteur 4 est rapporté sur une T4 de Kaggle). `torch.cuda.is_bf16_supported(including_emulation=False)` répond, lui, `False`. Pour savoir ce qu'un GPU calcule nativement, PyTorch donne sa **capacité de calcul** (*compute capability*), le numéro de version de ses fonctions matérielles : `torch.cuda.get_device_capability()` rend `(7, 5)` pour une T4, `(8, 9)` pour une L4 ; à partir de 8.0 (Ampere), le GPU a des Tensor Cores bfloat16. La règle : **float16 + `GradScaler` sur une T4 ; bfloat16 sur une L4, une A100, une H100**. L'étape H du lab mesure tout cela sur la T4 ; l'extension 🚀⁺ sur une L4.

**Comment vérifier que la précision ne se dégrade pas.** Une epoch ne suffit pas : l'accuracy d'une epoch varie de plusieurs points d'une exécution à l'autre. On compare des entraînements **complets**, si possible avec deux graines. `fast_train.py --data cache --channels-last --epochs 15`, sur la machine de génération :

| Graine | float32 | bfloat16 |
|---|---|---|
| 0 | 0,714 | 0,741 |
| 1 | 0,738 | 0,738 |

Avec 378 images de validation, l'écart type d'une accuracy autour de 0,73 vaut $\sqrt{0{,}73 \times 0{,}27 / 378} \approx 0{,}023$ : les écarts du tableau sont dans le bruit. bfloat16 apprend aussi bien, deux fois plus vite sur cette machine.

> ⚠️ **Pièges**
> - **float16 sans `GradScaler`** : les petits gradients s'annulent en silence ; le modèle apprend un peu moins bien, sans erreur ni avertissement.
> - **Le gradient clipping sur des gradients encore multipliés** (workbookIA §19.9) : le seuil 1,0 ne veut plus rien dire. Appelle `scaler.unscale_(optimizer)` **avant** `clip_grad_norm_`, puis `scaler.step(optimizer)`.
> - **`model.half()` au lieu d'`autocast`** : tout le modèle, poids compris, passe en float16 ; les mises à jour de l'optimiseur s'arrondissent à zéro et les sommes débordent. `autocast` garde les poids en float32.
> - **bfloat16 sur une T4, float16 sur un CPU sans `avx512_fp16`** : le code tourne, plusieurs fois plus lentement.
> - **Juger la précision mixte sur une epoch** : le bruit d'une epoch est plus grand que l'effet cherché.
> - **Les anciens noms** `torch.cuda.amp.autocast` et `torch.cuda.amp.GradScaler` sont dépréciés : utilise `torch.autocast("cuda", …)` et `torch.amp.GradScaler("cuda")`.

> 🏭 **En entreprise** — Sur les GPU d'aujourd'hui (A100, H100, L4), l'entraînement se fait en bfloat16 avec des poids maîtres en float32, sans `GradScaler` ; float16 et `GradScaler` restent sur les GPU plus anciens (T4, V100). Les plus gros entraînements descendent encore, en fp8 (8 bits) sur les H100, avec des bibliothèques dédiées. La question d'entretien classique : « pourquoi bfloat16 n'a-t-il pas besoin de loss scaling ? » : parce qu'il a l'exposant de float32, donc sa plage.

## §4 · La mémoire d'un entraînement

*Exercices : P09.4, P09.9, P09.10, P09.12 (étape F).*

**Pourquoi.** Sur GPU, le premier mur n'est pas le temps, c'est la mémoire : `CUDA out of memory` (le GPU n'a plus de place). La T4 a 16 Go ; un modèle de 7 milliards de paramètres en demande plus de 100 pour s'entraîner. Savoir **ce qui** occupe la mémoire dit quel remède essayer.

> 🔗 **Pont** — workbookIA ch. 18, §18.12 : la passe avant **garde** les entrées et sorties de chaque couche ($\mathbf{A}_{\ell-1}$, $\mathbf{Z}_\ell$) parce que la passe arrière en a besoin ; ch. 19, §19.5.5 : Adam tient **deux** moyennes par poids, $m$ et $v$ ; §18.12.5 (🕰️) : quand la mémoire manque, on accumule les gradients de plusieurs petits batches. P07 §3 : l'autograd enregistre pour chaque opération les tenseurs dont sa dérivée aura besoin.

> 💡 **Intuition** — Un déménagement. Le mobilier (les paramètres) a un volume fixe ; les cartons d'inventaire (gradients et états de l'optimiseur) aussi, proportionnels au mobilier. Mais pendant le trajet aller, on photographie chaque pièce pour pouvoir tout remettre en place au retour (les activations gardées pour la passe arrière) : plus on déménage de pièces à la fois (le batch), plus il y a de photos. L'analogie s'arrête là : on peut aussi **ne pas** prendre certaines photos, et refaire le trajet pour les retrouver (le *checkpointing*, plus bas).

> 📖 **Définitions** — La mémoire d'un entraînement a quatre parts :
> - les **paramètres** : 4 octets par poids en float32 ;
> - les **gradients** : un par paramètre, de même type, 4 octets ;
> - les **états de l'optimiseur** : 0 valeur par paramètre pour SGD, 1 pour SGD avec momentum (la vitesse), **2 pour Adam et AdamW** ($m$ et $v$), soit 8 octets ;
> - les **activations** : les tenseurs que l'autograd garde pendant la passe avant pour la passe arrière ; elles grandissent avec la taille du batch, la profondeur et la résolution des images.
>
> Avec AdamW en float32 : $4 + 4 + 8 = $ **16 octets par paramètre**, avant les activations. Pour 7 milliards de paramètres : 112 Go. S'y ajoutent des **temporaires** (les résultats intermédiaires d'une opération, libérés aussitôt) et, sur GPU, quelques centaines de Mo pour le contexte CUDA (le code et l'état du pilote chargés sur le GPU).

Le kata P09.9 code ces estimations, puis mesure les activations pour de vrai : `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` prend deux fonctions à toi : l'autograd appelle `pack` pour **chaque** tenseur qu'il garde (ce qui permet d'additionner leurs tailles), et `unpack` quand la passe arrière le relit. `memory_probe.py` les applique au CNN du lab (220 254 paramètres) :

```text
$ python memory_probe.py
1. Parameters, gradients, optimizer states (float32, AdamW)
   220,254 parameters; your estimate: parameters 0.88 MB, gradients 0.88 MB, optimizer 1.76 MB, total 3.52 MB
   measured after one step: parameters 0.88 MB, gradients 0.88 MB, optimizer 1.76 MB
2. Activations saved for the backward pass
   batch   16:     56.6 MB,  16.1 times parameters + gradients + optimizer
   batch   32:    113.3 MB,  32.1 times parameters + gradients + optimizer
   batch   64:    226.5 MB,  64.3 times parameters + gradients + optimizer
   batch  128:    453.1 MB, 128.6 times parameters + gradients + optimizer
```

L'estimation tombe juste ; et pour un CNN, ce sont les **activations** qui dominent : 3,5 Mo par image (226,5 / 64), parce que chaque couche garde des cartes d'activation de 64 × 48 ou 32 × 24 pixels sur des dizaines de canaux, alors que ses poids sont partagés par toutes les positions (workbookIA §21.2.3). Pour ResNet-18 (11 179 590 paramètres), la part fixe pèse 178,9 Mo, et les activations d'un batch de 64 images de 128 × 96, 347,8 Mo. En précision mixte, les activations gardées sont en 16 bits pour l'essentiel : moitié moins.

**L'accumulation de gradient.** Si un batch de 256 ne tient pas, on le coupe en 4 **micro-batches** de 64 : on fait 4 passes avant et arrière **sans** remettre les gradients à zéro entre elles (ils s'additionnent dans `.grad`, P07 §3), puis un seul pas de l'optimiseur. Pour retrouver **exactement** le gradient de la moyenne sur 256 exemples, chaque loss de micro-batch (une moyenne sur ses $n_k$ exemples) est multipliée par $n_k / N$ :

$$\nabla \frac{1}{N} \sum_{i=1}^{N} \ell_i = \sum_k \frac{n_k}{N}\, \nabla \Big(\frac{1}{n_k} \sum_{i \in k} \ell_i\Big).$$

Exemple : 10 exemples en micro-batches de 4, 4 et 2 : poids $0{,}4$, $0{,}4$ et $0{,}2$. Diviser par le **nombre** de micro-batches (3) serait faux dès qu'ils n'ont pas tous la même taille. La mémoire des activations est celle d'un micro-batch (113,3 Mo pour 32 images, contre 453,1 Mo pour 128). C'est le kata P09.10, testé contre le gradient du grand batch.

**L'*activation checkpointing*** (sauvegarde partielle des activations, *gradient checkpointing* chez certains) : on découpe le modèle en segments ; pendant la passe avant, on ne garde que l'**entrée** de chaque segment ; pendant la passe arrière, on **refait** la passe avant du segment pour retrouver ses activations. On paie une passe avant de plus, on gagne la mémoire des activations internes. En PyTorch, `torch.utils.checkpoint.checkpoint(segment, x, use_reentrant=False)` (l'argument `use_reentrant=False` choisit l'implémentation recommandée). Mesuré, sur un batch de 128 (chaque bloc du CNN est un segment) :

```text
3. Activation checkpointing
   without checkpointing, batch 128: saved   453.1 MB, step (forward + backward)    701 ms
   with    checkpointing, batch 128: saved   122.8 MB, step (forward + backward)   1002 ms
   after one step, a BatchNorm layer of a block has counted 1 batch without checkpointing, 2 with
```

3,7 fois moins de mémoire, 43 % de temps en plus (ResNet-18, batch 64 : 347,8 → 170,0 Mo, 905 → 1 119 ms, +24 %) ; d'une exécution à l'autre, ce surcoût a varié de 24 à 45 % sur la machine de génération. Avec $\sqrt{n}$ segments pour un réseau de $n$ couches, la mémoire des activations passe de proportionnelle à $n$ à proportionnelle à $\sqrt{n}$ (Chen et coll., 2016), pour environ une passe avant de plus.

**Comment vérifier.** L'estimation des parts fixes se compare à la mesure (`optimizer_state_bytes` après un vrai pas) ; les activations doivent doubler quand le batch double ; sur GPU, `torch.cuda.max_memory_allocated()` donne le pic réel (la colonne `peak MiB` de `gpu_bench.py`). `nvidia-smi` affiche davantage : PyTorch **réserve** des blocs de mémoire et les garde pour les réutiliser (son *caching allocator*), et le contexte CUDA s'y ajoute.

> ⚠️ **Pièges**
> - **`losses.append(loss)`** au lieu de `loss.item()` : chaque loss garde tout son graphe, donc toutes ses activations ; la mémoire grimpe à chaque pas.
> - **Une évaluation sans `torch.no_grad()`** : les activations sont gardées pour rien.
> - **Accumuler sans repondérer les losses** : le gradient est 4 fois trop grand. Avec SGD, c'est un learning rate 4 fois trop grand ; avec Adam, le pas change peu (il divise par la racine de la moyenne des carrés des gradients, workbookIA §19.5.5), mais un seuil de clipping ou une loss journalisée n'ont plus le même sens.
> - **Accumulation et BatchNorm** : la BatchNorm normalise chaque **micro**-batch avec ses propres statistiques ; le résultat n'est plus exactement celui du grand batch (la **LayerNorm**, qui normalise chaque exemple seul, sur ses propres valeurs, n'a pas ce problème ; c'est la normalisation des transformers, l'architecture des modèles de langage, P17).
> - **Checkpointing et BatchNorm** : la passe avant refaite met à jour une seconde fois les statistiques courantes de la BatchNorm (mesuré plus haut : 2 batches comptés pour 1 pas). On réserve le checkpointing aux modèles sans BatchNorm, comme les transformers, ou on accepte cet effet.
> - **`torch.cuda.empty_cache()`** ne libère que la mémoire réservée **inutilisée** ; il ne guérit pas un manque de mémoire.

> 🏭 **En entreprise** — Face à un `out of memory`, l'ordre habituel : réduire le batch et accumuler ; la précision mixte ; le checkpointing ; puis répartir les paramètres, gradients et états de l'optimiseur entre plusieurs GPU (FSDP, ZeRO : P10). Savoir dire de tête « 16 octets par paramètre avec Adam en float32, donc 112 Go pour 7 milliards, avant les activations » est attendu en entretien de ML Engineer.

## §5 · `torch.compile` et `channels_last`

*Exercices : P09.5, P09.14.*

**Pourquoi.** En mode normal (*eager*, « immédiat »), PyTorch exécute le modèle opération par opération, comme Python le lit : chaque ReLU, chaque addition lit tout son tenseur en mémoire et écrit tout son résultat, et chacune paie un petit coût fixe d'appel (sur GPU, le lancement d'un kernel). Compiler le modèle permet de **fusionner** plusieurs opérations en une seule passe sur les données, et de supprimer ces coûts fixes.

> 🔗 **Pont** — workbookIA ch. 24, §24.7 : `model = torch.compile(model)`, une première passe lente, les suivantes plus rapides, un compilateur C++ nécessaire sur CPU. P07 §1 : un tenseur, c'est un stockage et des **strides** (le pas, en éléments, pour passer à l'indice suivant de chaque axe) ; deux tenseurs de même forme peuvent ranger leurs valeurs dans des ordres différents.

> 💡 **Intuition** — Un interprète traduit phrase par phrase, au fil du discours ; un traducteur lit tout le chapitre avant d'écrire, et peut fondre trois phrases en une. Le second est bien plus lent à démarrer, et meilleur ensuite. Mais si l'orateur change de sujet (une autre forme d'entrée), le traducteur doit relire. L'analogie s'arrête là : PyTorch garde les traductions déjà faites et choisit la bonne à chaque appel.

> 📖 **Définitions**
> - **`torch.compile(model)`** rend un modèle qui, au premier appel, **capture** le calcul sous forme de **graphe** (la liste des opérations et de leurs dépendances), le compile, puis réutilise le code produit. Deux étages : **TorchDynamo** lit le code Python au moment de l'exécution et en extrait le graphe ; **TorchInductor** génère le code : du C++ parallélisé sur CPU (d'où le compilateur C++ nécessaire), des kernels **Triton** sur GPU (Triton est un langage de kernels GPU écrit en Python, P19).
> - Une **fusion** : plusieurs opérations élément par élément calculées en une seule passe, sans écrire en mémoire les résultats intermédiaires. Par exemple, la normalisation de la BatchNorm suivie de la ReLU : une lecture, une écriture, au lieu de deux de chaque (§6 dit pourquoi c'est ce qui compte).
> - Les **gardes** (*guards*) : les conditions sous lesquelles un graphe compilé reste valable (la forme et le type de chaque entrée, le mode `train` ou `eval`…), vérifiées à chaque appel. Une garde qui échoue provoque une **recompilation**.
> - Une **coupure du graphe** (*graph break*) : une ligne que TorchDynamo ne sait pas capturer (un `print`, un `.item()`, un `if` sur la **valeur** d'un tenseur) ; le modèle est alors coupé en plusieurs graphes, avec du Python normal entre eux, et l'on perd une partie du gain. Remède : écrire le choix avec des opérations de tenseurs, qui restent dans le graphe (`torch.where(condition, a, b)`, `torch.clamp`).

**Mesuré.** `fast_train.py --data cache --epochs 2`, sans puis avec `--compile`, sur la machine de génération (TriVision compte 1 765 images d'entraînement : 27 batches de 64 et un dernier de 37) :

| | Premier pas | Pas suivants (médiane, données + calcul) | Pas lents | Deux epochs (56 pas) | Val. accuracy |
|---|---|---|---|---|---|
| sans compilation | 0,35 s | 286,0 ms | aucun | 16,1 s | 0,593 |
| compilé, cache vide | 27,1 s | 216,8 ms | le 28ᵉ (`step 27` : le script compte à partir de 0) : 9,4 s | 48,2 s | 0,590 |
| compilé, cache plein | 11,8 s | 217,3 ms | aucun | 24,1 s | 0,590 |
| compilé, cache vide, `--drop-last` | 30,2 s | 219,1 ms | aucun | 42,0 s (54 pas) | 0,574 |

Quatre leçons :

1. **Le pas compilé est 1,3 fois plus rapide** (286 → 217 ms), mais la compilation a coûté près de 30 s. Elle n'est rentabilisée qu'après environ (48,2 − 16,1) s / 0,069 s ≈ 464 pas de plus que les 56 déjà faits, soit un entraînement d'environ 19 epochs de TriVision en tout : utile pour un vrai entraînement, inutile pour un essai rapide.
2. **La recompilation.** Le 28ᵉ pas reçoit un batch de 37 images au lieu de 64 : la garde sur la forme échoue, et l'on recompile (9,4 s). `TORCH_LOGS=recompiles` (une variable d'environnement qui active ce journal) l'affiche (extrait : chaque ligne commence aussi par la date et le fichier source) :
   ```text
   [__recompiles] Recompiling function inner in .../torch/_dynamo/external_utils.py:67
   [__recompiles]     triggered by the following guard failure(s):
   [__recompiles]     - 0/0: tensor 'args[0]' size mismatch at index 0. expected 64, actual 37
   ```
   En recompilant, PyTorch rend cette dimension **dynamique** (un code valable pour toute taille de batch) : l'epoch suivante ne recompile plus (un seul pas lent sur 56). Remèdes : `drop_last=True` dans le `DataLoader` (le dernier batch incomplet est sauté : 54 pas au lieu de 56, aucune recompilation) ; demander des formes dynamiques dès le départ, `torch.compile(model, dynamic=True)` ; ou des formes fixes par **remplissage** (*padding*).
3. **Le cache de compilation.** TorchInductor garde le code produit sur le disque (dans `/tmp/torchinductor_<utilisateur>` par défaut, ou dans le dossier de la variable `TORCHINDUCTOR_CACHE_DIR`) : la seconde exécution démarre en 11,8 s au lieu de 27,1 s.
4. **Les résultats ne sont pas identiques au bit près.** Le code fusionné fait les mêmes calculs dans un autre ordre (P05 §2 : l'ordre des additions change les derniers chiffres). Après deux epochs, l'accuracy de validation diffère de quelques millièmes ; on valide un modèle compilé sur un entraînement complet, pas en comparant les poids.

**`channels_last`.** Un batch d'images a la forme `(N, C, H, W)` : exemple, canal, ligne, colonne. Par défaut, il est rangé **canal par canal** (le format NCHW) : tout le canal rouge de l'image, puis tout le vert, puis tout le bleu. Le format **`channels_last`** (NHWC) garde la même forme, mais range les valeurs **pixel par pixel** : les 24 canaux du premier pixel, puis ceux du second. Les strides le montrent (P07 §1) :

```python
>>> x = torch.randn(64, 24, 48, 64)
>>> x.stride()
(73728, 3072, 64, 1)
>>> y = x.contiguous(memory_format=torch.channels_last)
>>> y.shape, y.stride()
(torch.Size([64, 24, 48, 64]), (73728, 1, 1536, 24))
```

Dans `y`, passer au canal suivant avance d'**un** élément : les canaux d'un pixel sont voisins en mémoire. Une convolution combine justement, pour chaque pixel, tous les canaux de son voisinage : les bibliothèques de convolution (oneDNN sur CPU, **cuDNN**, celle de NVIDIA, sur GPU) vont plus vite dans ce format, et les Tensor Cores le préfèrent. On convertit **le modèle et les entrées** : `model.to(memory_format=torch.channels_last)` et `x.contiguous(memory_format=torch.channels_last)`. Mesuré (`--data cache`, calcul d'un pas) : en float32, 268,6 → **221,4 ms** ; en bfloat16, 123,4 → **90,0 ms** ; en simulant ton Xeon, en float32, 264,3 → 229,0 ms.

> ⚠️ **Pièges**
> - **Juger la compilation sur 20 pas** : le premier pas en coûte des centaines. Mesure les pas suivants **et** compte le temps total jusqu'à la fin de l'entraînement.
> - **Des formes qui changent à chaque batch** (le dernier batch, des séquences de longueurs variables, P08 §1) : recompilations en série. `TORCH_LOGS=recompiles` les montre.
> - **Les coupures du graphe** : un `print` ou un `.item()` dans `forward`. `TORCH_LOGS=graph_breaks` les liste.
> - **Pas de compilateur C++** sur une machine neuve : `InductorError: InvalidCxxCompiler: No working C++ compiler found` (mesuré sur une machine sans `g++`). Installe `g++` (étape A du lab).
> - **`channels_last` sur les entrées seulement** (ou sur le modèle seulement) : PyTorch convertit à chaque couche, et l'on perd le gain.

> 🏭 **En entreprise** — `torch.compile` est standard pour les longs entraînements et pour le service des modèles (P11) ; on le désactive pendant le débogage (les erreurs d'un modèle compilé sont plus difficiles à lire). Sur GPU, le mode `torch.compile(model, mode="reduce-overhead")` ajoute les *CUDA Graphs* (toute une passe enregistrée et relancée d'un seul ordre), utiles quand le coût de lancement des kernels domine. En entretien : « qu'est-ce qu'une recompilation, et comment l'évitez-vous ? ».

## §6 · Calcul ou bande passante : le modèle *roofline*

*Exercices : P09.6, P09.8, P09.12 (étape F).*

**Pourquoi.** Après chaque accélération, il faut savoir si l'on peut encore gagner, et **comment**. Une opération attend soit les unités de calcul, soit la mémoire. Si elle attend la mémoire, un processeur qui calcule plus vite (ou la précision mixte sur ses Tensor Cores) ne l'aidera pas ; il faut lui faire lire moins d'octets (fusion, type plus court). Le modèle *roofline* (Williams, Waterman et Patterson, 2009) le dit en une figure.

> 🔗 **Pont** — workbookMaths M09a, §3 : le produit d'une matrice $(n, p)$ par une matrice $(p, m)$ coûte $n\,p\,m$ multiplications (et presque autant d'additions). workbookIA ch. 23, 🧮 de §23.10.3 : une epoch coûte environ $6 \times P \times N$ opérations, 2 par poids et par exemple dans la passe avant, 4 dans la passe arrière.

> 💡 **Intuition** — Un cuisinier (le calcul) et un commis qui apporte les ingrédients depuis la réserve (la mémoire). Une soupe demande peu de travail par kilo d'ingrédients : le cuisinier attend le commis. Une pièce montée demande des heures de travail pour un kilo de pâte : c'est le commis qui attend. Ce qui décide, c'est le **travail par kilo** d'ingrédients. L'analogie s'arrête là : un processeur a plusieurs niveaux de réserve (les mémoires **caches**, petites et rapides, près des cœurs), et une donnée déjà en cache ne coûte presque rien à relire.

> 📖 **Définitions**
> - Un **FLOP** (*floating-point operation*) : une opération en virgule flottante, une multiplication ou une addition. Les **FLOP/s** : le nombre de ces opérations par seconde (GFLOP/s : $10^9$ ; TFLOPS : $10^{12}$). Une couche linéaire de `in` vers `out` sur un batch de $b$ exemples fait $2 \times b \times in \times out$ FLOPs ; une convolution de noyau $k \times k$, $2 \times b \times C_{out} \times H_{out} \times W_{out} \times C_{in} \times k^2$ ; la passe arrière d'une couche en fait environ le **double** de sa passe avant (le gradient des poids et celui de l'entrée), d'où **3 fois la passe avant** pour un pas d'entraînement (le kata P09.8 les compte).
> - L'**intensité arithmétique** $I$ d'une opération : ses FLOPs divisés par les octets qu'elle doit au moins lire et écrire en mémoire (chaque entrée lue une fois, chaque sortie écrite une fois).
> - Les deux **plafonds** d'une machine : le **plafond de calcul** $P$ (FLOP/s) et la **bande passante** mémoire $B$ (octets/s, le débit entre la mémoire principale et les cœurs). Le **roofline** : la vitesse atteignable par une opération d'intensité $I$ est au plus $\min(P,\ I \times B)$. Le **point d'équilibre** $P / B$ (FLOP par octet) sépare les opérations **limitées par la mémoire** (*memory-bound*, $I < P/B$) des opérations **limitées par le calcul** (*compute-bound*).

**Mesuré.** `roofline.py` (lab, étape F) mesure les deux plafonds avec **ton** chronomètre, compte les FLOPs avec **tes** fonctions, et place six opérations (machine de génération, 2 threads, float32) :

```text
compute ceiling 333 GFLOP/s; memory ceiling 46.1 GB/s; balance point 7.2 FLOP/byte
operation                          FLOP/byte   GFLOP/s  roofline  share
z = x + y (128 M)                       0.08       1.9       3.8    48%
linear 16384->16384, batch 1            0.50      11.4      23.0    50%
linear 16384->16384, batch 16           7.98      37.0     333.2    11%
linear 16384->16384, batch 256        124.12     218.6     333.2    66%
linear 16384->16384, batch 1024       455.11     303.0     333.2    91%
conv 3x3 24->48, 64x48, batch 64       71.95     201.5     333.2    60%
```

![Une figure en échelles logarithmiques : en abscisse l'intensité arithmétique, en ordonnée les GFLOP/s. Le toit monte en pente droite jusqu'à 7,2 FLOP par octet, puis devient plat à 333 GFLOP/s. L'addition est tout en bas à gauche, la couche linéaire au batch 1 un peu plus haut sur la pente, le batch 16 près du coin mais bien en dessous, la convolution et les batches 256 et 1 024 près du toit plat](figures/roofline_generation.png)

*À regarder : plus le batch est grand, plus la couche linéaire avance vers la droite, car ses poids lus une fois servent à plus d'exemples ; l'addition reste en bas à gauche quoi qu'on fasse.*

Lecture :
- **L'addition** fait 1 FLOP pour 12 octets (deux lectures et une écriture de 4 octets) : 1,9 GFLOP/s, **0,6 %** du plafond de calcul. Seule la mémoire compte. Toutes les opérations élément par élément sont dans ce cas : ReLU, l'essentiel de la BatchNorm, la normalisation des images.
- **La couche linéaire au batch 1** lit 1 Go de poids pour 2 FLOP par poids (0,5 FLOP par octet) : limitée par la mémoire. Au batch 1 024, chaque poids lu sert à 1 024 exemples : 91 % du plafond de calcul. C'est pourquoi l'inférence d'un modèle de langage, qui produit son texte un **jeton** (un morceau de mot) à la fois, est limitée par la mémoire (P20).
- **Près du point d'équilibre** (batch 16), aucune des deux limites n'est atteinte : le roofline est une **borne**, pas une prédiction ; le code réel en est plus ou moins loin.
- **Le plafond mémoire dépend de la façon d'accéder** : la copie, l'addition, la somme et la ReLU en place donnent ici de 20 à 46 Go/s ; `roofline.py` garde la meilleure. Sur une machine virtuelle partagée, deux mesures diffèrent facilement de 20 %.

**Le CNN du lab.** Un pas (batch 64) fait **37,2 GFLOP** dans ses convolutions et sa couche linéaire (le kata P09.8 et `FlopCounterMode`, le compteur de PyTorch qui additionne les FLOPs des produits de matrices et des convolutions pendant l'exécution, donnent le même compte). La règle $6PN$ du ch. 23 en prévoit 0,085, **440 fois moins** : elle suppose que chaque poids sert une fois par exemple, ce qui est vrai pour une couche dense, mais un filtre de convolution sert à **chaque position** de l'image (le partage de poids, workbookIA §21.2.3). Les 268,6 ms du calcul d'un pas en float32 font 138 GFLOP/s, 42 % du plafond. Et dans le profil de la configuration la plus rapide (cache, bfloat16, `channels_last` : 90 ms), les convolutions ne prennent plus que 28 ms par pas, quand BatchNorm, ReLU et max pooling, qui ne font presque aucun FLOP, en prennent environ 60 : ce qui reste est **limité par la mémoire**. C'est exactement ce que vise la fusion de `torch.compile` (§5), et la **loi d'Amdahl** : accélérer une partie d'un programme ne réduit que **sa** part du temps ; si les convolutions deviennent infiniment rapides, il reste les 60 ms du reste.

**Sur les GPU.** Les points d'équilibre, d'après les fiches techniques : T4 en float32, 8,1 TFLOPS / 320 Go/s ≈ **25** FLOP/octet ; T4 en float16, 65 TFLOPS / 320 Go/s ≈ **200** ; L4 en bfloat16, 121 / 300 ≈ **400** ; contre environ 7 pour la machine de génération. Plus un processeur calcule vite, plus d'opérations deviennent limitées par la mémoire : sur une T4 en float16, une convolution de 72 FLOP par octet l'est déjà. C'est pourquoi les grands batches, la fusion et les formats compacts comptent encore plus sur GPU que sur CPU.

> ⚠️ **Pièges**
> - **Lire un roofline comme une promesse** : c'est un plafond ; le code réel en est souvent à 30–70 %.
> - **Mesurer la bande passante sur des données qui tiennent dans le cache** : on mesure le cache, pas la mémoire. Les tableaux de `roofline.py` font 512 Mo et plus.
> - **Les chiffres « avec parcimonie »** des fiches techniques : ils doublent le plafond pour un mode que l'entraînement ordinaire n'utilise pas (§3).
> - **Appliquer $6PN$ à un CNN** : la règle oublie le partage de poids ; on compte couche par couche.

> 🏭 **En entreprise** — Les équipes qui entraînent de grands modèles suivent le **MFU** (*Model FLOPs Utilization*) : les FLOPs utiles du modèle par seconde, divisés par le plafond du matériel. Le « 42 % » calculé plus haut pour le CNN du lab y ressemble, mais rapporté au plafond **mesuré** ; l'usage est de prendre le plafond de la fiche technique, ce qui donne un chiffre plus bas ; PaLM (un modèle de langage de 540 milliards de paramètres, Google, 2022) a annoncé 46,2 %, contre 21,3 % pour GPT-3. Savoir estimer à la main la durée d'un entraînement (FLOPs nécessaires / (plafond × MFU)) avant de réserver des GPU est une compétence qui se voit en entretien.

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| des durées trop courtes sur GPU | pas de synchronisation avant de lire l'horloge | `torch.cuda.synchronize()` (le kata P09.7) (§1) |
| des mesures qui varient beaucoup | premier pas compté, machine occupée, moyenne au lieu de médiane | échauffer, fermer le reste, garder la médiane (§1) |
| GPU loin de 100 % dans `nvidia-smi` | le GPU attend ses données | profiler ; décoder moins ou une fois, workers, `uint8` (§2) |
| plus de workers, calcul plus lent | les workers volent les cœurs du calcul | moins de workers, ou `--threads` réglé en conséquence (§2) |
| un `Dataset` de plus en plus lent avec la taille du fichier | tout le fichier relu à chaque exemple | lire une fois, dans `__init__` (P09.11) (§2) |
| apprentissage un peu moins bon en float16 | pas de `GradScaler` : gradients annulés | `torch.amp.GradScaler` (§3) |
| type court plus lent que float32 | pas d'instructions natives (Xeon sans AMX, bfloat16 sur T4) | float32 sur CPU ; float16 sur T4 ; bfloat16 sur Ampere et suivants (§3) |
| `out of memory` | activations trop grandes | batch plus petit et accumulation ; précision mixte ; checkpointing (§4) |
| mémoire qui grimpe à chaque pas | `losses.append(loss)` garde les graphes | `loss.item()`, ou `loss.detach()` (§4) |
| un pas de plusieurs secondes en fin d'epoch | recompilation sur le dernier batch | `drop_last=True`, formes fixes (§5) |
| `InvalidCxxCompiler` | pas de compilateur C++ | installer `g++` (§5) |
| BatchNorm et ReLU plus longues que les convolutions | opérations limitées par la mémoire | fusion (`torch.compile`), formats compacts (§6) |

## Auto-évaluation

- [ ] Je sais écrire un chronomètre correct (échauffement, synchronisation, médiane) et dire pourquoi chaque règle compte (§1).
- [ ] Je sais lancer `torch.profiler`, lire son tableau (Self CPU, CPU total, nombre d'appels) et ouvrir une trace dans Perfetto (§1).
- [ ] Je sais dire si un entraînement attend ses données, et choisir entre décodage réduit, cache, workers et format `uint8` (§2).
- [ ] Je sais écrire une boucle en précision mixte, expliquer la mise à l'échelle de la loss et le pas sauté, et choisir float16 ou bfloat16 selon le matériel (§3).
- [ ] Je sais estimer la mémoire d'un entraînement (16 octets par paramètre avec AdamW en float32, plus les activations) (§4).
- [ ] Je sais accumuler des gradients exactement, et dire ce que coûte l'activation checkpointing (§4).
- [ ] Je sais mesurer l'apport de `torch.compile`, reconnaître une recompilation et l'éviter ; je sais ce que change `channels_last` (§5).
- [ ] Je sais calculer une intensité arithmétique, placer une opération sur le roofline, et en déduire l'optimisation utile (§6).

## Pour aller plus loin

- **La documentation de PyTorch 2.11** : [`torch.profiler`](https://docs.pytorch.org/docs/2.11/profiler.html) ; [`torch.amp`](https://docs.pytorch.org/docs/2.11/amp.html) (la liste des opérations d'`autocast`, le `GradScaler`) ; [`torch.utils.checkpoint`](https://docs.pytorch.org/docs/2.11/checkpoint.html) ; [le tutoriel de `torch.compile`](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) ; [le format `channels_last`](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html).
- **[Perfetto](https://perfetto.dev/docs/)** : le visualiseur de traces ([ui.perfetto.dev](https://ui.perfetto.dev)).
- **S. Williams, A. Waterman, D. Patterson, « Roofline: An Insightful Visual Performance Model for Multicore Architectures »**, *Communications of the ACM*, 2009 : l'article du roofline.
- **P. Micikevicius et coll., « Mixed Precision Training »**, ICLR 2018, [arXiv:1710.03740](https://arxiv.org/abs/1710.03740) : les poids maîtres en float32 et la mise à l'échelle de la loss.
- **T. Chen, B. Xu, C. Zhang, C. Guestrin, « Training Deep Nets with Sublinear Memory Cost »**, 2016, [arXiv:1604.06174](https://arxiv.org/abs/1604.06174) : le checkpointing en $\sqrt{n}$.
- **Les fiches techniques de NVIDIA** : [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) et [L4](https://www.nvidia.com/en-us/data-center/l4/).
- **H. He, [« Making Deep Learning Go Brrrr From First Principles »](https://horace.io/brrr_intro.html)** (2022), un billet de blog qui explique le partage entre calcul, bande passante et surcoûts, avec des exemples PyTorch.
