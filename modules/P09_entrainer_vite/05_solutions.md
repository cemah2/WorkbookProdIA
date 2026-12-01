# P09 · Entraîner vite — solutions

> Lis une solution **après** avoir cherché (règle : 15 minutes, puis les indices). Les sorties citées sont réelles (PyTorch 2.11.0 ; machine de génération : 2 vCPU d'un Xeon récent, sauf mention contraire). Toutes les sorties du lab sont dans `solutions/lab/references_generation.txt`.

### P09.1 — Un chronomètre qui ment

a) Au moins quatre défauts, en dehors de b) (la synchronisation cachée) et c) (les données hors de la mesure) :
1. **Pas de synchronisation** avant de lire l'horloge : sur GPU, `model(x)`, `backward()` et `step()` rendent la main dès que leurs kernels sont **envoyés**. La durée notée est surtout le temps d'envoi : **trop petite**.
2. **Pas d'échauffement** : les premiers pas (allocation de la mémoire du GPU, choix des algorithmes de cuDNN) entrent dans la moyenne : **trop grande**.
3. **La moyenne** plutôt que la médiane : un pas exceptionnellement lent la tire vers le haut : **trop grande**.
4. **`time.time()`** plutôt que `time.perf_counter()` : moins précise, et une mise à l'heure du système peut la faire sauter (même jusqu'à une durée négative) : **peu fiable**, dans un sens ou dans l'autre.
5. Une seule exécution, sur une machine dont on ne sait pas si elle fait autre chose : **peu fiable**.

b) `loss.item()` doit rendre un nombre Python : il attend que le GPU ait fini **tout** ce qui est en file. C'est bien une synchronisation, mais placée **après** `times.append` : elle ne sert pas la mesure. Elle coûte à l'entraînement : à chaque pas, le processeur reste bloqué jusqu'à la fin du calcul, au lieu de préparer et d'envoyer le pas suivant pendant que le GPU travaille. Le GPU attend alors à chaque début de pas.

c) Le **chargement des données** : `enumerate(loader)` fournit le batch **avant** `start`. Si le GPU attend ses données (P09.2), la mesure ne le montre pas.

d) Une réécriture (pour une mesure ; en production, on mesure plutôt le débit sur N pas avec une seule synchronisation à la fin) :

```python
import statistics
import time

waits, computes = [], []
batches = iter(loader)
for step in range(205):
    t0 = time.perf_counter()
    x, y = next(batches)
    x, y = x.to("cuda", non_blocking=True), y.to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    loss = loss_fn(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    if step >= 5:  # warm-up steps are not measured
        waits.append(t1 - t0)
        computes.append(t2 - t1)
    if step % 50 == 0:
        print(f"step {step}: loss {loss.item():.3f}")  # a sync only every 50 steps
print(
    f"data {statistics.median(waits) * 1e3:.1f} ms, compute {statistics.median(computes) * 1e3:.1f} ms"
)
```

**Erreurs fréquentes** : synchroniser seulement à la fin de la boucle et diviser par le nombre de pas sans échauffement ; croire que `print(loss)` sans `.item()` évite la synchronisation (l'affichage d'un tenseur du GPU le copie vers le processeur : il synchronise aussi).

**Variante** : les **événements CUDA** (`torch.cuda.Event(enable_timing=True)`, `record()`, puis `elapsed_time()`) mesurent la durée **sur le GPU** lui-même, sans arrêter le processeur ; on les lit après une synchronisation, quand on veut.

### P09.2 — Le GPU qui attend

a) Le goulot est le **chargement des données** : 600 ms sur 850 (71 %). Un GPU deux fois plus rapide donnerait 600 + 125 = 725 ms par pas : 15 % de gain, pour un GPU qui coûte le double. Le débit passerait de 301 à 353 images/s.

b) Trois changements, du plus rentable au moins rentable :
1. **Décoder une seule fois** : un cache des images déjà réduites (par exemple en 256 × 256, en `uint8`), puis les augmentations aléatoires (recadrage, retournement) sur ces petites images. Gain : on supprime le décodage des grands JPEG à chaque epoch. Coût : le disque (196 608 octets par image en 256 × 256 × 3 : 197 Go pour un million d'images), le temps de préparation, et des augmentations limitées à l'image réduite.
2. **Décoder moins** : le mode brouillon (`image.draft("RGB", (224, 224))`) décode directement à la moitié, 512 × 384 (le quart donnerait 256 × 192, trop petit en hauteur : Pillow choisit la plus petite échelle qui reste au moins à la taille demandée). Quatre fois moins de pixels à reconstruire. Coût : presque rien, des pixels légèrement différents.
3. **Plus de workers**, sans dépasser les cœurs libres (5 à 6 sur 8), et la conversion en float32 sur le GPU, par batch. Coût : des cœurs et de la mémoire vive (chaque worker a sa copie du dataset).

En plus : `pin_memory=True` et `non_blocking=True` pour le transfert ; et si le processeur ne suit toujours pas, décoder sur le GPU (NVIDIA DALI).

c) $256 \times 3 \times 224 \times 224 = 38\,535\,168$ valeurs : **154,1 Mo** en float32, **38,5 Mo** en `uint8`. À 16 Go/s (un sens du lien PCIe ; un peu moins en pratique) : 9,6 ms contre 2,4 ms au mieux. Le transfert n'est pas le goulot ici, mais la conversion en float32 dans `__getitem__` fait travailler le processeur pour rien, et quadruple les octets à copier entre les workers et le processus principal.

d) Avec 8 workers et le processus principal sur 8 cœurs, le processus principal (la boucle Python qui envoie les kernels, la copie vers le GPU) se fait voler des cœurs : il envoie le travail en retard, et le GPU attend autrement. Sur la machine de génération, c'est le **calcul** qui ralentissait (278 → 335 ms avec 2 workers sur 2 vCPU, fiche §2). On garde un ou deux cœurs libres.

**Erreurs fréquentes** : conclure « il faut un plus gros GPU » ; multiplier les workers sans regarder le nombre de cœurs.

### P09.3 — Précision mixte : vrai ou faux ?

a) **Faux.** Les paramètres restent en float32 (les poids maîtres). `autocast` convertit à la volée, pour les opérations listées, des **copies** en float16 (qu'il garde en cache le temps de la passe avant).

b) **Vrai.** bfloat16 a la plage de float32 : les gradients ne s'y annulent pas plus qu'en float32. Le `GradScaler` est inutile (inoffensif, mais il ajoute un peu de travail).

c) **Faux.** Au début de l'entraînement, le `GradScaler` cherche sa plus grande échelle : quelques pas sautés sont normaux (un seul dans la sortie de `gpu_bench.py`, échelle 65 536 → 32 768). Ce qui doit alerter, c'est une échelle qui baisse **sans arrêt** : un vrai problème (loss NaN, learning rate trop grand).

d) **Faux.** La T4 (Turing) n'a pas de Tensor Cores bfloat16 : le calcul est émulé, plus lent que float16, et souvent que float32.

e) **Faux.** On ne met dans le bloc que la passe avant et la loss ; la documentation de `torch.amp` déconseille la passe arrière dans le bloc. Les opérations de la passe arrière tournent automatiquement dans le type de leur opération de la passe avant.

f) **Faux.** Juste après `scaler.scale(loss).backward()`, les gradients sont encore multipliés par l'échelle (65 536 au départ) : un seuil de 1,0 couperait tout. Il faut `scaler.unscale_(optimizer)`, puis `clip_grad_norm_`, puis `scaler.step(optimizer)` (qui ne divise pas une seconde fois).

g) **Faux.** Le Xeon E-2378G n'a ni `avx512_bf16` ni `amx_bf16` : bfloat16 y est émulé. Mesuré en simulant ce Xeon sur la machine de génération : 642,9 ms par pas contre 264,3 ms en float32 (2,4 fois plus lent ; à confirmer sur le vrai, étape E du lab).

h) **Faux.** Les paramètres restent en float32 (et `autocast` y ajoute même, temporairement, des copies en 16 bits). Le gain de mémoire vient surtout des **activations**, gardées en 16 bits.

### P09.4 — Le budget mémoire

a) $350 \times 10^6$ paramètres × 4 octets = **1,4 Go** pour les paramètres, 1,4 Go pour les gradients, **2,8 Go** pour les deux états d'AdamW : **5,6 Go** au total (16 octets par paramètre). Avec SGD avec momentum : 1,4 + 1,4 + 1,4 = **4,2 Go**.

b) Place pour les activations : 16 − 5,6 − 1 = 9,4 Go ; un exemple en prend 6 / 8 = 0,75 Go ; 9,4 / 0,75 = 12,5 : un batch de **12** au plus. Pour un batch effectif de 64 : 8 micro-batches de 8 (chaque loss multipliée par 8/64), et un seul pas de l'optimiseur ; ou 6 micro-batches (5 de 12 et un de 4, poids 12/64 et 4/64).

c) 40 = 24 + 16 : **deux** micro-batches, de poids $24/40 = 0{,}6$ et $16/40 = 0{,}4$. Diviser chacun par 2 (le nombre de micro-batches) donnerait trop de poids aux 16 exemples du second.

d) **Non**, pas exactement. En entraînement, la BatchNorm normalise avec la moyenne et la variance **du batch qu'elle voit** : un micro-batch de 8 au lieu du batch de 64. Les sorties, donc les gradients, diffèrent ; et ses statistiques courantes sont mises à jour 8 fois au lieu d'une. Une LayerNorm (ou une GroupNorm), qui normalise chaque exemple seul, ne pose pas ce problème.

e) Seules les **activations** baissent (on ne garde que l'entrée de chaque segment) ; paramètres, gradients et états de l'optimiseur ne changent pas. En échange : une passe avant de plus pendant la passe arrière (mesuré : 701 → 1 002 ms, +43 %, pour 453 → 123 Mo ; de 24 à 45 % selon les exécutions et les modèles), et la BatchNorm compte deux fois chaque batch.

### P09.5 — Les symptômes de `torch.compile`

a) Sur 20 pas : $40 + 19 \times 0{,}12 = 42{,}3$ s compilé, contre $20 \times 0{,}16 = 3{,}2$ s : le test ne mesure que la compilation. Le gain est de 40 ms par pas ; la compilation (40 s) est rentabilisée après environ $40 / 0{,}04 = 1\,000$ pas. Sur un entraînement de 50 000 pas, elle fait gagner 25 %. On compare la médiane des pas **après** l'échauffement, et la durée **totale** sur la longueur réelle de l'entraînement (avec un cache de compilation plein, le premier pas coûte moins).

b) Le dataset n'est pas un multiple de 64 : le dernier batch de l'epoch a 37 images. La garde sur la forme de l'entrée échoue, et TorchDynamo recompile. En recompilant, il rend cette dimension **dynamique** : à la fin de l'epoch suivante, rien ne se passe (mesuré : un seul pas lent sur 56). Pour l'éviter : `drop_last=True` dans le `DataLoader` (on perd 37 images par epoch, pas toujours les mêmes) ; ou demander tout de suite des formes dynamiques, `torch.compile(model, dynamic=True)` ; ou compléter le dernier batch (*padding*, avec des exemples ignorés par la loss).

c) Pour capturer un `if`, TorchDynamo devrait connaître la **valeur** de `x`, qui n'existe qu'à l'exécution : il coupe le graphe en deux, exécute le `if` en Python normal entre les deux (sur GPU, il faut alors attendre la valeur : une synchronisation), et l'on perd une partie de la fusion. Remède : exprimer le choix par des opérations de tenseurs, qui restent dans le graphe : `x = torch.where(x.abs().max() > 100, x / 100, x)`.

d) TorchInductor génère du C++ sur CPU et a besoin d'un compilateur : `sudo apt install -y g++` (étape A du lab).

e) Pas un bug. Le code fusionné fait les mêmes calculs dans un autre ordre : les arrondis diffèrent (P05 §2), les trajectoires d'entraînement s'écartent lentement. 0,003 d'écart est bien dans le bruit (l'écart type d'une accuracy sur 378 images est d'environ 0,025, fiche §3). On compare des métriques finales, sur des entraînements complets.

### P09.6 — Placer des opérations sur le roofline

a) $400 / 40 = $ **10 FLOP/octet**.

b) $10^8$ FLOPs ; $4 \times 10^8$ octets lus et autant écrits : $8 \times 10^8$ octets ; $I = 0{,}125$ FLOP/octet, bien sous 10 : **limitée par la mémoire**. Durée minimale : $8 \times 10^8 / (40 \times 10^9) = 20$ ms (le calcul seul prendrait 0,25 ms). Vitesse atteignable : $0{,}125 \times 40 = 5$ GFLOP/s.

c) Batch 1 : $2 \times 4\,096^2 = 33{,}6$ MFLOP ; octets : $(4\,096^2 + 4\,096 + 4\,096) \times 4 = 67{,}1$ Mo ; $I \approx 0{,}5$ : limitée par la mémoire, 20 GFLOP/s au plus, 1,7 ms. Batch 512 : $2 \times 512 \times 4\,096^2 = 17{,}2$ GFLOP ; octets : $(4\,096^2 + 2 \times 512 \times 4\,096) \times 4 = 83{,}9$ Mo ; $I = 204{,}8$ : **limitée par le calcul**, 400 GFLOP/s, 43 ms. Le même poids lu une fois sert à 512 exemples.

d) Point d'équilibre de la T4 en float16 : $65 \times 10^{12} / 320 \times 10^9 \approx 203$ FLOP/octet. Avec 2 octets par valeur, les octets du batch 512 sont divisés par 2 : $I = 409{,}6$, deux fois au-dessus : limitée par le calcul, de justesse ; 0,26 ms au mieux. Au batch 64, $I \approx 62$ : limitée par la mémoire sur la T4, alors qu'elle serait limitée par le calcul sur le CPU de l'énoncé.

e) BatchNorm et ReLU font quelques FLOPs par valeur lue et écrite : leur intensité, de l'ordre de 0,1 à 1 FLOP/octet, **ne dépend pas** de la taille du tenseur. Elles sont limitées par la mémoire : leur durée, c'est le nombre d'octets divisé par la bande passante. bfloat16 et `channels_last` ont accéléré les convolutions (limitées par le calcul : 167 → 28 ms par pas), pas elles. La technique qui les vise : la **fusion** (`torch.compile`, fiche §5), qui fait la normalisation et la ReLU en une seule passe sur les données ; et les formats plus compacts, qui réduisent les octets.

### P09.7 — Un chronomètre correct

```python
def sync_for(device):
    return torch.cuda.synchronize if torch.device(device).type == "cuda" else no_sync


def benchmark(fn, *, warmup=3, repeats=10, sync=no_sync, clock=time.perf_counter):
    if repeats < 1 or warmup < 0:
        raise ValueError(f"need repeats >= 1 and warmup >= 0, got {repeats} and {warmup}")
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        sync()  # the device must be idle before we start the clock
        start = clock()
        fn()
        sync()  # and must have finished fn's work before we stop it
        times.append(clock() - start)
    return {
        "times": times,
        "median": statistics.median(times),
        "min": min(times),
        "mean": statistics.fmean(times),
        "std": statistics.pstdev(times),
    }
```

**Démarche** : les tests remplacent l'horloge et la synchronisation par des fonctions qui **notent** leurs appels ; le seul ordre accepté est celui de la docstring. La synchronisation **avant** `start` compte autant que celle d'après : sans elle, le travail encore en file d'un appel précédent serait compté dans la mesure suivante.

**Erreurs fréquentes** : `sync_for` qui **appelle** `torch.cuda.synchronize()` au lieu de rendre la fonction (et plante sur une machine sans GPU) ; tester `device == "cuda"` (faux pour `"cuda:0"` et pour `torch.device("cuda", 1)`) ; l'écart type de l'échantillon (`statistics.stdev`, qui échoue avec une seule mesure) au lieu de `pstdev`.

**Variante** : ajoute un argument `min_time` : répéter jusqu'à cumuler au moins `min_time` secondes de mesures. C'est ce que fait `torch.utils.benchmark.Timer.blocked_autorange()`, le chronomètre de PyTorch.

### P09.8 — Compter les FLOPs

```python
import itertools


def linear_flops(batch, in_features, out_features):
    return 2 * batch * in_features * out_features


def linear_training_flops(batch, in_features, out_features, input_requires_grad=True):
    return (3 if input_requires_grad else 2) * linear_flops(batch, in_features, out_features)


def mlp_training_flops(batch, sizes):
    if len(sizes) < 2:
        raise ValueError(f"need at least an input and an output width, got {list(sizes)}")
    return sum(
        linear_training_flops(batch, a, b, input_requires_grad=k > 0)
        for k, (a, b) in enumerate(itertools.pairwise(sizes))
    )


def conv2d_flops(batch, in_channels, out_channels, kernel_size, out_height, out_width):
    return 2 * batch * out_channels * out_height * out_width * in_channels * kernel_size**2


def six_n_p(n_params, n_examples):
    return 6 * n_params * n_examples
```

**Démarche** : chaque sortie d'une couche linéaire est un produit scalaire de longueur `in_features` : `in_features` multiplications et autant d'additions (M09a §3). Le gradient des poids est le produit de la transposée de l'entrée par le gradient de la sortie, de même taille ; le gradient de l'entrée, encore un produit de même taille. Le CNN du lab : 37,2 GFLOP par pas de 64 images, par tes fonctions comme par `FlopCounterMode` ; $6PN$ en donne 0,085 (fiche §6).

**Erreurs fréquentes** : oublier le facteur 2 (une multiplication **et** une addition) ; compter le gradient de l'entrée de la première couche (les données n'en ont pas besoin) ; utiliser la taille de l'**entrée** de la convolution au lieu de celle de sa **sortie** (avec un stride de 2, quatre fois trop).

**Variante** : une convolution groupée (`groups=g`) : chaque sortie ne voit que `in_channels / g` canaux d'entrée. La formule devient $2 b\,C_{out} H W (C_{in}/g)\,k^2$ : une convolution *depthwise* ($g = C_{in}$) fait très peu de FLOPs… et a donc une intensité arithmétique faible (fiche §6).

### P09.9 — La mémoire d'un entraînement

```python
def tensor_bytes(t):
    return t.numel() * t.element_size()


def parameter_bytes(model):
    return sum(tensor_bytes(p) for p in model.parameters())


def optimizer_state_bytes(optimizer):
    return sum(
        tensor_bytes(v)
        for state in optimizer.state.values()
        for v in state.values()
        if isinstance(v, torch.Tensor)
    )


def estimate_training_bytes(n_params, optimizer, bytes_per_value=4):
    if optimizer not in STATES_PER_PARAMETER:
        raise ValueError(
            f"unknown optimizer {optimizer!r}; expected one of {sorted(STATES_PER_PARAMETER)}"
        )
    one = n_params * bytes_per_value
    parts = {
        "parameters": one,
        "gradients": one,
        "optimizer": STATES_PER_PARAMETER[optimizer] * one,
    }
    return parts | {"total": sum(parts.values())}


def saved_activation_bytes(model, forward):
    parameters = {p.untyped_storage().data_ptr() for p in model.parameters()}
    storages = {}

    def pack(t):
        storage = t.untyped_storage()
        if storage.data_ptr() not in parameters:
            storages[storage.data_ptr()] = storage.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        forward()
    return sum(storages.values())
```

**Démarche** : `saved_tensors_hooks` est le crochet de l'autograd qui voit passer **chaque** tenseur gardé pour la passe arrière (P07 §3 : chaque opération enregistre ce dont sa dérivée aura besoin). Plusieurs tenseurs gardés partagent souvent le même stockage (la sortie d'une couche est aussi l'entrée gardée de la suivante) : on compte par stockage. Les paramètres sont gardés aussi (une couche linéaire garde son poids), mais ils existent de toute façon : on les exclut. Pour le MLP du test (20 → 64 → 10, une ReLU au milieu, batch 32) : l'entrée, gardée par la première couche pour le gradient de ses poids, $32 \times 20 \times 4 = 2\,560$ octets ; la sortie de la ReLU, gardée par la ReLU pour sa dérivée **et** par la seconde couche (un seul stockage), $32 \times 64 \times 4 = 8\,192$ octets ; total 10 752 octets. La sortie du modèle n'est gardée par personne.

**Erreurs fréquentes** : additionner `t.numel() * t.element_size()` de chaque tenseur gardé (compte plusieurs fois le même stockage) ; oublier d'exclure les paramètres ; mesurer sous `torch.no_grad()` (rien n'est gardé : le test le vérifie, il attend 0).

**Variante** : mesure avec ton kata les activations du CNN du lab en précision mixte (`torch.autocast("cpu", dtype=torch.bfloat16)` autour du `forward`) : combien de fois moins ? (Pas exactement 2 : certaines opérations gardent des tenseurs en float32.)

### P09.10 — L'accumulation de gradient

```python
def accumulate_gradients(model, loss_fn, inputs, targets, micro_batch_size):
    n_total = len(inputs)
    if micro_batch_size < 1 or n_total == 0:
        raise ValueError("need micro_batch_size >= 1 and a non-empty batch")
    model.zero_grad()
    total = 0.0
    for start in range(0, n_total, micro_batch_size):
        x = inputs[start : start + micro_batch_size]
        y = targets[start : start + micro_batch_size]
        loss = loss_fn(model(x), y) * (len(x) / n_total)  # its share of the whole batch's mean
        loss.backward()  # adds to .grad
        total = total + loss.detach()  # no .item() here: no sync per micro-batch
    return float(total)  # one sync, at the end


def train_step_accumulated(model, optimizer, loss_fn, inputs, targets, micro_batch_size):
    loss = accumulate_gradients(model, loss_fn, inputs, targets, micro_batch_size)
    optimizer.step()
    return loss
```

**Démarche** : la moyenne sur $N$ exemples est la somme, pondérée par $n_k / N$, des moyennes des micro-batches ; le gradient est linéaire, il suit (fiche §4). `backward()` **additionne** dans `.grad` : il suffit de ne pas remettre à zéro entre les micro-batches. Les tests comparent au grand batch pour des micro-batches de 1, 7 (le dernier plus petit), 10, 50 et 64, puis trois pas de SGD avec momentum.

**Erreurs fréquentes** : diviser par le **nombre** de micro-batches (faux dès que le dernier est plus petit : le test à 7 le voit) ; `optimizer.zero_grad()` dans la boucle ; rendre la moyenne des losses des micro-batches au lieu de leur moyenne pondérée ; un `.item()` par micro-batch (juste, mais une synchronisation de plus à chaque fois sur GPU).

**Variante** : en entraînement distribué (P10), chaque GPU calcule le gradient de son morceau du batch et on fait la moyenne entre GPU : c'est la même formule. Avec des micro-batches **et** plusieurs GPU, on évite de synchroniser les GPU à chaque micro-batch (`model.no_sync()` de `DistributedDataParallel`).

### P09.11 — Le `DataLoader` qui fait attendre

**Le bug** : `__getitem__` ouvre l'archive et lit `data["images"][index]`. Dans un `.npz` (une archive zip de fichiers `.npy`, sans compression avec `np.savez`), `data["images"]` relit et copie **tout** le tableau depuis l'archive à chaque accès ; on n'en garde qu'une image. Le coût d'un exemple grandit comme la taille du fichier, celui d'une epoch comme son **carré**. Mesuré sur la machine de génération (images de 3 × 96 × 128 ; une seconde machine du même type a donné 1,14 et 6,85 ms au lieu de 0,81 et 5,0 : seul l'ordre de grandeur compte) :

| Images dans le fichier | Un `dataset[i]`, avec le bug | Corrigé |
|---|---|---|
| 100 | 0,81 ms | 0,032 ms |
| 1 000 | 5,0 ms | 0,034 ms |
| 1 765 (TriVision) | 17,7 ms, soit 31 s par epoch | 0,03 ms |

**La correction** : lire une fois, dans `__init__`.

```python
class ArrayImages(Dataset):
    def __init__(self, path, mean, std):
        self.path = Path(path)
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        with np.load(self.path) as data:  # read ONCE
            self.images = torch.from_numpy(data["images"])
            self.labels = torch.from_numpy(data["labels"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]
        return (image.float() / 255 - self.mean) / self.std, self.labels[index]
```

**Erreurs fréquentes** : garder l'objet `NpzFile` ouvert dans `__init__` (`self.data = np.load(path)`) et lire `self.data["images"][index]` : le fichier est ouvert une seule fois, mais **chaque** accès relit encore tout le tableau (mesuré : 1,10 ms pour 100 images, 7,40 ms pour 1 000, comme le bug ; le troisième test le voit) ; croire que `np.load(…, mmap_mode="r")` règle le problème (pour un `.npz`, l'option est ignorée : on obtient un tableau en mémoire, pas un `memmap`).

**Variante** : un dataset plus grand que la mémoire vive. On le range en `.npy` (un seul tableau, non compressé) et on l'ouvre avec `np.load(path, mmap_mode="r")` : un `numpy.memmap`, dont le système ne charge que les pages lues. Attention aux workers : chacun ouvre son propre `memmap`, ce qui est correct et économe.

### P09.12 — Profiler et accélérer un entraînement sur le homelab

Les références de la machine de génération sont dans le lab (blocs repliés) et dans `solutions/lab/references_generation.txt`. Ce qu'on attend de **ta** feuille, sur ta VM :

1. **Étape B** : une part des données **plus grande** que les 27 % de la machine de génération (le calcul profite de tes 12 vCPU, le décodage sans worker non) ; dans le profil, les mêmes opérations en tête (passe arrière des convolutions, chargement des données, passe avant des convolutions), dans un ordre qui peut changer ; la passe arrière des convolutions à un peu plus du double de leur passe avant.
2. **Étape C** : un journal d'une ligne par mesure. Sur ta VM, avec les 12 threads de calcul par défaut, tout worker se partage les cœurs du calcul : l'attente baisse, le calcul ralentit plus ou moins (comme sur la machine de génération). En baissant `--threads` (par exemple `--workers 4 --threads 8`), les workers ont des cœurs à eux : à mesurer. Le cache reste la meilleure solution pour TriVision (93 Mo, qui tiennent en mémoire). Configuration retenue attendue : `--data cache` (avec `--channels-last`, étape D), en float32 (étape E).
3. **Étape F** : un point d'équilibre plus grand que 7,2 FLOP/octet (le calcul grandit avec les cœurs, la bande passante est partagée) ; les mêmes tailles de mémoire qu'en référence (elles ne dépendent pas de la machine) ; des durées différentes.

Ces conclusions sur la VM `dev` sont **à valider** (`suivi/PROGRESS.md`) : la machine de génération n'a que 2 vCPU. La trace de la configuration la plus rapide de la machine de génération (cache, bfloat16, `channels_last`) montre ce qui reste à gagner :

![Trois pas de 105 ms environ. Chaque pas commence par un bloc orange très court (les données, 6 ms), puis une suite d'opérations où les blocs de la passe arrière dominent ; les convolutions n'en sont plus qu'une petite partie](figures/trace_fast.png)

*À regarder : l'attente des données a presque disparu ; le temps restant est surtout celui des BatchNorm, ReLU et max pooling, limitées par la mémoire (fiche §6).*

### P09.13 — La précision mixte float16 sur une T4

Pas encore de référence mesurée sur la T4 (« à valider sur Kaggle », `suivi/PROGRESS.md`). Ce que tu dois pouvoir expliquer, quels que soient tes chiffres :

- **(a) Un gain bien inférieur à 8.** Le rapport 65 / 8,1 des fiches techniques ne vaut que pour les produits de matrices et les convolutions (limités par le calcul). Les opérations élément par élément (BatchNorm, ReLU, additions des blocs résiduels, l'optimiseur) sont limitées par la mémoire : elles ne gagnent que le facteur 2 des octets en moins, voire rien si elles restent en float32. La loi d'Amdahl fait le reste : si les convolutions prennent 70 % du temps en float32 et vont 8 fois plus vite, le pas va au mieux $1 / (0{,}3 + 0{,}7/8) \approx 2{,}6$ fois plus vite. NVIDIA rapporte un facteur 2,8 pour ResNet-50 en inférence sur T4.
- **(b) `no-sync ms`** est la durée **d'envoi** des kernels par le processeur, sans attendre leur exécution. En float32, elle devrait être bien plus petite que `ms/step` ; quelqu'un qui oublie de synchroniser croirait que son GPU calcule un pas en quelques millisecondes. En float16, elle se rapproche de `ms/step` : le `GradScaler` lit à chaque pas s'il a trouvé des infinis, ce qui oblige le processeur à attendre le GPU.
- **(c) Les accuracies** de float32 et de float16 doivent être dans le bruit l'une de l'autre (environ ±0,025 sur 378 images) ; `zero grads` doit être non nul seulement en `fp16-noscale`.

Si `bf16` est **plus lent** que `fp32` sur ta T4, c'est l'émulation (fiche §3) ; la première ligne de `gpu_bench.py` doit dire `bf16 supported: True, natively: False`.

### P09.14 — Ce que rapporte `torch.compile`

Avec les références de la machine de génération : temps perdu $48{,}2 - 16{,}1 = 32{,}1$ s ; gain par pas $286{,}0 - 216{,}8 = 69{,}2$ ms ; rentabilisé après $32{,}1 / 0{,}0692 \approx 464$ pas de plus que les 56 déjà faits, soit un entraînement d'environ **19 epochs** en tout. Pour 30 epochs (840 pas) : sans compilation, $16{,}1 + 784 \times 0{,}286 \approx 240$ s ; compilé à froid, $48{,}2 + 784 \times 0{,}217 \approx 218$ s (9 % de gagné) ; à chaud, $24{,}1 + 784 \times 0{,}217 \approx 194$ s (19 %). Oui pour 30 epochs, surtout avec un cache de compilation plein ; **non** pour un essai de 2 epochs (48 s au lieu de 16).

Sur ta VM, refais le calcul avec **tes** mesures : le calcul y est plus rapide, donc le gain par pas en millisecondes aussi plus petit, et la compilation (faite en partie sur un seul cœur) pas forcément plus courte : le nombre d'epochs pour rentabiliser peut être plus grand.

**Erreurs fréquentes** : comparer les médianes sans compter la compilation ; mesurer la seconde exécution (cache plein) en croyant mesurer la première ; oublier la recompilation du dernier batch dans le temps perdu.

### P09.15 — bfloat16 sur trois machines

- **La VM `dev`** (Xeon E-2378G, sans `avx512_bf16` ni `amx_bf16`) : bfloat16 **plus lent** que float32, environ 2,4 fois d'après la simulation faite sur la machine de génération (642,9 contre 264,3 ms ; à confirmer sur ta VM : la simulation ne copie que le jeu d'instructions). On y entraîne en **float32**.
- **La T4** (Turing, capacité 7.5) : pas de Tensor Cores bfloat16 ; émulé, plus lent que float16, et souvent que float32. On y entraîne en **float16 + `GradScaler`**.
- **La L4** (Ada Lovelace, capacité 8.9) : Tensor Cores bfloat16 et float16 au même plafond (121 TFLOPS) ; bfloat16 aussi rapide que float16, sans `GradScaler`. On y entraîne en **bfloat16**.

La règle à retenir : un type court n'accélère que s'il est **calculé** par le matériel ; ailleurs, il ne fait gagner que de la mémoire, et coûte du temps.

### P09.16 — « Votre entraînement est trop lent : que faites-vous ? »

**Réponse modèle (une minute).** « Je mesure avant de toucher à quoi que ce soit. D'abord l'utilisation du GPU dans `nvidia-smi` : loin de 100 %, il attend, le plus souvent ses données. Puis je découpe un pas en attente des données et calcul, avec un chronomètre honnête : échauffement, synchronisation du GPU, médiane ; et je fais une trace de quelques pas avec `torch.profiler`, que je lis dans Perfetto. Si ce sont les données : décoder moins ou une seule fois, des workers, des images en `uint8` converties sur le GPU, la mémoire épinglée. Si c'est le calcul : la précision mixte (bfloat16 sur un GPU récent, float16 avec `GradScaler` sur une T4), `channels_last` pour un CNN, `torch.compile`, un batch plus grand si la mémoire le permet. Après chaque changement, je mesure de nouveau, et je vérifie que l'accuracy finale ne bouge pas. Sur le petit CNN de TriVision de mon lab, j'ai fait passer un pas de 380 à 275 ms rien qu'en mettant les images en cache ; et le roofline m'a dit pourquoi ce qui restait, BatchNorm et ReLU, était limité par la mémoire. »

**Relances** : « Comment savez-vous que c'est le chargement ? » → la part d'attente mesurée et la trace : le bloc `DataLoader` avant chaque pas, le GPU inactif pendant ce temps. « Le GPU est à 100 % : et maintenant ? » → la précision mixte et les Tensor Cores, la fusion (`torch.compile`), un roofline pour savoir si les opérations les plus longues sont limitées par la mémoire ou par le calcul ; ensuite seulement, plus de GPU (P10). « Quel gain avez-vous obtenu ? » → des chiffres, la machine, la méthode de mesure.

### P09.17 — « float16 ou bfloat16 ? »

**Réponse modèle.** « Les deux font 16 bits, répartis autrement. float16 a plus de précision mais une petite plage : il déborde au-delà de 65 504 et les gradients de moins de $3 \times 10^{-8}$ environ s'y annulent ; il faut donc un `GradScaler`, qui multiplie la loss avant la passe arrière et divise les gradients avant le pas, en sautant les pas qui débordent. bfloat16 a la plage de float32, avec moins de précision : pas de mise à l'échelle, et c'est plus robuste. Le choix dépend surtout du matériel : bfloat16 sur les GPU Ampere et suivants (A100, H100, L4) et sur les Xeon récents avec AMX ; float16 avec `GradScaler` sur une T4 ou une V100, qui n'ont pas de Tensor Cores bfloat16. Dans les deux cas, les poids maîtres restent en float32, et `autocast` ne passe en 16 bits que les produits de matrices et les convolutions. »

**Relances** : « Pourquoi un `GradScaler` ? » → l'annulation des petits gradients, mesurée : $6{,}4 \times 10^{-5}$ des coefficients des gradients exactement nuls sans lui, 0 avec. « Et sur une T4 ? » → float16 ; bfloat16 y est émulé, plus lent. « Comment vérifiez-vous que ça ne dégrade pas le modèle ? » → des entraînements complets comparés, si possible avec deux graines, et un écart rapporté au bruit de la métrique (fiche §3 : 0,714/0,741 et 0,738/0,738 sur 15 epochs).

### P09.18 — « Out of memory : quelles options ? »

**Réponse modèle.** « D'abord savoir ce qui occupe la mémoire. Les paramètres, les gradients et les états de l'optimiseur sont fixes : 16 octets par paramètre avec Adam en float32. Les activations grandissent avec le batch et la résolution ; pour un CNN, ce sont souvent elles qui dominent. Ensuite, dans l'ordre : réduire le batch et **accumuler** les gradients pour garder le même batch effectif, ce qui donne le même gradient au détail près de la BatchNorm ; la **précision mixte**, qui garde les activations en 16 bits ; l'**activation checkpointing**, qui ne garde que l'entrée de chaque segment et refait la passe avant pendant la passe arrière, environ un tiers de temps en plus ; enfin, répartir paramètres, gradients et états de l'optimiseur entre plusieurs GPU, avec FSDP ou ZeRO. Je mesure le pic avec `torch.cuda.max_memory_allocated`, pas avec `nvidia-smi`, qui inclut la mémoire réservée par PyTorch. »

**Relances** : « 7 milliards de paramètres avec Adam ? » → $7 \times 10^9 \times 16 = 112$ Go avant les activations : plus que n'importe quel GPU seul, d'où la répartition (P10) ou des optimiseurs plus économes. « L'accumulation change-t-elle le résultat ? » → non pour le gradient, au bon poids près ($n_k/N$) ; oui avec la BatchNorm, qui normalise chaque micro-batch. « Que coûte le checkpointing ? » → une passe avant de plus : de +24 à +45 % mesurés selon les modèles et les exécutions, pour 3,7 fois moins d'activations sur le CNN du lab ; et la BatchNorm qui compte deux fois chaque batch.
