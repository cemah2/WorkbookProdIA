# P10 · Entraîner à plusieurs — solutions

> Lis une solution **après** avoir cherché (règle : 15 minutes, puis les indices). Les sorties citées sont réelles (PyTorch 2.11.0 ; machine de génération : 2 vCPU d'un Xeon récent, sans GPU ni Proxmox, sauf mention contraire). Toutes les sorties du lab sont dans `solutions/lab/references_generation.txt`.

### P10.1 — Quelle forme de parallélisme ?

a) **Données** (DDP, un processus par T4, NCCL). Le modèle et ses états tiennent en 3,5 Mo : il n'y a rien à découper. Il est même si petit que le gain de deux GPU sera limité par tout ce qui n'est pas le calcul (le chargement des données, l'échange) : c'est pour cela que le lab G entraîne ResNet-18 en 256 × 192.

b) $3 \times 10^9 \times 16 = 48$ Go par GPU avec DDP : ça tient sur 80 Go, mais il ne reste que 32 Go pour les activations, ce qui limite le batch. On essaie **les données** si les activations du batch voulu tiennent ; sinon, **les données à états découpés** (FSDP ou ZeRO-3 : 12 Go par GPU sur 4 GPU, 68 Go libres). Pour un affinage de modèle de langage, aux longues séquences, FSDP est le choix courant (P17).

c) **Les tenseurs** : c'est la seule forme qui coupe **à l'intérieur** d'une couche. FSDP découpe aussi les poids de chaque couche au repos, mais les **reconstitue en entier** sur chaque GPU juste avant de calculer la couche : il ne sauve pas une couche qui ne tient pas d'un seul tenant.

d) Les tenseurs (× 4) **à l'intérieur** de chaque serveur, où le NVLink est rapide : chaque serveur porte deux groupes de 4 GPU. Entre les groupes, et donc entre les deux serveurs, du parallélisme de **données** (un échange par pas, recouvert par la passe arrière) ou un **pipeline** (des activations envoyées d'un étage au suivant). Jamais de tenseurs coupés **entre** les serveurs : ils échangent des résultats dans chaque couche, et le réseau lent ferait attendre chaque couche.

### P10.2 — Dérouler un all-reduce

a) All-reduce : la somme des rangs vaut $0 + 1 + 2 + 3 = 6$ ; chaque rang tient `[6, 60, 600, 6000]`. Broadcast depuis le rang 3 : chaque rang tient `[3, 30, 300, 3000]`. Reduce-scatter : le rang 0 reçoit `6`, le rang 1 `60`, le rang 2 `600`, le rang 3 `6000`.

b) $2 (N - 1) = 6$ pas ; à chaque pas, chaque rang envoie un morceau d'une valeur : 6 valeurs en tout, soit $2 \times \frac{3}{4} \times 4$. En général, $2\,\frac{N-1}{N}\,M$ valeurs par rang, en $2(N-1)$ pas.

c) Anneau, N = 2 : $2 \times \frac{1}{2} \times 44{,}7 = 44{,}7$ Mo par rang ; N = 64 : $2 \times \frac{63}{64} \times 44{,}7 = 88{,}0$ Mo. Méthode naïve, N = 64 : le rang 0 reçoit $63 \times 44{,}7 = 2\,816$ Mo et en renvoie autant, 32 fois plus que n'importe quel rang de l'anneau.

d) En traitant l'all-reduce de 2 rangs comme un seul échange : 4 Kio : $0{,}4 + 4\,096 / (1{,}0 \times 10^9)$ s $= 0{,}4 + 0{,}004$ ms $\approx 0{,}40$ ms : la **latence** domine (mesuré : 0,43 ms). 64 Mio : $0{,}4 + 67{,}1$ ms $\approx 67{,}5$ ms : la **bande passante** domine (mesuré : 69,11 ms).

e) Au mieux un **blocage** : le rang 0 attend dans son all-reduce des messages que les autres n'envoient pas. Au pire, pire encore : les collectives s'apparient **dans l'ordre** des appels ; l'all-reduce de la loss du rang 0 peut se trouver apparié à la collective suivante des autres (l'all-reduce d'un seau de gradients de DDP), ce qui donne une erreur de taille ou des valeurs fausses. Correction : **tous** les rangs appellent l'all-reduce, seul le rang 0 affiche.

```python
dist.all_reduce(loss_sum)  # every rank
if rank == 0:
    print(f"mean loss {loss_sum.item() / world_size:.3f}")
```

### P10.3 — Lire ce que donne `torchrun`

a) Sur le nœud 1 : `WORLD_SIZE=4` et `LOCAL_WORLD_SIZE=2` pour les deux ; le premier processus a `RANK=2`, `LOCAL_RANK=0` ; le second `RANK=3`, `LOCAL_RANK=1` (les rangs 0 et 1 sont sur le nœud 0).

b) Deux cœurs sur 12 : un thread par processus. Il faut `torch.set_num_threads(6)` dans chaque processus (12 cœurs // 2 processus de la machine), ce que fait `train_ddp.py` (`os.cpu_count() // LOCAL_WORLD_SIZE`).

c) **La surcharge** : 4 threads veulent calculer pour 2 vCPU. Le système les fait alterner ; chaque opération de PyTorch découpe son travail entre les threads d'un processus et attend le plus lent, qui est souvent celui qui n'a pas la main ; et les caches sont sans cesse vidés par l'autre processus. Mesuré : 136 images/s au lieu de 212.

d) Les threads d'un seul processus occupent déjà tous les cœurs d'une machine (le parallélisme **à l'intérieur** des opérations) ; DDP n'ajoute que l'échange. DDP devient indispensable avec **plusieurs GPU** (un processus pilote un GPU ; un seul processus ne sait pas répartir un batch entre deux GPU, sauf l'ancien `DataParallel`, déconseillé) et avec **plusieurs machines** (un processus ne peut pas utiliser les cœurs d'une autre machine).

### P10.4 — Batch effectif et learning rate

a) $32 \times 8 \times 2 = 512$. Chaque GPU reçoit $50\,000 / 8 = 6\,250$ images, soit 195 micro-batches complets de 32, donc **97 pas** de l'optimiseur par epoch (le 195ᵉ micro-batch reste seul ; selon la boucle, il est ignoré ou complété), contre 1 562 sur un GPU.

b) $k = 512 / 32 = 16$. Avec AdamW, la **racine carrée** : $10^{-3} \times \sqrt{16} = 4 \times 10^{-3}$. Avec SGD, la règle **linéaire** : $1{,}6 \times 10^{-2}$. Dans les deux cas, un point de départ, avec un warmup, à vérifier par quelques essais.

c) Au début, les poids sont aléatoires et les gradients grands et désordonnés (et, avec Adam, les moyennes $m$ et $v$ ne sont pas encore fiables) : un grand learning rate dès le premier pas peut faire diverger l'entraînement. Le warmup monte le learning rate progressivement (Goyal et coll. : sur 5 epochs).

d) **Non** : chaque GPU normalise ses 32 images avec leurs propres statistiques ; un seul GPU qui verrait 256 images d'un coup les normaliserait avec celles des 256. `SyncBatchNorm` calcule moyenne et variance sur les 8 GPU (256 images d'un micro-batch ; toujours pas les 512 du pas entier, puisque les micro-batches restent normalisés séparément), au prix d'un all-reduce dans **chaque** couche de BatchNorm, à chaque passe avant ; et seulement sur GPU.

e) L'écart type d'une accuracy vaut $\sqrt{0{,}8 \times 0{,}2 / 2\,000} \approx 0{,}009$ ; celui de la différence de deux mesures indépendantes, $0{,}009 \times \sqrt{2} \approx 0{,}013$. 1,5 point, c'est à peine plus d'un écart type : **pas significatif**. Avant de conclure : relancer avec d'autres graines, vérifier que le learning rate et le warmup ont été recalés, comparer à nombre d'epochs égal (pas à nombre de pas égal) et regarder les courbes.

### P10.5 — Deux nœuds qui ne se parlent pas

a) Le nœud 0 attend au **rendez-vous** : `worker-2` n'est pas lancé, ou n'atteint pas `192.168.1.52:29500` (pare-feu, mauvaise adresse, port ou `--nnodes` différents). Au bout de 15 minutes : `DistStoreError: Timed out after 901 seconds waiting for clients. 1/2 clients joined.` Vérifier les deux commandes, puis `nc -zv 192.168.1.52 29500` depuis `worker-2`.

b) Le rendez-vous passe (port 29500 ouvert), mais gloo ouvre ensuite des connexions directes **sur d'autres ports**, choisis par le système : le pare-feu les refuse. Remède : `sudo ufw allow from <adresse de l'autre worker>` sur chaque worker.

c) Sur `worker-2`, `localhost` désigne `worker-2` lui-même : il cherche le rendez-vous chez lui, où personne n'écoute. `--master-addr` doit être l'adresse de `worker-1` vue depuis `worker-2` : `192.168.1.52`.

d) gloo choisit l'adresse qu'il annonce à partir du **nom** de la machine ; ce nom désigne `127.0.1.1`, la boucle locale : `worker-2` essaie de joindre `worker-1` à cette adresse… et tombe sur lui-même. Remède : `export GLOO_SOCKET_IFNAME=eth0` (le nom donné par `ip -br addr`) sur les deux workers.

e) `worker-2` s'est arrêté (une erreur, un Ctrl+C, le système qui a tué le processus faute de mémoire, un redémarrage) : `worker-1` ne fait que le constater. Lire la sortie de `worker-2` (et `sudo dmesg | tail` pour un processus tué faute de mémoire), corriger, puis relancer les deux depuis le dernier checkpoint.

### P10.6 — Le budget mémoire avec ZeRO

a) Par GPU, $1{,}5 \times 10^9$ paramètres, 4 GPU :

| | octets par paramètre | Go par GPU | Reste sur 24 Go |
|---|---|---|---|
| DDP | 4 + 4 + 8 = 16 | 24 | 0 : ne tient pas |
| ZeRO-1 | 4 + 4 + 8/4 = 10 | 15 | 9 ✓ |
| ZeRO-2 | 4 + 12/4 = 7 | 10,5 | 13,5 ✓ |
| ZeRO-3 (FSDP) | 16/4 = 4 | 6 | 18 ✓ |

Les trois niveaux de ZeRO laissent au moins 6 Go ; DDP ne tient pas du tout (sans compter le contexte CUDA).

b) ZeRO-2 : **autant** que DDP (un reduce-scatter des gradients et un all-gather des poids mis à jour valent un all-reduce). ZeRO-3 : **1,5 fois** plus (les paramètres circulent avant chaque couche, en plus des gradients).

c) Avec 8 GPU : DDP 24 Go (rien ne change) ; ZeRO-1 $1{,}5 \times (8 + 1) = 13{,}5$ Go ; ZeRO-2 $1{,}5 \times (4 + 1{,}5) = 8{,}25$ Go ; ZeRO-3 $1{,}5 \times 2 = 3$ Go.

d) Ses paramètres, gradients et états pèsent 3,5 Mo ; ce sont ses **activations** qui dominent (226,5 Mo pour un batch de 64, P09 §4), et FSDP ne les découpe pas. Il ajouterait 1,5 fois les communications pour économiser quelques mégaoctets.

### P10.7 — L'all-reduce, à la main

```python
def all_reduce_mean(tensor):
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)  # every rank now holds the sum
    tensor /= dist.get_world_size()
    return tensor


def average_gradients(model):
    for parameter in model.parameters():
        if parameter.grad is not None:
            all_reduce_mean(parameter.grad)


def ring_all_reduce(arrays):
    n = len(arrays)
    if n == 0 or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("need at least one array, all of the same shape")
    shape, dtype = arrays[0].shape, arrays[0].dtype
    chunks = [[c.copy() for c in np.array_split(np.asarray(a).ravel(), n)] for a in arrays]
    sent = [0] * n
    # reduce-scatter: after N-1 steps, rank r owns the full sum of chunk (r + 1) % N
    for s in range(n - 1):
        messages = [((r + 1) % n, (r - s) % n, chunks[r][(r - s) % n].copy()) for r in range(n)]
        for r, (target, c, data) in enumerate(messages):
            chunks[target][c] += data
            sent[r] += data.size
    # all-gather: each complete chunk travels once around the ring
    for s in range(n - 1):
        messages = [
            ((r + 1) % n, (r + 1 - s) % n, chunks[r][(r + 1 - s) % n].copy()) for r in range(n)
        ]
        for r, (target, c, data) in enumerate(messages):
            chunks[target][c] = data
            sent[r] += data.size
    results = [
        np.concatenate(rank_chunks).reshape(shape).astype(dtype, copy=False)
        for rank_chunks in chunks
    ]
    return results, sent
```

**Démarche** : `dist.all_reduce` additionne sur place ; la division, **sur place** elle aussi, fait la moyenne dans le tenseur même de l'appelant, ce dont `average_gradients` a besoin (c'est le `.grad` du modèle qui doit changer). Pour l'anneau, la seule difficulté est le **simultané** : tous les rangs envoient en même temps ; on calcule donc tous les messages (des copies) à partir de l'état du début du pas, puis on les livre. Les tests comparent à `np.sum` pour (2 rangs, 6 valeurs), (3, 7), (4, 12), (5, 3) et (1, 4), vérifient $2(N-1)M$ valeurs envoyées en tout, 18 par rang pour (4, 12), et que les entrées ne changent pas.

**Erreurs fréquentes** : `tensor = tensor / world_size` (un **nouveau** tenseur : celui de l'appelant reste la somme, et les `.grad` ne sont pas moyennés) ; livrer chaque message dès qu'il est calculé (le rang suivant envoie alors un morceau déjà modifié dans ce pas : des sommes comptées deux fois) ; oublier les copies (NumPy partage la mémoire des tranches) ; `np.split`, qui échoue quand la taille n'est pas un multiple de N.

**Variante** : PyTorch 2.11 a aussi `ReduceOp.AVG` (avec NCCL, et avec gloo dans cette version). DDP fait le même travail, mais par **seaux** de 25 Mo et pendant la passe arrière ; NCCL choisit entre des anneaux et des arbres (moins de pas, donc moins de latence, pour de nombreux GPU).

### P10.8 — Le partage des données

```python
def shard_indices(n, world_size, rank, *, shuffle=True, seed=0, epoch=0, drop_last=False):
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError(f"need 0 <= rank < world_size, got rank={rank}, world_size={world_size}")
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed + epoch)  # same seed on every rank: same permutation
        order = torch.randperm(n, generator=generator).tolist()
    else:
        order = list(range(n))
    if drop_last and n % world_size != 0:
        per_rank = math.ceil((n - world_size) / world_size)
    else:
        per_rank = math.ceil(n / world_size)
    total = per_rank * world_size
    if total > len(order):  # pad with the order's own first indices, repeated if needed
        padding = total - len(order)
        order += (order * math.ceil(padding / len(order)))[:padding] if order else []
    order = order[:total]
    return order[rank:total:world_size]


def check_partition(shards, n):
    counts = Counter(i for shard in shards for i in shard)
    valid = {i: c for i, c in counts.items() if 0 <= i < n}
    duplicates = sum(c - 1 for c in counts.values())
    return {
        "sizes": [len(shard) for shard in shards],
        "covered": len(valid) == n,
        "missing": n - len(valid),
        "duplicates": duplicates,
        "disjoint": duplicates == 0,
        "out_of_range": sum(c for i, c in counts.items() if not 0 <= i < n),
    }
```

**Démarche** : la même graine (`seed + epoch`) sur tous les rangs donne la **même** permutation partout, sans aucun échange ; chacun en prend une valeur sur `world_size`, à partir de la sienne : les parts sont disjointes sans se concerter. Le complément répète l'ordre lui-même (avec 2 indices et 5 rangs, il en manque 3 : il faut répéter la liste plus d'une fois ; deux des dix cas des tests le vérifient). Pour TriVision, sur 4 rangs :

```text
{'sizes': [442, 442, 442, 442], 'covered': True, 'missing': 0, 'duplicates': 3, 'disjoint': False, 'out_of_range': 0}
```

442 images par rang ($\lceil 1\,765/4 \rceil$), 1 768 en tout : 3 images vues deux fois par epoch.

**Erreurs fréquentes** : un complément d'un seul tour, `order + order[:total - len(order)]` (un rang reçoit une part trop courte quand il manque plus d'indices que la liste n'en a) ; `torch.manual_seed` (le générateur **global**, que d'autres parties du programme consomment : les rangs finissent par diverger) ; oublier `epoch` dans la graine ; des blocs **contigus** (`order[rank * k:(rank + 1) * k]`) au lieu de l'entrelacement (la même partition en apparence, mais pas les mêmes indices que `DistributedSampler`) .

**Variante** : pour l'évaluation, ces doublons comptent deux fois des images ; c'est pourquoi `train_ddp.py` évalue sur le seul rang 0.

### P10.9 — DDP égale un grand batch

```python
def simulated_ddp_step(replicas, optimizers, loss_fn, inputs, targets):
    n = len(replicas)
    if n != len(optimizers) or len(inputs) < n:
        raise ValueError("need one optimizer per replica and at least one example per replica")
    losses = []
    for model, optimizer, x, y in zip(
        replicas,
        optimizers,
        torch.tensor_split(inputs, n),
        torch.tensor_split(targets, n),
        strict=True,
    ):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        losses.append(loss.detach())
    with torch.no_grad():  # the all-reduce: every replica gets the mean gradient
        for parameters in zip(*(model.parameters() for model in replicas), strict=True):
            mean = torch.stack([p.grad for p in parameters]).mean(dim=0)
            for p in parameters:
                p.grad.copy_(mean)
    for optimizer in optimizers:
        optimizer.step()
    return torch.stack(losses).mean().item()


def scaled_learning_rate(base_lr, base_batch, global_batch, rule="linear"):
    if base_batch < 1 or global_batch < 1:
        raise ValueError("batch sizes must be >= 1")
    ratio = global_batch / base_batch
    if rule == "linear":
        return base_lr * ratio
    if rule == "sqrt":
        return base_lr * math.sqrt(ratio)
    if rule == "none":
        return base_lr
    raise ValueError(f"unknown rule {rule!r}; expected 'linear', 'sqrt' or 'none'")
```

**Démarche** : la moyenne des gradients de N parts **égales** est le gradient de la moyenne sur le batch entier (fiche §1, le pont) ; les répliques font ensuite le même pas depuis les mêmes poids, et restent identiques. Les tests le vérifient à $10^{-6}$ près contre un grand batch, puis à $10^{-5}$ près contre un vrai DDP de 2 et 4 processus.

**Erreurs fréquentes** : faire le `step()` d'une réplique avant d'avoir moyenné les gradients de toutes (ses poids bougent, et elle diverge des autres) ; pondérer la moyenne par la taille des parts (DDP fait une moyenne **simple** entre rangs, quelle que soit la taille de leur part) ; oublier `zero_grad()` (les gradients s'additionnent d'un pas à l'autre).

**Variante** : avec des parts **inégales** (10 exemples sur 4 rangs : 3, 3, 2, 2), la moyenne simple des rangs n'est plus le gradient du batch entier (les exemples des petites parts pèsent plus) : c'est une raison de plus pour `drop_last=True`. Et avec des BatchNorm, l'égalité tombe même avec des parts égales (fiche §3).

### P10.10 — Sauvegarder à plusieurs

```python
def unwrap(model):
    if isinstance(model, DistributedDataParallel | DataParallel):
        return model.module
    return model


def save_checkpoint(state, path, *, rank, barrier):
    path = Path(path)
    wrote = False
    if rank == 0:
        tmp = path.with_name(path.name + ".tmp")  # same folder: os.replace stays a rename
        torch.save(state, tmp)
        os.replace(tmp, path)
        wrote = True
    barrier()  # every rank, after the write
    return wrote


def load_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=True)
```

**Démarche** : les quatre règles de la fiche §3, dans l'ordre : un seul écrivain, sans l'enveloppe, atomique, puis la barrière pour tous. Le test espion vérifie l'ordre `save`, `replace`, `barrier` sur le rang 0 et `barrier` seul sur le rang 2 ; le test à trois processus, qu'un seul fichier existe à la fin (`ckpt.pt`, sans `.tmp`).

**Erreurs fréquentes** : la barrière **dans** le `if rank == 0:` (le rang 0 attend des rangs qui ne l'appellent jamais : blocage) ; le fichier temporaire dans `/tmp`, sur un autre système de fichiers que `path` (`os.replace` ne peut plus renommer : `OSError: [Errno 18] Invalid cross-device link`) ; oublier `unwrap` (les clés `module.…`).

**Variante** : avec FSDP, chaque rang n'a qu'un morceau du modèle ; `torch.distributed.checkpoint` fait écrire à chaque rang sa part, en parallèle (fiche §5).

### P10.11 — L'epoch qui se répète

Avant correction (sortie réelle) :

```text
0 [[8, 9, 2, 1], [8, 9, 2, 1], [8, 9, 2, 1]]
1 [[0, 7, 10, 11], [0, 7, 10, 11], [0, 7, 10, 11]]
2 [[5, 4, 3, 6], [5, 4, 3, 6], [5, 4, 3, 6]]
```

Chaque rang a bien sa part (les trois parts sont disjointes et couvrent les 12 indices), mais **la même, dans le même ordre, à chaque epoch** : le sampler mélange avec `seed + epoch`, et personne ne lui dit que l'epoch change. La correction, une ligne au début de la boucle :

```python
for epoch in range(epochs):
    sampler.set_epoch(epoch)  # a new permutation, the same on every rank
    orders.append([int(i) for i in loader])
```

Après correction :

```text
0 [[8, 9, 2, 1], [1, 8, 5, 9], [0, 2, 6, 1]]
1 [[0, 7, 10, 11], [4, 11, 3, 10], [9, 10, 7, 4]]
2 [[5, 4, 3, 6], [6, 0, 2, 7], [3, 5, 8, 11]]
```

**Pourquoi ce bug est sournois** : aucune erreur, et la première epoch est correcte. Le modèle revoit ensuite les mêmes batches dans le même ordre, ce qui affaiblit le mélange (la loss d'entraînement baisse plus vite que ce que le modèle apprend vraiment) ; chaque rang revoit aussi toujours les mêmes images, groupées dans les mêmes batches : chaque epoch couvre bien tout le jeu de données, mais avec exactement les mêmes batches globaux, dans le même ordre. Le symptôme se voit en comparant les indices de deux epochs, comme ici.

### P10.12 — Le checkpoint que tout le monde écrit

```python
def end_of_epoch(model, optimizer, epoch, path, *, rank, barrier):
    if rank == 0:  # bug 1: every rank wrote the same file, at the same time
        plain = model.module if isinstance(model, DistributedDataParallel) else model  # bug 2
        state = {"model": plain.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")  # bug 3: a crash left half a file
        torch.save(state, tmp)
        os.replace(tmp, path)
    barrier()  # bug 4: the other ranks went on before the file was complete
```

Les symptômes et leurs causes :
1. **Fichier illisible** (`PytorchStreamReader failed reading zip archive`) : 4 rangs écrivaient le même fichier en même temps, et un arrêt pendant l'écriture laissait un fichier à moitié écrit. Remèdes : le rang 0 seul (bug 1), et l'écriture atomique (bug 3).
2. **Le rang 3 repart trop tôt** : personne n'attendait la fin de l'écriture. Remède : la barrière, sur **tous** les rangs (bug 4).
3. **`Missing key(s)` / `Unexpected key(s) … "module.0.weight"`** : l'état du modèle enveloppé. Remède : `model.module` (bug 2).

Les états de l'optimiseur, eux, n'ont pas de préfixe : ils sont rangés par numéro de paramètre.

### P10.13 — DDP sur la VM `dev`

**Étape B.** `all_reduce -> 10` sur chaque ligne, puisque $1 + 2 + 3 + 4 = 10$. `ddp_inside.py` donne les mêmes nombres que sur la machine de génération (le lab les déplie) : (a) le broadcast de la construction remplace les poids du rang 1 par ceux du rang 0 ; (b) $(-0{,}4297 + 0{,}5737)/2 = 0{,}0720$, la moyenne des deux gradients locaux ; (c) le préfixe `module.`, que `ddp.module.state_dict()` n'a pas.

**Étape C.** Le classement dépend de ta VM ; la façon de l'expliquer, non. Un thread de plus ne rapporte que s'il a du travail : les convolutions d'images de 128 × 96, par batch de 64, se partagent moins bien entre 12 threads qu'entre 3 ; plusieurs processus, eux, travaillent chacun sur leur part du batch, mais paient l'échange (4 % du pas sur la machine de génération) et se disputent les caches et la mémoire. Si 2 × 6 ou 4 × 3 bat 1 × 12 sur ta VM, c'est que le premier effet l'emporte ; sinon, le second. Le lancement `--threads 1` montre le piège de l'avertissement de `torchrun` : 2 cœurs sur 12. Le checkpoint : `<All keys matched successfully> 3 2`, un seul fichier. Le batch effectif : mêmes images, BatchNorm différentes, accuracies dans le bruit ; les trois règles de learning rate à 4 processus, avec 18 pas en tout, se départagent rarement au-delà de l'écart type de 0,025.

**Étape E.** $4 \times (2\,048 \times 2\,048 + 2\,048) = 16\,785\,408$ paramètres ; $\times 4$ octets $= 67{,}1$ Mo pour les paramètres comme pour les gradients ; AdamW en garde deux par paramètre : 134,3 Mo. Total 268,6 Mo avec DDP ; divisé par 2, puis par 4, avec FSDP. La loss est la même parce que FSDP reconstitue les poids complets avant chaque couche : il calcule la même chose, il range autrement.

### P10.14 — DDP sur deux VM

**F5.** Deux lignes `all_reduce -> 3` ; `worker-2` a `RANK=1` mais `LOCAL_RANK=0`, et `OMP_NUM_THREADS=None` (un processus par machine).

**F6.** (a) `worker-1` seul, avec 4 vCPU, va moins vite que `dev` avec 12. (b) Les deux workers ensemble vont plus vite que `worker-1` seul, d'autant moins que l'échange coûte (ici, par le pont virtuel `vmbr0`, des copies en mémoire, rapides). (c) La bande passante entre les deux VM est celle du pont virtuel et des cartes réseau virtuelles (virtio) : elle dépend de ta machine ; le workbook ne l'a pas mesurée (« à valider sur ton homelab »). La conclusion attendue : **non**, le homelab ne va pas plus vite à deux workers qu'avec `dev` seule, parce que les trois VM se partagent les 8 cœurs (16 threads) du même Xeon ; 2 × 4 vCPU, c'est moins que 12. L'intérêt du lab est le mécanisme : rendez-vous, pare-feu, interface, pannes. Les losses à deux workers doivent égaler celles de l'étape C2 à 2 processus (les mêmes batches, le même calcul).

**F7.** (1) Rien ne s'affiche ; laissé seul, le nœud 0 abandonne au bout de 15 minutes (`DistStoreError: Timed out after 901 seconds waiting for clients. 1/2 clients joined.`, mesuré sur la machine de génération). (2) Environ une seconde après le Ctrl+C sur `worker-2`, `worker-1` échoue au all-reduce suivant avec `Connection closed by peer`, et `torchrun` arrête tout : l'entraînement est à reprendre depuis le dernier checkpoint.

### P10.15 — DDP sur deux T4

Le workbook n'a pas de mesure validée sur les T4 (« à valider sur Kaggle ») : la correction porte sur la méthode. $S = $ images/s à 2 GPU / images/s à 1 GPU, $E = S/2$. Ce qui doit se retrouver : `world 2 (nccl), device cuda:0`, `13 steps per epoch`, `lr 4.24e-03`, et une accuracy comparable à celle d'un GPU à l'écart type près (0,025). Pour (a), la bande passante des grandes tailles (`busbw`) se compare aux 16 Go/s environ d'un sens du PCIe 3.0 x16 ; les lignes `via P2P` ou `via SHM` de NCCL disent si les données passent directement d'un GPU à l'autre ou par la mémoire du CPU (plus lent). Pour (b) et (c) : si `--bench-comm` montre un échange de quelques pour cent seulement et que E reste nettement sous 100 %, la perte vient d'ailleurs : le plus souvent du **CPU**, qui prépare les batches des deux processus avec les cœurs de la session (`nproc`), et du lancement des kernels.

### P10.16 — L'efficacité du passage à l'échelle

La méthode, avec les nombres de la machine de génération (2 rangs d'un thread contre 1) : $S(2) = 212 / 119 = 1{,}78$, $E(2) = 89\,\%$. L'échange mesuré par `--bench-comm` coûte 4 % du pas ; le reste de la perte (7 % environ) vient du partage de la machine : deux processus sur 2 vCPU, qui se disputent les caches et la bande passante de la mémoire. Sur ta VM, à 4 rangs de 3 threads, les 12 vCPU sont tous occupés : attends-toi à ce que E baisse avec N, d'autant plus que la mémoire est partagée par tous ; la part de l'échange grandit aussi (plus de pas dans l'anneau, chaque rang ayant le même volume à envoyer). Pour ResNet-18 : compare le coût mesuré à 44,7 Mo divisés par ta bande passante ; un coût plus grand vient de ce que, sur CPU, l'addition des gradients prend du calcul sur les mêmes cœurs. La conclusion : on n'ajoute plus de rangs quand le débit gagné ne vaut plus la complexité (un E qui passe sous 70 à 80 % est un repère courant, pas une règle) ; et sur **une** VM à CPU, le bon réglage est souvent celui qui occupe tous les cœurs avec le moins de processus.

### P10.17 — « Comment entraîner ce modèle sur 8 GPU ? »

**Réponse modèle.** « D'abord le compte de mémoire : 2 milliards de paramètres à 16 octets avec Adam, 32 Go, plus les activations ; ça tient sur un GPU de 80 Go, donc je commence par du parallélisme de données : DDP, un processus par GPU lancé par `torchrun --nproc-per-node 8`, NCCL, un `DistributedSampler` avec `set_epoch`, journaux et checkpoints sur le seul rang 0. Deux options pour le batch : garder le batch par GPU, donc un batch effectif 8 fois plus grand, et recaler le learning rate (racine carrée pour Adam, avec un warmup) ; ou garder le batch effectif, en divisant le batch par GPU par 8, ce qui garde les hyperparamètres mais donne moins de travail à chaque GPU. Au mieux 6 jours divisés par 8, environ 18 heures ; avec une efficacité de 85 à 90 % dans un serveur à NVLink, plutôt 20 heures. Je le vérifie tôt : quelques centaines de pas sur 1 puis 8 GPU, le débit, et j'en tire l'efficacité. »

**Relances** : « Et s'il ne tenait plus ? » → FSDP ou ZeRO-3 : 16/8 = 2 octets par paramètre et par GPU, soit 4 Go au lieu de 32, contre 1,5 fois plus de communications ; les tenseurs ou le pipeline seulement si une couche ne tient pas. « Combien de temps ? » → la division idéale, corrigée par l'efficacité mesurée ; et le nombre d'epochs qu'il faudra peut-être revoir si le batch effectif change. « Bien utilisés ? » → `nvidia-smi` (les 8 GPU occupés), la durée du pas sur chaque rang (le plus lent fixe la cadence), la part des communications dans le profileur, l'efficacité et le MFU.

### P10.18 — « Que fait DDP pendant un pas ? »

**Réponse modèle.** « Chaque GPU a son processus et sa copie du modèle ; à la construction, DDP copie les poids du rang 0 vers tous. Pendant le pas, chaque rang fait la passe avant sur sa part du batch, que lui donne le `DistributedSampler`. Pendant la passe arrière, DDP range les gradients dans des seaux d'environ 25 Mo et lance un all-reduce dès qu'un seau est prêt, pendant que la passe arrière continue : l'échange recouvre le calcul. À la fin, chaque gradient est la moyenne sur tous les rangs, donc chacun fait exactement le même pas d'optimiseur : les poids restent identiques sans jamais être échangés. Avec des parts égales et sans BatchNorm, c'est exactement le pas d'un grand batch. »

**Relances** : « Pourquoi identiques ? » → mêmes poids au départ (le broadcast), même gradient (l'all-reduce), même optimiseur : la même mise à jour partout. « L'anneau ? » → chaque rang envoie à son voisin des morceaux de 1/N, en 2(N − 1) pas : $2\,\frac{N-1}{N}M$ par rang, moins de 2 M quel que soit N ; le prix est la latence des pas. « Quels bugs ? » → `set_epoch` oublié (le même ordre à chaque epoch, sans erreur) ; tous les rangs qui écrivent le checkpoint ; le préfixe `module.` ; une collective dans un `if rank == 0` (blocage) ; un paramètre inutilisé (erreur au deuxième pas) ; un seul thread par processus sur CPU à cause de `torchrun`.

### P10.19 — « DDP, FSDP ou DeepSpeed ? »

**Réponse modèle.** « DDP tant que le modèle, ses gradients et les états de l'optimiseur tiennent sur un GPU avec les activations : c'est le plus simple et le plus rapide. Sinon, on découpe ces états entre les GPU : c'est ZeRO. FSDP est sa version intégrée à PyTorch, au niveau 3 : chaque GPU garde 1/N des paramètres, des gradients et des états, soit 16/N octets par paramètre avec Adam en float32, et reconstitue les poids de chaque couche juste avant de la calculer ; on paie 1,5 fois les communications de DDP. DeepSpeed, de Microsoft, propose les trois niveaux de ZeRO, plus le déchargement des états vers la mémoire du CPU ou un disque rapide quand même FSDP ne suffit pas. Le choix dépend aussi de l'outillage de l'équipe : Accelerate et Lightning savent lancer les trois. »

**Relances** : « Que découpe ZeRO-3 ? » → paramètres, gradients et états de l'optimiseur ; pas les activations. « Pourquoi pas toujours FSDP ? » → sur un modèle qui tient, il ajoute des communications (les paramètres circulent à chaque couche) sans rien économiser d'utile ; il complique aussi la sauvegarde et le débogage. « Sauvegarder un modèle FSDP ? » → avec `torch.distributed.checkpoint`, chaque rang écrit sa part en parallèle, et on peut reconstituer un état complet pour l'inférence ; ou rassembler l'état complet sur le rang 0, à condition qu'il tienne dans sa mémoire.
