# P10 · Indices

> Un niveau à la fois : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**. Les entretiens (💼) n'ont pas d'indices : leur réponse modèle est dans `05_solutions.md`.

### P10.1 — Quelle forme de parallélisme ?

1. Fiche §1 : les définitions, « Comment vérifier » et les pièges ; fiche §5 : le tableau des 7 milliards de paramètres.
2. Pour chaque cas, fais d'abord le compte de mémoire (16 octets par paramètre) et compare-le à la mémoire d'un GPU ; puis demande-toi quels échanges chaque forme impose, et sur quels liens.
3. b) $3 \times 10^9 \times 16$ octets : combien de place reste-t-il sur 80 Go pour les activations ? Et si l'on découpe les états entre 4 GPU ? c) Une seule forme coupe **à l'intérieur** d'une couche. d) Quelle forme échange des données dans **chaque** couche, et a donc besoin du NVLink ? Quelle forme n'échange qu'une fois par pas ?

### P10.2 — Dérouler un all-reduce

1. Fiche §2 : le tableau des collectives, puis le déroulé de l'anneau à 3 rangs et le modèle $t \approx \alpha + M/\beta$.
2. a) Additionne les quatre tenseurs ; dans un reduce-scatter, chaque rang ne garde qu'**un** morceau de la somme. b) Deux phases de N − 1 pas ; à chaque pas, chaque rang envoie un morceau de M/N valeurs.
3. c) $2\,\frac{N-1}{N}\,M$ pour l'anneau ; dans la méthode naïve, le rang 0 reçoit N − 1 tenseurs entiers et en renvoie autant. d) 4 Kio = 4 096 octets, 64 Mio = 67,1 Mo ; compare $\alpha$ et $M/\beta$. e) Fiche §2, le premier piège : qui appelle la collective, et qui l'attend ?

### P10.3 — Lire ce que donne `torchrun`

1. Fiche §2 (rang, rang local, nœud) et §3 (`torchrun`, son avertissement, le tableau des mesures).
2. a) Les rangs du nœud 0 viennent d'abord ; le rang local repart de 0 sur chaque machine ; `LOCAL_WORLD_SIZE` compte les processus d'une machine. b) Que veut dire `OMP_NUM_THREADS=1` pour un processus ?
3. c) Combien de threads veulent calculer en même temps, pour combien de vCPU ? d) Un processus pilote-t-il bien deux GPU ? Peut-il utiliser les cœurs d'une autre machine ?

### P10.4 — Batch effectif et learning rate

1. Fiche §3 : « Le batch effectif et le learning rate » et « L'équivalence avec un grand batch » ; P09 §4 pour l'accumulation.
2. a) Batch par GPU × nombre de GPU × micro-batches par pas ; puis 50 000 divisé par ce nombre, arrondi vers le bas. b) Le rapport des batches, $k$ = nouveau batch effectif / 32.
3. b) Règle linéaire : × $k$ ; racine carrée : × $\sqrt{k}$ ; laquelle pour AdamW, laquelle pour SGD ? c) workbookIA §19.8. e) L'écart type d'une accuracy : $\sqrt{p(1-p)/n}$ avec $p = 0{,}8$ et $n = 2\,000$ ; l'écart entre **deux** mesures indépendantes a un écart type $\sqrt{2}$ fois plus grand.

### P10.5 — Deux nœuds qui ne se parlent pas

1. Fiche §4 : les définitions (rendez-vous, interface réseau) et les pièges ; P01, étape H2, pour le pare-feu.
2. Pour chaque cas, demande-toi à quelle étape on en est : le rendez-vous (le TCPStore, sur le port du maître), les connexions directes de gloo entre processus, ou le calcul.
3. b) Quelles connexions gloo ouvre-t-il après le rendez-vous, et sur quels ports ? c) Sur `worker-2`, que désigne `localhost` ? d) Quelle adresse gloo annonce-t-il à l'autre nœud, quand il part du nom de la machine ? e) La ligne vient de `worker-1` ; la cause est ailleurs.

### P10.6 — Le budget mémoire avec ZeRO

1. Fiche §5 : les trois niveaux de ZeRO et le tableau des 7 milliards de paramètres.
2. En float32 : paramètres 4 octets, gradients 4, états d'AdamW 8 par paramètre ; chaque niveau de ZeRO divise par N une part de plus.
3. a) DDP : $1{,}5 \times 10^9 \times 16$ octets ; ZeRO-1 : $1{,}5 \times 10^9 \times (4 + 4 + 8/4)$… ; compare à 24 − 6 = 18 Go. b) Fiche §5, « Le coût en communications ». d) P09 §4 : ce qui domine la mémoire du CNN de TriVision.

### P10.7 — L'all-reduce, à la main

1. Fiche §2 : `dist.all_reduce` (somme par défaut, **sur place**) et le déroulé de l'anneau à 3 rangs. La docstring de `ring_all_reduce` donne l'ordre exact des envois.
2. `all_reduce_mean` : une collective, puis une division **sur place** (`/=`), pour que le tenseur de l'appelant soit bien modifié ; `average_gradients` : une boucle sur `model.parameters()`. Pour l'anneau : `np.array_split(a.ravel().copy(), N)` pour chaque rang donne `chunks[r][c]`, le morceau `c` du rang `r` (copie : les entrées ne doivent pas changer).
3. À chaque pas, calcule d'**abord** les messages de **tous** les rangs à partir de l'état du début du pas (destination, numéro du morceau, **copie** des valeurs), **puis** livre-les : addition pendant le reduce-scatter, remplacement pendant l'all-gather ; ajoute la taille du morceau à `sent[r]`. À la fin, `np.concatenate(chunks[r])`, remis à la forme et au type de l'entrée. Les morceaux vides (5 rangs, 3 valeurs) ne demandent rien de spécial si tu utilises `array_split`.

### P10.8 — Le partage des données

1. Fiche §3 : la définition de `DistributedSampler` ; la docstring de `shard_indices` donne ses trois étapes.
2. Le mélange : `g = torch.Generator()`, `g.manual_seed(seed + epoch)`, puis `torch.randperm(n, generator=g).tolist()`. Le complément : répète la liste **entière** autant de fois qu'il faut, puis coupe à la longueur voulue ; quand le complément est plus long que la liste elle-même (2 indices pour 5 rangs : il en manque 3), un seul tour ne suffit pas.
3. La part du rang : une tranche de pas `world_size` qui commence à `rank`, sur la liste de longueur `world_size × longueur par rang`. Pour `check_partition` : un `collections.Counter` de toutes les valeurs de toutes les parts ; doublons = somme des (compte − 1) ; manquants : les indices de `range(n)` absents du compteur. Pour TriVision : $\lceil 1\,765/4 \rceil$ par rang.

### P10.9 — DDP égale un grand batch

1. Fiche §3 : la définition de DDP (ce que fait l'all-reduce) et « L'équivalence avec un grand batch » ; la docstring décrit le pas.
2. `torch.tensor_split(inputs, N)` (de même pour `targets`) ; pour chaque rang : `zero_grad()`, la loss sur sa part, `backward()`, et garde la loss (`.item()`). Puis, pour chaque **position** de paramètre `i`, la moyenne des gradients des N répliques : `torch.stack([...]).mean(0)`, en parcourant `zip(*(m.parameters() for m in replicas))`.
3. Copie cette moyenne dans le `.grad` de **chaque** réplique, et seulement **ensuite** fais les N `step()` (sinon la première réplique bougerait avant que les autres aient leur gradient). Pour `scaled_learning_rate` : vérifie d'abord la règle et les batches (`ValueError`), puis `math.sqrt` pour la racine.

### P10.10 — Sauvegarder à plusieurs

1. Fiche §3 : « La sauvegarde », ses quatre règles ; P08 §3 pour l'écriture atomique.
2. `unwrap` : `isinstance(model, (DistributedDataParallel, nn.DataParallel))`. Le fichier temporaire dans le **même** dossier : `path.with_name(path.name + ".tmp")` (`Path(path)` d'abord).
3. Le rang 0 : `torch.save` dans le fichier temporaire, puis `os.replace` vers `path`. **Tous** les rangs, rang 0 compris : `barrier()` après, donc en dehors du `if`. Rends `rank == 0`. `load_checkpoint` : `torch.load(…, map_location=…, weights_only=True)`.

### P10.11 — L'epoch qui se répète

1. Fiche §3 : la définition de `DistributedSampler` (le mélange initialisé à `seed + epoch`) et le piège `set_epoch`.
2. Le sampler sait-il quelle epoch commence ? Qui devrait le lui dire, et où, dans la boucle d'`epoch_orders` ?
3. Une ligne à ajouter au début du corps de la boucle `for`, avant de parcourir le `DataLoader`. La variable de la boucle commence par `_` (« inutilisée ») : c'est justement elle qui manque.

### P10.12 — Le checkpoint que tout le monde écrit

1. Fiche §3 : « La sauvegarde » et ses quatre règles ; le kata P10.10 fait la même chose proprement.
2. Les trois symptômes, dans l'ordre de la docstring : un fichier illisible (deux causes : plusieurs rangs écrivent le même fichier en même temps, et une écriture interrompue par un arrêt laisse un fichier à moitié écrit) ; personne n'attend la fin de l'écriture (ce qui manque) ; des clés qui commencent par `module.`.
3. `if rank == 0:` autour de l'écriture, **pas** autour de la barrière ; l'état du modèle **sous** son enveloppe ; un fichier temporaire du même dossier, puis `os.replace` ; `barrier()` sur tous les rangs à la fin. Tu peux réutiliser tes fonctions de `safe_save.py` (`from safe_save import save_checkpoint, unwrap`, en haut du fichier : les deux katas sont dans le même dossier).

### P10.13 — DDP sur la VM `dev`

1. Étape B : fiche §2 et §3 (DDP à sa construction et pendant `backward()`) ; étape C : fiche §3 (threads, batch effectif, learning rate, sauvegarde) ; étape E : fiche §5.
2. `NotImplementedError: P10.9` ou `P10.10` : tes katas ne sont pas finis (étape A3). Un `torchrun` qui refuse de démarrer ou bloque : un ancien lancement tourne peut-être encore (`pgrep -af torchrun` le montre, `pkill -f torchrun` l'arrête).
3. C1 : compare ce que rapporte un thread de plus (des convolutions sur de petites images ont peu de travail à partager) et ce que coûte un processus de plus (l'échange, le partage des caches et de la mémoire). C4 : relis l'écart type de la fiche §3 avant de comparer trois accuracies.

### P10.14 — DDP sur deux VM

1. Fiche §4 en entier ; P01 (étapes D2, E2, H2 à H4) et P03 (étape G) pour créer, joindre et durcir une VM.
2. Rien ne s'affiche en F5 : vérifie dans l'ordre (a) que les deux `torchrun` tournent, avec les mêmes `--nnodes`, `--master-addr` et `--master-port`, et des `--node-rank` différents ; (b) que `worker-2` joint le port du maître : `nc -zv 192.168.1.52 29500` sur `worker-2` pendant que `worker-1` attend (`nc`, *netcat*, tente une connexion et dit `succeeded` ou non ; s'il manque, `sudo apt install netcat-openbsd`) ; (c) les règles `ufw` des **deux** côtés ; (d) `GLOO_SOCKET_IFNAME`, exporté sur les deux workers, avec le nom d'interface donné par `ip -br addr`.
3. F6 : additionne les vCPU des workers et compare à ceux de `dev` ; rappelle-toi sur quel processeur physique tournent les trois VM. Pour la bande passante : par où passent les données entre deux VM du même serveur (fiche §4) ?

### P10.15 — DDP sur deux T4

1. Fiche §6 ; P09, lab, étape G, pour préparer le notebook.
2. `device cpu`, ou `world 1` au lieu de `world 2 (nccl)` : l'accélérateur n'est pas activé (**Settings → Accelerator**), ou la commande n'est pas passée par `torchrun`. `NotImplementedError: P10.9` : la cellule `%%writefile` n'a pas été exécutée, ou pas vers le bon chemin. Un lancement qui bloque au démarrage : relance avec `!NCCL_P2P_DISABLE=1 torchrun …` (fiche §6).
3. S et E : les images/s des deux sorties de G3 (toutes deux avec `--amp` et 5 epochs). Pour comparer au PCIe (G4, question a) : la colonne `busbw` des grandes tailles. Pour la question (c) de G4 : si l'échange ne coûte que quelques pour cent du pas, que reste-t-il pour expliquer une efficacité plus basse (le chargement des données sur le CPU, partagé par les deux processus) ?

### P10.16 — L'efficacité du passage à l'échelle

1. Fiche §6 : S, E, le passage à l'échelle faible, et l'analyse « Où passent les 11 % ? ».
2. $E(N)$ = images/s à N rangs / (N × images/s à 1 rang). La part de l'échange : (avec − sans) / avec, dans la sortie de `--bench-comm`.
3. Ce qui n'est pas l'échange : les rangs d'une même VM partagent la mémoire, les caches et les vCPU (4 rangs de 3 threads occupent les 12). Pour la question (b) de l'étape D4 : 44,7 Mo divisés par ta bande passante des grandes tailles, à comparer au coût mesuré. Pour la question (c) : un rang de plus vaut-il encore la peine s'il n'augmente le débit que de quelques pour cent ?
