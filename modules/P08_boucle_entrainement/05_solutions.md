# P08 · La boucle d'entraînement professionnelle et le débogage — solutions

> Lis une solution **après** avoir cherché (règle : 15 minutes, puis les indices). Les sorties citées sont réelles (PyTorch 2.11.0, torchvision 0.26.0, MLflow 3.18.0 ; machine de génération : 2 vCPU d'un Xeon récent, sauf mention contraire).

### P08.1 — Ce que fait un `DataLoader`

a) $\lceil 10/4 \rceil = 3$ batches, de tailles 4, 4 et 2. Avec `drop_last=True` : $\lfloor 10/4 \rfloor = 2$ batches de 4 ; les 2 exemples restants sont laissés de côté, et ce ne sont pas les mêmes à chaque epoch, puisque l'ordre est mélangé.

b) Les **indices** : l'échantillonneur (`RandomSampler`, créé par `shuffle=True`, qui tire une permutation dans `g`) et l'échantillonneur de batches qui les regroupe par 4, dans le **processus principal**. Les **exemples** : `ds[i]` pour chacun des 4 indices, appelé dans **un worker** (chaque worker prépare un batch entier). L'**assemblage** : `pad_collate`, appelé dans **ce même worker** ; le batch terminé est ensuite envoyé au processus principal. Avec `num_workers=0`, les trois étapes se feraient dans le processus principal.

c) *Map-style* : `shuffle=True` (comme tout échantillonneur) demande des **indices**, que seul un dataset *map-style* sait servir. Avec un `IterableDataset`, l'appel échoue : `ValueError: DataLoader with IterableDataset: expected unspecified shuffle option, but got shuffle=True`.

d) Les 10 indices d'une epoch sont tirés **avec remise**, chacun avec une probabilité proportionnelle à son poids : certains exemples reviennent plusieurs fois, d'autres manquent ; avec des poids $1/n_k$, les classes rares sortent aussi souvent que les autres. On ne peut pas garder `shuffle=True` : `ValueError: sampler option is mutually exclusive with shuffle` (l'échantillonneur fait déjà le tirage).

**Erreurs fréquentes** : croire que les workers se partagent les exemples d'un batch (chacun prépare des batches entiers) ; croire que `drop_last` retire toujours les mêmes exemples.

**Variante** : avec `batch_size=None`, que rend le `DataLoader` ? (Les exemples un par un, sans `collate_fn` qui empile : c'est ce qu'utilise l'exemple du hasard dupliqué, fiche §1.)

### P08.2 — Workers : vrai ou faux ?

a) **Faux.** Les workers **préparent les données** ; le modèle calcule dans le processus principal, avec ses propres threads. PyTorch règle même chaque worker sur un seul thread de calcul.
b) **Faux.** Sous Linux (Python 3.13), un worker naît par `fork` : il a une **copie** du dataset. Ce qu'il modifie reste dans sa copie.
c) **Vrai.** Au démarrage de chaque worker, PyTorch fixe la graine de `random` (et de `torch`, et de l'ancien générateur global de NumPy) à une graine de base plus le numéro du worker.
d) **Faux.** Un générateur **objet** créé dans `__init__` est copié tel quel : les workers tirent les mêmes nombres (sortie de la fiche : `850, 850, 636, 636`). Remède : `worker_init_fn`.
e) **Faux.** La mémoire épinglée n'accélère que la copie vers un **GPU** ; sans GPU, PyTorch prévient qu'elle ne sert à rien (`'pin_memory' argument is set as true but no accelerator is found …`).
f) **Faux.** Lancer des processus et leur faire renvoyer chaque batch coûte ; pour des tenseurs prêts, ce surcoût dépasse le gain. Mesure du lab (étape G, génération) : le cache se lit en 0,05 s par epoch sans worker, 0,15 s avec 2 workers.

**Erreur fréquente** : confondre le parallélisme des **données** (workers) et celui du **calcul** (threads de PyTorch, P01 et P07).

### P08.3 — Une boucle qui ment

1. **`batch_losses.append(loss)`** garde des **tenseurs**, et avec eux le graphe de chaque batch (P07 §3) : la mémoire grandit pendant toute l'epoch. Correction : `loss.item()`, un nombre Python.
2. **`sum(batch_losses) / len(batch_losses)`** est une moyenne de moyennes : fausse dès que le dernier batch est plus petit. Correction : `total += loss.item() * len(yb)`, `count += len(yb)`, puis `total / count`.
3. **Le test sert à choisir** `best.pt` (et il est évalué à chaque epoch) : c'est une fuite ; la `test_acc` du modèle gardé est optimiste. Correction : choisir sur la **validation** (`val_loss` ou `val_acc`), et n'évaluer le test qu'une fois, à la fin, sur le modèle retenu.
4. **`mlflow.log_param("lr", …)` dans la boucle** : le planning change le learning rate après la première epoch ; à la deuxième, MLflow refuse (`MlflowException: INVALID_PARAMETER_VALUE: Changing param values is not allowed. …`), et le script s'arrête. Correction : le learning rate de départ en **paramètre**, une fois, avant la boucle ; le learning rate courant en **métrique**, à chaque epoch (`mlflow.log_metric("lr", lr, step=epoch)`).

On peut ajouter : pas de norme des gradients journalisée, pas de checkpoint `last.pt` pour reprendre, `scheduler.step()` placé avant la validation (le learning rate journalisé n'est pas celui de l'epoch ; `train.py` lit `get_last_lr()` **avant** d'entraîner).

**Variante** : réécris la boucle avec `fmnist.train_one_epoch` et `fmnist.evaluate` ; compare avec `train.py`.

### P08.4 — Ce qui manque au checkpoint

a) Reprise à l'epoch 6 :
- **sans l'optimiseur** : AdamW repart avec des moments nuls et un compteur de pas à 0 : ses pas ne sont plus ceux de l'entraînement d'une traite. Sur le petit CNN du lab, l'effet est faible mais réel (fiche §3 : 0,2467 au lieu de 0,2426 pour la loss de l'epoch de reprise) ; surtout, ce n'est plus le même entraînement ;
- **sans le planning** (ici, l'optimiseur manque aussi) : un optimiseur et un planning neufs repartent du learning rate de départ ; or, avec un cosinus sur 10 epochs, l'epoch 6 devait en utiliser la **moitié** : un saut vers le haut dans la courbe `lr` de MLflow, puis un nouveau cosinus complet, qui finit l'entraînement avec un learning rate encore grand. (Si seul le planning manque, l'optimiseur garde le learning rate courant : pas de saut, mais le planning recommence sa courbe à partir de lui, et le learning rate final reste bien trop grand : fiche §3, pièges.) ;
- **sans les générateurs** : un autre ordre des batches, d'autres masques de dropout ; les courbes ressemblent à celles d'un entraînement d'une traite, mais ne sont pas identiques, et l'expérience n'est plus reproductible (lab, étape F : `16 of 18 tensors differ`) ;
- **sans l'état de l'early stopping** : la meilleure `val_loss` repart à l'infini et le compteur à 0. La première epoch après la reprise est donc toujours une « amélioration » : elle **écrase** `best.pt`, même si elle est moins bonne que l'epoch 3 ; et la patience repart de zéro, ce qui peut prolonger l'entraînement.

b) Si le processus est tué pendant `torch.save`, `last.pt` reste **à moitié écrit** : l'ancien checkpoint est perdu, le nouveau illisible (`PytorchStreamReader failed reading zip archive: failed finding central directory …`). Écrit dans un temporaire puis renommé par `os.replace` (atomique), le nom désigne toujours un fichier complet.

c) `torch.load(…, weights_only=True)` refuse le tableau NumPy que contient cet état : `UnpicklingError: Weights only load failed. … Unsupported global: GLOBAL numpy._core.multiarray._reconstruct …`. Proposition : tirer avec un générateur objet (`rng = np.random.default_rng(seed)`) et sauver `rng.bit_generator.state` (un dictionnaire d'entiers, accepté) ; ou ne pas utiliser NumPy pour le hasard de l'entraînement. Repasser à `weights_only=False` « pour que ça marche » rouvre la porte au code malveillant (P06).

### P08.5 — Diagnostiquer d'après les symptômes

a) Des logits énormes dès le départ : entrées **non normalisées** (pixels de 0 à 255) ou initialisation trop grande. Contrôle 1 : regarder la moyenne et l'écart-type des entrées d'un batch (attendu : vers 0 et 1) ; contrôle 3 : loss initiale contre $\ln 10 = 2{,}30$.
b) $1{,}792 = \ln 6$ exactement : le modèle rend **toujours la même chose** (des logits égaux ou une constante) ; 0,312 est la part de cette classe dans la validation : il la prédit toujours. Contrôles : surapprendre un batch (il échouera), regarder ses sorties, journaliser le learning rate ; et regarder les labels des batches.
c) $1{,}461 = \ln(1 + 9/e)$ : le plancher d'une **softmax avant la cross-entropy** (fiche §4). Contrôle : surapprendre un batch (bloqué à 1,46) et regarder les sorties du modèle : des lignes de somme 1.
d) Les poids ne bougent plus alors que les gradients existent : le **learning rate est devenu presque nul** (un planning appelé à chaque batch au lieu de chaque epoch, ou un facteur trop agressif). Contrôle : journaliser le learning rate (lab, étape H : 8,22e-06 après une epoch).
e) **`model.eval()` oublié** : le dropout est actif à la validation, et la batchnorm se met à jour (P08.13). Contrôle : évaluer deux fois de suite ; afficher `model.training`.
f) Une loss qui **monte** puis devient NaN : **divergence**, un learning rate trop grand (ou une opération instable, `log(0)`). Contrôles : la garde contre les NaN (contrôle 6) pour s'arrêter tôt, puis la norme des gradients et le range test (contrôle 7).

### P08.6 — Tester, et choisir un dataset

a) Couche gelée → test « gradient partout » (son `.grad` est `None`). `reshape` à la place de `permute` **dans le modèle**, sur un axe qui touche le batch (par exemple `(N, T, D)` vers `(T, N, D)`) → test d'indépendance des exemples (un exemple reçoit des valeurs d'un autre) ; s'il ne mélange que les canaux d'une même image, ce test ne le voit pas ; **dans la préparation des données** (P08.15), aucun test du modèle ne le voit : il faut un test de données qui vérifie un pixel, ou regarder une image (contrôle 1). Checkpoint sans le planning → test de reprise. Softmax en trop → test de surapprentissage d'un batch (la loss initiale reste normale).

b) En mode entraînement, la batchnorm normalise avec la moyenne et l'écart-type **du batch** : chaque sortie dépend des autres exemples, normalement. Un code juste échouerait au test. En mode évaluation, elle utilise ses statistiques glissantes, fixes.

c) Un dataset **sans licence** n'autorise rien, même téléchargeable : la copie, l'usage et la publication de résultats restent soumis aux droits des auteurs des images (souvent récupérées sur le web par celui qui a monté le jeu). Remonter à la **source**, n'utiliser qu'un jeu dont la licence est écrite et compatible, la noter dans la fiche ; en entreprise, demander l'avis du service juridique. Et sa qualité est inconnue : doublons, images d'autres jeux.

d) Les images pèsent (47 Mo ici, des gigaoctets ailleurs), ne sont pas à nous, et se retrouvent à l'identique par leur URL figée et leur empreinte : on versionne la **recette**, pas le résultat (P04). Le découpage, lui, est petit et doit être **le même** pour PJ2, PJ3 et PJ4 : on le versionne.

e) Les deux copies d'un conflit sont la **même image** avec deux réponses : en garder une suppose de savoir laquelle est juste, ce qu'on ne peut pas vérifier pour une bouteille vue par le goulot. Les garder toutes deux apprend une contradiction, et si elles tombent dans deux parties différentes, le test contient une image vue à l'entraînement. Exclure 6 images sur 2 527 (0,24 %) ne coûte presque rien.

### P08.7 — Des séquences de longueurs variables

La référence (`solutions/katas/sequences.py`), l'essentiel :

```python
def pad_collate(batch, pad_value=0):
    if len(batch) == 0:
        raise ValueError("cannot collate an empty batch")
    sequences = [sequence for sequence, _ in batch]
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.int64)
    padded = torch.full((len(batch), int(lengths.max())), pad_value, dtype=torch.int64)
    for row, sequence in enumerate(sequences):
        padded[row, : len(sequence)] = sequence
    labels = torch.tensor([label for _, label in batch], dtype=torch.int64)
    return padded, lengths, labels


def padding_mask(lengths, max_len=None):
    ...  # checks
    positions = torch.arange(max_len)  # (max_len,)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)  # broadcast to (N, max_len)


class BucketBatchSampler(Sampler[list[int]]):
    def _batches(self):
        order = sorted(range(len(self.lengths)), key=lambda i: (self.lengths[i], i))
        batches = [order[k : k + self.batch_size] for k in range(0, len(order), self.batch_size)]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        return batches

    def __iter__(self):
        batches = self._batches()
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            permutation = torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[k] for k in permutation]
        yield from batches
```

`SequenceDataset` convertit les séquences en tenseurs **une fois**, dans `__init__` (et non à chaque `__getitem__`). `pad_sequence(sequences, batch_first=True, padding_value=pad_value)` remplace la boucle de `pad_collate`. L'échantillonneur ne mélange que l'**ordre** des batches : leur contenu reste groupé par longueur, d'où un remplissage faible (128 cases contre 716 pour un découpage dans l'ordre des indices, dans le test). La graine `seed + epoch` donne un ordre différent à chaque epoch, mais le même à chaque exécution : c'est ce qui permet la reprise exacte du §3 (`DistributedSampler`, en P10, a le même `set_epoch`).

**Erreurs fréquentes** : oublier `dtype=torch.int64` (un `torch.tensor` de booléens ou de flottants) ; trier les séquences **dans** `pad_collate` (les labels ne correspondent plus) ; mélanger le contenu des batches (on perd le regroupement par longueur) ; un `__len__` faux avec `drop_last`.

**Variante** : un vrai regroupement « par seaux » mélange aussi **à l'intérieur** de grands seaux de longueurs voisines (`k × batch_size` indices), pour que les batches ne soient pas toujours les mêmes d'une epoch à l'autre. Écris-le, et vérifie que les tests passent encore.

### P08.8 — Un checkpoint complet, une reprise au bit près

La référence (`solutions/katas/checkpoint.py`), l'essentiel :

```python
def save_checkpoint(path, *, model, optimizer, scheduler, epoch, loader_generator, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "rng": capture_rng_states(loader_generator),
        "extra": dict(extra or {}),
    }
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(checkpoint, tmp)
        os.replace(tmp, path)  # atomic on the same file system: old file or new file, never half
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_checkpoint(path, *, model, optimizer, scheduler, loader_generator):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    restore_rng_states(checkpoint["rng"], loader_generator)
    return checkpoint["epoch"], checkpoint["extra"]
```

`capture_rng_states` rend `{"python": random.getstate(), "torch": torch.get_rng_state(), "loader": loader_generator.get_state()}`, plus `"cuda"` si un GPU est là ; `restore_rng_states` fait les `set…` correspondants. `except BaseException` (et pas `Exception`) attrape aussi un `Ctrl+C` pendant l'écriture.

**Ce que le test a vérifié** (des variantes cassées de la référence, essayées à la génération) : sans le générateur du `DataLoader`, sans celui de Python, sans celui de PyTorch, sans l'optimiseur ou sans le planning, le test de reprise échoue ; une écriture directe dans `path` fait échouer le test de l'échec de sauvegarde. Le planning du test est un `MultiStepLR` (baisse à l'epoch 3) : avec un `StepLR` qui divise le learning rate courant à chaque epoch, l'oubli du planning ne se voyait pas, parce que l'optimiseur garde le learning rate courant dans son propre `state_dict`.

**Erreurs fréquentes** : restaurer les générateurs **avant** de construire le modèle (la construction tire des nombres et décale tout ; ici on restaure à la fin de `load_checkpoint`) ; `torch.save` sans dossier existant ; un temporaire dans un **autre** dossier (`/tmp`) : `os.replace` d'un système de fichiers à un autre n'est plus atomique, et peut même échouer (`OSError: [Errno 18] Invalid cross-device link`).

**Variante** : ajoute au checkpoint le nombre de pas global et la configuration (`vars(args)`), et fais refuser la reprise si la configuration a changé.

### P08.9 — La loss initiale attendue

```python
def expected_initial_loss(class_counts, prior_bias=False):
    p = class_frequencies(class_counts)
    if not prior_bias:
        return math.log(len(p))
    return float(-(p * p.log()).sum())


def init_last_layer_with_priors(layer, class_counts):
    ...  # checks: a bias, as many outputs as classes
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(p.log().to(layer.bias.dtype))
```

`measure_initial_loss` additionne `F.cross_entropy(…, reduction="sum")` et compte les exemples, sous `@torch.no_grad()`, en mode évaluation, et remet le mode d'avant dans un `finally`. Pour les classes de TriVision (137 à 594 images), l'entropie vaut environ 1,72, contre $\ln 6 = 1{,}79$ : un petit gain ici, un gain énorme pour des classes très déséquilibrées (1 % de positifs : 0,056 contre $\ln 2 = 0{,}693$).

**Erreurs fréquentes** : une moyenne des moyennes de batches (le test a des batches de 32, 32 et 6) ; mesurer en mode entraînement (le dropout change le résultat, et la batchnorm **met à jour** ses statistiques même sous `no_grad`) ; `layer.bias = …` (remplace le paramètre par un tenseur ordinaire : l'optimiseur ne le voit plus) au lieu de `copy_` ; oublier `no_grad` (`RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.`).

**Variante** : pour une classification binaire avec `BCEWithLogitsLoss`, quel biais initial donne la fréquence $p$ des positifs ? ($\ln \frac{p}{1-p}$, le logit de $p$.)

### P08.10 — Le contrôle « surapprend un batch »

```python
def overfit_one_batch(
    model, inputs, targets, *, loss_fn=F.cross_entropy, lr=1e-2, max_steps=300, target_loss=0.05
):
    trial = copy.deepcopy(model)
    trial.train()
    parameters = [p for p in trial.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("the model has no trainable parameter: check requires_grad")
    optimizer = torch.optim.Adam(parameters, lr=lr)
    losses = []
    for _ in range(max_steps):
        loss = loss_fn(trial(inputs), targets)
        losses.append(loss.item())
        if losses[-1] < target_loss:
            return True, losses
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return False, losses
```

Le modèle sain du test passe sous 0,05 en 25 pas ; la tête softmax plafonne à 1,461 ; le modèle sourd à son entrée, à 2,239 (fiche §4). Le contrôle travaille sur une **copie** : on peut le lancer avant l'entraînement sans toucher au modèle.

**Erreurs fréquentes** : entraîner le modèle de l'appelant ; tester le seuil après la mise à jour (une valeur de trop dans la liste) ; donner à Adam des paramètres gelés (sans effet, mais si **tous** le sont : `ValueError: optimizer got an empty parameter list`, d'où le message plus clair du contrat) ; un seuil trop exigeant pour un modèle avec beaucoup de dropout.

**Variante** : ajoute un argument `eval_mode=False` qui coupe le dropout pendant l'essai (la recette de Karpathy conseille d'enlever la régularisation pour ce contrôle), et compare le nombre de pas.

### P08.11 — Le range test du learning rate

```python
lrs_planned = lr_schedule(start_lr, end_lr, num_steps)
saved_model = copy.deepcopy(model.state_dict())
saved_optimizer = copy.deepcopy(optimizer.state_dict())
was_training = model.training
...
model.train()
try:
    for i, (lr, (inputs, targets)) in enumerate(zip(lrs_planned, endless(), strict=False)):
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss = loss_fn(model(inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        value = loss.item()
        if not math.isfinite(value):
            break
        avg = beta * avg + (1 - beta) * value
        smoothed = avg / (1 - beta ** (i + 1))
        lrs.append(lr)
        losses.append(smoothed)
        best = min(best, smoothed)
        if smoothed > diverge_factor * best:
            break
finally:
    model.load_state_dict(saved_model)
    optimizer.load_state_dict(saved_optimizer)
    model.train(was_training)
```

`endless()` est une fonction génératrice qui reparcourt `batches` dans une boucle `while True` (et lève `ValueError` si `batches` est vide). `suggest_lr` prend le minimum des losses lissées, vérifie qu'il n'est ni dans les trois premiers points ni au dernier, et rend son learning rate divisé par `divisor`. `copy.deepcopy` est indispensable : `state_dict()` rend des **références** vers les tenseurs du modèle, que l'entraînement modifie en place (P07 §6).

**Pourquoi « le minimum divisé par 10 » et pas « la pente la plus raide » ?** La règle de la pente la plus raide existe (fastai l'appelle `steep`), mais elle est sensible au bruit : sur la régression du test, avec des batches mélangés, la pente la plus raide tombait au début de la courbe (vers $10^{-5}$), là où la moyenne lissée ne repose que sur quelques valeurs. Le minimum lissé est plus stable : sur cinq graines, il tombait entre 0,39 et 0,62, d'où des suggestions de 0,039 à 0,062, toutes sous la limite de stabilité (0,207). Les détails de ton code (l'ordre des batches quand on reparcourt le loader, par exemple) déplacent un peu ces valeurs : c'est pourquoi le test n'exige qu'un intervalle.

**Erreurs fréquentes** : restaurer `model.state_dict()` sans copie profonde (on « restaure » les poids déjà modifiés) ; oublier de restaurer l'optimiseur (le momentum reste chargé) ; enregistrer le NaN avant de s'arrêter ; une correction du biais oubliée (la première valeur lissée vaut 2 % de la loss : un minimum artificiel au premier point).

**Variante** : trace la courbe de ton range test sur la régression, et marque la limite $2/\lambda_{\max}$ : où est le minimum par rapport à elle, et pourquoi (la moyenne lissée réagit avec retard) ?

### P08.12 — Images et labels mélangés à part

**Le symptôme** : chaque image garde sa place dans le tenseur mélangé, mais reçoit le label d'une autre ; le modèle apprend du bruit, et sa loss reste vers $\ln 10$. **La cause** : deux appels à `torch.randperm`, l'un pour les images, l'autre pour les labels ; le générateur avance entre les deux, donc deux permutations **différentes**. **La correction** : une seule permutation, appliquée aux deux :

```python
order = torch.randperm(len(labels), generator=generator)  # ONE order for images and labels
images, labels = images[order], labels[order]
```

**Erreur fréquente** : « corriger » en réinitialisant le générateur entre les deux appels (`manual_seed` deux fois) : ça marche, mais le jour où l'un des appels change de taille ou de position, le bug revient. **Variante** : `torch.utils.data.random_split(dataset, [n_train, n_val], generator=g)` découpe un dataset par indices : impossible de séparer une image de son label.

### P08.13 — La validation qui change à chaque appel

**Le symptôme** : deux appels de suite, deux résultats ; et le `state_dict` du modèle change. **La cause** : pas de `model.eval()`. Le dropout éteint des neurones au hasard à chaque appel, et la batchnorm normalise avec les statistiques du **batch de validation** et **met à jour** ses statistiques glissantes (même sous `torch.no_grad()` : ce sont des buffers, pas des paramètres). La validation modifie donc le modèle. **La correction** :

```python
was_training = model.training
model.eval()
try:
    with torch.inference_mode():
        ...  # the same loop
finally:
    model.train(was_training)  # back to the caller's mode, even after an exception
```

**Erreur fréquente** : `model.eval()` au début et `model.train()` à la fin, sans condition : un modèle déjà en mode évaluation (en service, P06) repasserait en mode entraînement. **Variante** : écris un décorateur ou un gestionnaire de contexte (P07 §5) `evaluating(model)` qui fait ce va-et-vient.

### P08.14 — Le classifieur qui plafonne

**Le symptôme** : la loss s'arrête à **0,905**, et $\ln(1 + 4/e) = 0{,}905$ pour 5 classes. **La cause** : `build_classifier` finit par `nn.Softmax(dim=1)`, et `F.cross_entropy` applique une log-softmax à ses entrées. Elle reçoit des probabilités, entre 0 et 1 : au mieux, la bonne classe a l'entrée 1 et les quatre autres 0, d'où la probabilité finale $e^1 / (e^1 + 4e^0)$ et la loss $\ln(1 + 4/e)$. Les gradients sont aussi écrasés par la double softmax : l'apprentissage est lent avant même d'atteindre le plancher. **La correction** : retirer la `nn.Softmax` du modèle (il rend des **logits**), et la mettre dans `predict_proba` : `F.softmax(model(X), dim=1)`.

**Erreur fréquente** : remplacer `F.cross_entropy` par `F.nll_loss(torch.log(probabilities))` : c'est juste en théorie, mais moins stable numériquement (`log` de probabilités qui arrondissent à 0) ; la cross-entropy sur les logits calcule la log-softmax de façon stable (ch. 17). **Variante** : vérifie que la loss finale ne dépend plus du nombre de classes : refais l'expérience avec 10 nuages.

### P08.15 — Les images brouillées

**Le symptôme** : le canal vert converti n'est pas l'image verte d'origine ; une image convertie, affichée, est une texture de rayures (la figure `trivision_scrambled.jpg` de la fiche §6). **La cause** : `x.reshape(n, c, h, w)` sur un tenseur rangé `(N, H, W, C)` ne **déplace** pas l'axe des canaux : il relit la même mémoire avec d'autres dimensions. Les trois premières valeurs de la « ligne » 0 du canal 0 sont les canaux R, V, B du premier pixel, et ainsi de suite. La forme est juste, aucune erreur ne survient. **La correction** : `x.permute(0, 3, 1, 2).contiguous()` ; `permute` rend une vue non contiguë (P07 §1), d'où `contiguous()`, que demandait le contrat (une convolution le ferait sinon elle-même, en silence).

**Erreur fréquente** : normaliser **après** le `permute` avec des statistiques de forme `(3,)` : le broadcasting les appliquerait sur l'axe des largeurs (dernier axe), et même lèverait une erreur si la largeur n'est pas 3. Il faut alors `mean.view(3, 1, 1)`. **Variante** : `torchvision.transforms.v2.functional.to_image` fait cette conversion pour une image ; lis sa documentation et compare.

### P08.16 — La loss qui explose en silence

**Le symptôme** : losses croissantes, `inf`, puis `nan`, sans arrêt. **La cause** : le learning rate 0,5 dépasse la limite de stabilité. Pour l'erreur quadratique moyenne de la régression, la hessienne vaut $H = 2 A^\top A / N$ ($A$ : $X$ avec une colonne de 1), dont la plus grande valeur propre vaut ici $\lambda_{\max} \approx 15{,}9$ (les variables ne sont pas à la même échelle : écarts-types 1 ; 2,5 ; 0,5 ; 1,5). La descente diverge dès que $\eta > 2/\lambda_{\max} \approx 0{,}126$ (ch. 19, §19.2.1). **La correction**, en deux parties :

```python
for epoch in range(1, epochs + 1):
    loss = F.mse_loss(model(X).squeeze(1), y)
    value = loss.item()
    if not math.isfinite(value):  # the guard: stop loudly, before the update
        raise FloatingPointError(f"non-finite loss ({value}) at epoch {epoch} with lr={lr}")
    ...
```

et un learning rate par défaut de **0,05**, sous la limite. Il doit aussi converger en 300 epochs : la plus petite courbure ($\lambda_{\min} \approx 0{,}51$) réduit l'écart d'un facteur $1 - 0{,}05 \times 0{,}51 \approx 0{,}975$ par epoch, soit $0{,}975^{300} \approx 5 \times 10^{-4}$ en 300 epochs. Avec 0,01, l'écart ne serait réduit que d'un facteur 0,22 : le test de convergence échouerait.

**Erreur fréquente** : `if torch.isnan(loss)` seulement : une loss **infinie** passe, et la suivante sera NaN ; `math.isfinite` attrape les deux. Mettre la garde **après** `optimizer.step()` : un pas a déjà été fait avec un gradient infini. **Variante** : standardise les variables (ch. 12) ; recalcule $\lambda_{\max}$ et $\lambda_{\min}$ : que deviennent la limite et la vitesse de convergence ?

### P08.17 — Fashion-MNIST, entraîné comme un professionnel

**Étape B.** Les labels du premier batch correspondent aux images (à quelques ambiguïtés près propres à Fashion-MNIST : un débardeur étiqueté *Shirt*) ; moyenne 0,045 et écart-type 1,025 : des entrées centrées réduites, comme voulu (la normalisation utilise les statistiques des 60 000 images d'entraînement, pas celles de ce batch) ; les dix classes sont présentes, de 7 à 18 fois : le mélange fonctionne.

**Étape C.** Prédictions de référence : (1) $\ln 10 = 2{,}30$ ; mesuré 2,3087 sur la validation. (2) Moins de 50 pas : **20 pas** (0,2 s). Le CNN a bien plus de paramètres que d'exemples à apprendre par cœur (106 000 contre 32), et de vraies images se distinguent facilement les unes des autres : il va même plus vite que le petit MLP de la fiche sur des entrées aléatoires.

**C3, le modèle cassé** (une `nn.Softmax` en fin de modèle, sortie réelle) :

```text
1. initial loss: expected 2.3026 (ln 10), measured 2.3028 on the 10000 validation images
2. overfit one batch of 32 images: FAILED after 300 steps (2.4 s), loss 2.303 -> 1.6788
```

et un seul des six tests échoue : `test_model_overfits_one_batch` (`loss still 2.211 after 300 steps`). La loss initiale est normale (la softmax de probabilités presque égales redonne des probabilités presque égales) ; seul le surapprentissage voit le bug, et la loss ne descend pas sous le plancher $\ln(1 + 9/e) = 1{,}461$ (elle n'y arrive même pas en 300 pas). C'est la démonstration du §5 : un test doit pouvoir échouer.

**Étape D.** La sortie réelle de `lr_find.py` :

```text
170 steps (stopped at lr 8.80e-01); lowest smoothed loss 0.9633 at lr 1.61e-01
   lr 1.0e-06: smoothed loss 2.3623
   lr 5.1e-06: smoothed loss 2.3586
   lr 2.6e-05: smoothed loss 2.3250
   lr 1.3e-04: smoothed loss 2.2180
   lr 6.5e-04: smoothed loss 1.8688
   lr 3.3e-03: smoothed loss 1.4407
   lr 1.7e-02: smoothed loss 1.1665
   lr 8.4e-02: smoothed loss 0.9908
   lr 4.2e-01: smoothed loss 1.3627
suggested learning rate: 1.6e-02
```

![La courbe du range test sur Fashion-MNIST : la loss lissée reste vers 2,36 jusqu'à 1e-5, descend régulièrement jusqu'à un minimum vers 0,16, puis explose vers 0,9 ; la suggestion 1,6e-2 est marquée en pointillés](figures/lr_find_fmnist.png)

La suggestion tombe dans la décennie de $10^{-2}$ à $10^{-1}$. Elle est grande pour AdamW, dont on lit souvent qu'il « aime » $10^{-3}$ : la batchnorm rend ce CNN tolérant à de grands pas.

**D2, les trois learning rates** (3 epochs, 20 000 images, valeurs de l'epoch 3, génération) :

| Learning rate | `train_loss` de l'epoch 1 | `val_acc` | Durée d'une epoch |
|---|---|---|---|
| 1,6e-3 ($s/10$) | 0,5646 | 0,8852 | 5,2 s |
| 1,6e-2 ($s$) | 0,9676 | 0,8839 | 5,1 s |
| 1,6e-1 ($10\,s$) | **4,6647** | 0,6990 | 4,8 s |

$s/10$ et $s$ font presque jeu égal ; $10\,s$ explose à la première epoch (loss moyenne de 4,66, au-dessus de $\ln 10$ : des pas qui envoient les poids trop loin), et ne s'en remet qu'en partie. Le range test a donc bien délimité la zone utile (de $10^{-3}$ à $2 \times 10^{-2}$ environ) ; à l'intérieur, la validation départage, ici à peine. Le `2e-3` de `train.py`, voisin de $s/10$, est un choix prudent pour 6 epochs : un learning rate plus grand serait aussi défendable, avec un planning qui le fait décroître.

**Étape E.** 76 s pour 6 epochs (11,4 à 12,0 s par epoch, 2 vCPU) ; `val_acc` 0,9164 à l'epoch 6 ; `test_acc` 0,9123, un peu sous la validation : normal, le modèle (l'epoch 6) a été choisi sur la validation. La courbe `lr` de MLflow suit un demi-cosinus : 2,00e-3, 1,87e-3, 1,50e-3, 1,00e-3, 5,00e-4, 1,34e-4. Sur ta VM, `threads` vaut 12, et une epoch dure quelques secondes.

**Étape F.** Prédictions de référence : (1) **oui**, identiques au bit ; (2) **(c)**, presque tous les tenseurs différents, avec des écarts de l'ordre de 0,1, et une `val_acc` **égale à 0,005 près**. Sorties réelles :

```text
identical to the bit: 18 tensors, 106060 values
16 of 18 tensors differ; largest gaps:
   1.running_var: 0.128
   5.running_mean: 0.12
   5.running_var: 0.107
   10.weight: 0.0729
   4.bias: 0.0629
```

La reprise complète refait exactement les mêmes calculs dans le même ordre : mêmes batches (le générateur du `DataLoader`), mêmes masques de dropout (le générateur de PyTorch), même état d'AdamW, même learning rate (le planning), même machine et mêmes threads. La reprise « oublieuse » tire d'autres batches et d'autres masques à partir de l'epoch 4 : 16 tenseurs sur 18 diffèrent (les deux identiques sont les compteurs `num_batches_tracked` des deux batchnorms, qui ne comptent que les batches vus), et sa `val_acc` finale vaut 0,9149 au lieu de 0,9164. Ce n'est **pas** un entraînement raté : c'est un autre entraînement, de même qualité, mais non reproductible. D'où la règle : une reprise se vérifie au bit près, sur la même machine. Dans MLflow, `resumed` est passé de `FAILED` à `FINISHED`, et sa courbe `val_acc` va de l'epoch 1 à l'epoch 6 sans trou ; `forgetful` est un run neuf, des epochs 4 à 6.

### P08.18 — TriVision : les données, puis l'enquête

**Étape G.** Les sorties de `download`, `check`, `split` et `cache` sont dans le lab (sorties réelles). Les six images en conflit : une bouteille vue par le goulot (verre ou métal ?), un emballage plastique froissé et transparent (verre ou plastique ?), une bouteille à étiquette (verre ou plastique ?) ; le doute raisonnable est la raison de les exclure.

**G6, décoder ou lire le cache** (une epoch de chargement des 1 765 images, génération, 2 vCPU) :

| Données | `num_workers` | Durée |
|---|---|---|
| JPEG | 0 | 2,95 s |
| JPEG | 2 | 1,72 s |
| JPEG | 4 | 1,70 s (avertissement) |
| cache | 0 | 0,05 s |
| cache | 2 | 0,15 s |
| cache | 4 | 0,17 s (avertissement) |
| JPEG | 8 | 2,26 s (avertissement) |
| cache | 8 | 0,23 s (avertissement) |

Prédictions de référence : (1) le cache est environ **60 fois** plus rapide sans worker (2,95 / 0,05) : décoder un JPEG de 512 × 384 et le réduire coûte bien plus que lire 9 216 octets déjà prêts ; (2) les workers **accélèrent les JPEG** (1,7 fois avec 2 workers sur 2 cœurs ; au-delà des cœurs, plus rien, puis une perte : 2,26 s avec 8 workers), et **ralentissent le cache** (lancer des processus et leur faire renvoyer les batches coûte plus que le travail lui-même). Sur 12 vCPU, les JPEG devraient profiter de plus de workers : c'est ce que tu mesures avec 4 et 8. Conclusion : des workers quand préparer un exemple coûte (décodage, augmentation) ; aucun quand les données sont prêtes en mémoire ; et, pour un petit dataset relu à chaque epoch, préparer un cache une fois est encore mieux. Le module P09 en fera une méthode.

**G7, une fiche des données de référence :**

```markdown
# TriVision — images de déchets (TrashNet)
- **Provenance** : TrashNet, G. Thung et M. Yang (projet du cours CS 229, Stanford, 2016) ;
  dépôt github.com/garythung/trashnet ; version redimensionnée publiée par l'auteur sur
  Hugging Face (garythung/trashnet), révision 94cd17ebfd6702bf62281d3c89f22ff649815b46
  (2 juin 2023), fichier dataset-resized.zip (42 834 870 octets).
- **Contenu** : 2 527 photos JPEG, RGB, 512 × 384, un objet par photo, posé sur un fond
  blanc, en lumière naturelle ou de pièce, prises avec trois modèles d'iPhone ; 6 classes :
  cardboard 403, glass 501, metal 410, paper 594, plastic 482, trash 137.
- **Défauts connus** : 3 photos présentes deux fois sous deux étiquettes (glass115 = metal91,
  glass176 = plastic152, glass389 = plastic332) : les 6 fichiers sont exclus ; classe trash
  rare (5,4 %) et hétérogène ; fond plus propre et éclairage plus doux qu'un vrai tapis de
  tri ; peu d'images ; fichiers parasites de macOS dans l'archive (__MACOSX, .DS_Store),
  ignorés.
- **Usage** : licence MIT (Copyright (c) 2017 Gary Thung) : tout usage, en gardant la mention
  de copyright et le texte de la licence ; citer le dépôt. Pas de personne sur les photos
  parcourues ; des marques sur les emballages.
- **Découpage** : trivision_split.csv (WorkbookProdIA, P08) : stratifié 70/15/15 par classe,
  graine 2026, sans les 6 fichiers en conflit : 1 765 / 378 / 378 images.
- **Reproduire** : python trivision.py download, split, cache --dest /data/trivision ;
  SHA-256 de l'archive : c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c ;
  cache 64 × 48 : moyennes R, V, B 0,6718 ; 0,6391 ; 0,6049, écarts-types 0,2004 ; 0,2006 ;
  0,2237 (entraînement seulement).
```

**Étape H, l'enquête.** Le symptôme (H1) : une loss d'entraînement figée à 1,9650 dès l'epoch 2, **au-dessus** de $\ln 6 = 1{,}792$ ; une `val_acc` figée à 0,159, la part des cartons dans la validation (60 sur 378) : le modèle prédit toujours `cardboard`, pire que la baseline « toujours *paper* » (0,235). Les contrôles, sur le script d'origine (sortie réelle du script de référence `solutions/lab/probe.py`) :

```text
1. batch 0: labels [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
1. batch 1: labels [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
1. batch 2: labels [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
   validation counts [60, 75, 61, 89, 72, 21]; majority baseline 0.235, always class 0: 0.159
2. initial loss 1.7991, expected 1.7918 (ln 6 = 1.7918)
3. overfit one batch: False after 300 steps, loss 0.3361
   logits: min 0.000, share of exact zeros 0.54
4. learning rate after one epoch: 8.22e-06 (set to 0.003; 56 batches per epoch)
```

Les trois bugs, et l'ordre où l'on peut les trouver :

| Bug | Contrôle qui le montre | Cause | Correction |
|---|---|---|---|
| **A** (données) | 1 : chaque batch ne contient qu'une classe | `build_loaders` ne mélange pas ; le commentaire « le fichier est déjà dans un ordre aléatoire » est faux : `trivision_split.csv` et le cache sont triés par nom de fichier, donc par classe | `shuffle=True` |
| **C** (optimisation) | journaliser le learning rate : 3e-3 au départ, 8,22e-06 après **une** epoch | `scheduler.step()` est appelé dans `train_one_epoch`, après **chaque batch** : $0{,}9^{56} \approx 0{,}0027$ dès la première epoch | `scheduler.step()` une fois par epoch, dans `main`, après l'epoch |
| **B** (modèle) | 4 : le surapprentissage échoue (0,336 après 300 pas) ; les sorties ne sont **jamais** négatives, 54 % sont exactement nulles | `dense(64, n_classes)` ajoute une ReLU **après** les logits : un logit négatif devient 0, et son gradient aussi | `nn.Linear(64, n_classes)` seul en dernière couche |

La loss initiale (contrôle 3) est normale : aucun des trois bugs ne la change, et c'est une leçon. Ce qui se passe quand on corrige **un bug à la fois** (sorties réelles, mêmes graines) :

- **A seul corrigé** : la `val_acc` monte à 0,476 dès l'epoch 1, puis ne bouge plus de l'epoch 2 à l'epoch 15 (loss d'entraînement 1,416) : le learning rate vaut déjà 8e-06. Le symptôme a changé : c'est le bug C qui se montre ;
- **A et C corrigés** : l'apprentissage progresse (0,635 à l'epoch 15), mais la classe `trash` n'est **jamais** prédite, et `metal` ne l'est qu'à partir de l'epoch 13 : leurs logits restent longtemps bloqués à 0 par la ReLU ; le surapprentissage d'un batch échoue toujours ;
- **les trois corrigés** (`solutions/lab/mystery_train.py`) :

```text
epoch  1  train_loss 1.3687  val_loss 1.4311  val_acc 0.458  lr 3.0e-03  1.7 s
epoch  2  train_loss 1.1914  val_loss 1.2097  val_acc 0.563  lr 2.7e-03  1.7 s
…
epoch 12  train_loss 0.7760  val_loss 0.9268  val_acc 0.688  lr 9.4e-04  1.7 s
epoch 13  train_loss 0.7384  val_loss 0.9343  val_acc 0.698  lr 8.5e-04  1.7 s
epoch 14  train_loss 0.7226  val_loss 0.9311  val_acc 0.680  lr 7.6e-04  1.7 s
epoch 15  train_loss 0.6983  val_loss 1.0225  val_acc 0.651  lr 6.9e-04  1.7 s
```

Les trois conditions de H4 sont remplies : `train_loss` 0,698 (sous 0,75), `val_acc` 0,651 (au moins 0,60), et le surapprentissage d'un batch mélangé de 32 images réussit en 26 pas (il échouait à 0,336 avec la ReLU finale). Sans la correction B, la `val_acc` passe le seuil (0,635), mais ni la `train_loss` (0,821) ni le surapprentissage : c'est pourquoi le critère compte trois conditions. La `val_acc` oscille encore d'une epoch à l'autre (378 images de validation : une image vaut 0,26 point), et la `val_loss` remonte à la fin : un petit CNN sur 1 765 images de 64 × 48 commence à surapprendre. Faire mieux (augmentation de données, un modèle pré-entraîné, plus d'epochs avec early stopping) est le travail de PJ2.

Pourquoi les trois bugs se cachaient : avec A, chaque batch pousse le modèle vers sa seule classe ; avec C, le learning rate meurt pendant la première epoch, en plein milieu des batches de la classe 0 (les cartons sont les premiers fichiers) ; avec B, les logits des autres classes, poussés vers le bas, s'écrasent à 0. Résultat : une sortie figée qui donne toujours `cardboard`.

**Erreurs fréquentes** : tout corriger d'un coup sans noter quel changement a fait quoi ; s'arrêter après le premier bug (la courbe bouge, mais plafonne) ; « corriger » la ReLU finale en baissant le learning rate.

### P08.19 — « Votre modèle n'apprend pas : que faites-vous ? »

**Réponse modèle (60 s).** « D'abord, je ne change rien au hasard : j'applique une suite de contrôles rapides, dont je connais le résultat attendu. Je regarde un batch tel que le modèle le reçoit : les images, les labels, la moyenne et l'écart-type des entrées. Je calcule une baseline bête, la classe majoritaire. Je vérifie la loss initiale : environ $\ln C$ pour $C$ classes. Puis le test le plus utile : surapprendre un seul petit batch ; si la loss ne tombe pas presque à zéro en quelques dizaines de pas, le bug est d'abord à chercher dans le modèle, la loss ou l'optimisation (ou dans des entrées absurdes, toutes nulles ou NaN). Ensuite je regarde le learning rate réellement utilisé et la norme des gradients, couche par couche, avec une garde contre les NaN. Enfin, si tout est sain, je cherche le learning rate avec un range test. Je corrige un seul problème à la fois, et je relance le contrôle qui l'a révélé. »

**Relances.** *Et si la loss initiale est normale ?* Elle ne voit pas tout : une softmax de trop ou une ReLU après les logits laissent une loss initiale normale ; le surapprentissage d'un batch, lui, échoue. *Comment trouvez-vous le learning rate ?* Le range test : un court entraînement où le learning rate grandit géométriquement à chaque batch ; je pars dix fois sous le minimum de la loss lissée, et je compare deux ou trois valeurs sur la validation. *Un bug que vous avez trouvé ?* Raconte ton enquête de l'étape H : les batches d'une seule classe, le planning appelé à chaque batch, la ReLU finale ; avec les chiffres (0,159 = la part d'une classe ; 8e-06 après une epoch).

**Erreurs qui coûtent cher** : une liste d'astuces sans ordre (« j'essaie un autre optimiseur, j'ajoute des couches ») ; ne jamais regarder les données ; ne citer aucune valeur attendue.

### P08.20 — « Comment reprenez-vous un entraînement interrompu ? »

**Réponse modèle (60 s).** « Avec un checkpoint complet, écrit à chaque epoch, ou tous les $k$ pas pour les epochs longues. Il contient les `state_dict` du modèle, de l'optimiseur et du planning, l'epoch, l'état de l'early stopping, et l'état de tous les générateurs aléatoires : Python, PyTorch, celui du `DataLoader`, ceux du GPU. Sans l'optimiseur, Adam repart de moments nuls ; sans le planning, le learning rate ne suit plus sa courbe ; sans les générateurs, l'ordre des batches change : à chaque fois, un autre entraînement. Je l'écris de façon atomique, dans un fichier temporaire puis par un renommage, pour qu'un arrêt pendant l'écriture ne détruise pas le dernier bon checkpoint. Je le recharge avec `weights_only=True`. Et je **vérifie** la reprise : un entraînement interrompu puis repris doit donner, sur la même machine, exactement les mêmes poids qu'un entraînement d'une traite ; je l'ai fait, `torch.equal` sur chaque tenseur. »

**Relances.** *Comment savez-vous que la reprise est exacte ?* Le test « interrompu puis repris contre d'une traite », au bit près ; il est dans ma CI, sur un modèle minuscule. *Et si le processus meurt pendant la sauvegarde ?* L'ancien fichier reste intact grâce à `os.replace`, atomique sur un même système de fichiers. *Et sur une autre machine ?* L'ordre des additions change avec le matériel et le nombre de threads : on n'attend plus l'identité au bit, on compare des métriques ; et l'on charge avec `map_location` si le GPU n'est pas le même.

**Erreurs qui coûtent cher** : « je sauvegarde le modèle » (les poids seuls) ; oublier l'état du hasard et de l'early stopping ; ne jamais avoir vérifié une reprise.

### P08.21 — « Comment testez-vous du code de deep learning ? »

**Réponse modèle (60 s).** « On ne connaît pas la bonne sortie d'un réseau, alors je teste des propriétés qui doivent toujours être vraies, sur de petites entrées aléatoires, en quelques secondes. La forme et le type de la sortie. Que chaque paramètre reçoit un gradient après une passe arrière : ça attrape une couche débranchée ou gelée par erreur. Qu'en mode évaluation, la sortie d'un exemple ne dépend pas des autres exemples du batch : ça attrape les mélanges d'axes. Que la loss initiale vaut environ $\ln C$. Que le modèle surapprend un petit batch. Qu'un entraînement interrompu puis repris redonne les mêmes poids. Et côté données : des labels dans la bonne plage, aucune image commune au train et au test, un découpage figé, vérifié par son empreinte. Graines fixées, tolérances avec `torch.testing.assert_close`, et je vérifie que chaque test sait échouer en cassant le code exprès. »

**Relances.** *Que testez-vous si on ne connaît pas la sortie ?* Des invariants et des comportements, comme ci-dessus ; plus, pour une opération écrite à la main, sa passe arrière avec `gradcheck` (P07). *Comment évitez-vous des tests lents ou instables ?* Des modèles et des données minuscules, des graines fixées, des seuils loin de la frontière, un marqueur `slow` pour le rare test long. *Qu'est-ce qui tourne dans votre CI, et la nuit ?* La CI : ces tests sur CPU, à chaque push ; la nuit : un petit entraînement complet, les tests sur GPU, et la comparaison des métriques à une référence.

**Erreurs qui coûtent cher** : « je regarde la courbe de loss » comme seule réponse ; des tests qui téléchargent les données ou entraînent pendant des minutes ; des comparaisons de réels avec `==`.
