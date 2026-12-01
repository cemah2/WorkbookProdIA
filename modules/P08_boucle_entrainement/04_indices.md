# P08 · Indices

> Un niveau à la fois : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**. Les entretiens (💼) n'ont pas d'indices : leur réponse modèle est dans `05_solutions.md`.

### P08.1 — Ce que fait un `DataLoader`

1. Fiche §1 : la définition, le schéma, et ch. 23, §23.7 pour le nombre de batches.
2. Suis un batch sur le schéma : d'où viennent les indices, qui appelle `ds[i]`, qui reçoit la liste des exemples. Avec `num_workers=2`, deux de ces trois étapes changent de processus.
3. Pour c) : quel genre de dataset un échantillonneur peut-il « mélanger par indices » ? Pour d) : un `DataLoader` n'accepte qu'**une** source d'indices ; essaie l'appel avec les deux arguments, le message d'erreur répond.

### P08.2 — Workers : vrai ou faux ?

1. Fiche §1, « Les workers et leurs réglages » et « Le hasard dupliqué ».
2. Un worker naît par `fork` : une **copie** de la mémoire du processus principal. Ce qui est copié n'est plus partagé ; ce que PyTorch règle au démarrage de chaque worker, ce sont les générateurs **globaux**.
3. Pour a) : ce que fait un worker de ses cœurs, et combien de threads de calcul PyTorch lui laisse. Pour f) : qu'est-ce qui coûte, en plus du travail utile, quand un batch est préparé dans un autre processus ?

### P08.3 — Une boucle qui ment

1. Fiche §2 : « Des moyennes justes », « MLflow, en production », « Le test, une seule fois », et le tableau des pièges.
2. Lis la boucle ligne par ligne en te demandant pour chacune : quel type d'objet (un nombre ou un tenseur) ? quelle moyenne ? quel jeu de données ? qu'arrive-t-il au deuxième passage dans la boucle d'epochs ?
3. Les quatre problèmes touchent : ce qu'on ajoute à `batch_losses`, la façon de moyenner, le jeu sur lequel on choisit `best.pt`, et la journalisation du learning rate (que fait le planning entre deux epochs ?).

### P08.4 — Ce qui manque au checkpoint

1. Fiche §3 : le tableau de la définition (colonne « Sans lui, à la reprise ») ; ch. 19 pour Adam et ses moments.
2. Pour chaque élément, imagine l'entraînement d'une traite et l'entraînement repris côte à côte, et cherche la **première** chose qui diffère (une courbe, un nombre, une décision).
3. Pour b) : que contient le fichier si le processus est tué au milieu de `torch.save` ? Pour c) : quels types `weights_only=True` accepte-t-il, et que renvoie `np.random.get_state()` ?

### P08.5 — Diagnostiquer d'après les symptômes

1. Fiche §4 : la loss initiale, l'exemple des modèles cassés, le tableau des symptômes.
2. Commence par comparer chaque nombre à une valeur de référence : $\ln C$, la part d'une classe, le plancher $\ln(1 + (C-1)/e)$, une loss qui ne change plus du tout.
3. a) une loss de 23,7 au premier batch veut dire des logits énormes ; b) $\ln 6 = 1{,}792$, et que veut dire une accuracy égale à la part d'une classe ? c) $\ln(1 + 9/e) = 1{,}461$ ; d) qu'est-ce qui peut empêcher les poids de bouger alors que les gradients existent ? e) quel état du modèle change entre deux appels ? f) dans quelle direction la loss part-elle ?

### P08.6 — Tester, et choisir un dataset

1. Fiche §5 (le tableau des tests) et §6 (définition, pièges).
2. Pour a) : pour chaque bug, quelle propriété est violée ? Pour c) : qu'autorise un dataset sans licence ? Pour d) et e) : qu'est-ce qui est lourd, qu'est-ce qui doit être identique pour tous les projets, et qu'est-ce qu'un conflit apprend au modèle ?
3. Pour b) : en mode entraînement, d'où la batchnorm tire-t-elle sa moyenne et son écart-type ?

### P08.7 — Des séquences de longueurs variables

1. Fiche §1 (« Exemple minimal », l'encadré 🧩 sur le remplissage et le masque, « Les échantillonneurs ») ; la documentation de `torch.utils.data.Sampler` et de `torch.nn.utils.rnn.pad_sequence`.
2. `pad_collate` : crée un tenseur rempli de `pad_value` à la bonne forme (`torch.full`), puis recopie chaque séquence au début de sa ligne (ou utilise `pad_sequence(..., batch_first=True)`). `padding_mask` : une comparaison entre les positions `0 … max_len-1` et les longueurs, par broadcasting (P07 §1). `BucketBatchSampler` : trie les indices par longueur, découpe en tranches, et ne mélange que l'**ordre** des tranches.
3. Le masque tient en une comparaison : un vecteur des positions (forme `(max_len,)`) contre la colonne des longueurs (forme `(N, 1)`) ; le broadcasting (P07 §1) donne `(N, max_len)`. L'échantillonneur : un tri des indices par la clé `(longueur, indice)`, un découpage en tranches de `batch_size`, puis une permutation des tranches tirée avec un `torch.Generator` neuf, graine `seed + epoch`.

### P08.8 — Un checkpoint complet, une reprise au bit près

1. Fiche §3 : le tableau, l'exemple « capturer et restaurer le hasard », l'écriture atomique ; ch. 23, §23.9.1.
2. `save_checkpoint` construit un dictionnaire (les trois `state_dict`, l'epoch, `capture_rng_states(…)`, `extra`), l'écrit dans un fichier temporaire à côté de `path`, puis renomme. `load_checkpoint` fait l'inverse : `torch.load(…, weights_only=True)`, les trois `load_state_dict`, puis la restauration des générateurs.
3. Adapte `write_json_atomically` (fiche §3) : `torch.save` à la place de l'écriture JSON. Pour l'échec, entoure ces deux lignes d'un `try` / `except BaseException:` qui supprime le temporaire (`Path.unlink(missing_ok=True)`) puis relance l'exception (`raise` seul). Le chemin du temporaire : `path.with_name(path.name + ".tmp")`.

### P08.9 — La loss initiale attendue

1. Fiche §4, « La loss initiale » ; ch. 6 pour l'entropie ; ch. 23, §23.6.3.
2. Sans initialisation sur les fréquences : $\ln C$. Avec : l'entropie $-\sum_k p_k \ln p_k$. Pour la mesure : une somme des losses (`reduction="sum"`) et un compte des exemples, en mode évaluation, sous `torch.no_grad()`, en remettant le mode d'avant à la fin.
3. Pour changer un paramètre sans que l'autograd l'enregistre : sous `torch.no_grad()`, des opérations **en place** (P07 §3 ; leur nom finit par `_`) qui mettent à zéro ou recopient. Pour remettre le mode d'avant : `model.training` dit le mode courant, et `model.train(...)` accepte un booléen.

### P08.10 — Le contrôle « surapprend un batch »

1. Fiche §4 (l'exemple des modèles cassés) et §5 ; P07 §6 pour `requires_grad`.
2. Travaille sur `copy.deepcopy(model)` ; ne donne à Adam que les paramètres qui demandent un gradient ; à chaque pas, calcule la loss, **note-la**, teste le seuil, puis seulement mets à jour.
3. Dans la boucle, teste le seuil **juste après** avoir noté la loss, et **avant** la mise à jour : la dernière valeur de la liste est alors celle qui a passé le seuil, et le contrat « au plus `max_steps` valeurs » se tient tout seul. Pour la copie : `copy.deepcopy(model)`, puis `.train()` sur la copie seulement.

### P08.11 — Le range test du learning rate

1. Fiche §4, « Le learning rate : le range test » (les quatre étapes) ; ch. 18 (🔬 18.23).
2. Sauvegarde `copy.deepcopy(model.state_dict())`, celui de l'optimiseur et `model.training` **avant** ; restaure-les dans un `finally`. Pour parcourir les batches sans fin, une fonction génératrice qui refait `for item in batches: yield item` dans une boucle `while True`.
3. Pour chaque pas `i` : `for group in optimizer.param_groups: group["lr"] = lr` ; après la mise à jour, `avg = beta * avg + (1 - beta) * value` et `smoothed = avg / (1 - beta ** (i + 1))`. Teste `math.isfinite(value)` **avant** d'enregistrer, et la divergence **après**.

### P08.12 — Images et labels mélangés à part

1. Fiche §4, le tableau des symptômes (première ligne).
2. Affiche une image de la validation et son label, puis retrouve cette image dans les données d'origine : a-t-elle le même label ? Compte combien de fois le générateur est utilisé pour mélanger.
3. Combien de permutations faut-il pour mélanger des paires (image, label) sans les séparer ?

### P08.13 — La validation qui change à chaque appel

1. Fiche §4 (tableau des symptômes) ; ch. 20, §20.9, piège « oublier `model.eval()` » ; ch. 23, §23.7.
2. Deux couches se comportent différemment selon le mode du modèle : lesquelles, et qu'est-ce que la batchnorm **modifie** en mode entraînement, même sous `torch.no_grad()` ?
3. Le contrat demande aussi de remettre le modèle dans le mode où il était : garde `model.training` au début, et remets-le à la fin, même si une exception survient.

### P08.14 — Le classifieur qui plafonne

1. Fiche §4 : l'exemple des modèles cassés et son explication des planchers.
2. Calcule $\ln(1 + (C-1)/e)$ pour $C = 5$, et compare à la loss où l'entraînement s'arrête. Lis ensuite la documentation de `F.cross_entropy` : qu'attend-elle en entrée ?
3. Le modèle doit rendre des **logits** ; les probabilités ne servent qu'à la lecture, dans `predict_proba`.

### P08.15 — Les images brouillées

1. Fiche §6 (la figure des images brouillées) ; P07 §1 (vues) ; ch. 23, §23.5.1 et ch. 22, §22.5 (`reshape` contre `permute`).
2. Affiche `images[0, :, :, 1]` (le canal vert d'origine) et `out[0, 1]` (le canal vert converti) : sont-ils la même image ? `reshape` garde l'ordre des éléments en mémoire ; quel ordre faut-il obtenir ?
3. `permute(0, 3, 1, 2)` déplace l'axe des canaux ; le contrat demande aussi un résultat contigu (P07 §1).

### P08.16 — La loss qui explose en silence

1. Fiche §4 : « Les NaN et les infinis », « Le learning rate » ; ch. 19, §19.2.1 ; ch. 18, 🧮 « la descente sur une parabole ».
2. La garde : `math.isfinite(loss.item())` à chaque epoch, **avant** `backward` et `step`. Le learning rate : pour l'erreur quadratique moyenne, la hessienne vaut $2 A^\top A / N$, où $A$ est $X$ avec une colonne de 1 (pour le biais) ; la descente diverge au-delà de $2/\lambda_{\max}$.
3. `A = torch.cat([X, torch.ones(len(X), 1)], dim=1)`, puis `torch.linalg.eigvalsh(2 * A.T @ A / len(A)).max()`. Choisis un learning rate nettement sous la limite, mais pas si petit que 300 epochs ne suffisent plus (la plus petite courbure décide de la lenteur, ch. 19).

### P08.17 — Fashion-MNIST, entraîné comme un professionnel

1. Étape C : fiche §4 (la loss initiale) ; étape D : fiche §4 (le range test) ; étape F : fiche §3.
2. Étape C : la loss initiale ne dépend que du nombre de classes. Étape D : relis où tombe la suggestion par rapport au minimum de la courbe. Étape F : qu'est-ce qui, dans un entraînement, dépend du hasard après l'epoch 3, et qu'est-ce que `--forget-rng` change ?
3. Étape F : `torch.equal` exige une égalité au bit près. Une reprise sans les générateurs n'est pas fausse : elle est **autre**. Compare la `val_acc` finale des deux reprises plutôt que leurs bits.

### P08.18 — TriVision : les données, puis l'enquête

1. Étape G : fiche §1 (les workers) et §6 (dont l'encadré 🧩, modèle de la fiche des données). Étape H : fiche §4, la méthode et son tableau des symptômes.
2. Étape H, comment faire chaque contrôle : regarder les labels de plusieurs batches de suite (`for k, (x, y) in zip(range(3), train_loader): print(y)`) ; la baseline : `torch.bincount(val_loader.dataset.labels)` ; la loss initiale : `measure_initial_loss(build_model(), val_loader)` ; le surapprentissage : un batch de 32 exemples tirés **au hasard** dans `train_loader.dataset` (`torch.randperm`), puis `overfit_one_batch` ; les sorties : `model(images).min()` et la part des sorties exactement nulles ; le learning rate : une epoch avec `train_one_epoch`, puis `scheduler.get_last_lr()`.
3. Étape H : il y a un bug dans les données, un dans le modèle, un dans l'optimisation ; chacun fait sortir de sa valeur attendue au moins un contrôle de l'indice 2. Quand un contrôle est anormal, relis la partie du script qui le produit, en vérifiant chaque commentaire et chaque fonction auxiliaire : un commentaire peut être faux.
