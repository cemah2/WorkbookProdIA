# P15 · Indices

> **Bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3.** Les 💼 n'ont pas d'indices : leur corrigé donne une réponse modèle.

### P15.1 — Trois passes, cinq C, et les bons sites

1. Fiche §1 : la lecture en trois passes, les définitions (arXiv, OpenReview, Hugging Face Papers), les pièges et l'encadré 🕰️.
2. a) La passe 1 ne lit que la surface (titres, résumé, conclusion) ; la passe 2 lit tout, figures comprises, sans refaire ; la passe 3 refait. b) Les cinq C : *Category*, *Context*, *Correctness*, *Contributions*, *Clarity* ; l'introduction de mixup se termine par la liste de ses contributions. c) La page `abs` d'un papier d'arXiv montre toutes ses versions.
3. d) Reprends le tableau des écarts typiques de la fiche §5 : chaque ligne suggère une question (sur quelles données ? avec quel protocole ? quelle recette pour la ligne de base ? combien de graines ?).

### P15.2 — Lecture guidée du papier ResNet

1. Fiche §3 (le tableau « du tableau au code ») ; dans le papier : tableau 1, §3.3 (*Network Architectures*), §3.4 (*Implementation*), §4.2 (*CIFAR-10 and Analysis*), tableau 6 et sa légende.
2. Lis chaque section une fois en entier, puis cherche chaque réponse en notant la phrase qui la donne. Les mots-clés à repérer : *multiply-adds*, *option A / B*, *right after each convolution*, *as in [13]*, *10-crop*, *45k/5k*, *warm up*, *best (mean±std)*.
3. b) Dans `torchvision/models/resnet.py`, cherche où `downsample` est créé et ce qu'il contient. f) Pense à ce que tu dois écrire dans le code et que le texte ne fixe pas : le jeu sur lequel on entraîne le modèle final, la façon de calculer la « moyenne par pixel », ce que le weight decay touche, l'ordre des exemples, le rembourrage du recadrage.

### P15.3 — Des équations aux formes

1. Fiche §2 (l'exemple des deux label smoothing) et §4 (mixup : « les deux détails qui ne sont pas dans l'équation »).
2. a) La loss est $-\sum_k q_k \log p_k$ : un produit terme à terme de la cible et du log-softmax donné, puis une somme. c) Une convolution 1×1 a « canaux d'entrée × canaux de sortie » poids ; une batchnorm, deux paramètres par canal. d) Regarde l'argument `reduction` de `F.cross_entropy` et sa valeur par défaut.
3. a) Pour PyTorch, la cible vaut $\varepsilon/K$ partout, plus $1 - \varepsilon$ sur la bonne classe. e) $\cos(\pi/2)$ et $\cos(\pi)$.

### P15.4 — Le bloc résiduel

1. Fiche §3 (les définitions, le tableau « du tableau au code », les pièges) ; le papier, figure 2 et §3.3 ; la docstring de `BasicBlock`, qui fixe les noms des attributs.
2. Le constructeur crée deux convolutions 3×3 sans biais, deux batchnorms, et une projection `downsample` (convolution 1×1 + batchnorm) seulement si le stride ou le nombre de canaux change. Le `forward` calcule la branche, le raccourci, les additionne, et applique la ReLU **à la fin**.
3. Squelette du `forward` :
   ```python
   identity = x if self.downsample is None else self.downsample(x)
   out = ...  # conv1 → bn1 → relu → conv2 → bn2
   return ...  # relu(out + identity)
   ```

### P15.5 — ResNet-18 et ResNet-34, interchangeables avec torchvision

1. Fiche §3 ; le papier, tableau 1 (colonnes 18 et 34 couches) ; la docstring de `ResNet`, qui fixe les noms et l'initialisation.
2. Construis les quatre étages dans une boucle : pour chacun, un `nn.Sequential` dont le premier bloc reçoit le stride (1 pour le premier étage, 2 pour les autres) et le nombre de canaux de l'étage précédent ; donne-lui le nom `layer1` … `layer4` avec `setattr(self, f"layer{i + 1}", …)`. L'initialisation se fait à la fin du constructeur, en parcourant `self.modules()`.
3. Si un test de clés échoue, compare `sorted(mine.state_dict())` et `sorted(tv.state_dict())` dans un terminal Python. Si seules les sorties diffèrent, relis la tige : `nn.Conv2d(3, 64, 7, 2, 3, bias=False)`, puis `nn.MaxPool2d(3, stride=2, padding=1)` après la ReLU ; et le `forward` : `torch.flatten(self.avgpool(x), 1)` avant `self.fc`.

### P15.6 — Compter les paramètres et les FLOPs à la main

1. Fiche §3 (l'exemple « compter les paramètres à la main » et le paragraphe sur les FLOPs) ; `cifar_resnet.py` pour l'architecture CIFAR.
2. Une convolution k×k de $c_{in}$ vers $c_{out}$, sans biais : $c_{in} \times c_{out} \times k^2$ poids ; une batchnorm : $2c$ paramètres ; une couche dense : $n_{in} \times n_{out} + n_{out}$. Une convolution produit $H_{out} \times W_{out} \times c_{out}$ valeurs, chacune coûtant $c_{in} \times k^2$ multiplications-additions.
3. b) La ResNet-20 : une convolution 3 → 16, trois étages de trois blocs (16, 32, 64 canaux), une couche dense 64 → 10 ; seul le premier bloc des étages 2 et 3 change de nombre de canaux. c) L'option B ajoute deux projections (16 → 32 et 32 → 64), chacune avec sa batchnorm. e) D'un étage au suivant, les canaux doublent et l'image perd la moitié de sa hauteur et de sa largeur.

### P15.7 — Le label smoothing, comparé à PyTorch

1. Fiche §2 (l'exemple), §4 (la définition et les pièges) ; workbookIA §6.8 (la cross-entropy) ; la docstring, qui donne la formule de `loss_i`.
2. Calcule `log_p = F.log_softmax(logits, dim=1)`, récupère $\log p_y$ avec `gather` (ou une indexation), calcule la moyenne de `log_p` sur les classes, combine. Pour `ignore_index` : remplace d'abord les cibles ignorées par une classe valide (0) pour pouvoir indexer, puis mets leur loss à 0 et divise par le nombre de lignes gardées.
3. Les lignes clés :
   ```python
   keep = targets != ignore_index
   safe = torch.where(keep, targets, torch.zeros_like(targets))
   nll = -log_p.gather(1, safe[:, None]).squeeze(1)  # (N,)
   ```

### P15.8 — Mixup, comparé à torchvision

1. Fiche §4 (mixup : la définition, les deux détails, les pièges) ; la docstring de chaque fonction ; le code officiel cité dans la fiche (`mixup_data`, `mixup_criterion`).
2. `sample_mixup` : `rng.beta(alpha, alpha)` puis `rng.permutation(batch_size)`, convertis en `float` et en tenseur `int64` (`torch.from_numpy(…).long()`). `mix` : `x[index]` réordonne le batch. `mixup_loss` : deux cross-entropies, mélangées par λ.
3. Le test de `torchvision` utilise `index = torch.arange(n).roll(1)` : l'exemple i est mélangé avec l'exemple i − 1. Si ton `mix` modifie `x` en place (`x.mul_`), le test « x inchangé » échoue : calcule un nouveau tenseur.

### P15.9 — Un planning warmup + cosinus pour PyTorch

1. Fiche §4 (warmup et cosinus : la définition, les trois conventions, le planning sur mesure, les pièges) ; la documentation de `torch.optim.lr_scheduler.LRScheduler`.
2. Écris d'abord `warmup_cosine_lr` et fais passer ses tests (`-k function`). Puis la classe : le constructeur valide les arguments, **stocke** `warmup_steps`, `total_steps` et `eta_min`, puis appelle `super().__init__(optimizer, last_epoch)` ; `get_lr` rend une liste, un learning rate par groupe, calculé à partir de `self.base_lrs` et `self.last_epoch`.
3. Pour valider sans dupliquer le code, le constructeur peut appeler `warmup_cosine_lr(0, 0.0, warmup_steps, total_steps, eta_min)` : elle lève les mêmes `ValueError`. Si un test signale un avertissement de PyTorch, cherche si tu appelles `get_lr()` toi-même ou si tu modifies `group["lr"]` à la main.

### P15.10 — L'hyperparamètre caché dans l'annexe

1. Fiche §2 (« où se cachent les détails »). Dans le papier : §2.1 *Training Techniques*, le début du §3 (*Training on ImageNet-1K*), l'annexe A.1 et son tableau 5, l'annexe C.
2. a) Fais deux listes : les techniques **nommées** dans le texte, les valeurs **données** dans le texte ; la différence est ce qu'il faut chercher dans l'annexe. c) Cherche la phrase de l'annexe A.1 qui commence par « For experiments in “modernizing a ConvNet” ».
3. e) Ni le texte ni le tableau 5 ne disent comment mixup et cutmix se combinent : le code officiel (`facebookresearch/ConvNeXt`, fichier `main.py`, les arguments `--mixup_prob`, `--mixup_switch_prob`, `--mixup_mode`) le dit.

### P15.11 — Diagnostiquer une reproduction

1. Fiche §5 (le tableau des écarts typiques) et §4 (les pièges du planning).
2. Pour chaque cas, demande-toi d'abord : est-ce un **bug**, un **écart de protocole ou de recette**, ou du **bruit** ? Puis : quelle mesure simple départage les hypothèses (un learning rate affiché, une liste de clés, un nombre de vues, un écart-type) ?
3. 2) Combien d'epochs faut-il pour atteindre 32 000 appels à `scheduler.step()` ? 7) La règle de Goyal et coll. relie learning rate et taille de batch. 8) P13 §5 : le momentum de la batchnorm de Keras et celui de PyTorch ne mesurent pas la même chose.

### P15.12 — Vrai ou faux : les astuces

1. Fiche §4, les trois parties, et le §2 (les deux label smoothing).
2. 2) Dessine la forme de la loi Beta(0,2 ; 0,2) : où se trouve l'essentiel de sa masse ? 6) Relis la note 5 et le §4.2 de ResNet : quel batch, quelle profondeur ?
3. 3) Calcule à la main les trois premières valeurs de `LinearLR(start_factor=1/m, total_iters=m-1)` pour m = 4. 7) Fiche §4, les pièges du label smoothing.

### P15.13 — Reproduire un tableau d'ablation sur CIFAR-10

1. `03_lab.md`, étape par étape ; fiche §6 pour la lecture du tableau ; les katas doivent passer leurs tests avant les étapes qui les importent.
2. Si un script échoue à l'import (`ModuleNotFoundError: No module named 'resnet'`), c'est qu'il ne trouve pas tes katas : il les cherche dans le dossier `katas` voisin du sien (`mon_travail/P15_papier_code/katas`, si le kit est dans `mon_travail/P15_papier_code/lab`, là où `start_module.py` l'a copié). Si la loss vaut `nan`, le script s'arrête avec un message : vérifie ton label smoothing sur de grands logits (P15.7) et ton planning (P15.9).
3. Pour conclure, compare chaque gain à l'écart-type des lignes : un gain de 0,3 point avec des écarts-types de 0,5 ne permet pas de conclure. Pour les écarts au papier, pense à : la quantité de données, la durée d'entraînement, le modèle, le dataset, la normalisation, la ligne de base.
