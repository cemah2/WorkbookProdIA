# P07 · PyTorch sous le capot — indices

> Règle : bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3. Les entretiens (💼) n'ont pas d'indice : la réponse modèle est dans `05_solutions.md`.

### P07.1 — Vue ou copie, forme et pas
1. P07 §1 : la définition (pas, décalage), l'exemple minimal et le tableau « vues et copies ». Les pas de `x` sont `(12, 4, 1)`.
2. Une tranche `a:b:c` multiplie le pas de sa dimension par `c` et ajoute `a × pas` au décalage ; `permute` réordonne les pas ; une liste d'indices copie. Pour `reshape`, demande-toi si les dimensions à fusionner se suivent en mémoire.
3. Pour d) : après `permute(2, 0, 1)`, les pas sont `(1, 12, 4)` ; fusionner les deux dernières dimensions (tailles 2 et 3, pas 12 et 4) est possible si le pas de la première vaut taille × pas de la seconde ($12 = 3 \times 4$). Vérifie ce que rend `reshape` avant de conclure.

### P07.2 — Quel type pour quel usage ?
1. P07 §2 : le tableau des types, l'exemple minimal, l'accumulation, les règles de promotion, la vitesse selon le processeur.
2. Pour a) : nombre de paramètres × octets par paramètre ; avec Adam en float32 : 4 (poids) + 4 (gradient) + 2 × 4 (moyennes). Pour b) : compare la valeur à la plage et à $\varepsilon$ de chaque type.
3. Pour c) : un nombre Python ne change pas la catégorie (réel ou entier) ; deux vrais tenseurs réels donnent le plus large ; la division `/` d'entiers rend toujours un réel (le type réel par défaut). Pour f) : que se passe-t-il pour une activation de 100 000 en float16, et pour un gradient de $10^{-9}$ ?

### P07.3 — Lire un graphe d'autograd
1. P07 §3 : la définition (feuilles, `grad_fn`), l'exemple minimal, « seules les feuilles reçoivent un `.grad` », « le graphe est libéré ».
2. Calcule d'abord les valeurs ($c = 6$, $d = 8$), puis la règle de la chaîne : $\frac{\partial e}{\partial a} = \frac{\partial e}{\partial d}\left(\frac{\partial d}{\partial c}\frac{\partial c}{\partial a} + \frac{\partial d}{\partial a}\right)$ : `a` intervient par deux chemins.
3. Pour f) : avec $a = 0{,}5$, $d = 2$, et c'est l'autre branche du `if` qui s'exécute : le graphe enregistré est celui du code réellement exécuté.

### P07.4 — Couper le graphe : quel outil ?
1. P07 §3 (le tableau « Couper le graphe ») et §6 (`train()` et `eval()`).
2. Deux questions pour chaque cas : faut-il changer le **comportement** des couches (dropout, batchnorm) ? Faut-il ne pas **enregistrer** de graphe, et le résultat repassera-t-il un jour par l'autograd ?
3. Pour d) : garder le tenseur `loss` lui-même garde tout son graphe en mémoire ; quel outil rend un simple nombre Python ? Pour e) : le professeur ne doit ni apprendre ni garder de graphe, mais sa sortie sert ensuite dans le calcul de la loss de l'élève.

### P07.5 — Quel hook pour quel besoin ?
1. P07 §5 : le tableau des hooks (qui est appelé quand, reçoit quoi, peut rendre quoi).
2. Un hook avant voit la sortie d'un module ; un *pre-hook* voit (et peut remplacer) ses entrées ; un hook de tenseur voit (et peut remplacer) le gradient de ce tenseur ; un hook arrière de module voit les gradients qui entrent et sortent du module.
3. Pour c) : un paramètre est un tenseur ; quel hook voit (et peut remplacer) le gradient d'un tenseur ? Pour g) : relis les pièges du §5.

### P07.6 — Ce que contient un module
1. P07 §6 : la définition (trois dictionnaires), l'exemple « buffers, attributs et `.to()` », le piège de la liste Python.
2. Classe chaque attribut : `nn.Parameter`, buffer persistant, buffer non persistant, tenseur ordinaire, liste Python de modules, `nn.ModuleList`. Seuls les trois dictionnaires internes sont parcourus par `parameters()`, `state_dict()` et `.to()`.
3. Pour d) : compte `scale` (4) et la `Linear(4, 2)` de `head` ($4 \times 2 + 2$) ; les `blocks` ne sont pas enregistrés. Pour f) : ce module contient-il une couche qui lit `self.training` ?

### P07.7 — Prédire et vérifier des pas
1. P07 §1 (définition, exemple, contiguïté, broadcasting) et les docstrings du kata. Fais d'abord les exemples des docstrings à la main.
2. `contiguous_strides` : pars de la dernière dimension (pas 1) et remonte en multipliant par la taille (une taille 0 compte pour 1). `slice_view` : `slice(start, stop, step).indices(size)` donne le début, la fin et le pas normalisés ; `len(range(...))` donne le nombre d'éléments. `expand_view` : aligne les formes **par la droite**. `is_contiguous` : parcours les dimensions de la dernière à la première en sautant celles de taille 1.
3. `is_contiguous` : garde une variable `expected` (le pas qu'aurait un tenseur contigu, 1 au départ) ; à chaque dimension de taille différente de 1, compare son pas à `expected`, puis multiplie `expected` par la taille. Pour `slice_view` : après `.indices()`, le nouveau pas est l'ancien multiplié par le pas de la tranche, et le décalage avance de `first` fois l'ancien pas (sauf si la tranche est vide).

### P07.8 — Une `Function` sur mesure, vérifiée par `gradcheck`
1. P07 §4 : l'exemple `MyExp`, la définition, « Comment vérifier : `gradcheck` ». La docstring donne la formule de la dérivée.
2. `forward(ctx, x)` : `ctx.save_for_backward(x)` puis le calcul ; `backward(ctx, grad_output)` : récupère `x` par `ctx.saved_tensors`, recalcule $s = \sigma(x)$, et rends `grad_output` multiplié par la dérivée. Pour `check_gradient` : un générateur, un tirage en float64 qui demande un gradient, puis `gradcheck`.
3. Pour `backward` : `s = torch.sigmoid(x)`, puis rends le produit de `grad_output` par la dérivée de la docstring. Pour `check_gradient` : la docstring donne l'appel à `torch.randn` ; passe ensuite à `gradcheck` la fonction, un **tuple** d'entrées `(x,)`, et les trois options demandées.

### P07.9 — Un module avec buffers
1. P07 §6 (buffers, `train()` et `eval()`) ; workbookIA ch. 20, §20.4.4 (la batchnorm) ; la docstring.
2. Dans `__init__` : `super().__init__()`, puis trois `self.register_buffer(...)`. Dans `forward` : vérifie la forme ; en évaluation, normalise avec les buffers ; en entraînement, calcule moyenne et variance du lot, mets à jour les buffers **sous `torch.no_grad()`**, puis normalise avec les statistiques du lot.
3. Variance biaisée du lot : `x.var(dim=0, unbiased=False)` ; pour le buffer, la variance non biaisée vaut la biaisée × $N/(N-1)$. Mise à jour en place : `self.running_mean.mul_(1 - m).add_(m * mean)` ; compteur : `self.num_batches_tracked += 1`.

### P07.10 — Un hook qui capture les activations
1. P07 §5 : l'exemple « capturer des activations », les poignées, le gestionnaire de contexte, les pièges (`detach`, `clone`).
2. Dans `__init__`, résous les noms avec `dict(model.named_modules())` et lève `KeyError` **avant** de poser quoi que ce soit ; une feuille est un module sans enfants (`next(module.children(), None) is None`). `__enter__` pose les hooks et garde les poignées ; `__exit__` les retire toutes (il est appelé même après une exception, et ne doit pas l'avaler : il rend `None`).
3. Une fabrique de hooks qui capture le nom : `def make_hook(name): def hook(module, inputs, output): self.activations[name] = output.detach().clone(); return hook`. Pour `stats()` : `act.mean().item()`, `act.std().item()`, `(act == 0).float().mean().item()`.

### P07.11 — Compter les paramètres
1. P07 §6 (« Geler et compter ») ; workbookIA ch. 16, §16.4 (la formule) ; la docstring.
2. `model.parameters()` ne rend chaque paramètre qu'une fois, même partagé ; `p.requires_grad` dit s'il est entraînable ; `model.named_children()` donne les enfants directs ; `model.parameters(recurse=False)` les paramètres du module lui-même. Pour la taille : `t.numel() * t.element_size()`.
3. Pour `model_size_bytes` sans double compte : un dictionnaire `{id(t): t for t in ...}` qui réunit paramètres et (si demandé) buffers, puis la somme sur ses valeurs.

### P07.12 — L'estimateur *straight-through*
1. P07 §4 (« L'estimateur straight-through ») et la docstring.
2. `RoundSTE.backward` rend `grad_output` tel quel. `round_ste_detach` : la valeur doit être `round(x)`, et seul `x` doit être vu par l'autograd. `fake_quantize` : divise par l'échelle, arrondis avec le STE, ajoute le point zéro, borne, puis reviens en réels.
3. La version détachée est l'astuce `x + (f(x) - x).detach()` de la fiche, avec $f$ = l'arrondi. Pour `fake_quantize` : l'ordre compte (arrondir **avant** de borner) ; `torch.clamp` met lui-même le gradient à 0 hors de la plage, tu n'as rien à faire pour cela.

### P07.13 — L'opération en place qui casse l'autograd
1. P07 §3 (« Les opérations en place et le compteur de versions ») : lis le message d'erreur mot à mot, il nomme le nœud et dit si le tenseur gardé était une entrée ou une sortie (`output 0 of …`).
2. `exp` et `sigmoid` gardent leur **résultat** pour la passe arrière. Cherche, dans chaque fonction, la ligne qui modifie ce résultat sans créer de nouveau tenseur : `/=` et une affectation indexée en sont.
3. La correction consiste à créer un **nouveau** tenseur au lieu de modifier celui que l'autograd a gardé : une division ordinaire `/` à la place de `/=` ; pour la porte, une multiplication par un masque booléen (converti en 0 et 1), ou `torch.where(condition, a, b)`.

### P07.14 — Le `zero_grad` oublié
1. P07 §3 (« Les gradients s'accumulent ») ; workbookIA ch. 20, §20.9 (les cinq gestes d'un pas d'entraînement).
2. Compte les cinq gestes d'un pas dans la boucle : il en manque un. Que contient `.grad` au deuxième pas, si personne ne l'a remis à zéro ?
3. Ajoute `optimizer.zero_grad()` au début de chaque tour de boucle (avant `backward()`). Au pas $k$, sans lui, la mise à jour utilise $g_1 + g_2 + \dots + g_k$ : une descente qui ne freine jamais.

### P07.15 — La page « Tensor Views »
1. La liste « full list of view ops » et les notes qui la suivent, sur la page indiquée.
2. Cherche dans la page (Ctrl+F) : `split`, `reshape`, `contiguous`, `advanced indexing`.
3. Pour d) : la page renvoie au comportement de NumPy et précise ce qu'il en est de l'**affectation**, qu'elle soit par indexation de base ou avancée.

### P07.16 — Sous le capot des tenseurs
1. `03_lab.md`, étape par étape ; chaque étape cite la section de la fiche qu'elle utilise.
2. Écris tes prédictions **avant** de lancer chaque commande : c'est ce qui rend le lab utile. Pour les explications, relis les sections citées et sers-toi de tes chiffres.
3. Étape B : position = décalage + Σ indice × pas. Étape C : pense aux lignes de cache (§1), et compare `x + x` à sa version `out=` pour (d). Étape E : additionne les tailles des entrées des `Linear` et des `GELU`, en float32 (4 octets) ; demande-toi de quoi a besoin le gradient des **poids** d'une `Linear`. Étape F : pour (a), le nombre de paramètres et la taille d'un float32 ; pour (c), quelle est la dérivée d'une ReLU là où son entrée est négative ?
