# P15 · Exercices

> Règle d'étude : **bloqué 15 minutes → indice 1 (`04_indices.md`) ; encore 5 minutes → indice 2, puis indice 3.** Les corrigés sont dans `05_solutions.md` : ouvre-les après avoir écrit ta réponse dans ta feuille (`mon_travail/P15_papier_code/06_mes_reponses.md`).
>
> **À partir de ce module, un énoncé donne l'objectif et les critères de réussite, pas la méthode** (BIBLE §8) : c'est à toi de chercher dans la fiche, la documentation et les papiers ; les indices sont là si tu bloques.
>
> Les katas (🔨) se font dans `mon_travail/P15_papier_code/katas/` (copiés par `python tools/start_module.py P15`). Les tests les comparent à torchvision et à PyTorch :
>
> ```bash
> python -m pytest modules/P15_papier_code/tests/test_resnet.py -q      # P15.4, P15.5
> python -m pytest modules/P15_papier_code/tests/test_tricks.py -q      # P15.7, P15.8
> python -m pytest modules/P15_papier_code/tests/test_schedule.py -q    # P15.9
> ```
>
> Tant qu'une fonction lève `NotImplementedError`, ses tests s'affichent ⏳. Les papiers se lisent sur arXiv (la page `abs` donne le PDF) : ResNet `1512.03385`, *Bag of Tricks* `1812.01187`, mixup `1710.09412`, Inception v3 (label smoothing) `1512.00567`, ConvNeXt `2201.03545`.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P15.1 | Trois passes, cinq C, et les bons sites | 🧠 | ★ | 20 min |
| P15.2 | Lecture guidée du papier ResNet | 📄 | ★★ | 50 min |
| P15.3 | Des équations aux formes | 🧠 | ★★ | 25 min |
| P15.4 | Le bloc résiduel | 🔨 | ★★ | 45 min |
| P15.5 | ResNet-18 et ResNet-34, interchangeables avec torchvision | 🔨 | ★★★ | 1 h |
| P15.6 | Compter les paramètres et les FLOPs à la main | 🧠 | ★★ | 25 min |
| P15.7 | Le label smoothing, comparé à PyTorch | 🔨 | ★★ | 35 min |
| P15.8 | Mixup, comparé à torchvision | 🔨 | ★★ | 40 min |
| P15.9 | Un planning warmup + cosinus pour PyTorch | 🔨 | ★★ | 40 min |
| P15.10 | L'hyperparamètre caché dans l'annexe | 📄 | ★★ | 30 min |
| P15.11 | Diagnostiquer une reproduction | 🧠 | ★★ | 25 min |
| P15.12 | Vrai ou faux : les astuces | 🧠 | ★ | 15 min |
| P15.13 | Reproduire un tableau d'ablation sur CIFAR-10 | 🧪 🔮 📏 | ★★★ | 2 h |
| P15.14 | « Ta réimplémentation fait 2 points de moins que le papier : que fais-tu ? » | 💼 | ★★ | 5 min |
| P15.15 | « Label smoothing et mixup : à quoi ça sert, et quand t'en passerais-tu ? » | 💼 | ★★ | 5 min |
| P15.16 | « Parle-moi d'un papier que tu as lu récemment » | 💼 | ★★ | 5 min |

---

### P15.1 — Trois passes, cinq C, et les bons sites 🧠 ★ ⏱️ 20 min
*P15 §1*

**Objectif** : savoir où trouver un papier et ce qu'on en tire à chaque passe.

a) Range chaque action dans la passe 1, 2 ou 3 de Keshav : (1) lire le résumé ; (2) vérifier ce que montrent les axes d'une figure ; (3) recoder l'équation 1 et la tester ; (4) lire les titres des sections ; (5) noter les références à lire plus tard ; (6) refaire le décompte des paramètres du tableau 1 ; (7) lire la conclusion.

b) Fais la première passe du papier de mixup (`arXiv:1710.09412v2`) en 10 minutes chrono, et écris les cinq C, une phrase chacun.

c) Vrai ou faux, avec une phrase de justification : (1) un papier sur arXiv a été relu par des pairs ; (2) quand un auteur dépose une `v2`, la `v1` disparaît ; (3) les relectures d'un papier **refusé** à ICLR sont publiques sur OpenReview ; (4) le résumé automatique de Hugging Face Papers peut être cité comme un résumé du papier ; (5) l'adresse `paperswithcode.com` mène aujourd'hui aux *Trending Papers* de Hugging Face.

d) Un collègue t'envoie un papier qui annonce « +3 points sur ImageNet ». Écris trois questions à te poser avant d'y croire.

**Critères de réussite** : en b), chacun des cinq C a sa phrase, tirée du résumé, de l'introduction ou de la conclusion ; en d), chaque question porte sur une condition différente (données, protocole, recette, hasard…).

### P15.2 — Lecture guidée du papier ResNet 📄 ★★ ⏱️ 50 min
*P15 §1, §2 et §3 · `arXiv:1512.03385v1`*

**Objectif** : trouver dans le papier tout ce qu'il faut pour coder la ResNet-18 (ImageNet) et la ResNet-20 (CIFAR-10), et repérer ce qui manque.

a) Tableau 1 : la composition et la taille de sortie de l'étage `conv3_x` de la ResNet-18 ; les FLOPs annoncés pour 18 et 34 couches ; la phrase du texte qui dit ce que ces « FLOPs » comptent.

b) §3.3 et §4.1 : les options de raccourci quand les dimensions augmentent ; celle des comparaisons du tableau 2 ; celle de torchvision (regarde son code, `torchvision/models/resnet.py`, ou la docstring de ton kata `BasicBlock`).

c) §3.4 : où est la batchnorm ; y a-t-il du dropout ; comment sont initialisés les poids ; la taille de batch, le learning rate et son planning, le nombre d'itérations, le weight decay, le momentum pour ImageNet ; le protocole de test des comparaisons.

d) §4.2 : l'architecture CIFAR-10 (première couche, nombre de couches, filtres, raccourcis) ; l'entraînement (batch, learning rate, paliers, fin, séparation entraînement/validation) ; l'augmentation ; le protocole de test ; ce qui est fait pour la ResNet-110, et la note de bas de page qui l'explique.

e) Tableau 6 : l'erreur et le nombre de paramètres de la ResNet-20 ; le sens exact de « 6.43 (6.61±0.16) ».

f) Trois choses dont tu as besoin pour coder la ResNet-20 et l'entraîner, que le papier ne dit pas (ou ne dit qu'à moitié).

**Critères de réussite** : chaque réponse cite sa source (section, tableau, figure ou note) ; en f), trois manques réels, chacun avec le choix que tu ferais et pourquoi.

### P15.3 — Des équations aux formes 🧠 ★★ ⏱️ 25 min
*P15 §2 et §4*

**Objectif** : traduire une équation sans ambiguïté : formes, axes, conventions.

a) Label smoothing, K = 4 classes, ε = 0,2, bonne classe y = 1 (on compte à partir de 0). Écris la cible selon PyTorch (Szegedy) et selon l'équation 4 de *Bag of Tricks*. Pour des logits $z = (2, 1, 0, -1)$, dont le log-softmax vaut $(-0{,}4402 ; -1{,}4402 ; -2{,}4402 ; -3{,}4402)$, calcule les deux losses.

b) Mixup (équations 7 et 8 de *Bag of Tricks*) sur un batch `x` de forme `(128, 3, 32, 32)` et des classes `y` de forme `(128,)`, K = 10 : la forme de λ, de $\hat{x}$, de $\hat{y}$. Dans le code officiel, λ est-il tiré une fois par exemple ou une fois par batch ?

c) Équation 2 de ResNet, $\mathbf{y} = F(\mathbf{x}) + W_s\mathbf{x}$, avec $\mathbf{x}$ de forme `(N, 64, 56, 56)` et $F(\mathbf{x})$ de forme `(N, 128, 28, 28)` : quelle forme doit avoir $W_s\mathbf{x}$ ? Quelle couche PyTorch réalise $W_s$ avec l'option B, et combien a-t-elle de paramètres (avec sa batchnorm) ?

d) Un papier écrit la loss **d'un exemple**, $\ell = -\sum_k q_k \log p_k$. Que rend `F.cross_entropy` sur un batch de 128, par défaut ? Si tu écris une somme au lieu d'une moyenne, que deviennent les gradients, et que faut-il changer pour retrouver le même entraînement avec SGD ?

e) Équation 1 de *Bag of Tricks* : que vaut $\eta_t$ pour $t = T/2$ ? pour $t = T$ ?

**Critères de réussite** : en a), les deux losses à 10⁻³ près (vérifie-les avec `F.cross_entropy`) ; en c), un nombre exact de paramètres.

### P15.4 — Le bloc résiduel 🔨 ★★ ⏱️ 45 min
*P15 §3 · kata `katas/resnet.py` (`BasicBlock`) · tests `tests/test_resnet.py`*

**Objectif** : écrire le bloc de base de ResNet d'après le papier (figure 2, §3.3 option B, §3.4), interchangeable avec celui de torchvision.

**Critères de réussite** : les tests `test_block_*` passent (`python -m pytest modules/P15_papier_code/tests/test_resnet.py -q -k block`) : mêmes clés de `state_dict` et même nombre de paramètres que `torchvision.models.resnet.BasicBlock` pour quatre configurations, mêmes sorties avec les mêmes poids en mode `train` et `eval`, pas de projection quand elle est inutile, une `ValueError` pour un stride invalide. Tu n'as pas le droit d'importer `torchvision` dans ton kata.

### P15.5 — ResNet-18 et ResNet-34, interchangeables avec torchvision 🔨 ★★★ ⏱️ 1 h
*P15 §3 · kata `katas/resnet.py` (`ResNet`, `resnet18`, `resnet34`) · tests `tests/test_resnet.py` · lab, étape B*

**Objectif** : assembler le réseau du tableau 1 avec ton `BasicBlock`, de sorte que `model.load_state_dict(torchvision_model.state_dict(), strict=True)` fonctionne et que les sorties soient les mêmes.

**Critères de réussite** : tous les tests de `test_resnet.py` passent (clés, 11 689 512 paramètres pour ResNet-18, mêmes logits que torchvision à 10⁻⁴ près pour trois tailles d'image, l'initialisation de torchvision, `zero_init_residual`) ; au lab, étape B, `check_resnet18.py` affiche le même nombre de paramètres que torchvision et un écart maximal des logits inférieur à 10⁻⁴ avec les poids ImageNet.

### P15.6 — Compter les paramètres et les FLOPs à la main 🧠 ★★ ⏱️ 25 min
*P15 §3 · lab, étapes B et D*

**Objectif** : savoir recalculer les chiffres d'un tableau d'architecture, pour les vérifier.

a) Le nombre de paramètres de `layer2` de la ResNet-18, détaillé (deux blocs et la projection).

b) Le nombre de paramètres de la ResNet-20 pour CIFAR-10 du papier (option A, sans biais dans les convolutions), détaillé par étage. Compare au « 0.27M » du tableau 6.

c) Combien de paramètres de plus avec l'option B ? Tu trouveras souvent « 272 474 paramètres » pour la ResNet-20 sur Internet : d'où vient ce chiffre ?

d) Le nombre de multiplications-additions de la première convolution (7×7, 3 → 64, stride 2) de la ResNet-18 pour une image 224×224. Combien de FLOPs `FlopCounterMode` en compterait-il ?

e) `layer4` porte les trois quarts des paramètres de la ResNet-18 : porte-t-il aussi les trois quarts des calculs ? Compare les multiplications-additions d'une convolution 3×3 de `layer1` (64 → 64, 56×56) et d'une de `layer4` (512 → 512, 7×7).

**Critères de réussite** : a) et b) au paramètre près (vérifie avec `count_parameters` et `python cifar_resnet.py` au lab) ; e) une conclusion en une phrase, chiffrée.

### P15.7 — Le label smoothing, comparé à PyTorch 🔨 ★★ ⏱️ 35 min
*P15 §2 et §4 · kata `katas/tricks.py` (`smooth_targets`, `label_smoothing_cross_entropy`) · tests `tests/test_tricks.py`*

**Objectif** : implémenter le label smoothing de Szegedy et coll. (Inception v3, §7) sans appeler l'option `label_smoothing` de PyTorch, et prouver qu'il lui est égal.

**Critères de réussite** : les tests du label smoothing passent (`-k smooth`) : valeurs exactes des cibles, égalité avec `F.cross_entropy(…, label_smoothing=ε)` pour quatre ε et trois réductions, mêmes gradients, `ignore_index`, logits de ±1000 sans `nan`, et les erreurs.

### P15.8 — Mixup, comparé à torchvision 🔨 ★★ ⏱️ 40 min
*P15 §2 et §4 · kata `katas/tricks.py` (`sample_mixup`, `mix`, `mixup_loss`) · tests `tests/test_tricks.py`*

**Objectif** : implémenter mixup comme son code officiel (un λ par batch, une permutation du batch, la loss mélangée), de façon reproductible.

**Critères de réussite** : les tests de mixup passent (`-k mix`) : tirage dans l'ordre du contrat, loi de λ (moyenne et variance d'une Beta(0,2 ; 0,2) sur 4 000 tirages), α = 0 sans mélange, images et étiquettes identiques à `torchvision.transforms.v2.MixUp` à λ et appariement égaux, loss égale à la cross-entropy contre la cible mélangée, et les erreurs.

### P15.9 — Un planning warmup + cosinus pour PyTorch 🔨 ★★ ⏱️ 40 min
*P15 §4 · kata `katas/schedule.py` (`warmup_cosine_lr`, `WarmupCosineLR`) · tests `tests/test_schedule.py`*

**Objectif** : traduire le §3.1 et l'équation 1 de *Bag of Tricks* en une fonction, puis en un planning PyTorch qui se reprend depuis un checkpoint.

**Critères de réussite** : tous les tests de `test_schedule.py` passent : égalité avec `SequentialLR(LinearLR, CosineAnnealingLR)` de PyTorch, cosinus seul sans warmup, plancher après la fin, plusieurs groupes de paramètres, reprise par `state_dict()`, **aucun avertissement** de PyTorch, et les erreurs.

### P15.10 — L'hyperparamètre caché dans l'annexe 📄 ★★ ⏱️ 30 min
*P15 §2 et §5 · ConvNeXt, `arXiv:2201.03545v2`*

**Objectif** : reconstituer la recette complète d'entraînement de ConvNeXt-T sur ImageNet-1K, et savoir où chaque valeur se trouve.

a) Le §2.1 (*Training Techniques*) et le §3 : quelles techniques sont **nommées**, quelles valeurs sont **données** (epochs, optimiseur, learning rate, warmup, batch, weight decay), et lesquelles manquent ?

b) L'annexe A.1, tableau 5 : pour ConvNeXt-T, les valeurs de mixup, cutmix, label smoothing, random erasing, stochastic depth, layer scale, et la décroissance de l'EMA (une moyenne mobile des poids). Le stochastic depth est-il le même pour ConvNeXt-B ?

c) Une condition cachée : quel réglage du tableau 5 est **désactivé** pour les expériences du §2 (« modernizing a ConvNet »), et pourquoi ?

d) Combien de graines pour les expériences « ResNet-50 regime » de l'annexe C ? Qu'en conclus-tu sur un écart de 0,1 point dans leurs tableaux ?

e) Le papier dit « Mixup » et « Cutmix » : sont-ils appliqués ensemble, l'un ou l'autre, à quelle fréquence ? Le texte et l'annexe suffisent-ils ? Où chercherais-tu ?

**Critères de réussite** : chaque valeur avec sa source exacte (section, tableau, ligne) ; en e), une réponse argumentée sur ce que le papier ne permet pas de savoir.

### P15.11 — Diagnostiquer une reproduction 🧠 ★★ ⏱️ 25 min
*P15 §4 et §5*

**Objectif** : associer un symptôme à sa cause la plus probable, et à la première vérification à faire.

Pour chaque situation, donne la cause la plus probable et la première chose à vérifier :

1. Ta ResNet-18 atteint 69,8 % de précision top-1 sur la validation d'ImageNet ; le tableau 2 du papier annonce 27,88 % d'erreur.
2. Ta ResNet-20 sur CIFAR-10 plafonne à 85 % ; la courbe montre un learning rate resté à 0,1 tout du long. Tu as écrit `MultiStepLR(opt, milestones=[32000, 48000])` et appelé `scheduler.step()` à la fin de chaque epoch.
3. Tu as chargé des poids pré-entraînés avec `strict=False` « parce que ça plantait » ; la précision est de 0,1 % sur 1 000 classes.
4. Avec mixup, après 15 epochs, ta précision de test baisse d'un point par rapport au même entraînement sans mixup.
5. Deux entraînements avec le même code et la même graine, sur GPU, diffèrent à la troisième décimale de la loss.
6. Ton astuce donne +0,3 point, mesuré sur une seule graine ; d'une graine à l'autre, la précision varie de 0,4 point.
7. Tu passes de 1 GPU (batch 256) à 4 GPU (batch 1 024) en gardant le learning rate de 0,1 du papier ; la précision baisse.
8. Tu as porté une ResNet de PyTorch vers Keras en recopiant `momentum=0.1` dans les `BatchNormalization` ; le modèle Keras est bon à l'entraînement, mauvais en évaluation.

**Critères de réussite** : pour chaque cas, une cause et une vérification concrète (une commande, une valeur à afficher, une courbe à tracer).

### P15.12 — Vrai ou faux : les astuces 🧠 ★ ⏱️ 15 min
*P15 §4*

Vrai ou faux, avec une phrase de justification (un chiffre ou une référence quand c'est possible) :

1. Avec `label_smoothing=0.1` et K = 10, PyTorch donne une cible de 0,9 à la bonne classe.
2. Mixup avec α = 0,2 produit surtout des images mélangées à peu près à moitié.
3. Avec m batchs de warmup et T batchs de cosinus (hors warmup), `SequentialLR(LinearLR(start_factor=1/m, end_factor=1, total_iters=m-1), CosineAnnealingLR(T_max=T))`, avec `milestones=[m]`, donne la courbe de *Bag of Tricks*.
4. Après `T_max` pas, `CosineAnnealingLR` reste à `eta_min`.
5. La loss de mixup peut se calculer sans jamais construire de cibles one-hot.
6. Le warmup ne sert qu'avec de très grands batchs.
7. Un professeur entraîné avec label smoothing est un meilleur professeur pour la distillation.

### P15.13 — Reproduire un tableau d'ablation sur CIFAR-10 🧪 🔮 📏 ★★★ ⏱️ 2 h
*P15 §3, §4 et §6 · `03_lab.md`, étapes A à G*

**Objectif** : reproduire, à petite échelle, le **sens** du tableau 6 de *Bag of Tricks* (des astuces empilées une à une) avec la ResNet-20 du papier ResNet sur un sous-ensemble de CIFAR-10, et conclure honnêtement.

**Critères de réussite** :
- tes katas P15.5, P15.7, P15.8 et P15.9 passent leurs tests (le lab les utilise) ;
- l'étape B montre ta ResNet-18 identique à celle de torchvision avec les poids ImageNet ;
- chaque 🔮 est écrite dans ta feuille **avant** l'exécution correspondante ;
- le tableau 📏 de l'étape F est rempli (4 lignes × 3 graines, moyenne, écart-type, gain), avec la machine et la durée ;
- ta conclusion (étape G), en cinq phrases au plus, dit pour chaque astuce si son effet dépasse la variation entre graines, compare au sens du tableau du papier, et nomme au moins deux écarts entre ton expérience et celle du papier.

### P15.14 — « Ta réimplémentation fait 2 points de moins que le papier : que fais-tu ? » 💼 ★★ ⏱️ 5 min
*P15 §5*

Réponds en 60 secondes, à voix haute : la méthode, dans l'ordre, avec un exemple réel d'écart. Puis réponds aux relances du corrigé.

### P15.15 — « Label smoothing et mixup : à quoi ça sert, et quand t'en passerais-tu ? » 💼 ★★ ⏱️ 5 min
*P15 §4 et §6*

Réponds en 60 secondes, à voix haute, avec un chiffre tiré de ton lab ou des papiers. Puis réponds aux relances du corrigé.

### P15.16 — « Parle-moi d'un papier que tu as lu récemment » 💼 ★★ ⏱️ 5 min
*P15 §1*

Choisis un papier de ce module (ou un autre que tu as lu en trois passes), et présente-le en 60 secondes : le problème, l'idée, le résultat et ses conditions, une limite, ce que tu en as fait. Puis réponds aux relances du corrigé.
