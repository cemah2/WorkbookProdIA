# P15 · Solutions

> À ouvrir **après** avoir écrit ta réponse. Les sorties citées sont réelles (machine de génération : 2 vCPU, Xeon à 2,8 GHz, Python 3.13, torch 2.11.0+cpu, torchvision 0.26.0+cpu ; `solutions/lab/references_generation.txt`). Les papiers sont cités dans leur version arXiv : ResNet `1512.03385v1`, *Bag of Tricks* `1812.01187v2`, mixup `1710.09412v2`, Inception v3 `1512.00567v3`, ConvNeXt `2201.03545v2`.

### P15.1 — Trois passes, cinq C, et les bons sites

**Démarche** : la fiche §1 ; pour b), le résumé, la fin de l'introduction (les contributions) et la conclusion du papier de mixup.

a) Passe 1 : (1) le résumé, (4) les titres, (7) la conclusion. Passe 2 : (2) les axes d'une figure, (5) les références à lire. Passe 3 : (3) recoder l'équation, (6) refaire le décompte des paramètres.

b) Une réponse possible :
- *Category* : une méthode (une règle d'augmentation de données), avec une justification théorique (la minimisation du risque vicinal) et beaucoup d'expériences.
- *Context* : la minimisation du risque empirique (ERM) et ses défauts (mémorisation, sensibilité aux exemples adverses) ; l'augmentation de données classique, qui demande de connaître le domaine.
- *Correctness* : l'hypothèse « une interpolation linéaire des entrées doit donner une interpolation linéaire des sorties » est plausible pour des images, discutable ailleurs ; les expériences couvrent images, parole et données tabulaires.
- *Contributions* : mixup (quelques lignes de code), de meilleurs résultats sur ImageNet, CIFAR-10 et CIFAR-100, plus de robustesse aux étiquettes corrompues et aux exemples adverses, des GAN plus stables.
- *Clarity* : court, clair, le code tient dans la figure 1.

c) (1) Faux : arXiv publie sans relecture (mixup a ensuite été accepté à ICLR 2018). (2) Faux : toutes les versions restent accessibles (`…/abs/1710.09412v1`), la page `abs` liste l'historique. (3) Vrai : pour ICLR, OpenReview publie relectures, réponses et décision, même pour un refus (pas pour NeurIPS, qui ne publie que les papiers acceptés). (4) Faux : c'est un résumé produit par un modèle de langue (le champ `ai_summary_model` le nomme), utile pour trier, à vérifier avant toute citation. (5) Vrai depuis juillet 2025 (vérifié le 9 décembre 2026 : une redirection 302 vers `huggingface.co/papers/trending`).

d) Par exemple : (1) *quel protocole ?* une ou dix vues par image, quelle taille d'image, validation ou test ; (2) *quelle ligne de base ?* la même recette d'entraînement pour la méthode et pour la comparaison, ou une ligne de base ancienne et mal réglée ; (3) *combien de graines ?* un meilleur run ou une moyenne, avec quel écart-type ; (4) *le code et les poids sont-ils publiés ?*

**Erreurs fréquentes** : faire une « première passe » qui lit tout (elle doit rester sous 10 minutes) ; confondre *Contributions* (ce que le papier apporte) et *Context* (ce qui existait).

**Variante** : fais la première passe de trois papiers des *Daily Papers* de Hugging Face d'aujourd'hui, et décide lequel mérite une deuxième passe.

### P15.2 — Lecture guidée du papier ResNet

a) Tableau 1, colonne « 18-layer » : `conv3_x`, sortie **28×28**, deux blocs `[3×3, 128 ; 3×3, 128]`. FLOPs : **1,8 × 10⁹** (18 couches), **3,6 × 10⁹** (34 couches). §3.3 : « Our 34-layer baseline has 3.6 billion FLOPs (multiply-adds) » : ce sont des multiplications-additions.

b) §3.3 : **(A)** l'identité, complétée par des zéros pour les nouveaux canaux, sans paramètre ; **(B)** la projection de l'équation 2, par des convolutions 1×1 ; dans les deux cas, un stride de 2 quand on change de taille d'image. Le §4.1 ajoute **(C)**, des projections partout (tableau 3). Les comparaisons du tableau 2 et de la figure 4 utilisent l'option **A** (§4.1, *Residual Networks* : « zero-padding for increasing dimensions (option A) », d'où « no extra parameter compared to their plain counterparts »). torchvision utilise l'option **B** : `downsample = nn.Sequential(conv1x1(…, stride), norm_layer(…))` quand `stride != 1` ou que le nombre de canaux change. Conséquence : la ResNet-18 de torchvision n'est pas exactement celle du tableau 2.

c) §3.4 : batchnorm « right after each convolution and before activation » ; **pas de dropout** ; poids initialisés « as in [13] » (He et coll. 2015) ; SGD, batch de **256**, learning rate **0,1** divisé par 10 quand l'erreur stagne, jusqu'à **60 × 10⁴** itérations (environ 120 epochs : 600 000 × 256 / 1,28 million) ; weight decay **0,0001**, momentum **0,9**. Augmentation : côté court tiré dans [256, 480], recadrage 224×224, retournement, moyenne par pixel soustraite, augmentation de couleur de [21]. Test des comparaisons : **10-crop**.

d) §4.2 : entrées 32×32, moyenne par pixel soustraite ; une convolution 3×3 ; puis 6n couches 3×3 sur des cartes de 32, 16 et 8 pixels (2n couches par taille), avec 16, 32 et 64 filtres ; sous-échantillonnage par des convolutions de stride 2 ; average pooling global, couche dense à 10 sorties, softmax ; 6n + 2 couches ; raccourcis **identité partout (option A)**. Entraînement : weight decay 0,0001, momentum 0,9, initialisation [13], batchnorm, pas de dropout ; batch de **128** sur deux GPU ; learning rate **0,1**, divisé par 10 à **32 000** et **48 000** itérations, arrêt à **64 000**, ces valeurs étant « déterminées sur une séparation 45k/5k » ; augmentation : 4 pixels ajoutés de chaque côté, recadrage 32×32 aléatoire dans l'image agrandie ou son miroir ; test : la seule vue de l'image originale. ResNet-110 : learning rate de **0,01** jusqu'à ce que l'erreur d'entraînement passe sous **80 %** (environ **400 itérations**), puis retour à 0,1 ; note 5 : avec 0,1 d'emblée, elle ne commence à converger (erreur sous 90 %) qu'après plusieurs epochs, mais atteint une précision semblable.

e) Tableau 6 : ResNet-20, **0,27 M** paramètres, **8,75 %** d'erreur (91,25 % de précision). « 6.43 (6.61±0.16) » : la ResNet-110 a été entraînée **5 fois** ; 6,43 % est le **meilleur** des cinq, 6,61 % la moyenne, 0,16 l'écart-type (la légende : « best (mean±std) »).

f) Parmi les manques réels :
1. **Le jeu d'entraînement final** : 45 000 images (la séparation qui a fixé le planning) ou 50 000 ? Choix raisonnable : 50 000, en gardant le planning (c'est ce que font la plupart des réimplémentations), et l'écrire.
2. **La « moyenne par pixel »** : calculée sur quel jeu, et faut-il aussi diviser par un écart-type ? Choix : la moyenne sur l'entraînement, sans division, si l'on veut coller au papier ; beaucoup normalisent par canal (moyenne et écart-type), un écart à noter.
3. **Ce que touche le weight decay** : tous les paramètres, ou pas les batchnorms et les biais ? Le papier ne dit rien ; en 2015, l'usage était tous les paramètres.
4. **Les réglages de la batchnorm** (momentum, ε), ceux du framework des auteurs (Caffe), différents de ceux de PyTorch ; et « deux GPU » : la batchnorm voit-elle 64 ou 128 images ?
5. **La valeur des pixels ajoutés** (des zéros, avant ou après la soustraction de la moyenne ?) et l'ordre des exemples (mélange à chaque epoch ?).
6. **Le nombre d'epochs** : 64 000 × 128 / 45 000 ≈ 182 (ou 164 avec 50 000 images) : le papier compte en itérations, ta boucle probablement en epochs.

**Erreurs fréquentes** : répondre « option B » pour le tableau 2 (c'est torchvision qui a choisi B) ; lire 6,43 comme une moyenne ; oublier que les FLOPs du papier sont des multiplications-additions.

**Variante** : fais la même lecture pour le papier *Identity Mappings in Deep Residual Networks* (`1603.05027`, la « pre-activation » ResNet) : où passe la batchnorm, et pourquoi ?

### P15.3 — Des équations aux formes

a) PyTorch (Szegedy) : $q = (0{,}05 ; 0{,}85 ; 0{,}05 ; 0{,}05)$ (ε/K = 0,05 partout, plus 0,8 sur la classe 1). *Bag of Tricks* (4) : $q = (0{,}0667 ; 0{,}8 ; 0{,}0667 ; 0{,}0667)$ (ε/(K − 1) = 0,2/3). Losses, $-\sum_k q_k \log p_k$ :
- PyTorch : 0,05 × (0,4402 + 2,4402 + 3,4402) + 0,85 × 1,4402 = 0,3160 + 1,2242 = **1,5402** ; vérifié : `F.cross_entropy(z, y, label_smoothing=0.2)` rend 1,54019 ;
- *Bag of Tricks* : 0,0667 × 6,3206 + 0,8 × 1,4402 = 0,4214 + 1,1522 = **1,5735**, égale (à 10⁻⁶ près) à `F.cross_entropy(…, label_smoothing=0.2 × 4/3)` = 1,57352 : la même chose avec ε × K/(K − 1).
Sans lissage, la loss vaudrait 1,4402.

b) λ : **un nombre** (forme `()`), tiré **une fois par batch** dans le code officiel (`lam = np.random.beta(alpha, alpha)` dans `mixup_data`, avant la permutation) ; $\hat{x}$ : `(128, 3, 32, 32)` ; $\hat{y}$ : `(128, 10)` si on construit les cibles mélangées ; le code officiel ne les construit pas, il garde `y_a` et `y_b`, de forme `(128,)`, et mélange les losses.

c) $W_s\mathbf{x}$ doit avoir la forme de $F(\mathbf{x})$ : `(N, 128, 28, 28)`. Option B : `nn.Conv2d(64, 128, kernel_size=1, stride=2, bias=False)` suivie de `nn.BatchNorm2d(128)` (c'est `downsample` dans torchvision) : 64 × 128 = 8 192 poids + 2 × 128 = 256, soit **8 448** paramètres.

d) `F.cross_entropy` rend la **moyenne** sur le batch (`reduction="mean"`). Avec une somme, la loss et ses gradients sont **128 fois plus grands** ; avec SGD, pour retrouver le même entraînement, il faut diviser le learning rate par 128. Piège de plus : le weight decay de `SGD(weight_decay=wd)` est multiplié par le learning rate à chaque pas ; divisé par 128 lui aussi, il faut donc multiplier `wd` par 128 pour garder la même régularisation.

e) $t = T/2$ : $\cos(\pi/2) = 0$, donc $\eta_t = \eta/2$. $t = T$ : $\cos\pi = -1$, donc $\eta_t = 0$ (ou $\eta_{\min}$ avec un plancher) : dans la convention du papier et de PyTorch, ce learning rate nul arrive **après** le dernier batch (le dernier batch utilise $t = T - 1$).

**Erreurs fréquentes** : en a), oublier que ε/K s'ajoute aussi à la bonne classe ; en b), croire que λ est tiré par exemple (c'est une variante, le mode `elem` de timm) ; en c), compter un biais à la convolution 1×1.

### P15.4 — Le bloc résiduel

**Démarche** : la figure 2 et le §3.4 donnent l'ordre des opérations ; la docstring donne les noms ; les tests comparent à `torchvision.models.resnet.BasicBlock`.

```python
class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        if in_channels < 1 or out_channels < 1:
            raise ValueError(f"channels must be >= 1, got {in_channels} and {out_channels}")
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != out_channels:
            # Option B: a 1×1 convolution (with the same stride) projects x to the new shape.
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)  # the addition comes BEFORE the last ReLU
```

`nn.ReLU(inplace=True)` écrit le résultat dans le tenseur d'entrée (moins de mémoire) ; c'est sans danger ici, car les tenseurs modifiés ne servent plus. Le raccourci est calculé **avant** la branche par goût, pas par nécessité. **Erreurs fréquentes** : la ReLU avant l'addition (seul le test de sortie le voit) ; une projection seulement quand le stride vaut 2 (le cas `BasicBlock(64, 128, stride=1)` des tests échoue) ; un attribut `shortcut` (les clés ne correspondent plus) ; `bias=True` par défaut. **Variante** : écris le bloc *Bottleneck* (1×1, 3×3, 1×1, quatre fois plus de canaux en sortie) et compare-le à celui de torchvision : attention à la position du stride (fiche §3, « ResNet V1.5 »).

### P15.5 — ResNet-18 et ResNet-34, interchangeables avec torchvision

```python
class ResNet(nn.Module):
    def __init__(self, layers, num_classes=1000, zero_init_residual=False):
        super().__init__()
        if len(layers) != 4 or any(n < 1 for n in layers):
            raise ValueError(f"layers must be 4 numbers >= 1, got {list(layers)}")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        channels = 64
        for i, (width, blocks) in enumerate(zip((64, 128, 256, 512), layers, strict=True)):
            stride = 1 if i == 0 else 2
            stage = [BasicBlock(channels, width, stride)]
            stage += [BasicBlock(width, width) for _ in range(blocks - 1)]
            setattr(self, f"layer{i + 1}", nn.Sequential(*stage))
            channels = width
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.zeros_(m.bn2.weight)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))


def resnet18(num_classes=1000):
    return ResNet([2, 2, 2, 2], num_classes)


def resnet34(num_classes=1000):
    return ResNet([3, 4, 6, 3], num_classes)
```

`setattr(self, "layer1", module)` revient à écrire `self.layer1 = module` : `nn.Module` enregistre le sous-module sous ce nom, et ses clés deviennent `layer1.0.conv1.weight`… `nn.AdaptiveAvgPool2d((1, 1))` moyenne chaque carte, quelle que soit sa taille : le réseau accepte donc des images de 96×96 comme de 224×224 (les tests le vérifient). Au lab (étape B), avec les poids ImageNet : 11 689 512 paramètres des deux côtés, écart maximal **0**, 16 classes sur 16 identiques.

**Erreurs fréquentes** : la max pooling sans `padding=1` (la sortie de `layer1` passe de 56×56 à 55×55, puis les sorties diffèrent) ; un stride de 2 dans `layer1` ; l'initialisation en *fan_in* (le test d'initialisation le voit : 0,0589 au lieu de 0,0417) ; mettre à zéro `bn1` au lieu de `bn2` avec `zero_init_residual`. **Variante** : ajoute la ResNet-50 avec un *Bottleneck* et vérifie ses 25 557 032 paramètres contre torchvision.

### P15.6 — Compter les paramètres et les FLOPs à la main

a) `layer2` = premier bloc (64 → 128, stride 2) + second bloc (128 → 128) :
- premier bloc : conv1 64 × 128 × 9 = 73 728, bn1 256, conv2 128 × 128 × 9 = 147 456, bn2 256, projection 64 × 128 = 8 192 + 256 = 8 448 → **230 144** ;
- second bloc : 2 × 147 456 + 2 × 256 = **295 424** ;
- total : **525 568** (le décompte de la fiche §3).

b) ResNet-20, option A :
- tige : 3 × 16 × 9 = 432, batchnorm 32 → 464 ;
- étage 1 (3 blocs 16 → 16) : 3 × (2 × 16 × 16 × 9 + 2 × 32) = 3 × 4 672 = 14 016 ;
- étage 2 : premier bloc 16 × 32 × 9 + 32 × 32 × 9 + 2 × 64 = 4 608 + 9 216 + 128 = 13 952, puis 2 × (2 × 9 216 + 128) = 37 120 → 51 072 ;
- étage 3 : premier bloc 32 × 64 × 9 + 64 × 64 × 9 + 2 × 128 = 18 432 + 36 864 + 256 = 55 552, puis 2 × (2 × 36 864 + 256) = 147 968 → 203 520 ;
- couche dense : 64 × 10 + 10 = 650.
Total : **269 722**, soit les « 0.27M » du tableau 6 (`python cifar_resnet.py` le confirme).

c) Option B : deux projections, 16 × 32 + 64 = 576 et 32 × 64 + 128 = 2 176, soit **2 752** paramètres de plus : 269 722 + 2 752 = **272 474**. Les nombreuses réimplémentations qui annoncent 272 474 paramètres utilisent donc l'option B, pas celle du papier : un écart silencieux, sans effet sur le « 0.27M » arrondi.

d) Sortie 112 × 112 × 64 valeurs, chacune coûtant 7 × 7 × 3 = 147 multiplications-additions : 112 × 112 × 64 × 147 = **118 013 952**, soit 0,118 G. `FlopCounterMode` compte le double : **236 027 904** FLOPs (mesuré).

e) Une convolution 3×3 de `layer1` : 56 × 56 × 64 × 64 × 9 = **115 605 504** multiplications-additions ; une de `layer4` : 7 × 7 × 512 × 512 × 9 = **115 605 504**, exactement autant. D'un étage au suivant, les canaux doublent (× 4 pour le nombre de poids d'une convolution) et la surface de l'image est divisée par 4 : les **calculs** par convolution restent constants, les **paramètres** sont multipliés par 4. Mesuré avec `FlopCounterMode` : `layer1` 0,92 GFLOP, `layer2`, `layer3` et `layer4` 0,82 GFLOP chacun. `layer4` porte 72 % des paramètres et 23 % des calculs.

**Erreurs fréquentes** : compter un biais par convolution ; oublier les batchnorms ; comparer des FLOPs de deux sources qui ne comptent pas la même chose.

### P15.7 — Le label smoothing, comparé à PyTorch

```python
def smooth_targets(targets, num_classes, epsilon):
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if targets.ndim != 1:
        raise ValueError(f"targets must be 1-D (N,), got shape {tuple(targets.shape)}")
    _check_targets(targets, num_classes, None)  # every target in [0, K)
    one_hot = F.one_hot(targets.long(), num_classes).float()
    return (1.0 - epsilon) * one_hot + epsilon / num_classes


def label_smoothing_cross_entropy(
    logits, targets, epsilon=0.1, reduction="mean", ignore_index=-100
):
    ...  # the checks of the docstring (shapes, epsilon, reduction, targets)
    keep = targets != ignore_index
    safe = torch.where(keep, targets, torch.zeros_like(targets)).long()  # valid index everywhere
    log_p = F.log_softmax(logits, dim=1)  # log p = z - logsumexp(z): no overflow
    nll = -log_p.gather(1, safe[:, None]).squeeze(1)  # -log p[true class], (N,)
    uniform = -log_p.mean(dim=1)  # -(1/K) Σ_k log p[k], (N,)
    loss = torch.where(keep, (1.0 - epsilon) * nll + epsilon * uniform, 0.0)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.sum() / keep.sum()  # 0/0 = NaN when every row is ignored, as in PyTorch
```

`gather(1, index)` prend, dans chaque ligne, la colonne indiquée par `index` (de forme `(N, 1)`) ; `squeeze(1)` enlève la dimension de taille 1. Le code complet, avec les vérifications, est dans `solutions/katas/tricks.py`. **Erreurs fréquentes** : `torch.log(torch.softmax(…))` (le test des logits de ±1000 donne `nan`) ; ε/(K − 1) au lieu de ε/K ; diviser par N au lieu du nombre de lignes gardées ; indexer avec une cible égale à `-100` (`IndexError` ou valeur fausse). **Variante** : écris la version « Bag of Tricks » et vérifie qu'elle égale la tienne avec ε × K/(K − 1).

### P15.8 — Mixup, comparé à torchvision

```python
def sample_mixup(batch_size, alpha, rng):
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if alpha == 0:
        return 1.0, torch.arange(batch_size)
    lam = float(rng.beta(alpha, alpha))
    index = torch.from_numpy(rng.permutation(batch_size)).long()
    return lam, index


def mix(x, y, lam, index):
    ...  # checks: lam in [0, 1], x floating point, same lengths
    mixed = lam * x + (1.0 - lam) * x[index]
    return mixed, y, y[index]


def mixup_loss(logits, y_a, y_b, lam, epsilon=0.0):
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    loss_a = F.cross_entropy(logits, y_a, label_smoothing=epsilon)
    loss_b = F.cross_entropy(logits, y_b, label_smoothing=epsilon)
    return lam * loss_a + (1.0 - lam) * loss_b
```

Un **générateur** NumPy (`np.random.default_rng(seed)`) a son propre état : deux runs avec la même graine tirent les mêmes λ et les mêmes permutations, quoi que fasse le reste du programme (workbookIA §23.11). Le test de distribution vérifie la moyenne (0,5) et la variance d'une loi Beta(α, α), $1/(4(2\alpha + 1))$ = 0,179 pour α = 0,2 : la loi en U place l'essentiel de la masse près de 0 et de 1. **Erreurs fréquentes** : `torch.randperm` au lieu du générateur (le test d'ordre du contrat échoue, et le run n'est plus reproductible par `rng`) ; `x.mul_(lam)` qui modifie l'entrée ; mélanger `y` en flottant au lieu de rendre `y_a` et `y_b`. **Variante** : écris CutMix (un rectangle d'une image collé dans l'autre, λ = la part de surface gardée) et compare à `v2.CutMix`.

### P15.9 — Un planning warmup + cosinus pour PyTorch

```python
def warmup_cosine_lr(step, base_lr, warmup_steps, total_steps, eta_min=0.0):
    ...  # the checks of the docstring
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return eta_min
    t, T = step - warmup_steps, total_steps - warmup_steps
    return eta_min + (base_lr - eta_min) * (1.0 + math.cos(math.pi * t / T)) / 2.0


class WarmupCosineLR(LRScheduler):
    def __init__(self, optimizer, warmup_steps, total_steps, eta_min=0.0, last_epoch=-1):
        warmup_cosine_lr(0, 0.0, warmup_steps, total_steps, eta_min)  # validates the arguments
        # The attributes must exist BEFORE super().__init__, which calls step() → get_lr().
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [
            warmup_cosine_lr(
                self.last_epoch, base_lr, self.warmup_steps, self.total_steps, self.eta_min
            )
            for base_lr in self.base_lrs
        ]
```

`self.base_lrs` est rempli par `LRScheduler.__init__` à partir du learning rate de chaque groupe (`group["initial_lr"]`) ; `self.last_epoch` vaut 0 juste après la construction, puis augmente de 1 à chaque `step()`. Comme `get_lr` ne dépend que de ces deux valeurs (pas du learning rate actuel), `state_dict()` suffit à reprendre. **Erreurs fréquentes** : `(step / warmup_steps)` (la convention de Hugging Face : le test contre PyTorch échoue au premier batch) ; `T = total_steps` au lieu de `total_steps - warmup_steps` (« the warmup stage is ignored ») ; les attributs après `super().__init__` (`AttributeError`). **Variante** : ajoute un paramètre `final_lr_at_last_step` qui fait finir le cosinus **sur** le dernier batch (la convention de PJ2) et compare les deux courbes.

### P15.10 — L'hyperparamètre caché dans l'annexe

a) §2.1 (*Training Techniques*) : 300 epochs (au lieu de 90 pour les ResNet), AdamW ; techniques **nommées** : Mixup, Cutmix, RandAugment, Random Erasing, Stochastic Depth, Label Smoothing ; renvoi : « The complete set of hyper-parameters we use can be found in Appendix A.1 ». La recette seule fait passer une ResNet-50 de 76,1 % à 78,8 %. §3.1 (*Training on ImageNet-1K*) : valeurs **données** : learning rate 4e-3, warmup linéaire de 20 epochs puis cosinus, batch de 4 096, weight decay 0,05, Layer Scale à 1e-6, EMA. **Manquent** : α de mixup et de cutmix, réglages de RandAugment, probabilité de Random Erasing, taux de stochastic depth, valeur du label smoothing, décroissance de l'EMA.

b) Tableau 5, colonne ImageNet-1K : mixup **0,8**, cutmix **1,0**, label smoothing **0,1**, random erasing **0,25**, RandAugment (9, 0,5), stochastic depth **0,1** pour ConvNeXt-T (« 0.1/0.4/0.5/0.5 » pour T/S/B/L : **0,5** pour ConvNeXt-B), layer scale 1e-6, EMA **0,9999**, initialisation « trunc. normal (0.2) », AdamW β = (0,9 ; 0,999), pas de *gradient clipping*. Non, le stochastic depth n'est pas le même : il dépend de la taille du modèle.

c) Annexe A.1 : pour les expériences de « modernisation » du §2, l'**EMA est désactivée**, « as we find using EMA severely hurts models with BatchNorm layers » : les modèles intermédiaires de cette section ont encore des batchnorms (ConvNeXt les remplace par des layer norms plus tard).

d) Annexe C : **3 graines** pour le régime ResNet-50. Avec 3 runs, l'écart-type est mal estimé ; un écart de 0,1 point entre deux lignes de leur tableau est très probablement dans le bruit (à comparer à la variation entre graines, §6 ; P16 donnera les outils).

e) Le texte et le tableau 5 ne le disent pas. Le code officiel (`facebookresearch/ConvNeXt`, `main.py`) : `Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0, switch_prob=0.5, mode="batch", label_smoothing=0.1, …)` de la bibliothèque timm : chaque batch reçoit **soit** mixup, **soit** cutmix (une chance sur deux), toujours (`prob=1.0`), avec un λ par batch ; le label smoothing est appliqué **dans** la transformation des étiquettes, et la loss devient alors `SoftTargetCrossEntropy`. Bonus : le code initialise les poids avec `trunc_normal_(m.weight, std=.02)`, alors que le tableau 5 imprime « trunc. normal (0.2) » : quand le papier et le code divergent, le code est ce qui a produit les chiffres (et 0,2 est très probablement une coquille).

**Erreurs fréquentes** : prendre le 0,8 de mixup pour une probabilité (c'est l'α de la loi Beta) ; croire que mixup et cutmix s'appliquent au même batch.

### P15.11 — Diagnostiquer une reproduction

1. **Protocole d'évaluation** : le papier mesure en 10 vues (27,88 % d'erreur, soit 72,12 %) ; 69,8 % en une vue centrale est le chiffre de torchvision. Vérifier : le nombre de vues et la taille d'image de ton évaluation.
2. **Planning dans la mauvaise unité** : les jalons sont en **itérations**, `step()` est appelé par **epoch** ; il faudrait plus de 32 000 epochs pour le premier palier. Vérifier : afficher `optimizer.param_groups[0]["lr"]` à chaque epoch ; corriger en appelant `step()` à chaque batch, ou en convertissant les jalons en epochs.
3. **Clés qui ne correspondent pas** : avec `strict=False`, les couches mal nommées gardent leurs poids aléatoires. Vérifier : la valeur rendue par `load_state_dict` (`missing_keys`, `unexpected_keys`), ou recharger avec `strict=True` et lire le message.
4. **Pas un bug** : mixup demande un entraînement plus long (*Bag of Tricks* passe de 120 à 200 epochs) ; sur 15 epochs, il peut coûter de la précision. Vérifier : la même comparaison avec un entraînement deux fois plus long, et plusieurs graines.
5. **Non-déterminisme du GPU** : certains noyaux (des additions atomiques, cuDNN) changent l'ordre des additions ; une graine ne suffit pas. Normal ; si le bit près compte, `torch.use_deterministic_algorithms(True)` (plus lent) et `CUBLAS_WORKSPACE_CONFIG` (workbookIA §23.11).
6. **Bruit** : +0,3 point avec des variations de 0,4 point d'une graine à l'autre ne prouve rien. Vérifier : au moins 3 graines par configuration, comparer les moyennes à l'écart-type (§6) ; P16 donnera un test.
7. **Règle de mise à l'échelle** : batch × 4 demande un learning rate × 4 (0,4, règle de Goyal et coll.) et un warmup. Vérifier : la courbe de loss des premières itérations, et un essai à 0,4 avec warmup.
8. **Momentum de batchnorm inversé** : en Keras, `momentum` est le poids de l'**ancienne** moyenne (0,99 par défaut) ; en PyTorch, celui de la **nouvelle** valeur (0,1). `momentum=0.1` en Keras fait des moyennes mobiles presque égales au dernier batch : bon en entraînement (on utilise le batch), mauvais en évaluation. Vérifier : comparer `moving_mean` aux statistiques du jeu entier ; corriger avec `momentum = 1 - 0.1 = 0.9` (P13 §5).

### P15.12 — Vrai ou faux : les astuces

1. **Faux** : 0,9 + 0,1/10 = **0,91** (fiche §2) ; 0,9 est la convention de *Bag of Tricks*.
2. **Faux** : la loi Beta(0,2 ; 0,2) est en U : deux fois sur trois, λ est inférieur à 0,1 ou supérieur à 0,9 (P(0,1 ≤ λ ≤ 0,9) ≈ 0,33, calculé avec `scipy.stats.beta`) ; la plupart des images sont à peine touchées. C'est α = 1 qui donne un λ uniforme.
3. **Vrai** : `LinearLR` donne 1/m, 2/m, …, 1 aux batchs 0 à m − 1 (le « iη/m » du papier), puis `CosineAnnealingLR` prend le relais au batch m avec t = 0 ; c'est l'oracle des tests P15.9.
4. **Faux** : c'est un cosinus périodique ; il remonte après `T_max` (mesuré : 0,0 au pas 10, puis 0,0024, 0,0095, 0,0206).
5. **Vrai** : la cross-entropy est linéaire en la cible, donc $\ell(\lambda q_a + (1-\lambda)q_b) = \lambda\ell(q_a) + (1-\lambda)\ell(q_b)$ : deux cross-entropies avec des indices de classe suffisent (le code officiel et ton `mixup_loss`).
6. **Faux** : Goyal et coll. l'ont rendu nécessaire pour les grands batchs, mais la ResNet-110 du papier ResNet, avec un batch de 128, utilise déjà un warmup (0,01 pendant environ 400 itérations) parce qu'elle est **profonde** : sans lui, elle met plusieurs epochs à démarrer (note 5), même si elle finit à une précision semblable. Et les Transformers en ont besoin à toutes les tailles de batch (P17).
7. **Faux** : Müller, Kornblith et Hinton (2019) montrent qu'un professeur entraîné avec label smoothing transmet **moins bien** sa connaissance par distillation : le lissage efface l'information que portent les probabilités des mauvaises classes.

### P15.13 — Reproduire un tableau d'ablation sur CIFAR-10

**Les 🔮 et les 📏** : voir les références repliées de `03_lab.md`, étapes B, D, E et F, et la référence de l'étape G pour la conclusion.

**Le tableau de référence** (2 vCPU, 3 graines, 1 000 images par classe, 15 epochs) :

| ligne | graine 0 | graine 1 | graine 2 | moyenne | écart-type | gain | gain du papier |
|---|---|---|---|---|---|---|---|
| baseline | 66,49 | 67,98 | 66,19 | 66,89 | 0,96 | — | — |
| cosine | 71,18 | 72,43 | 70,21 | 71,27 | 1,11 | +4,39 | +0,75 |
| smoothing | 70,63 | 72,13 | 70,51 | 71,09 | 0,90 | −0,18 | +0,40 |
| mixup | 68,54 | 70,19 | 68,85 | 69,19 | 0,88 | −1,90 | +0,84 |

**Démarche attendue de la conclusion** : (1) comparer chaque gain à l'écart-type (environ 1 point) ; mieux, regarder les différences graine par graine, bien plus stables parce qu'une même graine donne la même initialisation et le même ordre des batchs dans toutes les lignes ; (2) dire ligne par ligne si le **sens** du papier est retrouvé ; (3) nommer les écarts d'expérience. Tes chiffres seront différents (autre machine, autre nombre de cœurs) ; tes conclusions devraient être les mêmes : warmup + cosinus nettement positif, label smoothing dans le bruit, mixup négatif sur 15 epochs.

**Erreurs fréquentes** : conclure sur la graine 0 seule ; comparer 66,89 % aux 91,25 % du papier ; attribuer tout le gain de la ligne `cosine` au cosinus (elle ajoute aussi le warmup) ; écrire « mixup ne marche pas » sans la durée d'entraînement ; oublier que le tableau 6 du papier n'a pas d'écart-type (une seule exécution par ligne).

**Variante** : ajoute une ligne qui sépare le warmup du cosinus (par exemple un cosinus sans warmup : `--warmup-epochs 0` sur les lignes suivantes, ou un warmup avec les paliers de la base) ; ou refais le tableau avec 5 000 images par classe ; ou fais l'étape H (mixup sur 30 epochs) et l'étape I (Kaggle).

**Étape H (facultative)** : sur 30 epochs, `smoothing` 76,98 et 77,92 % (moyenne 77,45), `mixup` 77,81 et 77,59 % (77,70) : le gain de mixup passe de −1,90 à +0,25 point ; le coût de mixup disparaît avec un entraînement plus long, sans qu'un gain soit démontré (deux graines, écarts de signes opposés : +0,83 et −0,33).

### P15.14 — « Ta réimplémentation fait 2 points de moins que le papier : que fais-tu ? »

**Réponse modèle (60 s)** : « D'abord je vérifie que je compare la même chose : même protocole d'évaluation, mêmes données, même nombre d'epochs. Exemple réel : la ResNet-18 du papier fait 72,1 % en dix vues par image, celle de torchvision 69,8 % en une vue ; il n'y a pas d'écart, il y a deux protocoles. Ensuite je regarde le bruit : plusieurs graines, et je compare l'écart à leur variation. S'il reste un vrai écart, je pars du code officiel s'il existe : je retrouve leur chiffre avec leur code, puis je remplace leurs morceaux par les miens un par un, données, modèle, loss, optimiseur, planning, en mesurant à chaque pas. Je compare aussi des valeurs intermédiaires : mêmes sorties couche par couche avec les mêmes poids, même loss au premier pas, même courbe de learning rate. Je note chaque écart au papier dans un fichier, et je conclus par un rapport : reproduit, partiellement, ou pas. »

**Relances probables** :
- *Et s'il n'y a pas de code officiel ?* Je contacte les auteurs, je lis les relectures OpenReview et les issues des réimplémentations publiques, et je teste les choix non précisés un par un, en commençant par ceux qui ont le plus d'effet (planning, augmentation, normalisation).
- *Combien de graines ?* Trois au minimum pour estimer une variation, plus si l'écart cherché est petit ; la taille dépend de l'écart et du bruit (P16).
- *Quel est l'écart le plus fréquent selon toi ?* La recette, pas l'architecture : la même ResNet-50 passe de 76,1 % à 80,9 % selon les poids de torchvision (deux recettes d'entraînement).

**Erreurs qui coûtent cher** : changer dix choses à la fois ; conclure sur une graine ; choisir la meilleure epoch sur le test ; accuser le papier sans avoir vérifié son propre protocole.

### P15.15 — « Label smoothing et mixup : à quoi ça sert, et quand t'en passerais-tu ? »

**Réponse modèle (60 s)** : « Ce sont deux régularisations par les cibles. Le label smoothing remplace la cible one-hot par 0,91 sur la bonne classe et 0,01 ailleurs, pour dix classes : le modèle n'est plus récompensé pour pousser ses logits à l'infini ; il est en général mieux calibré et généralise un peu mieux, environ +0,4 point sur ImageNet dans *Bag of Tricks*. Mixup entraîne sur des mélanges de deux images et de leurs étiquettes, avec un coefficient tiré d'une loi Beta : le modèle apprend à varier linéairement entre les exemples ; +0,8 point dans le même papier, mais avec 200 epochs au lieu de 120. Je m'en passerais : pour le label smoothing, si le modèle doit servir de professeur pour une distillation ou si j'ai besoin de ses probabilités brutes ; pour mixup, sur un entraînement court, où il coûte de la précision (dans mon lab : −1,9 point sur 15 epochs, avec trois graines), ou quand mélanger deux entrées n'a pas de sens, comme du texte. »

**Relances probables** :
- *Comment l'implémentes-tu ?* `CrossEntropyLoss(label_smoothing=0.1)` ; `v2.MixUp` ou deux cross-entropies mélangées par λ ; je l'ai aussi réécrit et comparé à PyTorch et torchvision.
- *Quel α pour mixup ?* 0,2 dans *Bag of Tricks* sur ImageNet, 1 dans le papier de mixup sur CIFAR, 0,8 dans ConvNeXt (avec cutmix) : à régler sur la validation, avec plusieurs graines.
- *Et la précision d'entraînement avec mixup ?* Elle ne veut plus dire grand-chose : je mesure sur des images non mélangées.

**Erreurs qui coûtent cher** : annoncer un gain sans ses conditions (durée, dataset) ; croire que le label smoothing change les étiquettes elles-mêmes ; confondre les deux conventions de ε.

### P15.16 — « Parle-moi d'un papier que tu as lu récemment »

**Réponse modèle (60 s)**, avec *Bag of Tricks* : « J'ai lu *Bag of Tricks for Image Classification*, de He et coll., CVPR 2019. Le problème : beaucoup de gains publiés en vision viennent de la recette d'entraînement, mais ces détails sont dispersés dans le code des auteurs. L'idée : rassembler une douzaine d'astuces, en mesurer chacune par une ablation, puis les empiler. Résultat : une ResNet-50 passe de 75,3 % à 79,3 % de précision top-1 sur ImageNet, surtout grâce à la recette, avec une retouche mineure de l'architecture (la ResNet-50-D) et de la distillation pour la dernière ligne ; et les gains se transmettent à la détection et à la segmentation. La limite : chaque astuce est mesurée une fois, sans écart-type, donc les gains de 0,1 ou 0,2 point sont fragiles. Ce que j'en ai fait : j'ai implémenté le label smoothing, mixup et le warmup cosinus, je les ai vérifiés contre PyTorch et torchvision, et j'ai reproduit le sens de leur tableau 6 à petite échelle sur CIFAR-10, avec trois graines : le warmup et le cosinus gagnaient 4,4 points, le label smoothing restait dans le bruit et mixup perdait 1,9 point, parce que mes 15 epochs étaient bien trop courtes pour lui. »

**Relances probables** :
- *Comment l'as-tu lu ?* Trois passes : 10 minutes pour le résumé et les tableaux, une heure pour les sections 3 à 5, puis l'implémentation.
- *Qu'est-ce qui t'a surpris ?* Deux conventions de label smoothing (ε/K ou ε/(K − 1)) ; le cosinus calculé sans le warmup ; mixup qui exige plus d'epochs.
- *Que ferais-tu pour aller plus loin ?* Refaire l'ablation sur l'échelle complète (GPU), avec plus de graines et un test statistique (P16).

**Erreurs qui coûtent cher** : réciter le résumé sans chiffres ni conditions ; ne citer aucune limite ; parler d'un papier qu'on n'a lu qu'en première passe.
