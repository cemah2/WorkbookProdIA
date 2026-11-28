# P07 · PyTorch sous le capot — solutions

> Lis une solution **après** avoir cherché (règle : 15 minutes, puis les indices). Les sorties citées sont réelles (PyTorch 2.11.0, machine de génération : 2 vCPU d'un Xeon récent, sauf mention contraire).

### P07.1 — Vue ou copie, forme et pas

`x` a la forme `(2, 3, 4)` et les pas `(12, 4, 1)`. Sorties de Python :

| | Expression | Forme | Pas | Décalage | Vue ? | Contigu ? |
|---|---|---|---|---|---|---|
| a | `x[1]` | (3, 4) | (4, 1) | 12 | vue | oui |
| b | `x[:, 1:, ::2]` | (2, 2, 2) | (12, 4, 2) | 4 | vue | non |
| c | `x.permute(2, 0, 1)` | (4, 2, 3) | (1, 12, 4) | 0 | vue | non |
| d | `x.permute(2, 0, 1).reshape(4, 6)` | (4, 6) | (1, 4) | 0 | **vue** | non |
| e | `x.reshape(6, 4)` | (6, 4) | (4, 1) | 0 | vue | oui |
| f | `x[..., [0, 3]]` | (2, 3, 2) | (6, 2, 1) | 0 | copie | oui |
| g | `x.unsqueeze(1)` | (2, 1, 3, 4) | (12, 12, 4, 1) | 0 | vue | oui |
| h | `x[0].t().contiguous()` | (4, 3) | (3, 1) | 0 | copie | oui |

**La démarche.** a) Un indice entier supprime la dimension et ajoute $1 \times 12$ au décalage. b) `1:` ajoute $1 \times 4$ au décalage, `::2` double le pas de la dernière dimension (les valeurs lues sont 4, 6, 8, 10, 16, 18, 20, 22). c) `permute` réordonne seulement les pas. e) `x` est contigu : un `reshape` est toujours une vue. f) Une liste d'indices (indexation avancée) copie. g) Le pas d'une dimension de taille 1 n'est jamais utilisé (PyTorch y met 12). h) `x[0].t()` n'est pas contigu, donc `contiguous()` copie.

**La surprise, d)** : on attendait une copie, puisque le tenseur permuté n'est pas contigu. Mais `reshape(4, 6)` ne fusionne que les deux dernières dimensions, de tailles 2 et 3 et de pas 12 et 4 ; or $12 = 3 \times 4$ : ces deux dimensions se suivent en mémoire comme une seule de taille 6 et de pas 4. Une vue est donc possible, et `reshape` la prend. Ce n'est pas la contiguïté du tenseur entier qui compte, mais celle des dimensions qu'on fusionne.

**Erreurs fréquentes** : croire que `reshape` copie toujours un tenseur non contigu (d) ; oublier le décalage (a, b) ; croire que `unsqueeze` copie.

**Variante** : prédis `x.permute(1, 0, 2).reshape(6, 4)`. (Copie : les dimensions 0 et 1 permutées ont les pas 4 et 12, et $4 \neq 2 \times 12$.)

### P07.2 — Quel type pour quel usage ?

a) Poids : $1{,}3 \times 10^9 \times 4$ octets = 5,2 Go en float32, 2,6 Go en bfloat16, 1,3 Go en int8. Entraînement avec Adam en float32 : 4 (poids) + 4 (gradient) + 8 (deux moyennes) = **16 octets par paramètre**, soit 20,8 Go, avant les activations.

b) Sorties réelles : `tensor(inf, dtype=torch.float16)` (au-delà de 65 504) ; `tensor(1., dtype=torch.bfloat16)` (0,001 est bien plus petit que l'écart entre 1 et le bfloat16 suivant, $\varepsilon = 0{,}0078$ : l'addition arrondit à 1) ; `tensor(0., dtype=torch.float16)` ($10^{-8}$ est sous la moitié du plus petit float16, $6 \times 10^{-8}$ : il s'arrondit à 0) ; `tensor(-56, dtype=torch.int8)` (200 − 256 : les entiers débordent en silence).

c) float16 (un nombre Python ne change pas la catégorie) ; float32 (deux vrais tenseurs réels : le plus large) ; float32 (la division `/` rend un réel, dans le type réel par défaut, même entre entiers).

d) En **float32**. Sur un processeur sans instructions float16 (`avx512_fp16`) ni bfloat16 (`avx512_bf16`, `amx_bf16`), les bibliothèques convertissent et calculent par des chemins lents : la même machine de génération, ces instructions interdites, a été 5 fois plus lente en bfloat16 et plus de 400 fois plus lente en float16 qu'en float32 (fiche §2 ; lab, étape D). Pour aller plus vite sur ce CPU, la voie est int8 avec VNNI (P11).

e) Arrivée à une certaine taille, la somme devient si grande que l'écart entre deux nombres voisins dépasse le terme ajouté : chaque addition arrondit au même nombre, et la somme se bloque (256 en float16 et 32 en bfloat16 pour des pas de 0,1, lab, étape D). En float32, l'écart reste minuscule devant les termes.

f) bfloat16 a la **plage** de float32 : pas de débordement des activations ni d'annulation des petits gradients, donc pas besoin de mettre la loss à l'échelle ; sa précision moindre gêne peu l'entraînement, du moment que les poids maîtres et les accumulations restent en float32. float16, plus précis, déborde à 65 504, perd sa précision sous $6 \times 10^{-5}$ et s'annule sous $3 \times 10^{-8}$, d'où la mise à l'échelle de la loss qu'il exige (P09).

**Erreur fréquente** : croire qu'un type plus court est toujours plus rapide (d).

### P07.3 — Lire un graphe d'autograd

a) Feuilles : `a` et `b` (créés par l'utilisateur) ; `c`, `d`, `e` ne sont pas des feuilles. Les cinq ont `requires_grad=True` (`c`, `d`, `e` l'héritent).

b) `MulBackward0`, `AddBackward0`, `ExpBackward0` ($d = 8 > 5$ : c'est la branche `exp`).

c) $\frac{\partial e}{\partial d} = e^d = e^8$ ; `a` agit par deux chemins : $\frac{\partial d}{\partial a} = b + 1 = 4$, donc `a.grad` $= 4e^8 \approx 11\,923{,}8$ ; $\frac{\partial d}{\partial b} = a = 2$, donc `b.grad` $= 2e^8 \approx 5\,961{,}9$ (sortie réelle : `tensor(11923.8320) tensor(5961.9160)`).

d) `None` (avec un avertissement) : `c` n'est pas une feuille ; son gradient a servi pendant la passe arrière mais n'a pas été gardé (`c.retain_grad()` avant `backward()` l'aurait demandé).

e) `RuntimeError: Trying to backward through the graph a second time…` : les valeurs gardées (ici, $e^8$ pour `ExpBackward0`) ont été libérées après la première passe arrière.

f) $d = 0{,}5 \times 3 + 0{,}5 = 2 \le 5$ : la branche `d ** 2` s'exécute, et le dernier nœud est `PowBackward0`. $\frac{\partial e}{\partial d} = 2d = 4$, d'où `a.grad` $= 4 \times (b + 1) = 16$ et `b.grad` $= 4 \times a = 2$ (sortie réelle : `tensor(16.) tensor(2.)`). **Graphe dynamique** : le graphe est construit pendant l'exécution du code Python, à chaque passe ; il suit donc les `if` et les boucles, et peut changer d'une passe à l'autre.

### P07.4 — Couper le graphe : quel outil ?

a) `model.eval()` **et** `torch.no_grad()` (ou `inference_mode`) : `eval` pour que dropout et batchnorm se comportent comme en production, `no_grad` pour ne pas construire de graphe (mémoire) ; puis `model.train()`.
b) `torch.no_grad()` : la mise à jour ne doit pas être enregistrée dans le graphe (et une opération en place sur une feuille qui demande un gradient est refusée hors de `no_grad`).
c) `model.eval()` et `torch.inference_mode()` : rien ne repassera par l'autograd, autant économiser aussi le suivi des tenseurs.
d) `loss.item()` : un nombre Python. Garder `loss` (ou même `loss.detach()`, qui garde un tenseur) dans une liste est inutile ; garder `loss` lui-même garde tout le graphe de chaque pas en mémoire.
e) `torch.no_grad()` (et `teacher.eval()`) autour de la passe avant du professeur ; pas `inference_mode` : la sortie du professeur sert ensuite dans la loss de l'élève, qui passe par l'autograd, et un tenseur d'inférence y serait refusé (`Inference tensors cannot be saved for backward`) s'il devait être gardé.
f) `.detach()` (et `.cpu()` si besoin) sur l'activation, souvent capturée par un hook ; ou un calcul sous `torch.no_grad()`. Le graphe de l'entraînement, lui, doit continuer normalement.

### P07.5 — Quel hook pour quel besoin ?

a) Un hook avant (`register_forward_hook`) sur `model.get_submodule("encoder.fc2")`, qui garde `output.detach()`.
b) Un hook de tenseur (`t.register_hook`) sur ce tenseur intermédiaire.
c) Un hook de tenseur sur le paramètre `embedding.weight`, qui rend `grad.clamp(-1, 1)` (la valeur rendue remplace le gradient).
d) Un *pre-hook* avant (`register_forward_pre_hook`) sur la couche, qui rend les entrées normalisées.
e) Un hook arrière de module (`register_full_backward_hook`) sur chaque bloc, qui journalise `grad_output[0].norm()`.
f) La liste grandit à chaque passe : la mémoire grimpe jusqu'à l'arrêt du programme (et si les sorties ne sont pas détachées, chaque élément garde tout un graphe). Le hook continue aussi de tourner à l'évaluation et en production s'il n'est jamais retiré.
g) `output` seul garde le graphe (mémoire) ; `output.detach()` partage la mémoire de la sortie : une couche en place qui suit (`nn.ReLU(inplace=True)`) modifie ce qu'on a gardé ; `detach().clone()` donne une copie indépendante.

### P07.6 — Ce que contient un module

a) `['scale', 'head.0.weight', 'head.0.bias']` : les `Linear` de la liste Python `blocks` ne sont pas enregistrées.
b) `['scale', 'mean', 'head.0.weight', 'head.0.bias']` : `cache` est non persistant, `offset` est un attribut ordinaire, `blocks` n'est pas enregistré.
c) `scale`, `mean`, `cache` et les poids de `head` passent en float64 ; `offset` et les poids des `blocks` restent en float32 (sortie réelle).
d) 14 réels : 4 (`scale`) + $4 \times 2 + 2$ (`head`). Les 40 paramètres des `blocks` ne seront jamais entraînés.
e) `self.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])` ; `self.register_buffer("offset", torch.zeros(4))` si c'est un état à sauvegarder (ou `nn.Parameter` s'il doit être appris).
f) Il met `training = False` dans le module et ses sous-modules (y compris `head` et sa `Linear`). Cela ne change rien au calcul ici : aucune de ces couches (des `Linear`) ne lit `self.training`. Avec un dropout ou une batchnorm, ce serait différent.

### P07.7 — Prédire et vérifier des pas

**La démarche.** Toutes les fonctions découlent de la règle position = décalage + Σ indice × pas :

```python
def contiguous_strides(shape):
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step *= max(size, 1)  # a size 0 counts as 1 (PyTorch's convention)
    return tuple(reversed(strides))


def slice_view(shape, strides, storage_offset, dim, start=None, stop=None, step=None):
    if step is not None and step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    first, last, by = slice(start, stop, step).indices(shape[dim])
    count = len(range(first, last, by))
    new_shape, new_strides = list(shape), list(strides)
    new_shape[dim], new_strides[dim] = count, strides[dim] * by
    offset = storage_offset + (first * strides[dim] if count > 0 else 0)
    return tuple(new_shape), tuple(new_strides), offset
```

`expand_view` aligne les formes par la droite, met un pas 0 aux nouvelles dimensions et aux dimensions de taille 1 étendues, garde les autres (et `-1`) ; `is_contiguous` parcourt les dimensions depuis la dernière en ignorant celles de taille 1. La référence complète est dans `solutions/katas/strides.py`.

**Erreurs fréquentes** : multiplier par la taille de la dimension **courante** au lieu de celle d'après dans `contiguous_strides` ; oublier d'aligner `expand` par la droite ; traiter un pas « anormal » d'une dimension de taille 1 comme une rupture de contiguïté (`(4, 1).t()` est contigu) ; oublier les indices négatifs de `transpose_view` (`dim % ndim`).

**Variante** : écris `permute_view(shape, strides, dims)`, et vérifie-la contre `x.permute(*dims)`.

### P07.8 — Une `Function` sur mesure, vérifiée par `gradcheck`

```python
class SiLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)  # only the input
        return x * torch.sigmoid(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        s = torch.sigmoid(x)  # recomputed instead of saved
        return grad_output * s * (1 + x * (1 - s))
```

La dérivée : $(x\sigma(x))' = \sigma(x) + x\,\sigma(x)(1 - \sigma(x)) = s\,(1 + x(1 - s))$. Garder seulement $x$ coûte un appel à `sigmoid` de plus à la passe arrière, et économise un tenseur de la taille des activations par couche SiLU : c'est le compromis calcul contre mémoire du *gradient checkpointing* (P09), à petite échelle. `check_gradient` : voir l'indice 3.

**Erreurs fréquentes** : oublier `grad_output` (le test « backward » multiplie la sortie par un gradient amont non uniforme et l'attrape) ; garder `s` ou la sortie en plus de `x` (le test « only the input » échoue) ; `gradcheck` en float32 ; oublier `raise_exception=False` (une exception au lieu de `False`).

**Variante** : écris la version `setup_context` (fiche §4, 🕰️) et vérifie-la avec ton `check_gradient`.

### P07.9 — Un module avec buffers

```python
def __init__(self, num_features, momentum=0.1, eps=1e-5):
    super().__init__()
    self.num_features, self.momentum, self.eps = num_features, momentum, eps
    self.register_buffer("running_mean", torch.zeros(num_features))
    self.register_buffer("running_var", torch.ones(num_features))
    self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))


def forward(self, x):
    if x.dim() != 2 or x.shape[1] != self.num_features:
        raise ValueError(...)
    if not self.training:
        return (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)
    if x.shape[0] < 2:
        raise ValueError(...)
    mean, var = x.mean(dim=0), x.var(dim=0, unbiased=False)
    with torch.no_grad():
        n, m = x.shape[0], self.momentum
        self.running_mean.mul_(1 - m).add_(m * mean)
        self.running_var.mul_(1 - m).add_(m * var * n / (n - 1))  # unbiased for the buffer
        self.num_batches_tracked += 1
    return (x - mean) / torch.sqrt(var + self.eps)
```

Pourquoi deux variances : on normalise le lot avec sa variance biaisée (celle qui rend la sortie de variance 1 sur ce lot), mais on estime la variance de la population avec la variance non biaisée ; c'est ce que fait `nn.BatchNorm1d`. Pourquoi `torch.no_grad()` : les buffers sont de l'état, pas un calcul à dériver ; sans lui, les buffers deviendraient des tenseurs reliés au graphe (le test le détecte), et la passe arrière d'un lot dépendrait de tous les lots précédents.

**Erreurs fréquentes** : statistiques rangées en attributs ordinaires (absentes du `state_dict`, non déplacées par `.to()`) ; mise à jour des statistiques en évaluation ; variance biaisée dans le buffer ; remplacer les buffers par de nouveaux tenseurs (`self.running_mean = …` marche aussi, PyTorch garde le nom dans `_buffers`, mais une mise à jour en place évite de recréer des tenseurs).

### P07.10 — Un hook qui capture les activations

```python
def __init__(self, model, layer_names=None):
    modules = dict(model.named_modules())
    if layer_names is None:
        names = [n for n, m in modules.items() if n and next(m.children(), None) is None]
    else:
        names = list(layer_names)
        unknown = [n for n in names if n not in modules]
        if unknown:
            raise KeyError(f"no module named {unknown} in the model")
    self.layers = {name: modules[name] for name in names}
    self.activations, self._handles = {}, []


def __enter__(self):
    for name, module in self.layers.items():
        self._handles.append(module.register_forward_hook(self._hook_for(name)))
    return self


def __exit__(self, exc_type, exc, tb):
    for handle in self._handles:
        handle.remove()
    self._handles.clear()  # returns None: the exception, if any, propagates
```

avec `_hook_for(name)` qui rend un hook gardant `output.detach().clone()`. Le nom vide `""` de `named_modules()` est le modèle lui-même : on l'exclut des feuilles.

**Erreurs fréquentes** : `detach()` sans `clone()` (le test avec `ReLU(inplace=True)` échoue : 13 valeurs nulles au lieu des négatives) ; hooks posés dans `__init__` (ils tournent avant même le `with`) ; `__exit__` qui rend `True` (il avale l'exception) ; une fermeture qui capture la variable de boucle (`lambda m, i, o: self.activations.__setitem__(name, …)` dans une boucle : toutes les lambdas voient le **dernier** `name`).

### P07.11 — Compter les paramètres

```python
def mlp_parameter_count(sizes, bias=True):
    return sum(n_in * n_out + (n_out if bias else 0) for n_in, n_out in zip(sizes[:-1], sizes[1:]))


def count_parameters(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
```

`parameters_by_child` : `{name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()}`, plus la clé `""` si `model.parameters(recurse=False)` n'est pas vide. `model_size_bytes` : un dictionnaire par `id` pour ne compter chaque tenseur qu'une fois, puis $\sum$ `numel() * element_size()`.

**Erreurs fréquentes** : compter deux fois des poids liés en parcourant `state_dict()` (deux clés pour un seul tenseur) ; compter les buffers comme des paramètres ; oublier le `int64` de `num_batches_tracked` (8 octets) dans la taille.

### P07.12 — L'estimateur *straight-through*

```python
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # as if round were the identity


def round_ste_detach(x):
    return x + (torch.round(x) - x).detach()  # value round(x), gradient that of x


def fake_quantize(x, scale, zero_point=0, qmin=-128, qmax=127):
    q = torch.clamp(round_ste(x / scale) + zero_point, qmin, qmax)
    return (q - zero_point) * scale
```

Contrairement au `SignSTE` de la fiche, `RoundSTE` n'a rien à garder pour sa passe arrière : il laisse passer tout le gradient. Pourquoi le gradient vaut 0 hors de la plage : `torch.clamp` a une dérivée nulle quand la valeur est bornée ; c'est voulu : une valeur saturée ne peut pas s'améliorer en bougeant un peu, et c'est le comportement de `torch.fake_quantize_per_tensor_affine`, utilisé en entraînement avec quantification (P11). Le gradient vaut $\frac{1}{s} \times s = 1$ à l'intérieur (à l'arrondi près des réels : les tests comparent avec une tolérance).

**Erreurs fréquentes** : arrondir avec `torch.round` sans STE (gradient nul partout) ; borner **avant** d'arrondir (les valeurs à la limite basculent mal) ; oublier de retrancher le point zéro avant de multiplier par l'échelle.

### P07.13 — L'opération en place qui casse l'autograd

Le message, pour `softmax_rows` : `… which is output 0 of ExpBackward0, is at version 1; expected version 0 instead.` `exp` a gardé son **résultat** `e` (sa dérivée, c'est lui-même) ; `e /= e.sum(...)` l'a écrasé en place. Correction : `return e / e.sum(dim=1, keepdim=True)`.

Pour `sparse_gate` : `… output 0 of SigmoidBackward0 …`. `sigmoid` a gardé son résultat `g` ($\sigma' = \sigma(1 - \sigma)$) ; `g[g < threshold] = 0.0` est une **affectation indexée**, donc une opération en place, qui l'a écrasé. Correction : `return g * (g >= threshold)` (le masque booléen est converti en 0 et 1 ; le gradient vaut $\sigma'$ là où la porte est ouverte, 0 ailleurs).

**Erreur fréquente** : remplacer `e /= s` par `e.div_(s)` (toujours en place), ou par `e = e.clone(); e /= s` (marche, mais copie pour rien : `e / s` crée déjà un nouveau tenseur). **Variante** : la même erreur avec `tanh`, et `torch.autograd.set_detect_anomaly(True)` pour obtenir la ligne de la passe avant fautive.

### P07.14 — Le `zero_grad` oublié

Les losses du code bogué (sortie réelle) : `5.49, 3.91, 1.72, 0.27, 0.40, 1.96, …`, puis encore 1,06 après 200 epochs : elles baissent vite, passent sous 0,3, remontent, oscillent. Le code corrigé descend régulièrement (`5.49, 3.91, 2.79, 2.00, 1.44, 1.04, …`) jusqu'à 0,00015.

La cause : `backward()` **ajoute** au `.grad`. Sans `optimizer.zero_grad()`, le pas $k$ applique $g_1 + g_2 + \dots + g_k$. Au début, tous ces gradients vont dans le même sens : les pas grandissent (d'où la descente plus rapide des trois premiers pas, 1,72 au lieu de 2,79). Une fois le minimum dépassé, les nouveaux gradients ont beau pointer en arrière, la somme accumulée garde l'élan : comme une bille sans frottement dans une cuvette, les poids oscillent autour du minimum sans s'y arrêter. Correction : `optimizer.zero_grad()` au début de chaque tour (ou juste après `step()`).

**Variante** : l'accumulation **voulue** sur plusieurs mini-batches (P08, P09) : `zero_grad()` tous les $k$ pas, et la loss divisée par $k$.

### P07.15 — La page « Tensor Views »

a) Oui : `split`, `chunk`, `unbind` et `diagonal` figurent dans la liste des opérations qui rendent des vues (*full list of view ops*), avec `split_with_sizes`, `tensor_split`, `hsplit`, `vsplit`…
b) La note dit que `reshape()`, `reshape_as()` et `flatten()` peuvent rendre une vue **ou** un nouveau tenseur, et que le code de l'utilisateur ne doit pas dépendre de l'un ou de l'autre (*user code shouldn't rely on whether it's view or not*). Consigne : ne jamais écrire dans le résultat d'un `reshape` en comptant sur le partage (ou son absence).
c) Le tenseur lui-même s'il est déjà contigu ; sinon, un nouveau tenseur, par copie.
d) L'indexation de base rend une vue, l'indexation avancée une copie, comme dans NumPy ; mais **toute affectation** par indexation, de base ou avancée, se fait en place : `x[[0, 2]] = 0` modifie bien `x`.
e) Par exemple : `narrow`, `unfold`, `movedim`, `swapaxes`, `unflatten`, `as_strided`, `view_as_real`, `select`.

### P07.16 — Sous le capot des tenseurs

**Étape B1.** `x[:, 1][2]` : décalage 1, pas 4 → position $1 + 2 \times 4 = 9$ (la valeur 9). `x[1:, 2:][1, 0]` : décalage 6, pas (4, 1) → $6 + 1 \times 4 + 0 = 10$. Le pas 0 de `expand` : avancer dans la dimension répétée ne bouge pas dans le stockage, chaque ligne relit les 4 mêmes éléments (ceux de `x[1]`, à partir de la position 4).

**Étape B2.** Sortie réelle et explication :

| | Code | `x` changé ? | Pourquoi |
|---|---|---|---|
| a | `y = x[0]` | oui | un indice entier : une vue |
| b | `y = x.t()` | oui | transposer : une vue |
| c | `y = x.reshape(3, 2)` | oui | `x` contigu : `reshape` rend une vue |
| d | `y = x.t().reshape(6)` | non | les pas ne permettent pas de vue : `reshape` copie |
| e | `y = x[:, [0, 2]]` | non | une liste d'indices : copie |
| f | `y = x[x > 2]` | non | un masque : copie |
| g | `y = x.detach()` | oui | `detach` partage la mémoire |
| h | `y = x.clone()` | non | une copie, par définition |
| i | `y = x.flatten()` | oui | comme c : vue sur un tenseur contigu |
| j | `y = x.to(torch.float32)` | oui | déjà en float32 : `.to()` rend `x` lui-même |
| k | `t = torch.from_numpy(a)` | oui (`a`) | partage le tableau NumPy |
| l | `t = torch.tensor(a)` | non (`a`) | copie |

Les surprises les plus fréquentes : j (un `.to()` qui ne copie pas), i et c (la même opération copie ou non selon la mémoire), g.

**Étape C.** Prédictions de référence : rapport `x + x.t()` / `x + x` ≈ 5 (mesuré : 121,4 / 22,9 = 5,3) ; rapport `a @ b.t()` / `a @ b` ≈ 1 (mesuré : 66,5 / 69,1 = 1,0). (a) Dans `x + x.t()`, l'un des deux opérandes est lu dans l'ordre de l'autre : pour `x.t()`, deux éléments voisins dans le résultat sont à 4096 éléments d'écart en mémoire ; chaque ligne de cache de 64 octets chargée ne sert qu'à un réel au lieu de 16, et le processeur attend la mémoire. (b) `x` est déjà contigu : `contiguous()` rend `x` lui-même, sans rien copier (0,12 µs, le temps d'un appel de fonction). (c) MKL (BLAS) sait multiplier des matrices transposées en le lui indiquant, sans les recopier, et organise lui-même ses accès en blocs qui tiennent dans les caches. (d) Surtout l'**allocation** du résultat : avec un résultat déjà alloué (`out=`), `x + x` ne prend que 3,6 ms ; le reste sert à obtenir 64 Mio de mémoire neuve, que le système d'exploitation fournit page par page à la première écriture. Sans ce coût commun, la lecture dans le désordre rend `x + x.t()` environ 30 fois plus lent (106,5 / 3,6).

**Étape D.** Sur la VM `dev` (Xeon E-2378G, sans `avx512_bf16`, `amx_bf16` ni `avx512_fp16`), on attend le profil de la deuxième table du lab : float32 le plus rapide des types réels courts, bfloat16 plusieurs fois plus lent, float16 des centaines de fois plus lent (plusieurs secondes par produit) ; les erreurs relatives sont celles de la référence ($5{,}5 \times 10^{-7}$, $3{,}6 \times 10^{-3}$, $5{,}1 \times 10^{-4}$). *Mesure à valider sur ton homelab* (la génération l'a seulement simulée en interdisant ces instructions). (a) Les instructions du processeur : un type n'est rapide que si le CPU sait le calculer nativement ; sinon les bibliothèques convertissent, ou passent par du code générique lent. (b) Quand la somme atteint 256 en float16, l'écart entre deux float16 voisins vaut 0,25 : $256 + 0{,}1$ s'arrondit à 256 ; en bfloat16 (8 bits de précision, contre 11 en float16), l'écart vaut déjà 0,25 à 32 (fiche §2). (c) Servir sur la VM : float32 (ou int8 après P11) ; entraîner sur la T4 : précision mixte float16 avec mise à l'échelle de la loss, car la T4 calcule float16 nativement, pas bfloat16 (P09).

**Étape E.** Prédictions de référence : les trois façons ont à peu près la même durée sur ce réseau (le calcul domine ; les écarts sont du bruit de mesure) ; 9 Mio d'activations pour 256 exemples, 36 Mio pour 1024. (a) La **mémoire** : rien n'est gardé sous `no_grad`, ce qui permet des lots plus grands ; la vitesse change peu sur CPU. (b) En float32 (4 octets) : l'entrée `x` (256 × 1024 → 1 Mio), gardée par la première `Linear` pour calculer le gradient de ses poids ($\frac{\partial L}{\partial W} = \delta^\top x$) ; l'entrée de la première `GELU` (256 × 2048 → 2 Mio) ; l'entrée de la deuxième `Linear`, qui est la sortie de la `GELU` (2 Mio) ; l'entrée de la seconde `GELU` (2 Mio) ; l'entrée de la dernière `Linear` (2 Mio) : 9 Mio. L'entrée du réseau est gardée parce que le gradient des **poids** de la première couche en a besoin, même si `x` lui-même ne demande pas de gradient ; à l'inverse, les poids de la première couche ne sont pas gardés : personne n'a besoin du gradient par rapport à `x`. (c) Chaque activation a une ligne par exemple : 4 fois plus d'exemples, 4 fois plus d'octets (36 Mio).

**Étape F.** Prédiction de référence : 1,0 (toutes nulles) ; gradients des poids nuls. (a) 5 699 paramètres float32 × 4 octets = 22 796 octets (ce réseau n'a pas de buffer). (b) La passe arrière va de la loss vers l'entrée : le gradient des poids de la couche `4` est calculé en premier, celui de la couche `0` en dernier ; chaque hook de tenseur est appelé quand **son** gradient est prêt. (c) Avec un biais de −2, toutes les entrées de la ReLU `3` sont négatives : ses sorties sont nulles, et sa dérivée aussi, partout. La couche `4` reçoit une entrée nulle : le gradient de ses poids, $\delta^\top \times 0$, est nul. Et aucun gradient ne traverse la ReLU `3` vers les couches `2` et `0` : elles ne reçoivent rien, si bonnes soient-elles. (d) $\ln 3 \approx 1{,}0986$ : la sortie du réseau ne dépend plus de l'entrée (seul le biais de la couche `4`, petit, en reste), les trois classes ont une probabilité proche de 1/3, et la loss vaut celle d'un tirage au hasard (P08 : « la loss initiale attendue »). Seul le biais de la dernière couche peut encore apprendre (on n'a posé de hook que sur les poids).

### P07.17 — « Qu'est-ce qu'un tenseur contigu, et pourquoi s'en soucier ? »

**Réponse modèle (60 s).** « Un tenseur PyTorch, c'est un bloc de mémoire, le stockage, plus une forme, des pas et un décalage, qui disent comment lire ce bloc. Il est contigu quand ses éléments, lus dans l'ordre naturel, se suivent en mémoire, ligne par ligne. Transposer, permuter ou découper avec un pas rendent des vues non contiguës : aucune copie, juste d'autres pas. Ça compte pour deux raisons. D'abord, certaines opérations l'exigent : `view` refuse un tenseur non contigu, et certains noyaux de calcul le recopient en silence. Ensuite, la vitesse : une opération qui lit dans le désordre utilise mal les lignes de cache ; j'ai mesuré `x + x.t()` près de six fois plus lent que `x + x` sur une matrice de 4096 × 4096. `contiguous()` fait une copie rangée, gratuite si le tenseur l'est déjà ; je l'appelle juste avant ce qui en a besoin, pas partout. »

**Relances.** `.contiguous()` : copie si nécessaire, sinon rend le tenseur lui-même. `view` après `transpose` : les pas ne permettent pas de lire la nouvelle forme sans copie ; `reshape` copie, `view` refuse. Le broadcasting : non, il utilise des vues à pas nul (`expand`) ; seul le résultat est alloué.

**Erreurs qui coûtent cher** : dire que `transpose` copie les données ; mettre des `contiguous()` partout « par sécurité » ; ne pas savoir ce qu'est un pas.

### P07.18 — « Comment vérifiez-vous la passe arrière que vous avez écrite ? »

**Réponse modèle (60 s).** « Par les différences finies, avec `torch.autograd.gradcheck`. Il calcule la jacobienne deux fois, avec ma passe arrière et numériquement, en perturbant chaque entrée de plus et moins epsilon, et compare avec une tolérance. Trois précautions : des entrées en float64, sinon l'arrondi des différences finies domine et le test échoue même sur un code juste ; des points loin des coudes, une ReLU en zéro par exemple, où la dérivée n'existe pas ; et de petites tailles, parce que le coût grandit avec le nombre d'entrées. Si l'on dérive un jour **à travers** la passe arrière (une pénalité sur la norme du gradient, une méthode du second ordre), `gradgradcheck` vérifie aussi la dérivée seconde. Et je le mets dans un test pytest, avec une graine fixée, pour que la CI le rejoue à chaque modification. »

**Relances.** Float64 : avec $\varepsilon = 10^{-6}$, l'erreur d'arrondi en float32 ($\sim 10^{-7}$ relative sur chaque évaluation, divisée par $2\varepsilon$) fausse la dérivée numérique de quelques pour cent, bien au-delà de la tolérance relative de `gradcheck` ($10^{-3}$). Point anguleux : choisir des entrées loin du coude, ou vérifier séparément de part et d'autre. CI : un test qui appelle `gradcheck(…, raise_exception=False)` et vérifie `True`, sur quelques formes et graines (kata P07.8).

**Erreurs qui coûtent cher** : « je regarde si la loss baisse » (un gradient faux peut faire baisser la loss, lentement) ; ignorer la question de la précision.

### P07.19 — « Quelle différence entre `model.eval()` et `torch.no_grad()` ? »

**Réponse modèle (60 s).** « Ils agissent sur deux choses différentes. `model.eval()` change le **comportement** des couches : il met le drapeau `training` à faux dans tous les sous-modules ; le dropout s'éteint, la batchnorm utilise ses statistiques glissantes au lieu de celles du lot et cesse de les mettre à jour. Il ne touche pas à l'autograd. `torch.no_grad()` coupe l'**enregistrement du graphe** : pas de passe arrière possible, et surtout pas d'activations gardées, donc beaucoup moins de mémoire. Pour évaluer ou servir un modèle, il faut les deux. `torch.inference_mode()` est une version plus stricte de `no_grad`, un peu plus économe, dont les tenseurs ne peuvent plus servir à l'autograd : idéale pour une API de prédiction. »

**Relances.** `inference_mode` : comme `no_grad`, sans suivi des versions ni des vues ; ses tenseurs sont refusés plus tard par l'autograd. Oublier `eval()` avec une batchnorm : la validation est normalisée avec les statistiques de ses propres lots, et les met à jour : la validation modifie le modèle, et les résultats dépendent de la taille du lot. Servir : `model.eval()` une fois au chargement, `inference_mode` autour de chaque prédiction.

**Erreurs qui coûtent cher** : croire que `eval()` désactive les gradients, ou que `no_grad` éteint le dropout.
