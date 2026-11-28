# P07 · PyTorch sous le capot — fiche de cours

| | |
|---|---|
| **Durée** | 11 h : lecture 2 h 30, questions 1 h 15, katas 4 h 15, lecture de documentation 15 min, lab 2 h 30, entretiens 15 min |
| **Métiers** | ML Engineer, AI Research Engineer |
| **Quand** | après le chapitre 20 de workbookIA (deep learning et premiers pas en PyTorch) |
| **Prérequis** | workbookIA 0A (§100.8.2 : vues et copies NumPy ; §100.8.4 : broadcasting), ch. 5 (sections « Les arrondis et le choix du pas » et « La différentiation automatique »), ch. 16 (§16.4 : nombre de paramètres et mémoire ; §16.4.1 : initialisation), ch. 17 (§17.6 : SiLU ; §17.9 : softmax sans débordement), ch. 18 (§18.14 : vérifier un gradient ; §18.15 : un micro-autograd), ch. 20 (§20.2.1 : les tenseurs ; §20.9 : PyTorch en pratique) ; workbookMaths M18 (§4 : le mode inverse) ; P01 (cœurs, AVX-512), P02 (pytest) |
| **Matériel** | 🖥️ la VM (machine virtuelle) `dev`, sur CPU ; aucun GPU (processeur graphique) nécessaire |

## Ce que tu sauras faire

1. **Expliquer** ce qu'est vraiment un tenseur (un stockage, une forme, des pas, un décalage), **prédire** si une opération rend une vue ou une copie, et **mesurer** ce que coûte un tenseur non contigu (§1).
2. **Choisir** un type numérique (float32, bfloat16, float16, int8) en connaissant sa plage, sa précision et sa vitesse sur ton matériel, et **placer** les tenseurs sur le bon appareil (§2).
3. **Lire** le graphe que construit l'autograd, **expliquer** l'accumulation des gradients, et **choisir** entre `no_grad`, `inference_mode` et `detach` (§3).
4. **Écrire** une opération différentiable sur mesure (`torch.autograd.Function`), la **vérifier** avec `gradcheck`, et **utiliser** l'estimateur *straight-through* (§4).
5. **Poser** des hooks sur des tenseurs et des modules pour observer activations et gradients sans toucher au code du modèle (§5).
6. **Décrire** l'intérieur d'un `nn.Module` : paramètres, buffers, `state_dict`, modes `train` et `eval`, initialisation, et **compter** ses paramètres (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Un tenseur est une **vue** sur un **stockage** (un bloc d'éléments à la suite) : une forme, des **pas** (combien d'éléments sauter par dimension) et un **décalage** (§1).
2. Transposer, découper, `view`, `expand` rendent des **vues** (même mémoire) ; l'indexation par une liste ou un masque, `clone`, `contiguous` sur un tenseur non contigu rendent des **copies** (§1).
3. Un tenseur **non contigu** se lit dans le désordre : certaines opérations deviennent plusieurs fois plus lentes ; `contiguous()` fait une copie rangée (§1).
4. float32 par défaut ; bfloat16 garde la **plage** de float32 avec moins de précision ; float16 garde plus de précision mais déborde vers 65 504 ; sur CPU, c'est le **processeur** qui décide si les types courts sont rapides (§2).
5. L'autograd enregistre chaque opération dans un **graphe** construit pendant le calcul ; `backward()` le parcourt à l'envers et **ajoute** les gradients dans le `.grad` des **feuilles** (§3).
6. `no_grad` et `inference_mode` ne construisent pas de graphe (moins de mémoire) ; `detach` rend un tenseur sorti du graphe qui **partage** la mémoire de l'original (§3).
7. Une **opération en place** sur un tenseur que l'autograd a gardé casse la passe arrière : le **compteur de versions** le détecte (§3).
8. Une `torch.autograd.Function` définit sa propre passe avant et sa propre passe arrière ; **`gradcheck`** la compare aux différences finies, en float64 (§4).
9. Un **hook** est une fonction que PyTorch appelle pendant la passe avant ou arrière : pour observer ou modifier, sans toucher au modèle ; on le **retire** après usage (§5).
10. Un `nn.Module` range ses **paramètres** (appris), ses **buffers** (état non appris, sauvegardé) et ses sous-modules ; `state_dict()` contient les deux premiers ; `train()` et `eval()` changent le comportement de certaines couches (§6).

---

## §1 · Un tenseur, c'est un stockage et une façon de le lire

*Exercices : P07.1, P07.7, P07.15, P07.16 (étapes B et C), P07.17.*

**Pourquoi.** `x.t()` est instantané même sur une matrice d'un gigaoctet, mais `x.t().view(-1)` plante, et `x + x.t()` est cinq fois plus lent que `x + x`. Ces trois faits ont la même explication : la façon dont un tenseur est rangé en mémoire. Sans elle, on ne comprend ni les erreurs de `view`, ni les copies cachées qui doublent la mémoire, ni les lenteurs.

> 🔗 **Pont** — workbookIA 0A, §100.8.2 : une tranche NumPy est une **vue** (les mêmes cases en mémoire), un masque booléen donne une **copie** ; §100.8.4 : le broadcasting « étire » virtuellement un tableau sans copier. Ch. 20, §20.2.1 : un tenseur PyTorch est un tableau NumPy qui vit sur un appareil et peut garder la trace de ses calculs ; `view` remodèle sans copier « si la mémoire s'y prête ». Cette section dit **quand** elle s'y prête.

> 💡 **Intuition** — Un livre de 12 pages numérotées de 0 à 11, posé sur une étagère : c'est le stockage. Lire « par lignes de 4 pages », « par colonnes », « une page sur deux à partir de la page 6 », c'est choisir une règle de lecture, pas réécrire le livre. Transposer, c'est changer la règle ; recopier le livre dans un autre ordre, c'est `contiguous()`. L'analogie s'arrête là : une règle de lecture peut aussi relire plusieurs fois la même page (le pas 0 du broadcasting).

> 📖 **Définition** — Un tenseur PyTorch est fait de :
> - un **stockage** (*storage*) : un bloc d'éléments d'un même type, rangés les uns après les autres en mémoire ;
> - une **forme** (*shape*) : la taille de chaque dimension ;
> - des **pas** (*strides*) : pour chaque dimension, le nombre d'éléments du stockage à sauter pour avancer de 1 dans cette dimension ;
> - un **décalage** (*storage offset*) : la position, dans le stockage, de l'élément `[0, 0, …]`.
>
> L'élément d'indices $(i_0, i_1, \dots)$ se trouve à la position **décalage $+ \sum_k i_k \times \text{pas}_k$** du stockage. Pas et décalage comptent des **éléments**, pas des octets.

**Exemple minimal.** Une matrice 3 × 4, puis quelques façons de la lire (sortie réelle, PyTorch 2.11 ; le script complet est `anatomy.py`, lab, étape B) :

```python
import torch

x = torch.arange(12.0).reshape(3, 4)  # 0., 1., ..., 11. in a 3 x 4 matrix
for name, t in [("x", x), ("x.t()", x.t()), ("x[:, 1]", x[:, 1]), ("x[1:, 2:]", x[1:, 2:])]:
    print(name, tuple(t.shape), t.stride(), t.storage_offset(), t.is_contiguous())
```

```text
x (3, 4) (4, 1) 0 True
x.t() (4, 3) (1, 4) 0 False
x[:, 1] (3,) (4,) 1 False
x[1:, 2:] (2, 2) (4, 1) 6 False
```

- `x` : pour passer à la ligne suivante, on saute 4 éléments ; à la colonne suivante, 1. C'est le rangement **ligne par ligne** (*row-major*, ou « ordre C »), celui que PyTorch et NumPy créent par défaut.
- `x.t()` : la même mémoire, les pas échangés. Aucune donnée n'a bougé.
- `x[:, 1]` : la colonne 1 commence à la position 1, et ses éléments sont espacés de 4. Son élément d'indice 2 est en position $1 + 2 \times 4 = 9$ : c'est bien la valeur 9.
- `x[1:, 2:]` : le bloc en bas à droite commence en position $4 + 2 = 6$ et garde les pas de `x`.

> 📖 **Définition** — Un tenseur est **contigu** (*contiguous*) quand ses éléments, lus dans l'ordre naturel (dernier indice le plus rapide), se suivent dans le stockage sans trou ni retour : ses pas sont ceux d'un rangement ligne par ligne, $(\ldots, n_2 n_3, n_3, 1)$ pour une forme $(n_0, n_1, n_2, n_3)$. Les dimensions de taille 1 ne comptent pas (leur pas n'est jamais utilisé), et un tenseur vide est contigu.

**Vues et copies.** Une **vue** (*view*) est un nouveau tenseur qui partage le stockage d'un autre : écrire dans l'une modifie l'autre. Une **copie** a son propre stockage.

| Rend une **vue** (même stockage) | Rend une **copie** (stockage neuf) |
|---|---|
| tranches `x[1:, ::2]`, un indice entier `x[1]` | indexation par une liste ou un tenseur d'indices `x[[0, 2]]` |
| `t()`, `transpose`, `permute`, `T`, `mT` | masque booléen `x[x > 2]` |
| `view`, `unsqueeze`, `squeeze`, `expand` | `clone()`, `flip` |
| `reshape` et `flatten`, **si** une vue est possible | `reshape` et `flatten` sur un tenseur qui ne s'y prête pas |
| `contiguous()` et `.to(...)` sur un tenseur **déjà** contigu ou du bon type (ils rendent le tenseur lui-même) | `contiguous()` sur un tenseur non contigu, `.to()` vers un autre type ou un autre appareil |
| `detach()`, `torch.from_numpy(a)` | `torch.tensor(a)` |

La documentation tient à jour la liste exacte (page « Tensor Views », exercice P07.15).

**Comment vérifier.** Deux tenseurs partagent leur stockage si `a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()` (l'adresse du début du stockage, que les vues ont en commun même avec un décalage différent). Le plus parlant reste l'expérience : écrire dans l'un et regarder l'autre (lab, étape B).

**`view` ou `reshape`.** `view` ne fait **jamais** de copie : si les pas ne permettent pas de lire la nouvelle forme dans le stockage tel qu'il est, elle refuse (sortie réelle) :

```text
>>> x.t().view(12)
RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
```

`reshape` rend une vue quand c'est possible, et **copie** sinon, sans prévenir : `x.t().reshape(12)` donne `tensor([0., 4., 8., 1., 5., 9., …])` dans un stockage neuf. Écrire dans le résultat d'un `reshape` modifie donc l'original… ou pas, selon la mémoire : n'écris jamais dans un résultat de `reshape` en comptant sur l'un ou l'autre.

**Le broadcasting, c'est un pas de 0.** `expand` répète une dimension de taille 1 **sans copier**, en lui donnant un pas de 0 : tous les indices de cette dimension lisent le même élément. Le broadcasting d'une opération fait la même chose en interne :

```python
a = torch.tensor([[1.0], [2.0], [3.0]])  # (3, 1)
b = torch.tensor([10.0, 20.0, 30.0, 40.0])  # (4,)
ea, eb = torch.broadcast_tensors(a, b)  # the views an operation actually uses
print(ea.shape, ea.stride(), eb.shape, eb.stride(), (a + b).stride())
```

```text
torch.Size([3, 4]) (1, 0) torch.Size([3, 4]) (0, 1) (4, 1)
```

Les deux opérandes deviennent des vues 3 × 4 à pas nul ; seul le résultat `a + b` occupe 12 éléments.

> ⚠️ **Pièges** —
> - **Écrire dans une vue étendue** : `x[1].expand(5, 4).add_(1)` refuse, car plusieurs éléments partagent la même case : `RuntimeError: unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation.` Remède : `clone()` d'abord.
> - **Modifier une vue sans le vouloir** : `col = x[:, 1]` puis `col[:] = 0` met à zéro une colonne de `x`. Remède : `x[:, 1].clone()` quand tu veux une copie indépendante.
> - **`.to()` qui ne copie pas** : `y = x.to(torch.float32)` sur un `x` déjà en float32 rend **`x` lui-même** ; écrire dans `y` modifie `x` (lab, étape B, cas j). Remède : `x.clone()`, ou `x.to(..., copy=True)`.
> - **`torch.from_numpy` partage la mémoire** du tableau NumPy (et garde son float64) ; `torch.tensor(a)` copie.

### Ce que coûte un tenseur non contigu

Les opérations sont plus rapides quand elles lisent la mémoire **dans l'ordre**. Le processeur ne lit pas un réel à la fois : il charge des **lignes de cache** (*cache lines*) de 64 octets, 16 réels float32 voisins. Lire dans l'ordre utilise les 16 ; lire avec un pas de 4096 éléments n'en utilise qu'un par ligne chargée, et le processeur attend la mémoire.

Trois conséquences, que l'étape C du lab te fait mesurer (fais tes prédictions avant d'ouvrir les chiffres) :
- mélanger deux dispositions coûte cher : dans `x + x.t()`, l'un des deux opérandes est forcément lu dans le désordre ;
- `contiguous()` est gratuit sur un tenseur déjà contigu (il rend le tenseur lui-même), et coûte une copie complète sinon ;
- le produit de matrices ne voit pas la transposition : les bibliothèques de calcul matriciel (BLAS, *Basic Linear Algebra Subprograms* ; ici MKL, *Math Kernel Library*, la bibliothèque d'Intel qu'utilise PyTorch sur les processeurs x86) savent multiplier une matrice transposée sans la recopier, en le leur indiquant.

<details><summary>Les mesures de référence (à ouvrir après l'étape C du lab)</summary>

Matrices 4096 × 4096 float32 de 64 Mio, 2 vCPU, médiane de trois lancements :

| Opération | Durée |
|---|---|
| `x + x` (deux tenseurs contigus) | 22,9 ms |
| `x + x.t()` (mêmes additions, deux dispositions mélangées) | 121,4 ms |
| les mêmes, dans un résultat déjà alloué (`torch.add(x, x, out=buf)`) | 3,6 ms et 106,5 ms |
| `x.clone()` (copie dans l'ordre) | 21,5 ms |
| `x.t().contiguous()` (copie qui transpose) | 56,6 ms |
| `x.contiguous()` (déjà contigu : aucun travail) | 0,12 µs |
| `a @ b` puis `a @ b.t()` (2048 × 2048) | 69,1 ms et 66,5 ms |

`x + x.t()` est 5,3 fois plus lent que `x + x`, et même 30 fois quand on retire le coût de l'allocation du résultat : sur les 22,9 ms de `x + x`, l'essentiel sert à obtenir 64 Mio de mémoire neuve (le système fournit des pages de mémoire à la première écriture), l'addition elle-même n'en prend que 3,6.

</details>

> 🏭 **En entreprise** — On ne rend pas tout contigu « au cas où » : chaque `contiguous()` inutile est une copie. On le fait juste avant ce qui l'exige (`view`, certains noyaux de calcul, l'export d'un modèle). Un **noyau de calcul** (*kernel*) est la fonction compilée qui exécute une opération sur le processeur ou le GPU (rien à voir avec le noyau du système d'exploitation de P01) ; certains n'acceptent que des tenseurs contigus et recopient les autres en silence. et on surveille les copies cachées quand la mémoire est juste. La disposition compte aussi pour les images : PyTorch range par défaut les images en NCHW (exemples, canaux, hauteur, largeur), et offre une disposition `channels_last` (NHWC en mémoire, avec la même forme) plus rapide pour les convolutions sur certains matériels (P09).

---

## §2 · Types numériques et appareils

*Exercices : P07.2, P07.16 (étape D).*

**Pourquoi.** Un modèle de 7 milliards de paramètres pèse 28 Go en float32, 14 Go en bfloat16, 7 Go en int8. Le type des nombres décide de la mémoire, de la vitesse, et parfois du résultat : une loss qui devient `inf`, un gradient qui s'annule, un compteur bloqué.

> 🔗 **Pont** — workbookIA ch. 5, section « Les arrondis et le choix du pas » : un float64 garde environ 16 chiffres significatifs ($\varepsilon \approx 2{,}2 \times 10^{-16}$) et chaque opération arrondit son résultat. Ch. 16, §16.4 : un paramètre float32 occupe 4 octets ; l'encadré 🕰️ de la fin du §16.5 présente la précision mixte en bfloat16. Ici, on mesure ce que changent les types courts.

> 💡 **Intuition** — Un nombre à virgule flottante, c'est une notation scientifique avec un nombre fixe de chiffres : $1{,}2345 \times 10^{3}$. Les bits de l'**exposant** fixent jusqu'où on peut aller (la plage) ; ceux de la **mantisse**, combien de chiffres on garde (la précision). bfloat16 et float16 ont tous deux 16 bits, répartis autrement. L'analogie s'arrête là : la machine compte en base 2.

> 📖 **Définition** — Les types courants du deep learning :
>
> | Type | Octets | Plage (plus grand nombre) | Précision ($\varepsilon$, l'écart entre 1 et le nombre suivant) |
> |---|---|---|---|
> | `torch.float64` | 8 | $1{,}8 \times 10^{308}$ | $2{,}2 \times 10^{-16}$ |
> | `torch.float32` (défaut) | 4 | $3{,}4 \times 10^{38}$ | $1{,}2 \times 10^{-7}$ |
> | `torch.bfloat16` | 2 | $3{,}4 \times 10^{38}$ | $7{,}8 \times 10^{-3}$ |
> | `torch.float16` | 2 | $65\,504$ | $9{,}8 \times 10^{-4}$ |
> | `torch.int8` | 1 | de −128 à 127 | entiers seulement |
>
> (Valeurs de `torch.finfo(dtype)` et `torch.iinfo(dtype)`.) bfloat16 (*brain floating point*, inventé chez Google) garde l'exposant de float32 et sacrifie la mantisse ; float16 (*half precision*, défini par la norme IEEE 754, celle qui fixe le format des nombres à virgule flottante sur tous les ordinateurs) fait l'inverse.

**Exemple minimal** (sorties réelles) :

Dans l'interpréteur Python (lancé par `python`, il affiche la valeur de chaque expression tapée après `>>>`) :

```text
>>> import torch
>>> f16, bf16 = torch.float16, torch.bfloat16
>>> torch.tensor(70000.0).to(f16), torch.tensor(70000.0).to(bf16)   # beyond float16's range
(tensor(inf, dtype=torch.float16), tensor(70144., dtype=torch.bfloat16))
>>> torch.tensor(1e-8).to(f16), torch.tensor(1e-8).to(bf16)         # a tiny gradient
(tensor(0., dtype=torch.float16), tensor(1.0012e-08, dtype=torch.bfloat16))
>>> torch.tensor(0.1).item(), torch.tensor(0.1, dtype=bf16).item(), torch.tensor(0.1, dtype=f16).item()
(0.10000000149011612, 0.10009765625, 0.0999755859375)
```

`.item()` rend la valeur d'un tenseur à un seul élément sous forme de nombre Python (ici, pour voir tous les chiffres que garde chaque type).

float16 **déborde** (*overflow*) vers `inf` au-delà de 65 504 ; en dessous de $6 \times 10^{-5}$ (son plus petit nombre « normal »), il perd peu à peu sa précision, et sous $3 \times 10^{-8}$ il **s'annule** (*underflow*) : un petit gradient disparaît. bfloat16 garde la plage, mais arrondit plus grossièrement : 70 000 devient 70 144.

**L'accumulation.** Ajouter 0,1 dix mille fois, une addition à la fois (lab, étape D) donne 999,903 en float32, mais **256** en float16 et **32** en bfloat16. Arrivé à 256, l'écart entre deux float16 voisins vaut 0,25 : ajouter 0,1 arrondit au même nombre, et le total ne bouge plus. C'est pourquoi on garde en float32 tout ce qui **accumule** : les sommes d'une réduction (PyTorch le fait en interne : `torch.full((10000,), 0.1).half().sum()` rend bien 1000), les poids mis à jour par l'optimiseur, la loss.

**Les règles de promotion.** Quand deux types se rencontrent, PyTorch choisit le type du résultat (sorties réelles) :

| Opération | Type du résultat |
|---|---|
| `int64 + float16` | float16 (un réel l'emporte sur un entier) |
| `float16 + 1.5` (un nombre Python) | float16 (un scalaire ne change pas la catégorie) |
| `float16 + torch.tensor(1.5)` (un tenseur à 0 dimension, float32) | float16 (idem) |
| `float16 + torch.ones(2)` (un vrai tenseur float32) | float32 (le plus large l'emporte) |
| `torch.tensor([1, 2])` | int64 ; `torch.tensor([1.0])` : float32 |
| `torch.arange(3) / 2` (division `/` d'entiers) | float32 (`/` rend toujours un réel, du type réel par défaut) ; `torch.arange(3) // 2` reste en int64 |

**Les entiers débordent en silence.** `torch.tensor(200).to(torch.int8)` donne −56 (le compte repart de −128), et `torch.tensor(-1.7).to(torch.int64)` donne −1 (troncature vers zéro). La **quantification** (P11) n'est donc jamais une simple conversion : on choisit une **échelle** (*scale*) $s$, on calcule $q = \text{arrondi}(x / s)$, borné à $[-128, 127]$, et on retrouve $\hat{x} = q \times s$ (pour des valeurs qui ne sont pas centrées sur 0, on ajoute un **point zéro**, *zero point* : l'entier qui représente le réel 0). Pour `[-1.0, -0.37, 0.0, 0.5, 0.92]` et $s = 1/127$ : `q = [-127, -47, 0, 64, 117]`, puis $\hat{x}$ = `[-1.0000, -0.3701, 0.0000, 0.5039, 0.9213]` (sortie réelle) : une erreur d'au plus $s / 2$.

**La vitesse dépend du processeur.** Sur CPU, un type court n'est rapide que si le processeur a des **instructions** pour lui : `avx512_bf16` et `amx_bf16` pour bfloat16, `avx512_fp16` pour float16, présentes sur les Xeon récents (génération Sapphire Rapids et suivantes). Sans elles, les bibliothèques de calcul convertissent, ou passent par du code générique : le type court devient **plus lent** que float32. Le Xeon E-2378G de ton homelab a l'AVX-512 et VNNI (*Vector Neural Network Instructions*, des instructions de produits d'entiers int8, utiles à la quantification, P11), mais aucune de ces trois-là : sur lui, le type rapide reste float32. Les erreurs, elles, ne dépendent pas du matériel : elles viennent de la précision du type. L'étape D du lab te fait prédire puis mesurer tout cela sur ta VM.

<details><summary>Les mesures de référence (à ouvrir après l'étape D du lab)</summary>

Produit de deux matrices 1024 × 1024, 2 vCPU :

| Type | Machine de génération (avec `avx512_bf16`, `amx_bf16`, `avx512_fp16`) | La même machine, ces instructions interdites | Erreur relative |
|---|---|---|---|
| float32 | 10,0 ms | 8,1 ms | $5{,}5 \times 10^{-7}$ |
| bfloat16 | 2,0 ms (5 fois plus vite) | 38,8 ms (5 fois plus lent) | $3{,}6 \times 10^{-3}$ |
| float16 | 8,1 ms | 3 435 ms (plus de 400 fois plus lent) | $5{,}1 \times 10^{-4}$ |

</details>

> 🚀 **GPU** — Sur la T4 de Kaggle (architecture Turing), float16 est rapide (ses *Tensor Cores*, des unités spécialisées dans les produits de matrices en types courts, le calculent), bfloat16 ne l'est pas (émulé) : on y entraîne en précision mixte float16, avec une mise à l'échelle de la loss contre l'annulation des petits gradients (P09). Les GPU récents (architecture Ampere et suivantes, comme la L4 de Colab Pro) calculent bfloat16 nativement : c'est le type de la précision mixte moderne, sans mise à l'échelle.

**Les appareils.** Chaque tenseur vit sur un **appareil** (*device*) : `cpu`, `cuda` (un GPU NVIDIA ; `cuda:0`, `cuda:1`… s'il y en a plusieurs), `mps` (les puces Apple). `x.to("cuda")` copie le tenseur vers le GPU ; `model.to(device)` y déplace tous ses paramètres et buffers. Une opération exige que ses opérandes soient sur le **même** appareil : sur GPU, l'erreur commence par `RuntimeError: Expected all tensors to be on the same device` (à reconnaître sur Kaggle, en P09). Le code portable choisit l'appareil une fois :

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

> ⚠️ **Pièges** —
> - **float16 sur un CPU qui ne le calcule pas** : parfois des centaines de fois plus lent. Vérifie les instructions du processeur avant de croire qu'un type court accélère : `grep -o -w -E 'avx512_bf16|amx_bf16|avx512_fp16' /proc/cpuinfo | sort -u` (`-E` : une expression régulière, où `|` veut dire « ou » ; `-o` : n'afficher que le mot trouvé ; `-w` : des mots entiers ; `sort -u` : trier et supprimer les doublons, une ligne par cœur sinon) n'affiche rien sur un processeur qui n'en a aucune.
> - **Accumuler en float16 ou bfloat16** : un compteur ou une somme bloqués, une loss fausse. Remède : accumuler en float32.
> - **Un `inf` qui apparaît en float16** : une activation ou une loss au-delà de 65 504. Remède : bfloat16 si le matériel le permet, ou la précision mixte avec mise à l'échelle (P09).
> - **`torch.from_numpy` sur un tableau float64** : un tenseur float64, deux fois plus lourd et plus lent, qui contamine les calculs suivants. Remède : `.float()`.

> 🏭 **En entreprise** — L'entraînement se fait en précision mixte (bfloat16 sur les GPU récents) avec des poids maîtres en float32 ; le service se fait en float32, bfloat16 ou int8 selon le matériel, mesuré, et la précision du modèle quantifié est vérifiée sur un jeu de test avant tout déploiement (P11). Un recruteur attend que tu saches dire pourquoi bfloat16 évite les débordements de float16, et ce que coûte un modèle en mémoire.

---

## §3 · L'autograd : un graphe construit en calculant

*Exercices : P07.3, P07.4, P07.13, P07.14, P07.16 (étape E), P07.19.*

**Pourquoi.** Tu sais que `loss.backward()` remplit les `.grad` et qu'il faut `zero_grad()` avant chaque passe arrière (ch. 20). Mais pourquoi le gradient d'un tenseur intermédiaire vaut-il `None` ? pourquoi un second `backward()` plante-t-il ? pourquoi une division `e /= s` casse-t-elle tout ? Ces questions reviennent dès qu'on écrit autre chose que la boucle standard.

> 🔗 **Pont** — workbookIA ch. 18, §18.15 : ton micro-autograd enregistre chaque opération dans un **graphe de calcul**, range ses nœuds dans un ordre topologique, puis appelle les fonctions de retour dans l'ordre **inverse**, en **ajoutant** (`+=`) les contributions. Ch. 20, §20.9 : les feuilles, l'accumulation, `no_grad`, `detach`. workbookMaths M18, §4 : le **mode inverse** propage des adjoints de la sortie vers les entrées ; §5 : il coûte quelques passes avant, quel que soit le nombre de paramètres. PyTorch fait exactement cela, sur des tenseurs entiers.

> 💡 **Intuition** — Pendant la passe avant, PyTorch tient un **carnet de route** : à chaque opération, il note « j'ai multiplié ceci par cela » et met de côté ce qu'il faudra pour revenir (les opérandes, ou le résultat). `backward()` relit le carnet de la fin au début, puis le jette. L'analogie s'arrête là : le carnet est un graphe, pas une liste, et plusieurs chemins peuvent mener au même nœud.

> 📖 **Définition** — Tout tenseur qui ne sort pas d'une opération enregistrée par l'autograd (un tenseur créé par l'utilisateur : des données, ou un paramètre avec `requires_grad=True`) est une **feuille** (*leaf*) du graphe ; seules les feuilles qui demandent un gradient en recevront un. Chaque opération faite avec lui crée un tenseur dont l'attribut **`grad_fn`** désigne le **nœud** de l'opération (`MulBackward0`, `SumBackward0`…) ; `grad_fn.next_functions` mène aux nœuds précédents, jusqu'aux nœuds `AccumulateGrad`, qui écrivent dans le `.grad` des feuilles. Le graphe est **dynamique** : il est reconstruit à chaque passe avant, en suivant le code Python réellement exécuté (les `if` et les boucles compris).

**Exemple minimal** (sortie réelle) :

```python
w = torch.tensor([2.0, -1.0], requires_grad=True)  # a leaf (a "parameter")
x = torch.tensor([3.0, 4.0])  # data: no gradient needed
z = w * x
loss = (z.relu() ** 2).sum()
print(loss.grad_fn, loss.grad_fn.next_functions)
print(z.grad_fn.next_functions)
print(w.is_leaf, x.is_leaf, z.is_leaf, x.requires_grad, z.requires_grad)
loss.backward()
print(w.grad)
```

```text
<SumBackward0 object at 0x…> ((<PowBackward0 object at 0x…>, 0),)
((<AccumulateGrad object at 0x…>, 0), (None, 0))
True True False False True
tensor([36.,  0.])
```

- On remonte de la somme à la puissance, puis (non affiché) à la ReLU et au produit. Le produit a deux entrées : `w`, qui mène à un `AccumulateGrad`, et `x`, qui mène à `None` (pas de gradient à calculer).
- `x` est une feuille aussi (créée par l'utilisateur), mais sans `requires_grad` ; `z` hérite de `requires_grad=True` parce qu'une de ses entrées l'avait.
- $\frac{\partial L}{\partial w_0} = 2 z_0 x_0 = 2 \times 6 \times 3 = 36$ ; pour $w_1$, la ReLU coupe ($z_1 = -4$) : 0.

**Seules les feuilles reçoivent un `.grad`.** Après `backward()`, `z.grad` vaut `None`, avec un avertissement : `UserWarning: The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. Its .grad attribute won't be populated during autograd.backward(). If you indeed want the .grad field to be populated for a non-leaf Tensor, use .retain_grad() on the non-leaf Tensor.` Garder tous les gradients intermédiaires coûterait de la mémoire pour rien ; `z.retain_grad()` avant `backward()` le demande pour un tenseur précis (ici, `z.grad` vaut alors `tensor([12., 0.])`), et un hook (§5) l'observe sans le garder.

**Le graphe est libéré après `backward()`.** Les valeurs mises de côté sont effacées dès qu'elles ont servi. Un second `backward()` sur le même graphe échoue :

```text
RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
```

On a rarement besoin de `retain_graph=True` : refaire la passe avant est la règle (une boucle d'entraînement le fait à chaque pas).

**Les gradients s'accumulent.** `backward()` **ajoute** au `.grad` existant. Deux `backward()` (avec `retain_graph=True`) donnent `w.grad = [72, 0]`, le double. C'est voulu : un paramètre utilisé deux fois reçoit la somme de ses contributions (ch. 18, §18.15), et l'**accumulation de gradients** sur plusieurs mini-batches simule un batch plus grand (P08, P09). Mais dans une boucle, il faut remettre à zéro avant chaque passe arrière : `optimizer.zero_grad()` met les `.grad` à `None` (le défaut depuis PyTorch 2.0, plutôt qu'à 0 : moins d'écritures, et une erreur visible si l'on lit un gradient jamais calculé). Oublier cette ligne fait une erreur silencieuse : le modèle oscille ou diverge (🐛 P07.14).

**Un `backward()` sur un tenseur non scalaire.** `(w * 2).backward()` refuse : `RuntimeError: grad can be implicitly created only for scalar outputs`. Le mode inverse calcule un **produit vecteur-jacobienne** (M18, §4, « Le lien avec M17 » ; M17, §5) : il faut lui donner le vecteur, le « gradient amont », `(w * 2).backward(torch.tensor([1.0, 10.0]))` (ici, `w.grad` vaut `[2., 20.]`).

### Couper le graphe : `no_grad`, `inference_mode`, `detach`

| Outil | Ce qu'il fait | Quand |
|---|---|---|
| `with torch.no_grad():` | aucune opération n'est enregistrée ; les résultats ont `requires_grad=False` | évaluation, mise à jour manuelle de poids, statistiques |
| `with torch.inference_mode():` | comme `no_grad`, et les tenseurs créés sont des **tenseurs d'inférence**, que l'autograd refusera plus tard | service d'un modèle (P06), quand rien ne repassera par l'autograd |
| `t.detach()` | un tenseur sorti du graphe, qui **partage la mémoire** de `t` | garder une valeur pour l'afficher, la journaliser, la comparer |

Ce que cela change : avec l'autograd actif, chaque opération garde ce qu'il lui faudra pour la passe arrière (ses entrées ou son résultat), et cette mémoire croît avec la taille du lot ; sous `no_grad`, rien n'est gardé. L'étape E du lab mesure les deux effets possibles, mémoire et temps, sur un réseau dense : prédis lequel compte le plus avant de l'ouvrir. `inference_mode` économise en plus un peu de travail de suivi par tenseur, au prix d'une contrainte (sortie réelle) :

```text
RuntimeError: Inference tensors cannot be saved for backward. Please do not use Tensors created in inference mode in computation tracked by autograd. To work around this, you can make a clone to get a normal tensor and use it in autograd, or use `torch.no_grad()` instead of `torch.inference_mode()`.
```

> ⚠️ **Piège : `detach` n'est pas une copie** — `q = p * p`, `d = q.detach()`, `d.zero_()` : `q` vaut maintenant `tensor([0., 0.], grad_fn=<MulBackward0>)`, sans aucune erreur (sortie réelle). Remède : `t.detach().clone()` pour garder une valeur indépendante.

### Les opérations en place et le compteur de versions

Une **opération en place** (*in-place*) modifie un tenseur au lieu d'en créer un nouveau : les méthodes terminées par `_` (`add_`, `mul_`, `relu_`, `zero_`), les affectations composées sur un tenseur (`e /= s`, `h += 1`), et les affectations indexées (`g[g < 0.5] = 0`). Elles économisent de la mémoire, mais l'autograd a peut-être mis de côté la valeur qu'elles écrasent : `exp`, `sigmoid` et `tanh` gardent leur **résultat**, parce que leur dérivée s'en déduit ($\exp' = \exp$, $\sigma' = \sigma(1 - \sigma)$).

> 📖 **Définition** — Chaque tenseur a un **compteur de versions** (`t._version`), augmenté de 1 à chaque modification en place. L'autograd note la version de chaque tenseur qu'il met de côté ; s'il la trouve changée au moment de la passe arrière, il refuse de calculer un gradient faux.

```python
a = torch.tensor([1.0, 2.0], requires_grad=True)
b = a.sigmoid()  # sigmoid saves its output b (version 0)
b.mul_(2)  # in place: b is now at version 1
b.sum().backward()
```

```text
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]], which is output 0 of SigmoidBackward0, is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False).
```

Le message dit tout : un tenseur de forme `[2]`, **résultat** de `SigmoidBackward0`, a été modifié. Le remède est d'écrire l'opération hors place (`b = b * 2`). `torch.autograd.set_detect_anomaly(True)` montre, en plus, la ligne de la passe avant qui a créé le nœud fautif (lent : pour déboguer seulement). Une opération en place n'est pas toujours fautive : `h = a * 3` puis `h += 1` marche, car le produit par une constante n'a rien gardé de `h`. Et sur une feuille qui demande un gradient, PyTorch refuse tout de suite : `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.` (pour modifier un paramètre à la main : sous `torch.no_grad()`).

> ⚠️ **Pièges** —
> - **Le gradient d'un tenseur intermédiaire vaut `None`** : seules les feuilles reçoivent un `.grad`. Remède : `retain_grad()`, ou un hook (§5).
> - **Un `zero_grad()` oublié** : aucune erreur, des gradients qui s'additionnent d'un pas à l'autre ; la loss oscille ou diverge. Remède : `optimizer.zero_grad()` à chaque pas (🐛 P07.14).
> - **Une affectation indexée sur le résultat d'une sigmoïde** (`g[mask] = 0`) : c'est une opération en place, l'erreur ci-dessus apparaît au `backward()`. Remède : `g * mask` ou `torch.where` (🐛 P07.13).
> - **Confondre `model.eval()` et `torch.no_grad()`** : l'un change le comportement des couches (dropout, batchnorm, §6), l'autre coupe l'autograd. Pour évaluer : les deux.

> 🏭 **En entreprise** — Un service de prédiction tourne sous `inference_mode` (ou `no_grad`) avec le modèle en `eval()` ; la mémoire de l'entraînement se dimensionne d'abord par les activations gardées (P09 : le *gradient checkpointing* en échange contre du calcul). Le message du compteur de versions fait partie des erreurs que tout ingénieur PyTorch doit savoir lire sans chercher.

---

## §4 · Une opération sur mesure, vérifiée par `gradcheck`

*Exercices : P07.8, P07.12, P07.18.*

**Pourquoi.** L'autograd sait dériver toute composition d'opérations PyTorch. On écrit parfois soi-même la passe arrière : pour **économiser de la mémoire** (ne garder que l'entrée, et recalculer le reste), pour une opération **plus stable** numériquement que sa composition, pour appeler du code **hors de PyTorch** (une bibliothèque C, un noyau de calcul GPU écrit à la main en P19), ou pour imposer un **gradient choisi**, comme l'estimateur *straight-through* plus bas. Une passe arrière écrite à la main contient souvent une erreur : il faut la vérifier.

> 🔗 **Pont** — workbookIA ch. 18, §18.14 : on vérifie un gradient par **différences finies centrées**, $\frac{f(x + \varepsilon) - f(x - \varepsilon)}{2\varepsilon}$, en float64, avec une erreur relative ; le paragraphe se termine sur l'équivalent de PyTorch, `torch.autograd.gradcheck`. Ch. 17, §17.6 : SiLU, $z\,\sigma(z)$, l'activation des Transformers récents.

> 💡 **Intuition** — Une `Function`, c'est une boîte noire que tu ajoutes au carnet de route de l'autograd : tu lui dis quoi faire à l'aller, quoi mettre de côté, et comment revenir. L'autograd ne regarde pas dedans : si ton retour est faux, il calculera de faux gradients sans broncher. L'analogie s'arrête là : `gradcheck` peut, lui, ouvrir la boîte.

> 📖 **Définition** — Une **`torch.autograd.Function`** est une classe avec deux **méthodes statiques** (marquées `@staticmethod` : des méthodes qui ne reçoivent pas `self` et s'appellent sur la classe elle-même) : `forward(ctx, *inputs)` calcule la sortie et met de côté, avec `ctx.save_for_backward(...)`, ce dont la passe arrière aura besoin ; `backward(ctx, grad_output)` reçoit le gradient de la loss par rapport à la sortie et rend celui par rapport à **chaque entrée** (un produit vecteur-jacobienne, ou `None` pour une entrée non différentiable). On l'appelle avec `MaFonction.apply(x)`, jamais en l'instanciant.

**Exemple minimal** (sortie réelle) :

```python
class MyExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = x.exp()
        ctx.save_for_backward(y)  # exp' = exp: keeping the output is enough
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (y,) = ctx.saved_tensors
        return grad_output * y  # chain rule: dL/dx = dL/dy * dy/dx


x = torch.randn(4, dtype=torch.float64, requires_grad=True)
print(torch.autograd.gradcheck(MyExp.apply, (x,)))
print(MyExp.apply(x).grad_fn)
```

```text
True
<torch.autograd.function.MyExpBackward object at 0x…>
```

La sortie a un nœud `MyExpBackward` : l'autograd appellera ta méthode `backward` à la passe arrière.

**Comment vérifier : `gradcheck`.** `torch.autograd.gradcheck(f, inputs)` calcule la jacobienne de `f` deux fois, par ta passe arrière (« analytique ») et par différences finies (« numérique »), et les compare. Avec une passe arrière fausse de 1 % (sortie réelle, extrait) :

```text
torch.autograd.gradcheck.GradcheckError: Jacobian mismatch for output 0 with respect to input 0,
numerical:tensor([[7.2811, 0.0000, 0.0000, 0.0000],
        [0.0000, 1.9826, 0.0000, 0.0000], …
analytical:tensor([[7.3540, 0.0000, 0.0000, 0.0000],
        [0.0000, 2.0025, 0.0000, 0.0000], …
```

Trois règles : des entrées en **float64** (en float32, l'arrondi domine les différences finies : `gradcheck` avertit `Input #0 requires gradient and is not a double precision floating point or complex. This check will likely fail…`, puis échoue même sur une `Function` juste) ; des points d'entrée **loin des coudes** (une ReLU en 0, un arrondi : la dérivée n'y existe pas) ; et `raise_exception=False` pour obtenir `True` ou `False` au lieu d'une exception. Ses tolérances par défaut sont `eps=1e-6` et `atol=1e-5` ; `gradgradcheck` vérifie de même les dérivées secondes.

> 🕰️ **Mise à jour** — **Avant** : `forward` recevait toujours `ctx`. · **Aujourd'hui** (depuis PyTorch 2.0) : une seconde écriture sépare le calcul de la mise de côté : `forward(x)` sans `ctx`, puis `setup_context(ctx, inputs, output)` ; elle est exigée pour combiner une `Function` avec `torch.func`, le module de PyTorch qui transforme des fonctions (par exemple `vmap`, qui applique une fonction à tout un lot sans boucle, et `grad`, qui rend la fonction gradient ; P13 y revient avec JAX). · **Faut-il encore apprendre l'ancienne ?** Oui : c'est la plus répandue dans le code existant, et les deux marchent avec `apply` et `gradcheck`. · *Source* : [documentation de PyTorch, « Extending PyTorch »](https://docs.pytorch.org/docs/2.11/notes/extending.html).

### L'estimateur *straight-through*

**Pourquoi.** Pour qu'un réseau apprenne à vivre avec des poids **arrondis** (la quantification, P11), il faudrait dériver à travers `round`. Or sa dérivée vaut 0 partout (et n'existe pas aux demi-entiers) : `torch.round(v).sum().backward()` donne `v.grad = [0., 0., 0.]`, et rien n'apprend.

> 📖 **Définition** — L'**estimateur straight-through** (*straight-through estimator*, STE, Bengio et al., 2013) applique à l'aller une opération à gradient nul (un arrondi, un signe) et fait comme si c'était l'identité au retour : le gradient passe **tel quel**, parfois limité à une zone utile. Ce gradient est faux au sens mathématique, mais utile : il dit dans quel sens bouger la valeur continue cachée derrière l'opération.

Exemple : les réseaux **binaires** remplacent les poids par leur signe, $\pm 1$. Le STE classique laisse passer le gradient là où $|x| \le 1$, et le coupe ailleurs (sortie réelle) :

```python
class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.sign(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * (x.abs() <= 1)  # straight through, inside [-1, 1] only


v = torch.tensor([-2.0, -0.5, 0.3, 1.5], requires_grad=True)
out = SignSTE.apply(v)
out.sum().backward()
print(out, v.grad)
```

```text
tensor([-1., -1.,  1.,  1.], grad_fn=<SignSTEBackward>) tensor([0., 1., 1., 0.])
```

Avec `torch.sign` directement, `v.grad` vaudrait `[0., 0., 0., 0.]`. Une astuce courante écrit un STE **sans** `Function`, en une ligne : `x + (f(x) - x).detach()` a pour valeur $f(x)$, mais la partie détachée ne compte pas pour l'autograd, qui ne voit que `x` : le gradient passe tel quel (sans limite de zone). Le kata P07.12 te fait écrire les deux versions pour l'arrondi. Attention : `torch.round` arrondit les demi-entiers au **pair** le plus proche (`round(0.5) = 0`, `round(1.5) = 2`, `round(2.5) = 2`), comme NumPy.

> ⚠️ **Pièges** —
> - **`gradcheck` en float32** : faux échecs. Remède : float64.
> - **Oublier de multiplier par `grad_output`** dans `backward` : le gradient est juste pour une loss égale à la sortie, faux partout ailleurs. `gradcheck` l'attrape.
> - **Garder trop de choses avec `save_for_backward`** : la mémoire qu'on voulait économiser. Et ne range pas un tenseur dans un attribut de `ctx` (`ctx.y = y`) : il resterait en mémoire aussi longtemps que le graphe et échapperait au compteur de versions (§3) ; les attributs de `ctx` sont pour les nombres et les options.
> - **Instancier la Function** (`MyExp()(x)`) au lieu de `MyExp.apply(x)` : PyTorch refuse, avec un message trompeur, `RuntimeError: Legacy autograd function with non-static forward method is deprecated.` (précédé d'un avertissement plus clair : `should not be instantiated`). Remède : `MyExp.apply(x)`.

> 🏭 **En entreprise** — Les `Function` sur mesure vivent dans les bibliothèques d'opérations optimisées (attention, quantification, noyaux de calcul GPU) et se testent toujours par `gradcheck` dans la CI (l'intégration continue, P02 §9). Depuis PyTorch 2.4, `torch.library.custom_op` est l'autre façon d'enregistrer une opération, compatible avec `torch.compile` (P09) ; le principe de la passe arrière ne change pas.

---

## §5 · Les hooks : regarder dans un modèle sans le modifier

*Exercices : P07.5, P07.10, P07.16 (étape F).*

**Pourquoi.** Pour comprendre pourquoi un réseau n'apprend pas, il faut voir ses activations et ses gradients couche par couche : des ReLU toutes à zéro, des gradients qui s'évanouissent, un NaN qui apparaît. Modifier le `forward` de chaque modèle pour y ajouter des `print` est fastidieux et dangereux. Les hooks s'accrochent de l'extérieur.

> 🔗 **Pont** — workbookIA ch. 20, §20.9 : on appelle `model(x)` et jamais `model.forward(x)`, parce que `__call__` exécute aussi les hooks. Ch. 16, §16.5 : diagnostiquer l'évanouissement et l'explosion des activations, couche par couche ; les hooks sont l'outil qui le fait sur n'importe quel modèle PyTorch.

> 💡 **Intuition** — Un hook, c'est un capteur posé sur une canalisation : l'eau passe, le capteur la mesure, et peut même la filtrer. On le visse, on le dévisse. L'analogie s'arrête là : un hook qui modifie ce qui passe change vraiment le calcul.

> 📖 **Définition** — Un **hook** est une fonction que PyTorch appelle à un moment précis du calcul. Chaque `register_…_hook` rend une **poignée** (*handle*) dont `handle.remove()` retire le hook.
>
> | Hook | Appelé | Reçoit | Peut rendre |
> |---|---|---|---|
> | `tensor.register_hook(f)` | quand le gradient de ce tenseur est calculé | le gradient | un gradient de remplacement |
> | `module.register_forward_pre_hook(f)` | avant le `forward` du module | `(module, inputs)` | de nouvelles entrées |
> | `module.register_forward_hook(f)` | après le `forward` | `(module, inputs, output)` | une nouvelle sortie |
> | `module.register_full_backward_hook(f)` | pendant la passe arrière du module | `(module, grad_input, grad_output)` | de nouveaux `grad_input` |

**Exemple minimal : capturer des activations** (sortie réelle) :

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.BatchNorm1d(8), nn.Linear(8, 2))
acts = {}


def save(name):
    def hook(module, inputs, output):
        acts[name] = output.detach()  # out of the graph: we only look

    return hook


handles = [
    m.register_forward_hook(save(n)) for n, m in model.named_modules() if isinstance(m, nn.Linear)
]
model(torch.randn(5, 4))
print({k: tuple(v.shape) for k, v in acts.items()})
for h in handles:
    h.remove()
print(model[0]._forward_hooks)
```

```text
{'0': (5, 8), '3': (5, 2)}
OrderedDict()
```

`named_modules()` parcourt le modèle et ses sous-modules avec leurs noms (`'0'`, `'3'`, ou `'encoder.fc1'` dans un modèle imbriqué). La fonction `save(name)` fabrique un hook qui « se souvient » de son nom (une fermeture, ch. 18, §18.15). Après `remove()`, plus aucun hook : `_forward_hooks` (un attribut interne, pour vérifier) est vide.

**Un hook sur un tenseur : voir passer un gradient**, même celui d'un tenseur intermédiaire, sans `retain_grad` (sortie réelle) :

```python
u = torch.tensor([1.0, 2.0], requires_grad=True)
v = u * 3
v.register_hook(lambda g: print("grad reaching v:", g))
(v**2).sum().backward()
print(u.grad)
```

```text
grad reaching v: tensor([ 6., 12.])
tensor([18., 36.])
```

Un hook qui **rend** une valeur la substitue au gradient : avec `w.register_hook(lambda g: g * 10)`, le gradient de `w` est multiplié par 10. C'est ainsi qu'on peut écrêter (*clip*) un gradient tenseur par tenseur, ou le mettre à zéro pour geler une partie d'un paramètre.

**Comment vérifier.** Un hook oublié continue de tourner à chaque passe : il ralentit, garde des tenseurs en mémoire, ou modifie le calcul longtemps après. Vérifie que tes hooks sont retirés (`module._forward_hooks` vide), et range-les dans un **gestionnaire de contexte** : c'est le kata P07.10.

> 🧩 **Le minimum à savoir — écrire un gestionnaire de contexte** — Un **gestionnaire de contexte** (*context manager*) est un objet qu'on utilise avec `with` (comme `open`, ch. 0A). Python appelle sa méthode `__enter__()` à l'entrée du bloc : ce qu'elle rend est la valeur liée par `as` (souvent `self`). À la sortie du bloc, **même après une exception**, Python appelle `__exit__(exc_type, exc, tb)` : les trois arguments décrivent l'exception (ou valent `None` s'il n'y en a pas). Si `__exit__` rend `None` (le cas d'une méthode sans `return`), l'exception continue sa route ; si elle rend `True`, elle est **avalée**, ce qu'on ne veut presque jamais.
> ```python
> class Timer:
>     def __enter__(self):
>         self.start = time.perf_counter()
>         return self                        # bound by "as"
>
>     def __exit__(self, exc_type, exc, tb):  # always called, even after an exception
>         self.seconds = time.perf_counter() - self.start
>
> with Timer() as t:
>     model(x)
> print(t.seconds)
> ```
> (P06 utilisait la forme courte, une fonction décorée par `@asynccontextmanager` : même principe.)

> ⚠️ **Pièges** —
> - **Garder la sortie sans `detach()`** : tout le graphe de la passe avant reste en mémoire tant que tu gardes le tenseur. Remède : `output.detach()`.
> - **Garder `detach()` sans `clone()` avant une couche en place** : un `nn.ReLU(inplace=True)` qui suit modifie le stockage que tu crois avoir gardé (la sortie de la `Linear` devient celle de la ReLU). Remède : `output.detach().clone()` (kata P07.10).
> - **Ne jamais retirer ses hooks** : mémoire qui grimpe, calcul ralenti, résultats modifiés. Remède : les poignées, et `with`.
> - **`register_backward_hook`** (sans `full_`) : l'ancienne version, dépréciée, qui donnait des gradients faux sur les modules à plusieurs opérations. Remède : `register_full_backward_hook`.

> 🏭 **En entreprise** — Les hooks servent à extraire des représentations d'un modèle pré-entraîné (les *features* d'une couche, pour un autre modèle), à surveiller les normes des gradients et des activations pendant un entraînement long (les journaliser dans MLflow, P08), à traquer le premier NaN, et ils sont le mécanisme sous-jacent de nombreuses bibliothèques (élagage, quantification, interprétabilité). Retirer ses hooks fait partie des bonnes pratiques qu'on vérifie en revue de code.

---

## §6 · `nn.Module` de l'intérieur

*Exercices : P07.6, P07.9, P07.11, P07.16 (étape F), P07.19.*

**Pourquoi.** Tu sais écrire un module (ch. 20). Mais qu'est-ce qui finit dans `model.parameters()` ? Pourquoi les statistiques d'une batchnorm sont-elles sauvegardées alors qu'elles ne sont pas apprises ? Pourquoi un `load_state_dict` échoue-t-il après un changement de code ? Comprendre l'intérieur d'un module, c'est comprendre la sauvegarde, la reprise, l'export et le gel de couches.

> 🔗 **Pont** — workbookIA ch. 20, §20.9 : un `nn.Module` crée ses couches comme attributs dans `__init__` ; `model.parameters()` les parcourt ; `state_dict()` contient les paramètres **et les buffers** ; `model.train()` et `model.eval()` changent le mode du dropout et de la batchnorm. Ch. 16, §16.4 : un réseau dense a $P = \sum_\ell (n_{\ell-1} n_\ell + n_\ell)$ paramètres ; §16.4.1 : pourquoi l'initialisation compte.

> 💡 **Intuition** — Un module, c'est une machine dans un atelier : ses **réglages** appris (les paramètres), ses **compteurs** qui tournent tout seuls (les buffers : un compteur kilométrique n'est pas un réglage, mais on veut le retrouver après un déménagement), ses **sous-machines** (les sous-modules), et un interrupteur « en production / à l'essai » (`train` et `eval`). L'analogie s'arrête là : chaque sous-machine a son propre interrupteur, que `model.eval()` actionne pour toutes à la fois.

> 📖 **Définition** — Un `nn.Module` range dans trois dictionnaires internes ce qu'on lui affecte :
> - **`_parameters`** : les `nn.Parameter` (un tenseur avec `requires_grad=True`, que l'optimiseur met à jour) ;
> - **`_buffers`** : les tenseurs enregistrés par `self.register_buffer(nom, tenseur)` : de l'**état non appris**, déplacé par `.to()` et sauvegardé dans `state_dict()` (sauf avec `persistent=False`) ;
> - **`_modules`** : les sous-modules.
>
> Un tenseur ordinaire affecté en attribut (`self.scale = torch.ones(3)`) n'est **rien de tout cela** : ni appris, ni sauvegardé, ni déplacé par `.to()`.

**Exemple minimal** (sortie réelle) :

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.BatchNorm1d(8), nn.Linear(8, 2))
for name, p in model.named_parameters():
    print("param ", name, tuple(p.shape))
for name, b in model.named_buffers():
    print("buffer", name, tuple(b.shape), b.dtype)
print(list(model.state_dict().keys()))
print(sum(p.numel() for p in model.parameters()))
```

```text
param  0.weight (8, 4)
param  0.bias (8,)
param  2.weight (8,)
param  2.bias (8,)
param  3.weight (2, 8)
param  3.bias (2,)
buffer 2.running_mean (8,) torch.float32
buffer 2.running_var (8,) torch.float32
buffer 2.num_batches_tracked () torch.int64
['0.weight', '0.bias', '2.weight', '2.bias', '2.running_mean', '2.running_var', '2.num_batches_tracked', '3.weight', '3.bias']
74
```

Les noms suivent l'arborescence (`2.running_mean` : le buffer `running_mean` du sous-module `2`). La batchnorm a deux paramètres appris (son échelle et son décalage) et trois buffers ; 74 paramètres en tout : $4 \times 8 + 8 + 8 + 8 + 8 \times 2 + 2$.

**Buffers, attributs et `.to()`** (sortie réelle) :

```python
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(3))
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("cache", torch.ones(3), persistent=False)
        self.scale = torch.ones(3)  # a plain attribute


m = M().to(torch.float64)
print(list(m.state_dict()), m.w.dtype, m.mean.dtype, m.scale.dtype)
```

```text
['w', 'mean'] torch.float64 torch.float64 torch.float32
```

`cache` (non persistant) n'est pas sauvegardé ; `scale` n'a pas suivi la conversion en float64 : sur GPU, il serait resté sur le CPU, et la première opération qui le mélange aux autres échouerait.

**`state_dict` et `load_state_dict`.** Le `state_dict` est un dictionnaire ordonné nom → tenseur : c'est ce qu'on sauvegarde (`torch.save(model.state_dict(), "model.pt")`, ch. 20). Recharger exige les **mêmes noms et formes** (sorties réelles) :

```text
>>> nn.Linear(4, 2).load_state_dict({"weight": torch.zeros(2, 4)})
RuntimeError: Error(s) in loading state_dict for Linear:
	Missing key(s) in state_dict: "bias".
>>> nn.Linear(4, 2).load_state_dict({"weight": torch.zeros(3, 4), "bias": torch.zeros(2)})
RuntimeError: Error(s) in loading state_dict for Linear:
	size mismatch for weight: copying a param with shape torch.Size([3, 4]) from checkpoint, the shape in current model is torch.Size([2, 4]).
```

`strict=False` charge ce qui correspond et **rend** la liste du reste (`_IncompatibleKeys(missing_keys=['bias'], unexpected_keys=[])`) : utile pour reprendre une partie d'un modèle pré-entraîné, dangereux si on ne lit pas cette liste.

**`train()` et `eval()`.** Chaque module a un drapeau `self.training`. `model.train()` et `model.eval()` le mettent à `True` ou `False` **récursivement** dans tous les sous-modules ; c'est tout ce qu'ils font. Les couches qui le lisent changent de comportement : le dropout s'éteint en `eval`, la batchnorm normalise avec ses buffers au lieu des statistiques du lot (et cesse de les mettre à jour). Le kata P07.9 te fait écrire un module de ce genre.

**L'initialisation.** Une `nn.Linear(n_in, n_out)` tire ses poids uniformément dans $[-1/\sqrt{n_{in}}, 1/\sqrt{n_{in}}]$ (pour `nn.Linear(100, 10)`, tous les poids tirés restent sous la borne $1/\sqrt{100} = 0{,}1$ ; le plus grand vaut par exemple 0,09998). Pour en choisir une autre, `model.apply(f)` appelle `f` sur chaque sous-module :

```python
def init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")  # suited to ReLU networks
        nn.init.zeros_(m.bias)


model.apply(init)
```

Les fonctions de `nn.init` modifient en place (le `_` final) sans enregistrer d'opération dans le graphe.

**Geler et compter.** `model[0].requires_grad_(False)` **gèle** une couche : ses paramètres ne reçoivent plus de gradient (l'optimiseur ne les bouge plus). Compter les paramètres demande un peu de soin : un paramètre **partagé** (le même objet utilisé par deux couches, comme les poids liés de l'entrée et de la sortie d'un modèle de langage) ne compte qu'une fois. `model.parameters()` ne rend chaque paramètre qu'une fois : pour `nn.Sequential(lin, nn.ReLU(), lin)`, avec `lin = nn.Linear(3, 3)`, il rend 2 tenseurs (12 nombres), alors que `state_dict()` a 4 entrées (`0.weight`, `0.bias`, `2.weight`, `2.bias`).

> ⚠️ **Pièges** —
> - **Un tenseur d'état en simple attribut** : pas sauvegardé, pas déplacé par `.to()`. Remède : `register_buffer`.
> - **Une liste Python de couches** (`self.layers = [nn.Linear(…), …]`) : ses couches ne sont pas enregistrées, leurs paramètres n'apparaissent pas dans `parameters()`, l'optimiseur ne les voit pas. Remède : `nn.ModuleList` (et `nn.ParameterList` pour des paramètres).
> - **Évaluer sans `model.eval()`** : dropout actif, batchnorm qui se met à jour sur les données d'évaluation (ch. 20, §20.9).
> - **Un `load_state_dict(strict=False)` qui ne charge rien** : des noms préfixés différemment (`module.` après un entraînement distribué, P10), une liste `missing_keys` complète, et un modèle resté aléatoire. Remède : lire les clés manquantes.

> 🏭 **En entreprise** — On compte les paramètres (entraînables et totaux) et la taille en mémoire de tout modèle qu'on présente, on sauvegarde des `state_dict` (jamais le module entier par `pickle`, P06), et on vérifie les clés au rechargement. Geler l'essentiel d'un réseau pré-entraîné et n'entraîner que la fin (le *fine-tuning*, PJ2) commence par `requires_grad_(False)`.

---

## Les pièges classiques

| Symptôme | Cause | Remède |
|---|---|---|
| `view size is not compatible with input tensor's size and stride` | `view` sur un tenseur non contigu (transposé) | `reshape`, ou `contiguous().view(...)` (§1) |
| une écriture dans un résultat modifie aussi l'original | c'était une vue (tranche, `t()`, `detach`, `.to()` sans changement) | `clone()` (§1, §3) |
| `more than one element of the written-to tensor refers to a single memory location` | écriture en place dans une vue étendue (`expand`) | `clone()` d'abord (§1) |
| une opération plusieurs fois plus lente que prévu | opérandes de dispositions différentes (non contigus) | `contiguous()` une fois, au bon endroit (§1) |
| `inf` ou `0` inattendus en float16 | débordement au-delà de 65 504, annulation sous $3 \times 10^{-8}$ | bfloat16, ou précision mixte avec mise à l'échelle (§2) |
| une somme ou un compteur bloqués | accumulation en float16 ou bfloat16 | accumuler en float32 (§2) |
| float16 ou bfloat16 bien plus lents que float32 sur CPU | pas d'instructions natives pour ces types | rester en float32 (§2) |
| `Expected all tensors to be on the same device` | tenseurs sur des appareils différents | `.to(device)` pour le modèle et les données (§2) |
| `z.grad` vaut `None` (avec un avertissement) | `z` n'est pas une feuille | `retain_grad()` ou un hook (§3, §5) |
| `Trying to backward through the graph a second time` | second `backward()` sur un graphe libéré | refaire la passe avant (§3) |
| `grad can be implicitly created only for scalar outputs` | `backward()` sur un tenseur non scalaire | réduire en scalaire, ou passer le gradient amont (§3) |
| la loss oscille ou diverge, sans erreur | `zero_grad()` oublié : gradients accumulés | `optimizer.zero_grad()` à chaque pas (§3) |
| `… modified by an inplace operation … is at version 1; expected version 0` | opération en place sur un tenseur gardé par l'autograd | version hors place (§3) |
| `Inference tensors cannot be saved for backward` | tenseur créé sous `inference_mode` réutilisé dans l'autograd | `no_grad`, ou `clone()` (§3) |
| `gradcheck` échoue sur une passe arrière juste | entrées en float32, ou point sur un coude | float64, points loin des coudes (§4) |
| des activations gardées par un hook qui changent toutes seules | `detach()` sans `clone()` avant une couche en place | `detach().clone()` (§5) |
| mémoire qui grimpe d'une passe à l'autre | hooks jamais retirés, ou sorties gardées sans `detach()` | poignées et `with`, `detach()` (§5) |
| paramètres absents de `parameters()` | couches rangées dans une liste Python | `nn.ModuleList` (§6) |
| `Missing key(s)` ou `size mismatch` au chargement | architecture différente de celle du `state_dict` | mêmes noms et formes, ou `strict=False` en lisant les clés (§6) |

## Auto-évaluation

Coche honnêtement ; reviens sur la section indiquée pour chaque « pas encore ».

- [ ] Je sais trouver la position d'un élément dans le stockage à partir de la forme, des pas et du décalage, et dire si un tenseur est contigu (§1).
- [ ] Je sais prédire si une opération rend une vue ou une copie, et pourquoi `view` refuse parfois quand `reshape` accepte (§1).
- [ ] Je sais expliquer pourquoi un tenseur non contigu ralentit certaines opérations, et quand `contiguous()` coûte quelque chose (§1).
- [ ] Je sais comparer float32, bfloat16, float16 et int8 (plage, précision, mémoire), et dire ce qui décide de leur vitesse sur un CPU (§2).
- [ ] Je sais lire un graphe d'autograd (`grad_fn`, feuilles) et expliquer pourquoi les gradients s'accumulent (§3).
- [ ] Je sais choisir entre `no_grad`, `inference_mode` et `detach`, et lire l'erreur du compteur de versions (§3).
- [ ] Je sais écrire une `torch.autograd.Function` et la vérifier avec `gradcheck` (§4).
- [ ] Je sais poser, utiliser et retirer un hook de module et un hook de tenseur (§5).
- [ ] Je sais distinguer paramètres, buffers et attributs, et ce que contient un `state_dict` (§6).

## Pour aller plus loin

- [Documentation de PyTorch, « Tensor Views »](https://docs.pytorch.org/docs/2.11/tensor_view.html) : la liste des opérations qui rendent des vues (exercice P07.15).
- [Documentation de PyTorch, « Autograd mechanics »](https://docs.pytorch.org/docs/2.11/notes/autograd.html) : le graphe, le compteur de versions, `no_grad` et `inference_mode`.
- [Documentation de PyTorch, « Extending PyTorch »](https://docs.pytorch.org/docs/2.11/notes/extending.html) : écrire une `torch.autograd.Function`, et `setup_context`.
- [Documentation de PyTorch, `torch.nn.Module`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Module.html) : `register_buffer`, les hooks, `state_dict`, `apply`.
- [E. Yang, « PyTorch internals »](http://blog.ezyang.com/2019/05/pytorch-internals/) : le stockage, les pas et l'autograd expliqués par un développeur de PyTorch (en anglais).
