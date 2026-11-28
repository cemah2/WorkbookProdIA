# P07 · PyTorch sous le capot — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P07_pytorch_capot/06_mes_reponses.md` (créée par `python tools/start_module.py P07`, étape A du lab), et tes katas dans `mon_travail/P07_pytorch_capot/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`.
> **Ordre conseillé** : l'étape A du lab d'abord (elle installe PyTorch) ; les questions P07.1 à P07.6 au fil de la lecture de la fiche ; les katas P07.7 à P07.14 ; la lecture P07.15 ; la suite du lab (P07.16 ; l'étape F demande les katas P07.10 et P07.11) ; les entretiens (P07.17 à P07.19) à la fin.
> **À partir de ce module, l'énoncé d'un kata donne le contrat ; la méthode est dans les indices** (BIBLE §8, échafaudage dégressif). Lis d'abord la docstring du kata en entier.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P07.1 | Vue ou copie, forme et pas | 🧠 | ★ | 12 min |
| P07.2 | Quel type pour quel usage ? | 🧠 | ★★ | 12 min |
| P07.3 | Lire un graphe d'autograd | 🧠 | ★★ | 12 min |
| P07.4 | Couper le graphe : quel outil ? | 🧠 | ★★ | 10 min |
| P07.5 | Quel hook pour quel besoin ? | 🧠 | ★★ | 10 min |
| P07.6 | Ce que contient un module | 🧠 | ★★ | 12 min |
| P07.7 | Prédire et vérifier des pas | 🔨 | ★★ | 1 h |
| P07.8 | Une `Function` sur mesure, vérifiée par `gradcheck` | 🔨 | ★★ | 30 min |
| P07.9 | Un module avec buffers | 🔨 | ★★ | 35 min |
| P07.10 | Un hook qui capture les activations | 🔨 | ★★ | 45 min |
| P07.11 | Compter les paramètres | 🔨 | ★ | 25 min |
| P07.12 | L'estimateur *straight-through* | 🔨 | ★★ | 25 min |
| P07.13 | L'opération en place qui casse l'autograd | 🐛 | ★★ | 20 min |
| P07.14 | Le `zero_grad` oublié | 🐛 | ★ | 15 min |
| P07.15 | La page « Tensor Views » | 📄 | ★ | 15 min |
| P07.16 | Sous le capot des tenseurs | 🧪 🔮 📏 | ★★ | 2 h 30 |
| P07.17 | « Qu'est-ce qu'un tenseur contigu, et pourquoi s'en soucier ? » | 💼 | ★★ | 5 min |
| P07.18 | « Comment vérifiez-vous la passe arrière que vous avez écrite ? » | 💼 | ★★ | 5 min |
| P07.19 | « Quelle différence entre `model.eval()` et `torch.no_grad()` ? » | 💼 | ★ | 5 min |

---

## 🧠 Compréhension

### P07.1 — Vue ou copie, forme et pas 🧠 ★ ⏱️ 12 min
*P07 §1*

Soit `x = torch.arange(24.0).reshape(2, 3, 4)`. Pour chaque expression, donne, **sans exécuter**, la forme, les pas, le décalage, et dis si c'est une vue de `x` ou une copie. Puis vérifie dans Python (`t.shape`, `t.stride()`, `t.storage_offset()`, et l'adresse du stockage, §1 « Comment vérifier »).

a) `x[1]`
b) `x[:, 1:, ::2]`
c) `x.permute(2, 0, 1)`
d) `x.permute(2, 0, 1).reshape(4, 6)`
e) `x.reshape(6, 4)`
f) `x[..., [0, 3]]`
g) `x.unsqueeze(1)` (le pas d'une dimension de taille 1 n'est jamais utilisé : n'importe quelle valeur est juste ; PyTorch y met 12)
h) `x[0].t().contiguous()`

i) Lesquels sont contigus ? Une seule des réponses d) à h) t'a surpris à la vérification ? Explique-la en une phrase.

### P07.2 — Quel type pour quel usage ? 🧠 ★★ ⏱️ 12 min
*P07 §2*

a) Un modèle a 1,3 milliard de paramètres. Combien pèsent ses poids en float32, en bfloat16 et en int8 ? Pour l'entraîner avec Adam en float32, il faut garder les poids, les gradients et deux moyennes par paramètre (ch. 19) : combien d'octets par paramètre, et combien de gigaoctets en tout, sans compter les activations ?
b) Que donne chacune de ces lignes : `torch.tensor(70000.0).half()`, `torch.tensor(1.0, dtype=torch.bfloat16) + torch.tensor(0.001, dtype=torch.bfloat16)`, `torch.tensor(1e-8).half()`, `torch.tensor(200).to(torch.int8)` ?
c) Quel est le type du résultat de : `torch.ones(3, dtype=torch.float16) * 2.5` ; `torch.ones(3, dtype=torch.float16) + torch.ones(3)` ; `torch.arange(3) / 2` ?
d) Ton Xeon E-2378G a l'AVX-512 et les instructions VNNI, mais ni `avx512_bf16`, ni `amx_bf16`, ni `avx512_fp16`. Dans quel type ferais-tu les produits de matrices d'un modèle servi sur ce CPU, et pourquoi pas en float16 ?
e) Pourquoi une somme de dix mille termes doit-elle être accumulée en float32, même si les termes sont en bfloat16 ?
f) Pourquoi bfloat16 est-il devenu le type de la précision mixte sur les GPU récents, plutôt que float16 ?

### P07.3 — Lire un graphe d'autograd 🧠 ★★ ⏱️ 12 min
*P07 §3*

```python
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
c = a * b
d = c + a
e = d.exp() if d > 5 else d**2
e.backward()
```

a) Quels tenseurs sont des feuilles ? Lesquels ont `requires_grad=True` ?
b) Que valent `c.grad_fn`, `d.grad_fn` et `e.grad_fn` (le nom de la classe suffit) ?
c) Que valent `a.grad` et `b.grad` après `e.backward()` (une expression avec $e^8$ suffit) ?
d) Que vaut `c.grad`, et pourquoi ?
e) Que se passe-t-il si l'on appelle `e.backward()` une seconde fois ?
f) On recommence tout avec `a = torch.tensor(0.5, requires_grad=True)`. Quel nœud est maintenant au bout du graphe, et que valent `a.grad` et `b.grad` ? Que veut dire « graphe dynamique » ?

### P07.4 — Couper le graphe : quel outil ? 🧠 ★★ ⏱️ 10 min
*P07 §3 et §6*

Pour chaque situation, choisis parmi `torch.no_grad()`, `torch.inference_mode()`, `.detach()`, `.item()`, `model.eval()` (un ou plusieurs), et justifie en une phrase.

a) Mesurer la loss et l'accuracy de validation à la fin de chaque epoch.
b) Écrire à la main la mise à jour d'un optimiseur : `w -= lr * w.grad`.
c) Le `predict` d'une API de prédiction (P06), qui ne fera jamais de passe arrière.
d) Garder la loss de chaque pas dans une liste, pour tracer la courbe à la fin.
e) Calculer la cible d'un modèle « élève » à partir d'un modèle « professeur » gelé (la distillation, P11), puis entraîner l'élève.
f) Afficher l'histogramme des activations d'une couche pendant l'entraînement.

### P07.5 — Quel hook pour quel besoin ? 🧠 ★★ ⏱️ 10 min
*P07 §5*

a) à e) : quel hook (de tenseur, *pre-hook* avant, hook avant, hook arrière de module) poses-tu, et sur quoi ?

a) Récupérer la sortie de la couche `encoder.fc2` d'un modèle pré-entraîné, pour s'en servir comme représentation.
b) Voir le gradient qui arrive sur un tenseur intermédiaire, sans `retain_grad()`.
c) Écrêter (*clip*) à ±1 chaque coordonnée du gradient des poids d'une couche d'embedding (`nn.Embedding` : une table de vecteurs appris, un par mot ou par catégorie, dont la ligne $i$ est le vecteur de l'élément numéro $i$ ; workbookIA la présentera plus tard).
d) Normaliser l'entrée d'une couche donnée, sans modifier le code du modèle.
e) Journaliser, pendant la passe arrière, la norme du gradient de la loss par rapport à la **sortie** de chaque bloc.
f) Un hook de capture range chaque sortie dans une liste, et n'est jamais retiré. Que se passe-t-il au fil d'un entraînement de 10 000 pas ?
g) Pourquoi `output.detach().clone()` plutôt que `output` ou `output.detach()` ?

### P07.6 — Ce que contient un module 🧠 ★★ ⏱️ 12 min
*P07 §6*

```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(4))
        self.register_buffer("mean", torch.zeros(4))
        self.register_buffer("cache", torch.zeros(4), persistent=False)
        self.offset = torch.zeros(4)
        self.blocks = [nn.Linear(4, 4), nn.Linear(4, 4)]
        self.head = nn.ModuleList([nn.Linear(4, 2)])
```

a) Que rend `[n for n, _ in Net().named_parameters()]` ?
b) Quelles sont les clés de `Net().state_dict()` ?
c) Après `net = Net().to(torch.float64)`, quels tenseurs sont en float64 ?
d) Combien de paramètres l'optimiseur `torch.optim.SGD(net.parameters(), lr=0.1)` mettra-t-il à jour, en nombre de réels ?
e) Quelles lignes corriges-tu, et comment, pour que tout l'état utile soit appris ou sauvegardé ?
f) Que fait exactement `net.eval()` sur ce module ? Changerait-il quelque chose à son calcul ?

---

## 🔨 Katas

> Chaque kata se teste avec `python -m pytest modules/P07_pytorch_capot/tests/test_<thème>.py -q` depuis la racine du dépôt (moins de 30 s). Les messages d'échec disent ce qui était attendu et ce que tu as obtenu.

### P07.7 — Prédire et vérifier des pas 🔨 ★★ ⏱️ 1 h
*P07 §1 · fichier `katas/strides.py` · tests `test_strides.py`*

Six fonctions en Python pur (sans PyTorch : les tests comparent tes réponses à celles de PyTorch) :

- `contiguous_strides(shape)` : les pas d'un tenseur contigu de cette forme ;
- `element_offset(index, shape, strides, storage_offset=0)` : la position d'un élément dans le stockage ;
- `transpose_view`, `slice_view`, `expand_view` : la forme, les pas (et le décalage, pour `slice_view`) de la vue que rendent `x.transpose(d0, d1)`, `x[..., start:stop:step, ...]` et `x.expand(*new_shape)` ;
- `is_contiguous(shape, strides)` : la définition de PyTorch, dimensions de taille 1 comprises.

Les docstrings donnent les règles exactes, les cas limites (tailles nulles, indices négatifs, `-1` dans `expand`) et les erreurs à lever.

### P07.8 — Une `Function` sur mesure, vérifiée par `gradcheck` 🔨 ★★ ⏱️ 30 min
*P07 §4 · fichier `katas/silu_function.py` · tests `test_silu_function.py`*

Écris `SiLUFunction`, une `torch.autograd.Function` qui calcule $\mathrm{silu}(x) = x\,\sigma(x)$ et dont la passe arrière, écrite à la main, ne garde **que l'entrée** $x$ (elle recalcule $\sigma(x)$). Puis écris `check_gradient(fn, shape, seed)`, qui vérifie la passe arrière de n'importe quelle fonction avec `gradcheck`, dans les conditions de la docstring. Les tests comparent ta SiLU à `torch.nn.functional.silu`, vérifient le nœud créé dans le graphe et ce qui est gardé, et donnent à ton `check_gradient` une fonction juste et une fausse.

### P07.9 — Un module avec buffers 🔨 ★★ ⏱️ 35 min
*P07 §6 · fichier `katas/standardizer.py` · tests `test_standardizer.py`*

Écris `RunningStandardizer(num_features, momentum, eps)`, un module qui standardise chaque colonne d'un lot avec les statistiques du lot en entraînement, et avec des statistiques glissantes en évaluation : le cœur d'une batchnorm, sans son échelle ni son décalage appris. Son état est fait de trois **buffers** et d'aucun paramètre. Les tests le comparent à `nn.BatchNorm1d(num_features, affine=False)`, lot après lot, en entraînement puis en évaluation, et vérifient `state_dict`, `.to()` et le gradient.

### P07.10 — Un hook qui capture les activations 🔨 ★★ ⏱️ 45 min
*P07 §5 · fichier `katas/activations.py` · tests `test_activations.py`*

Écris `ActivationRecorder(model, layer_names=None)`, un **gestionnaire de contexte** (*context manager*, un objet qu'on utilise avec `with`) : à l'entrée du bloc, il pose un hook avant sur chaque couche choisie ; pendant le bloc, il garde une copie de leur sortie ; à la sortie du bloc, il retire ses hooks, même si une exception a été levée. Sa méthode `stats()` résume chaque activation (moyenne, écart-type, part de zéros). L'étape F du lab s'en sert pour diagnostiquer des ReLU mortes.

### P07.11 — Compter les paramètres 🔨 ★ ⏱️ 25 min
*P07 §6 · fichier `katas/count_params.py` · tests `test_count_params.py`*

Quatre fonctions : `mlp_parameter_count(sizes, bias)` par la formule du ch. 16 ; `count_parameters(model, trainable_only)`, où un paramètre partagé ne compte qu'une fois et un paramètre gelé ne compte pas en mode `trainable_only` ; `parameters_by_child(model)` ; `model_size_bytes(model, include_buffers)`. L'étape F du lab s'en sert.

### P07.12 — L'estimateur *straight-through* 🔨 ★★ ⏱️ 25 min
*P07 §4 · fichier `katas/straight_through.py` · tests `test_straight_through.py`*

La fiche (§4) montre un STE pour le signe. Écris celui de l'arrondi : `RoundSTE` (une `Function` qui arrondit à l'aller et laisse passer tout le gradient au retour), la même chose en une ligne avec `.detach()` (`round_ste_detach`), puis `fake_quantize(x, scale, zero_point, qmin, qmax)`, qui simule une quantification en int8 de façon différentiable. Les tests la comparent à `torch.fake_quantize_per_tensor_affine`, valeurs et gradient compris.

---

## 🐛 Débogage

### P07.13 — L'opération en place qui casse l'autograd 🐛 ★★ ⏱️ 20 min
*P07 §3 · fichier `katas/inplace_bug.py` · tests `test_inplace_bug.py`*

`softmax_rows` et `sparse_gate` calculent la bonne valeur… et plantent à la passe arrière. Reproduis l'erreur (un petit script qui appelle chaque fonction sur un tenseur avec `requires_grad=True`, puis `.sum().backward()`), lis le message en entier, trouve la ligne fautive de chaque fonction et corrige-la sans changer ce qu'elle calcule. Écris dans ta feuille, pour chacune : le nœud cité par le message, ce qu'il avait gardé, et l'opération qui l'a écrasé.

### P07.14 — Le `zero_grad` oublié 🐛 ★ ⏱️ 15 min
*P07 §3 · fichier `katas/zero_grad_bug.py` · tests `test_zero_grad_bug.py`*

`train_regression` ajuste une régression linéaire par descente de gradient… et n'y arrive pas. Lance-la sur les données des tests :

```python
g = torch.Generator().manual_seed(0)
X = torch.randn(100, 3, generator=g)
y = X @ torch.tensor([2.0, -1.0, 0.5]) + 0.3 + 0.01 * torch.randn(100, generator=g)
model, losses = train_regression(X, y)
```

Affiche les losses epoch par epoch, décris leur évolution dans ta feuille, trouve le bug et corrige-le. Puis explique, avec ce que contient `.grad` aux trois premiers pas, pourquoi la loss finit par osciller au lieu de baisser.

---

## 📄 Lecture

### P07.15 — La page « Tensor Views » 📄 ★ ⏱️ 15 min
*P07 §1*

Ouvre la page [« Tensor Views »](https://docs.pytorch.org/docs/2.11/tensor_view.html) de la documentation de PyTorch 2.11, et réponds en citant la phrase ou la ligne de la page qui justifie chaque réponse.

a) `split`, `chunk`, `unbind` et `diagonal` rendent-ils des vues ?
b) Que dit la page de `reshape`, `reshape_as` et `flatten` ? Quelle consigne en tire-t-elle pour ton code ?
c) Que rend `contiguous()` quand le tenseur est déjà contigu ?
d) L'indexation « de base » (tranches, entiers) et l'indexation « avancée » (listes, tenseurs d'indices, masques) : laquelle rend une vue ? Et une **affectation** par indexation avancée, `x[[0, 2]] = 0`, modifie-t-elle `x` ?
e) Cite deux opérations de la liste que la fiche (§1) ne mentionne pas.

---

## 🧪 Lab

### P07.16 — Sous le capot des tenseurs 🧪 🔮 📏 ★★ ⏱️ 2 h 30
*P07 §1 à §6 · `03_lab.md`, étapes A à F*

Suis le lab. Ce qui est évalué (dans ta feuille de réponses) :

1. **Étape B** : tes trois positions calculées à la main, tes douze prédictions « vue ou copie » **écrites avant** l'exécution, puis la règle qui t'a manqué pour chaque erreur.
2. **Étape C** : tes deux prédictions, ton tableau de mesures, et tes trois explications.
3. **Étape D** : ta prédiction, les jeux d'instructions de ton processeur, ton tableau (durée, GFLOP/s, erreur par type), et ta réponse aux trois questions.
4. **Étape E** : tes prédictions, tes mesures, et le calcul qui retrouve les 9,0 Mio.
5. **Étape F** : ta prédiction, la sortie de `inspect_mlp.py` avec **tes** katas, et tes quatre explications.

---

## 💼 Entretiens

> Réponds **à voix haute**, en 60 secondes, sans notes, puis compare avec la réponse modèle de `05_solutions.md`. Les entretiens n'ont pas d'indices.

### P07.17 — « Qu'est-ce qu'un tenseur contigu, et pourquoi s'en soucier ? » 💼 ★★ ⏱️ 5 min
*P07 §1*

Relances probables : « Que fait `.contiguous()` ? Quand le mettre ? » ; « Pourquoi `view` échoue-t-il après un `transpose` ? » ; « Le broadcasting copie-t-il les données ? »

### P07.18 — « Comment vérifiez-vous la passe arrière que vous avez écrite ? » 💼 ★★ ⏱️ 5 min
*P07 §4*

Relances probables : « Pourquoi en float64 ? » ; « Et si l'opération a un point anguleux, comme une ReLU ? » ; « Comment l'intégrer à la CI ? »

### P07.19 — « Quelle différence entre `model.eval()` et `torch.no_grad()` ? » 💼 ★ ⏱️ 5 min
*P07 §3 et §6*

Relances probables : « Et `torch.inference_mode()` ? » ; « Que se passe-t-il si on oublie `model.eval()` avec une batchnorm ? » ; « Faut-il les deux pour servir un modèle ? »
