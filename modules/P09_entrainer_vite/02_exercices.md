# P09 · Entraîner vite — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P09_entrainer_vite/06_mes_reponses.md` (créée par `python tools/start_module.py P09`, étape A du lab), et tes katas dans `mon_travail/P09_entrainer_vite/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`. Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**.
> **Ordre conseillé** : l'étape A du lab d'abord (elle prépare les données) ; les questions P09.1 à P09.6 au fil de la lecture de la fiche ; les katas P09.7 à P09.11 ; la suite du lab (l'étape F demande les katas P09.7 à P09.10) ; les entretiens (P09.16 à P09.18) à la fin.
> L'énoncé d'un kata donne le **contrat** ; la méthode est dans les indices (BIBLE §8). Lis d'abord la docstring du kata en entier.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P09.1 | Un chronomètre qui ment | 🧠 | ★★ | 15 min |
| P09.2 | Le GPU qui attend | 🧠 | ★★ | 10 min |
| P09.3 | Précision mixte : vrai ou faux ? | 🧠 | ★★ | 10 min |
| P09.4 | Le budget mémoire | 🧠 | ★★ | 15 min |
| P09.5 | Les symptômes de `torch.compile` | 🧠 | ★★ | 10 min |
| P09.6 | Placer des opérations sur le roofline | 🧠 | ★★★ | 15 min |
| P09.7 | Un chronomètre correct | 🔨 | ★ | 30 min |
| P09.8 | Compter les FLOPs | 🔨 | ★★ | 25 min |
| P09.9 | La mémoire d'un entraînement | 🔨 | ★★★ | 50 min |
| P09.10 | L'accumulation de gradient | 🔨 | ★★ | 40 min |
| P09.11 | Le `DataLoader` qui fait attendre | 🐛 | ★ | 25 min |
| P09.12 | Profiler et accélérer un entraînement sur le homelab | 🧪 🔮 📏 | ★★ | 1 h 55 |
| P09.13 | La précision mixte float16 sur une T4 | 🧪 🔮 📏 🚀 | ★★ | 1 h |
| P09.14 | Ce que rapporte `torch.compile` | 📏 🔮 | ★★ | 30 min |
| P09.15 | bfloat16 sur trois machines | 📏 🔮 (🚀⁺) | ★★ | 15 min (+ 30 min 🚀⁺) |
| P09.16 | « Votre entraînement est trop lent : que faites-vous ? » | 💼 | ★★ | 5 min |
| P09.17 | « float16 ou bfloat16 ? » | 💼 | ★★ | 5 min |
| P09.18 | « Out of memory : quelles options ? » | 💼 | ★★ | 5 min |

---

## 🧠 Compréhension

### P09.1 — Un chronomètre qui ment 🧠 ★★ ⏱️ 15 min
*P09 §1*

Un collègue mesure la vitesse de son entraînement sur une T4 :

```python
import time

model = model.to("cuda")
times = []
for step, (x, y) in enumerate(loader):
    start = time.time()
    x, y = x.to("cuda"), y.to("cuda")
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    times.append(time.time() - start)
    print(f"step {step}: loss {loss.item():.3f}")
print("mean step time:", sum(times) / len(times))
```

a) Trouve au moins **quatre** défauts de cette mesure, en dehors de ceux que visent b) et c). Pour chacun : la durée affichée sera-t-elle trop grande, trop petite, ou simplement peu fiable ?
b) Le `print` de chaque pas contient une synchronisation cachée. Laquelle ? Mesure-t-elle quand même le calcul ? Et que coûte-t-elle à la vitesse de l'entraînement lui-même ?
c) Une partie du temps d'un pas n'est pas du tout dans la mesure. Laquelle ?
d) Réécris la mesure : durée médiane du calcul **et** de l'attente des données, sans ralentir l'entraînement.

### P09.2 — Le GPU qui attend 🧠 ★★ ⏱️ 10 min
*P09 §2*

Un entraînement sur une machine à 8 cœurs et une T4. `nvidia-smi` montre une utilisation du GPU qui oscille entre 30 et 40 %. Le `Dataset` ouvre des JPEG de 1 024 × 768, les réduit à 224 × 224, les convertit en float32 et les normalise dans `__getitem__` ; `DataLoader(..., batch_size=256, num_workers=2)`. Mesure par pas : attente des données 600 ms, calcul 250 ms.

a) Où est le goulot ? Que gagnerait un GPU deux fois plus rapide ?
b) Propose trois changements, classés par gain attendu ; pour chacun, dis ce qu'il coûte (en mémoire, en disque, en complexité, en cœurs).
c) Combien d'octets fait un batch en float32 ? En `uint8` ? Le lien entre la machine et la T4 (PCIe 3.0 avec 16 voies) débite 32 Go/s d'après sa fiche technique, en comptant les deux sens : environ 16 Go/s dans un sens. Combien de temps de transfert pour chacun, au mieux ?
d) Le collègue passe à `num_workers=8`. Qu'est-ce qui peut arriver au temps de **calcul** ? Pourquoi ?

### P09.3 — Précision mixte : vrai ou faux ? 🧠 ★★ ⏱️ 10 min
*P09 §3*

Vrai ou faux ? Justifie chaque réponse en une phrase.

a) Dans un bloc `torch.autocast("cuda", dtype=torch.float16)`, les poids du modèle sont stockés en float16.
b) Le `GradScaler` ne sert à rien en bfloat16.
c) Un pas « sauté » par le `GradScaler` est un bug à corriger.
d) Sur une T4, bfloat16 va plus vite que float32, puisqu'il ne fait que 16 bits.
e) `loss.backward()` doit être écrit **dans** le bloc `autocast`, sinon la passe arrière se fait en float32.
f) Pour le gradient clipping, on appelle `clip_grad_norm_` juste après `scaler.scale(loss).backward()`.
g) Sur le Xeon E-2378G du homelab, `autocast` en bfloat16 accélère l'entraînement.
h) La précision mixte divise par deux la mémoire occupée par les paramètres.

### P09.4 — Le budget mémoire 🧠 ★★ ⏱️ 15 min
*P09 §4*

a) Un modèle de 350 millions de paramètres, entraîné en float32 avec AdamW. Combien d'octets pour les paramètres, les gradients, les états de l'optimiseur, et au total (sans les activations) ? Et avec SGD avec momentum ?
b) Toujours le modèle de a), sur une T4 (16 Go), avec AdamW : les activations mesurées prennent 6 Go pour un batch de 8. Quel est le plus grand batch qui tient, en gardant 1 Go pour le contexte CUDA et les temporaires ? On veut un batch effectif de 64 : comment ?
c) Dans un dataset de 1 000 exemples, en batches de 64, le dernier batch a 40 exemples. Tu l'accumules en micro-batches de 24 au plus : combien de micro-batches, de quelles tailles, et par quels poids multiplies-tu leurs losses ?
d) Le modèle contient des BatchNorm. L'accumulation donne-t-elle exactement le gradient du grand batch ? Pourquoi ?
e) Avec l'*activation checkpointing*, laquelle des quatre parts de la mémoire baisse ? Que paie-t-on en échange ?

### P09.5 — Les symptômes de `torch.compile` 🧠 ★★ ⏱️ 10 min
*P09 §5*

Pour chaque situation, explique ce qui se passe et ce que tu fais.

a) Le premier pas dure 40 s, les suivants 120 ms contre 160 ms sans compilation. Ton collègue conclut, sur un test de 20 pas, que la compilation ralentit.
b) Au dernier pas de la première epoch, un pas dure 10 s, et le journal (`TORCH_LOGS=recompiles`) affiche `size mismatch at index 0. expected 64, actual 37`. Pourquoi ce pas-là ? Que se passera-t-il à la fin de l'epoch suivante ? Donne deux façons de l'éviter.
c) Le `forward` du modèle contient `if x.abs().max() > 100: x = x / 100`. `TORCH_LOGS=graph_breaks` signale une coupure du graphe à cette ligne.
d) Sur une VM neuve : `InvalidCxxCompiler: No working C++ compiler found`.
e) Avec la compilation, l'accuracy de validation après 2 epochs vaut 0,590 au lieu de 0,593.

### P09.6 — Placer des opérations sur le roofline 🧠 ★★★ ⏱️ 15 min
*P09 §6*

Une machine atteint 400 GFLOP/s en calcul et 40 Go/s en mémoire (float32, 4 octets par valeur).

a) Son point d'équilibre, en FLOP par octet ?
b) `torch.relu(x)` sur $10^8$ éléments (une comparaison par élément, comptée comme 1 FLOP ; lecture de `x`, écriture du résultat) : FLOPs, octets, intensité arithmétique, durée minimale. Est-elle limitée par le calcul ou par la mémoire ?
c) Une couche linéaire 4 096 → 4 096 (sans biais), batch 1 puis batch 512 : FLOPs (kata P09.8), octets (poids, entrée, sortie), intensité, et vitesse atteignable d'après le roofline.
d) Même question pour le batch 512 sur une T4 en float16 (65 TFLOPS, 320 Go/s, 2 octets par valeur).
e) Dans le profil de `fast_train.py` en bfloat16 et `channels_last`, les BatchNorm et les ReLU prennent plus de temps que les convolutions, alors qu'elles font moins de 2 % des FLOPs. Explique avec le roofline. Quelle technique de la fiche les vise directement ?

---

## 🔨 Katas

### P09.7 — Un chronomètre correct 🔨 ★ ⏱️ 30 min
*P09 §1 · `katas/timer.py` · tests : `test_timer.py`*

Écris `sync_for` (la synchronisation qui convient à un device : `torch.cuda.synchronize` pour un GPU, rien pour un CPU) et `benchmark` (échauffement, synchronisation avant chaque lecture de l'horloge, répétitions ; rend les durées, leur médiane, leur minimum, leur moyenne et leur écart type). Les tests t'imposent l'**ordre** exact des appels avec une horloge et une synchronisation factices. `roofline.py` et `memory_probe.py` (lab, étape F) se servent de **ton** chronomètre.

### P09.8 — Compter les FLOPs 🔨 ★★ ⏱️ 25 min
*P09 §6 · `katas/flops.py` · tests : `test_flops.py`*

Écris `linear_flops`, `linear_training_flops` (passe avant et passe arrière, avec ou sans gradient de l'entrée), `mlp_training_flops`, `conv2d_flops` et `six_n_p` (la règle $6PN$ du ch. 23). Les tests comparent tes comptes à ceux de `torch.utils.flop_counter.FlopCounterMode`, le compteur de PyTorch. `roofline.py` s'en sert.

### P09.9 — La mémoire d'un entraînement 🔨 ★★★ ⏱️ 50 min
*P09 §4 · `katas/memory.py` · tests : `test_memory.py`*

Écris `tensor_bytes`, `parameter_bytes` (paramètres partagés comptés une fois), `optimizer_state_bytes` (ce que garde un vrai optimiseur), `estimate_training_bytes` (paramètres, gradients, états de l'optimiseur, d'après le nombre de paramètres et le nom de l'optimiseur) et `saved_activation_bytes` (les tenseurs gardés par l'autograd, mesurés avec `saved_tensors_hooks`). `memory_probe.py` s'en sert.

### P09.10 — L'accumulation de gradient 🔨 ★★ ⏱️ 40 min
*P09 §4 · `katas/accumulation.py` · tests : `test_accumulation.py`*

Écris `accumulate_gradients` (les gradients d'un grand batch, calculés micro-batch par micro-batch, avec les bons poids, même quand le dernier micro-batch est plus petit) et `train_step_accumulated` (un pas d'optimiseur complet). Un des tests compare tes gradients à ceux du grand batch pour cinq tailles de micro-batch ; un autre, trois pas d'un optimiseur avec momentum.

---

## 🐛 Débogage

### P09.11 — Le `DataLoader` qui fait attendre 🐛 ★ ⏱️ 25 min
*P09 §2 · `katas/slow_loader.py` · tests : `test_slow_loader.py`*

`ArrayImages` sert des images rangées dans un fichier `.npz`. L'entraînement qui s'en sert est très lent, et le profileur montre presque tout le temps dans le chargement des données. Avant de corriger, mesure la durée d'un `dataset[i]` pour un fichier de 100 images, puis de 1 000, avec ton chronomètre (le kata P09.7, à réussir avant). Depuis `mon_travail/P09_entrainer_vite/katas` :

```python
import numpy as np
from slow_loader import ArrayImages
from timer import benchmark

rng = np.random.default_rng(0)
for n in (100, 1000):
    path = f"/tmp/images_{n}.npz"
    np.savez(
        path,
        images=rng.integers(0, 256, (n, 3, 96, 128), dtype=np.uint8),
        labels=rng.integers(0, 6, n),
    )
    dataset = ArrayImages(path, (0.6, 0.6, 0.6), (0.2, 0.2, 0.2))
    seconds = benchmark(lambda: dataset[0], warmup=1, repeats=10)["median"]
    print(f"{n} images: {seconds * 1e3:.2f} ms per item")
```

Dis comment le coût d'une epoch grandit avec le nombre d'images. Puis corrige, et refais la mesure.

---

## 🧪 Labs

### P09.12 — Profiler et accélérer un entraînement sur le homelab 🧪 🔮 📏 ★★ ⏱️ 1 h 55
*P09 §1, §2, §4 et §6 · `03_lab.md`, étapes A, B, C et F*

Suis le lab. Ce qui est évalué (dans ta feuille de réponses) :

1. **Étape B** : ta prédiction **écrite avant** d'exécuter, la sortie du point de départ, les trois opérations les plus coûteuses du profil, et ce que tu as vu dans la trace.
2. **Étape C** : tes prédictions, puis ton **journal des accélérations** (une ligne par changement : configuration, attente des données, calcul, images/s), et ta configuration retenue, justifiée.
3. **Étape F** : tes deux prédictions, les sorties de `roofline.py` et de `memory_probe.py` avec **tes** katas, et tes conclusions sur ta VM.

### P09.13 — La précision mixte float16 sur une T4 🧪 🔮 📏 🚀 ★★ ⏱️ 1 h
*P09 §1, §3 et §4 · `03_lab.md`, étapes G et H · Kaggle, « GPU T4 x2 », environ 30 min de quota*

1. **Étape G** : la sortie de `nvidia-smi`, `nproc` et la version de PyTorch de Kaggle.
2. **Étape H** : tes prédictions, la première ligne de `gpu_bench.py` (GPU, capacité de calcul, bfloat16), le tableau de `gpu_bench.py`, les deux accuracies de l'entraînement complet, et tes réponses aux trois questions de l'étape H3.

---

## 📏 Mesures

### P09.14 — Ce que rapporte `torch.compile` 📏 🔮 ★★ ⏱️ 30 min
*P09 §5 · `03_lab.md`, étape D*

Avant de mesurer, prédis pour ta VM, en partant des mesures de la fiche §5 (machine de génération, 2 vCPU) : la durée du premier pas compilé, l'accélération par pas, et le nombre de pas au bout duquel la compilation est rentabilisée, chacun plus grand ou plus petit que sur la machine de génération, et pourquoi. Puis mesure sur ta VM (deux epochs, avec et sans compilation, puis avec `--drop-last`), et calcule ce nombre de pas à partir de **tes** mesures. Conclus : pour un entraînement de TriVision de 30 epochs, compilerais-tu ? Et pour un essai de 2 epochs ?

### P09.15 — bfloat16 sur trois machines 📏 🔮 (🚀⁺) ★★ ⏱️ 15 min (+ 30 min 🚀⁺)
*P09 §3 · `03_lab.md`, étapes E, H et I*

Prédis, puis mesure, la durée d'un pas en bfloat16 par rapport à float32 : sur ta VM (étape E), sur la T4 de Kaggle (étape H, mode `bf16` de `gpu_bench.py`), et, en extension facultative, sur une L4 (étape I, Colab Pro). Pour chaque machine, explique le résultat par ce que le matériel sait calculer, et dis quel type tu choisirais pour y entraîner.

---

## 💼 Entretiens

> Réponds **à voix haute**, en une minute, sans notes ; enregistre-toi si tu peux. Puis compare avec la réponse modèle de `05_solutions.md`.

### P09.16 — « Votre entraînement est trop lent : que faites-vous ? » 💼 ★★ ⏱️ 5 min
*P09 §1, §2, §5 et §6*

Relances probables : « Comment savez-vous que c'est le chargement des données ? » ; « Le GPU est à 100 % : et maintenant ? » ; « Quel gain avez-vous déjà obtenu, et comment l'avez-vous mesuré ? »

### P09.17 — « float16 ou bfloat16 ? » 💼 ★★ ⏱️ 5 min
*P09 §3*

Relances probables : « Pourquoi faut-il un `GradScaler` en float16 ? » ; « Et sur une T4 ? » ; « Comment vérifiez-vous que la précision mixte ne dégrade pas le modèle ? »

### P09.18 — « Out of memory : quelles options ? » 💼 ★★ ⏱️ 5 min
*P09 §4*

Relances probables : « Combien de mémoire pour entraîner un modèle de 7 milliards de paramètres avec Adam ? » ; « L'accumulation de gradient change-t-elle le résultat ? » ; « Que coûte l'activation checkpointing ? »
