# P10 · Entraîner à plusieurs — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P10_entrainer_plusieurs/06_mes_reponses.md` (créée par `python tools/start_module.py P10`, étape A du lab), et tes katas dans `mon_travail/P10_entrainer_plusieurs/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`. Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**.
> **Ordre conseillé** : les questions P10.1 à P10.6 au fil de la lecture de la fiche ; les katas P10.7 à P10.12 ; puis le lab (les étapes C, D, F et G lancent `train_ddp.py`, qui importe **tes** katas P10.9 et P10.10 : réussis-les avant) ; les entretiens (P10.17 à P10.19) à la fin.
> L'énoncé d'un kata donne le **contrat** ; la méthode est dans les indices (BIBLE §8). Lis d'abord la docstring du kata en entier. Les tests des katas P10.7, P10.9, P10.10 et P10.12 démarrent de **vrais processus** (gloo, sur le CPU) : quelques secondes chacun.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P10.1 | Quelle forme de parallélisme ? | 🧠 | ★★ | 10 min |
| P10.2 | Dérouler un all-reduce | 🧠 | ★★ | 20 min |
| P10.3 | Lire ce que donne `torchrun` | 🧠 | ★ | 10 min |
| P10.4 | Batch effectif et learning rate | 🧠 | ★★ | 20 min |
| P10.5 | Deux nœuds qui ne se parlent pas | 🧠 | ★★ | 10 min |
| P10.6 | Le budget mémoire avec ZeRO | 🧠 | ★★ | 10 min |
| P10.7 | L'all-reduce, à la main | 🔨 | ★★★ | 1 h |
| P10.8 | Le partage des données | 🔨 | ★★ | 35 min |
| P10.9 | DDP égale un grand batch | 🔨 | ★★ | 40 min |
| P10.10 | Sauvegarder à plusieurs | 🔨 | ★ | 20 min |
| P10.11 | L'epoch qui se répète | 🐛 | ★ | 15 min |
| P10.12 | Le checkpoint que tout le monde écrit | 🐛 | ★★ | 25 min |
| P10.13 | DDP sur la VM `dev` | 🧪 🔮 | ★★ | 1 h 15 |
| P10.14 | DDP sur deux VM | 🧪 🔮 | ★★★ | 2 h |
| P10.15 | DDP sur deux T4 | 🧪 🔮 📏 🚀 | ★★ | 50 min |
| P10.16 | L'efficacité du passage à l'échelle | 📏 🔮 | ★★ | 30 min |
| P10.17 | « Comment entraîner ce modèle sur 8 GPU ? » | 💼 | ★★ | 5 min |
| P10.18 | « Que fait DDP pendant un pas ? » | 💼 | ★★ | 5 min |
| P10.19 | « DDP, FSDP ou DeepSpeed ? » | 💼 | ★★ | 5 min |

---

## 🧠 Compréhension

### P10.1 — Quelle forme de parallélisme ? 🧠 ★★ ⏱️ 10 min
*P10 §1 et §5*

Pour chaque situation, dis quelle forme de parallélisme tu essaierais **d'abord** (données, données à états découpés, pipeline, tenseurs), et pourquoi, en une ou deux phrases. Les comptes de mémoire suivent P09 §4 (float32, AdamW : 16 octets par paramètre).

a) Le CNN de TriVision (220 254 paramètres) sur les deux T4 d'une session Kaggle.
b) Affiner tous les poids d'un modèle de 3 milliards de paramètres sur 4 GPU de 80 Go, dans un même serveur.
c) Un modèle dont **une seule** couche a des poids plus gros que la mémoire d'un GPU.
d) Deux serveurs de 8 GPU, reliés entre eux par un réseau lent, et un modèle qui exige des tenseurs coupés en 4 : comment répartirais-tu les 16 GPU, et quelle forme ne mettrais-tu surtout **pas** entre les deux serveurs ?

### P10.2 — Dérouler un all-reduce 🧠 ★★ ⏱️ 20 min
*P10 §2*

Quatre rangs ; le rang r tient le tenseur `[r, 10 r, 100 r, 1000 r]` (le rang 2 tient `[2, 20, 200, 2000]`).

a) Que tient chaque rang après un **all-reduce** (somme) ? Après un **broadcast** depuis le rang 3 ? Après un **reduce-scatter** (somme ; le rang r reçoit le morceau r) ?
b) En anneau, combien de pas compte l'all-reduce, et combien de valeurs chaque rang envoie-t-il en tout ? Généralise : un tenseur de M valeurs, N rangs.
c) ResNet-18 a 44,7 Mo de gradients en float32. Combien d'octets chaque rang envoie-t-il par pas en anneau avec N = 2, puis N = 64 ? Et le rang 0 dans la méthode naïve (tout le monde lui envoie, il renvoie la somme), avec N = 64 ?
d) Avec le modèle $t \approx \alpha + M/\beta$ appliqué à **tout** l'all-reduce de 2 rangs (ici, $\alpha = 0{,}4$ ms est la durée mesurée d'un tout petit all-reduce, toutes étapes comprises, et $\beta = 1{,}0$ Go/s la bande passante mesurée sur la machine de génération) : estime la durée d'un all-reduce de 4 Kio, puis de 64 Mio. Lequel des deux termes domine dans chaque cas ?
e) Un collègue écrit `if rank == 0: dist.all_reduce(loss)` pour afficher la loss moyenne. Que se passe-t-il ?

### P10.3 — Lire ce que donne `torchrun` 🧠 ★ ⏱️ 10 min
*P10 §2 et §3*

a) On lance `torchrun --nnodes 2 --node-rank 1 --nproc-per-node 2 … train.py` sur la seconde de deux machines. Pour chacun des deux processus de cette machine, donne `RANK`, `LOCAL_RANK`, `WORLD_SIZE` et `LOCAL_WORLD_SIZE`.
b) Sur la VM `dev` (12 vCPU), `torchrun --standalone --nproc-per-node 2 train.py` affiche l'avertissement `Setting OMP_NUM_THREADS environment variable for each process to be 1 in default…`. Si `train.py` ne règle pas lui-même ses threads, combien de cœurs travaillent ? Que vaudrait `torch.set_num_threads(…)` dans chaque processus ?
c) Sur la machine de génération (2 vCPU), 2 processus de 2 threads ont traité 136 images/s, contre 212 pour 2 processus d'un thread (fiche §3). Explique cette baisse.
d) Pourquoi, sur une machine **sans GPU**, un seul processus à plusieurs threads a-t-il fait aussi bien que DDP ? Dans quels cas DDP devient-il indispensable ?

### P10.4 — Batch effectif et learning rate 🧠 ★★ ⏱️ 20 min
*P10 §3*

Une équipe entraîne un modèle sur 50 000 images, avec AdamW, un batch de 32 et `lr = 1e-3`, sur un GPU. Elle passe à 8 GPU, 32 images par GPU, et accumule 2 micro-batches avant chaque pas de l'optimiseur.

a) Quel est le batch effectif ? Combien de pas de l'optimiseur compte une epoch (avec `drop_last=True`) ?
b) Quel learning rate proposes-tu, et selon quelle règle ? Et si l'optimiseur était SGD ?
c) Pourquoi ajouter un **warmup** quand le learning rate grandit ?
d) Le modèle a des BatchNorm. Les 8 GPU de 32 images donnent-ils exactement le même gradient qu'un GPU qui verrait les 256 images d'un coup ? Que changerait `SyncBatchNorm`, et que coûte-t-il ?
e) Après le passage à 8 GPU, l'accuracy de validation baisse de 1,5 point (sur 2 000 images, autour de 0,80). Est-ce significatif ? Que fais-tu avant de conclure ?

### P10.5 — Deux nœuds qui ne se parlent pas 🧠 ★★ ⏱️ 10 min
*P10 §4*

Pour chaque symptôme d'un lancement sur deux machines, donne la cause la plus probable et ce que tu vérifies ou changes.

a) Sur `worker-1`, `torchrun --nnodes 2 --node-rank 0 …` n'affiche rien depuis 5 minutes.
b) Tout marche pare-feu coupé ; pare-feu actif avec la seule règle `sudo ufw allow 29500/tcp`, le lancement bloque.
c) `worker-2` a été lancé avec `--master-addr localhost`.
d) Les deux nœuds se joignent, puis le premier all-reduce bloque ; `getent hosts $(hostname)` affiche `127.0.1.1 worker-1` sur `worker-1`.
e) Au milieu de l'epoch 2, `worker-1` affiche `RuntimeError: […] Connection closed by peer […]`.

### P10.6 — Le budget mémoire avec ZeRO 🧠 ★★ ⏱️ 10 min
*P10 §5*

Un modèle de 1,5 milliard de paramètres, AdamW, tout en float32 ; 4 GPU de 24 Go.

a) Mémoire par GPU (paramètres, gradients, états de l'optimiseur, sans les activations) avec DDP, ZeRO-1, ZeRO-2 et ZeRO-3 (FSDP). Lesquels laissent au moins 6 Go pour les activations ?
b) Par rapport à DDP, combien ZeRO-2 et ZeRO-3 échangent-ils par pas ?
c) Avec 8 GPU au lieu de 4, que deviennent ces quatre nombres ?
d) Pourquoi FSDP ne servirait-il à rien pour le CNN de TriVision ?

---

## 🔨 Katas

### P10.7 — L'all-reduce, à la main 🔨 ★★★ ⏱️ 1 h
*P10 §2 · `katas/allreduce.py` · tests : `test_allreduce.py`*

Écris `all_reduce_mean` (la moyenne d'un tenseur sur tous les rangs, avec `torch.distributed`), `average_gradients` (ce que fait DDP après `backward()`), et `ring_all_reduce`, qui **simule** l'all-reduce en anneau avec NumPy, pas à pas, et compte les valeurs envoyées par chaque rang. Les tests lancent trois vrais processus gloo pour les deux premières, et comparent la troisième à une simple somme pour cinq combinaisons de rangs et de tailles (dont 5 rangs et 3 valeurs : des morceaux vides).

### P10.8 — Le partage des données 🔨 ★★ ⏱️ 35 min
*P10 §3 · `katas/sampler.py` · tests : `test_sampler.py`*

Écris `shard_indices`, qui donne au rang `rank` **exactement** la même liste d'indices que `DistributedSampler` (avec et sans mélange, avec et sans `drop_last`, pour une epoch donnée), et `check_partition`, qui dit comment les parts de tous les rangs couvrent le jeu de données (tailles, indices manquants, doublons, valeurs hors limites). Les tests comparent ta liste à celle du vrai `DistributedSampler` pour dix cas et deux epochs. Puis, dans ta feuille, retrouve avec ton kata (`check_partition` des parts des 4 rangs) les nombres que la fiche §3 donne pour les 1 765 images d'entraînement de TriVision : images par rang, images vues deux fois par epoch.

### P10.9 — DDP égale un grand batch 🔨 ★★ ⏱️ 40 min
*P10 §3 · `katas/equivalence.py` · tests : `test_equivalence.py`*

Écris `simulated_ddp_step`, un pas de DDP simulé dans un seul processus avec une liste de copies du modèle, et `scaled_learning_rate` (règles `"linear"`, `"sqrt"` et `"none"`). Les tests vérifient que les copies restent identiques, que des parts égales donnent exactement le pas d'un grand batch, et comparent ta simulation à un **vrai** DDP de 2 puis 4 processus. `train_ddp.py` (le lab) importe ta fonction `scaled_learning_rate`.

### P10.10 — Sauvegarder à plusieurs 🔨 ★ ⏱️ 20 min
*P10 §3 · `katas/safe_save.py` · tests : `test_safe_save.py`*

Écris `unwrap` (le modèle sous son enveloppe DDP), `save_checkpoint` (le rang 0 seul écrit, de façon atomique, puis tous les rangs attendent) et `load_checkpoint`. Un test espionne l'ordre des actions de chaque rang ; un autre lance trois vrais processus et vérifie qu'un seul fichier, complet, a été écrit. `train_ddp.py --save` utilise tes fonctions.

---

## 🐛 Débogage

### P10.11 — L'epoch qui se répète 🐛 ★ ⏱️ 15 min
*P10 §3 · `katas/epoch_bug.py` · tests : `test_epoch_bug.py`*

Lis la docstring du module, puis, avant de corriger, depuis `mon_travail/P10_entrainer_plusieurs/katas` :

```python
from epoch_bug import epoch_orders

for rank in range(3):
    print(rank, epoch_orders(12, 3, rank=rank, epochs=3))
```

Décris ce que tu vois (d'une epoch à l'autre, et d'un rang à l'autre). Puis corrige, et réaffiche.

### P10.12 — Le checkpoint que tout le monde écrit 🐛 ★★ ⏱️ 25 min
*P10 §3 · `katas/checkpoint_bug.py` · tests : `test_checkpoint_bug.py`*

La docstring décrit trois symptômes rapportés par l'équipe. Pour chacun, écris dans ta feuille la ligne du code qui le cause, ou ce qui **manque** au code, **avant** de corriger (un symptôme peut avoir deux causes). Puis corrige ta copie : le contrat de la docstring doit tenir avec 4 rangs.

---

## 🧪 Labs

### P10.13 — DDP sur la VM `dev` 🧪 🔮 ★★ ⏱️ 1 h 15
*P10 §2, §3 et §5 · `03_lab.md`, étapes A, B, C et E*

Suis le lab. Ce qui est évalué (dans ta feuille de réponses) :

1. **Étape B** : la sortie de `hello_dist.py` et de `ddp_inside.py`, et ton explication des trois observations de `ddp_inside.py`.
2. **Étape C** : tes prédictions **écrites avant** d'exécuter ; ton tableau des configurations (processus × threads, batch effectif, pas, images/s, accuracy) ; la configuration la plus rapide sur ta VM, expliquée ; le test de ton checkpoint dans un modèle ordinaire ; tes conclusions sur le learning rate.
3. **Étape E** : les sorties de `fsdp_demo.py` à 2 et 4 rangs, et le calcul qui les retrouve.

### P10.14 — DDP sur deux VM 🧪 🔮 ★★★ ⏱️ 2 h
*P10 §4 · `03_lab.md`, étape F*

1. **F1 à F4** : les commandes de création des VM `worker-1` et `worker-2`, `sudo ufw status` sur chacune, et la version de PyTorch des deux.
2. **F5** : la sortie de `hello_dist.py` sur les deux nœuds.
3. **F6** : tes prédictions, puis les sorties de `train_ddp.py` (un worker seul, puis les deux) et d'`allreduce_bench.py` entre les deux VM ; ta conclusion : le homelab va-t-il plus vite à deux workers qu'avec la VM `dev` seule ? Pourquoi ?
4. **F7** : ce qu'affiche chaque nœud quand l'autre manque, puis quand il s'arrête en route.

### P10.15 — DDP sur deux T4 🧪 🔮 📏 🚀 ★★ ⏱️ 50 min
*P10 §6 · `03_lab.md`, étape G · Kaggle, « GPU T4 x2 », environ 45 min de quota*

1. **G1 et G2** : la sortie de `nvidia-smi` et la version de PyTorch de Kaggle.
2. **G3** : tes prédictions, puis les sorties de `train_ddp.py` sur un, puis deux GPU ; l'accélération S et l'efficacité E calculées à partir de **tes** mesures.
3. **G4** : la sortie d'`allreduce_bench.py` avec NCCL et celle de `--bench-comm` ; compare la bande passante mesurée à celle qu'annonce NVIDIA pour le PCIe de la T4.

---

## 📏 Mesures

### P10.16 — L'efficacité du passage à l'échelle 📏 🔮 ★★ ⏱️ 30 min
*P10 §2 et §6 · `03_lab.md`, étape D*

Prédis d'abord, pour ta VM `dev`, l'efficacité de DDP à 2 puis 4 rangs de 3 threads chacun, par rapport à 1 rang de 3 threads : plus haute, à peu près égale ou plus basse que les 89 % de la machine de génération (2 rangs d'un thread), et pourquoi. Mesure (étape D), calcule S et E à partir de **tes** débits, mesure le coût de l'échange avec `--bench-comm` et la bande passante de ta VM avec `allreduce_bench.py`, puis réponds aux trois questions de l'étape D4 : (a) d'où vient la perte d'efficacité ? (b) le coût de l'échange de ResNet-18 est-il cohérent avec ta bande passante ? (c) à partir de combien de rangs n'ajouterais-tu plus de processus sur ta VM ?

---

## 💼 Entretiens

> Réponds **à voix haute**, en une minute, sans notes ; enregistre-toi si tu peux. Puis compare avec la réponse modèle de `05_solutions.md`.

### P10.17 — « Comment entraîner ce modèle sur 8 GPU ? » 💼 ★★ ⏱️ 5 min
*P10 §1, §5 et §6*

L'interlocuteur décrit un modèle de 2 milliards de paramètres qui s'entraîne sur un GPU de 80 Go en précision mixte, en 6 jours. Relances probables : « Et si le modèle ne tenait plus sur un GPU ? » ; « Combien de temps avec 8 GPU ? » ; « Comment savez-vous que vos 8 GPU sont bien utilisés ? »

### P10.18 — « Que fait DDP pendant un pas ? » 💼 ★★ ⏱️ 5 min
*P10 §2 et §3*

Relances probables : « Pourquoi les poids restent-ils identiques sans être échangés ? » ; « Qu'est-ce qu'un all-reduce en anneau, et pourquoi passe-t-il à l'échelle ? » ; « Quels bugs avez-vous déjà rencontrés en distribué ? »

### P10.19 — « DDP, FSDP ou DeepSpeed ? » 💼 ★★ ⏱️ 5 min
*P10 §5*

Relances probables : « Que découpe ZeRO-3, et que coûte-t-il ? » ; « Pourquoi pas toujours FSDP ? » ; « Comment sauvegardez-vous un modèle FSDP ? »
