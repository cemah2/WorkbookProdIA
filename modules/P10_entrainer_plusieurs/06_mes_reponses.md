# P10 · Mes réponses

> Ta copie personnelle (`mon_travail/P10_entrainer_plusieurs/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`.

## P10.1 — Quelle forme de parallélisme ?

| Cas | Forme essayée d'abord | Pourquoi |
|---|---|---|
| a | | |
| b | | |
| c | | |
| d | | |

## P10.2 — Dérouler un all-reduce

a)
- all-reduce :
- broadcast depuis le rang 3 :
- reduce-scatter :

b)
c)
d)
e)

## P10.3 — Lire ce que donne `torchrun`

a)

| Processus | `RANK` | `LOCAL_RANK` | `WORLD_SIZE` | `LOCAL_WORLD_SIZE` |
|---|---|---|---|---|
| premier du nœud 1 | | | | |
| second du nœud 1 | | | | |

b)
c)
d)

## P10.4 — Batch effectif et learning rate

a)
b)
c)
d)
e)

## P10.5 — Deux nœuds qui ne se parlent pas

| Cas | Cause probable | Vérification ou remède |
|---|---|---|
| a | | |
| b | | |
| c | | |
| d | | |
| e | | |

## P10.6 — Le budget mémoire avec ZeRO

a)

| | Octets par paramètre | Go par GPU (4 GPU) | Reste sur 24 Go |
|---|---|---|---|
| DDP | | | |
| ZeRO-1 | | | |
| ZeRO-2 | | | |
| ZeRO-3 (FSDP) | | | |

b)
c)
d)

## P10.7 — L'all-reduce, à la main

Kata dans `katas/allreduce.py`. Notes (ce qui t'a bloqué, ce que tu as compris) :

## P10.8 — Le partage des données

Kata dans `katas/sampler.py`. TriVision sur 4 rangs : images par rang = … ; images vues deux fois par epoch = …

## P10.9 — DDP égale un grand batch

Kata dans `katas/equivalence.py`. Notes :

## P10.10 — Sauvegarder à plusieurs

Kata dans `katas/safe_save.py`. Notes :

## P10.11 — L'epoch qui se répète

Avant correction, ce que je vois :

```text

```

La cause :
Après correction :

## P10.12 — Le checkpoint que tout le monde écrit

| Symptôme | Ligne en cause, ou ce qui manque | Correction |
|---|---|---|
| fichier illisible | | |
| le rang 3 repart trop tôt | | |
| `Missing key(s)` / `Unexpected key(s)` | | |

## P10.13 — DDP sur la VM `dev`

**Étape B** — sorties de `hello_dist.py` et de `ddp_inside.py` :

```text

```

(a) (b) (c)

**Étape C** — 🔮 mes prédictions (avant de lancer) :

| Lancement | Processus × threads | Batch effectif | Learning rate | Pas (médiane) | Images/s | Accuracy |
|---|---|---|---|---|---|---|
| `python train_ddp.py` | 1 × 12 | | | | | |
| `--nproc-per-node 2` | 2 × 6 | | | | | |
| `--nproc-per-node 4` | 4 × 3 | | | | | |
| `--nproc-per-node 2 --threads 1` | 2 × 1 | | | | | |

La configuration la plus rapide sur ma VM, et pourquoi :

Le checkpoint (C3) :

```text

```

C4 — 🔮 mes prédictions :
1. Même batch effectif (1 × 64 contre 2 × 32) :
2. Règles de learning rate à 4 processus :

| Règle | Learning rate | Loss de la dernière epoch | Accuracy |
|---|---|---|---|
| none | | | |
| sqrt | | | |
| linear | | | |

Mes conclusions :

**Étape E** — sorties de `fsdp_demo.py` et calcul :

```text

```

## P10.14 — DDP sur deux VM

F1 à F4 — commandes, `sudo ufw status` des deux workers, versions de PyTorch :

```text

```

F5 — `hello_dist.py` sur les deux nœuds :

```text

```

F6 — 🔮 mes prédictions (a) (b) (c) :

| Lancement | Images/s | Accuracy |
|---|---|---|
| `worker-1` seul | | |
| deux workers | | |

Bande passante entre les deux VM (`allreduce_bench.py`, grandes tailles) :
Ma conclusion :

F7 — les pannes : (1) nœud seul ; (2) Ctrl+C sur `worker-2` :

## P10.15 — DDP sur deux T4

G1 — `nvidia-smi`, version de PyTorch :
G3 — 🔮 mes prédictions (a) (b) :

| Lancement | Images/s | Accuracy |
|---|---|---|
| 1 GPU | | |
| 2 GPU | | |

S = … ; E = …

G4 — bande passante NCCL (grandes tailles), part de l'échange (`--bench-comm`), chemin (`via …`) :
(a) (b) (c)

## P10.16 — L'efficacité du passage à l'échelle

🔮 Mes prédictions (avant de mesurer) : E(2) = … ; E(4) = … ; pourquoi :

| Rangs × threads | Images/s | S(N) | E(N) |
|---|---|---|---|
| 1 × 3 | | 1 | 100 % |
| 2 × 3 | | | |
| 4 × 3 | | | |

Coût de l'échange (`--bench-comm`, 4 rangs) : CNN … ; ResNet-18 … ; bande passante (2 et 4 rangs) :
(a) (b) (c)

## P10.17 — « Comment entraîner ce modèle sur 8 GPU ? »

Mes points clés (après m'être enregistré) :

## P10.18 — « Que fait DDP pendant un pas ? »

Mes points clés :

## P10.19 — « DDP, FSDP ou DeepSpeed ? »

Mes points clés :
