# PJ2 · TriVision 1 : entraîner le modèle

| | |
|---|---|
| **Quand** | après P10 et le checkpoint CP5 de workbookIA (la partie V : CNN, PyTorch en pratique) |
| **Durée** | 18 h environ, en six jalons (J1 à J6) de 2 h à 4 h |
| **Machines** | 🖥️ la VM `dev` (tout le projet), la VM `services` (MLflow), GitHub (dépôt et CI) ; 🚀 un notebook Kaggle « GPU T4 x2 » (jalon J5, environ 1 h de quota) ; en option, les VM `worker-1` et `worker-2` de P10 |
| **Prérequis** | P02 (uv, ruff, pytest, CI), P05 (MLflow sur `services`, tunnel `services-mlflow`, `git_dirty`, comparer honnêtement), P07 (tenseurs, autograd), P08 (la boucle, le checkpoint atomique, TriVision dans `/data/trivision`), P09 (profiler, précision mixte, `channels_last`), P10 (DDP, `torchrun`, `DistributedSampler`, efficacité) ; PJ1 conseillé (un projet de bout en bout, l'intervalle de Wilson) |
| **Ce que tu rends** | un **dépôt GitHub public à toi**, `trivision-train`, avec sa CI verte, son README (qui est le **rapport** du projet) et sa model card ; tes runs dans l'expérience MLflow `pj2-trivision` |
| **Kit** | [`depart/`](depart/) : le paquet `trivision` (configuration, données, modèles, boucle, entraînement distribué, profilage, évaluation), avec les fonctions à écrire et leur contrat, et 54 cas de test de contrat |
| **Évaluation** | [`GRILLE.md`](GRILLE.md) (sur 20) ; indices gradués dans [`04_indices.md`](04_indices.md) ; solution de référence dans [`solution/`](solution/) |

Dans les modules P07 à P10, tu as appris chaque geste à part : la boucle, la reprise, le profilage, la précision mixte, DDP. Ce projet les assemble dans **un** dépôt d'entraînement de qualité professionnelle, sur le fil rouge TriVision : un modèle de vision qui trie les déchets d'un tapis roulant. À la fin, tu as un modèle choisi honnêtement, un rapport chiffré, et une chaîne d'entraînement que n'importe qui peut relancer, interrompre, reprendre et répartir sur plusieurs processeurs. PJ3 mettra ce modèle en production.

> 💡 **Comment travailler** — Lis tout ce cahier des charges avant de commencer. Avance jalon par jalon : chaque jalon a un critère « fini quand ». Bloqué plus de 20 minutes ? Les indices (`04_indices.md`), un par un. N'ouvre `solution/` qu'à la fin, pour comparer : la grille vérifie des choses que la solution ne peut pas faire à ta place (tes mesures, ta VM, tes runs, ta CI).

---

## 1. Le contexte

TriVision, la PME du fil rouge, trie les déchets d'un centre de recyclage. Une caméra photographie chaque objet qui passe sur le tapis ; un bras le pousse ensuite dans le bac de son matériau. Il faut un modèle qui reconnaît **six matériaux** : carton (`cardboard`), verre (`glass`), métal (`metal`), papier (`paper`), plastique (`plastic`) et le reste (`trash`).

Le responsable technique ne veut pas seulement « un bon modèle ». Il veut :
- une **accuracy de validation d'au moins 0,85** pour le modèle retenu, et une estimation honnête de ce qu'il fera sur des images jamais vues (le test, regardé une seule fois) ;
- un entraînement qu'on peut **relancer** à l'identique, **interrompre** et **reprendre** sans perdre le travail fait, et **suivre** dans MLflow ;
- savoir **combien de temps** coûte un entraînement, sur le homelab et sur GPU, et ce qu'on gagne à ajouter des processeurs ;
- un **rapport** : ce qui marche, ce qui ne marche pas, et pourquoi.

> 📖 **Définition** — Un **run** est un entraînement complet, avec sa configuration, ses métriques et ses fichiers. Ici, chaque run écrit son dossier `runs/<nom>/` (configuration résolue, description de l'environnement, historique par epoch, checkpoints), puis on l'envoie dans MLflow. Un **rapport d'entraînement** dit, run par run, ce qui a été essayé, avec quel résultat, mesuré sur quelle machine, et ce qu'on en conclut.

> 🧩 **Le minimum à savoir : le transfer learning** (*apprentissage par transfert* ; workbookIA le développera au chapitre bonus B1) — Un réseau entraîné sur ImageNet (1,2 million de photos, 1 000 catégories) a appris dans ses premières couches des détecteurs généraux : bords, textures, motifs, morceaux d'objets. Pour une nouvelle tâche avec peu d'images, on **réutilise** ces couches au lieu de partir de poids aléatoires. Concrètement, avec ResNet-18 :
> 1. on crée le réseau, on charge les poids d'ImageNet ;
> 2. on remplace sa dernière couche (la **tête**, `fc` : 512 entrées, 1 000 sorties) par une couche neuve à 6 sorties ; le reste s'appelle la **backbone** (l'« épine dorsale ») ;
> 3. on entraîne d'abord la tête seule quelques instants (backbone **gelée** : ses paramètres ne reçoivent pas de gradient), pour qu'une tête aléatoire n'envoie pas de grands gradients désordonnés dans des poids déjà bons ;
> 4. puis on **dégèle** et on affine tout, avec un learning rate plus petit pour la backbone que pour la tête (*fine-tuning*) ;
> 5. on normalise les images **comme pendant le pré-entraînement** (moyenne et écart type des canaux d'ImageNet), sinon les entrées ne ressemblent plus à ce que les couches ont appris.
>
> Avec 1 765 images d'entraînement, l'écart est net : sur la machine de génération, le petit CNN de P09 atteint 0,735 d'accuracy de validation en 15 epochs ; ResNet-18 pré-entraîné, 0,878 en 8 (§6, J3).

> 🔗 **Pont** — workbookIA ch. 21 (les CNN, les blocs résiduels de ResNet), ch. 23 et 24 (PyTorch en pratique : boucle, sauvegarde, recherche d'hyperparamètres), et le mini-projet MP5 du checkpoint CP5 (un classifieur CIFAR-10 de bout en bout) : PJ2 refait ce chemin avec les outils d'un ingénieur, sur des données à toi.

## 2. Les données et les poids

**Les images** sont celles de TriVision depuis P08 : **TrashNet** (G. Thung et M. Yang, Stanford, 2016 ; licence **MIT**), dans sa version redimensionnée (512 × 384), à une révision figée de sa page Hugging Face et vérifiée par son empreinte SHA-256. L'archive contient 2 527 photos, mais trois y figurent deux fois, sous deux étiquettes différentes (un verre rangé aussi en métal, par exemple) : les six fichiers sont exclus, il reste **2 521 images**. Le **découpage figé** de P08 (`trivision_split.csv`, dans le paquet) donne 1 765 images d'entraînement, 378 de validation et 378 de test. Sur `dev`, tout est déjà dans `/data/trivision/` depuis P08 à P10 : l'archive, les images, et le **cache** `cache_128x96.pt` (les images décodées une fois en `uint8`, 93 Mo ; `ls -lh` affiche `89M`, parce qu'il compte en Mio : 1 Mio = 1 048 576 octets).

**Les poids pré-entraînés** de ResNet-18 viennent de torchvision (`ResNet18_Weights.IMAGENET1K_V1`, 69,76 % de top-1 sur ImageNet) : un fichier de 46,8 Mo, `resnet18-f37072fd.pth`, téléchargé une fois dans `~/.cache/trivision/` et vérifié par son SHA-256 complet (`f37072fd…07ec` ; le nom du fichier n'en porte que les 8 premiers chiffres). Ni les données, ni les poids, ni les runs n'entrent dans git.

> ⚠️ **Piège : la licence des poids** — Le code de torchvision est sous licence BSD-3, mais sa documentation prévient que les modèles pré-entraînés peuvent avoir leurs propres conditions, issues des données qui ont servi à les entraîner ; or ImageNet n'autorise que la recherche non commerciale. Pour un portfolio et l'apprentissage, aucun problème ; pour un produit vendu, il faudrait vérifier avec un juriste, ou s'en passer. Ton README doit le dire.

## 3. Les livrables

Dans **ton** dépôt public `trivision-train` :

1. **Le code** (`src/trivision/`), complété à partir du kit, et **tes tests** : ceux du kit, plus au moins six de ton cru (deux par jalon de code, J1 à J3), sans réseau ni vraies données.
2. **`uv.lock`, `conf/train.yaml`**, et rien de lourd ni de secret dans l'historique git.
3. **Une CI** (`.github/workflows/ci.yml`) verte sur le dernier commit : tests et ruff, puis un entraînement court sur les vraies données.
4. **`README.md`** : le rapport (le modèle du kit, rempli), avec ses figures dans `figures/` (augmentation, courbes, matrice de confusion, erreurs).
5. **`MODEL_CARD.md`** : la fiche du modèle final (le modèle du kit, rempli).

Dans MLflow (expérience `pj2-trivision`) : chaque run comparé dans le README, dont au moins TriNet, ResNet-18 depuis zéro, ResNet-18 pré-entraîné, une ablation, un run DDP sur le homelab et deux runs de Kaggle (1 et 2 GPU) ; le run final porte son évaluation de test.

## 4. Les contraintes

Chaque contrainte est **observable** : la grille vérifie exactement ces points.

| Domaine | Contrainte |
|---|---|
| Configuration | tout hyperparamètre vit dans `conf/train.yaml` ou dans un *override* de la ligne de commande (`train.epochs=15` : une *surcharge* `section.clé=valeur`, qui remplace la valeur du fichier pour ce run) ; chaque run garde sa configuration résolue (`config.yaml`) ; chaque run du README se relance par une commande donnée |
| Reproductibilité | même configuration, même machine, mêmes threads : mêmes métriques ; tout le hasard de l'entraînement dérive de `(seed, epoch, rang)` ; un run interrompu puis repris finit **identique** à un run d'une traite (un test le vérifie, et une démonstration sur les vraies données est rapportée) |
| Suivi | chaque run comparé est dans MLflow : paramètres, métriques par epoch (`step` = epoch), tags (`git_commit`, `git_dirty` à `false`, `cache_sha256`, versions, appareil, nombre de rangs), `best.pt` et l'historique en artefacts ; les runs de Kaggle y sont rapatriés |
| Protocole | les modèles se départagent sur la validation, avec l'intervalle de Wilson de chaque accuracy ; la règle de choix du modèle final est écrite avant d'évaluer le test ; le test est évalué **une fois**, pour le seul modèle final |
| Objectif | modèle final : accuracy de validation ≥ 0,85 (ResNet-18 pré-entraîné l'atteint en 128 × 96 sur CPU) |
| Vitesse | un profil lu et interprété ; au moins un réglage mesuré ; un entraînement DDP sur le homelab avec son accélération et son efficacité ; 🚀 un run sur 1 T4 et un run sur 2 T4 (DDP, NCCL, précision mixte float16), même configuration |
| Tests et CI | les tests du kit et au moins six à toi passent, sans réseau ; la CI exécute ruff, pytest, puis télécharge les données, entraîne deux epochs et évalue |
| Documentation | README (le rapport) et model card avec des chiffres **réels** et la machine qui les a produits ; une analyse des erreurs du test ; au moins quatre limites honnêtes |

## 5. Démarrer

Sur `dev`, crée ton dépôt à partir du kit, **en dehors** du dossier du workbook :

```bash
cp -r ~/WorkbookProdIA/projets/PJ2_trivision/depart ~/trivision-train
cd ~/trivision-train
git init -b main
uv sync --locked
uv run pytest
```

`uv sync --locked` installe Python 3.13, PyTorch et torchvision dans leur version **CPU** (le `pyproject.toml` les fait venir de l'index de PyTorch, comme en P07), MLflow (groupe `train`) et les outils (groupe `dev` : pytest, ruff, et scikit-learn, qui sert d'oracle aux tests du rapport). **Résultat attendu** : `37 failed, 13 passed, 4 errors`. Les 13 tests qui passent portent sur le code fourni (configuration, données, `unwrap`, la construction des deux modèles sans poids pré-entraînés) ; les autres s'arrêtent sur `NotImplementedError: PJ2 J…`, qui dit à quel jalon appartient la première fonction manquante (les 4 *errors* viennent de fixtures qui entraînent un petit modèle, donc du jalon J2). Seul `test_distributed.py` affiche autre chose : `ProcessRaisedException`, l'erreur d'un des deux processus qu'il lance, avec le `NotImplementedError` dans sa trace.

Puis crée sur GitHub un dépôt **public** vide nommé `trivision-train` (sans README ni licence) et relie-le comme en P02 (lab, étape C) :

```bash
git add -A
git commit -m "Start from the PJ2 kit"
git remote add origin git@github.com:<ton-identifiant>/trivision-train.git
git push -u origin main
```

**Ce que contient le kit.**

| Fichier | État |
|---|---|
| `pyproject.toml` (ruff avec les règles de P02), `uv.lock`, `.python-version`, `.gitignore`, `conf/train.yaml` | fournis |
| `config.py` (configuration et *overrides*), `data.py` (téléchargement, empreinte, découpage, cache), `distributed.py` (un processus par appareil, P10), `train.py` (l'orchestration : chargeurs, modèle, DDP, reprise, dossier du run), `profile.py`, `evaluate.py`, `compare.py`, `look.py` | fournis : lis-les, ils appellent tes fonctions |
| `augment.py` (J1) ; `schedule.py`, `checkpoint.py`, `loop.py`, `tracking.py` (J2) ; `models.py` (J3 : le modèle pré-entraîné, le gel, les groupes de paramètres) ; `report.py` (J3 : `wilson_interval`, dont `compare` a besoin ; J6 : le reste) | **à écrire** : chaque fonction a sa signature et son contrat (docstring en anglais) |
| `tests/` | 54 cas de test de contrat ; à toi d'en ajouter |
| `.github/workflows/ci.yml` | squelette commenté, **à compléter** (J1 et J6) |
| `README.md`, `MODEL_CARD.md` | plans commentés, **à remplir** |

> 💡 **Le dépôt est à toi** — Tu peux tout changer : un autre modèle, une autre augmentation, une autre organisation. Deux règles : les contraintes du §4 restent vraies, et ce que tu changes est expliqué dans ton README.

> ⚠️ **Piège : un run sur du code non commité** — `train.py` note dans `run.json` le commit et si le dépôt a des modifications non commitées (`git_dirty`, P05 §3). Un run comparé dans le README doit venir d'un code commité : commite **avant** de lancer, et lance depuis la racine du dépôt (le dossier `runs/` est ignoré par git, il ne salit rien).

## 6. Les jalons

### J1 · Le dépôt, les données et l'augmentation (2 h 30)

1. Vérifie que les données de P08 à P10 sont là : `ls -lh /data/trivision` doit montrer `trashnet-resized.zip`, `images/` et `cache_128x96.pt`. S'il manque quelque chose : `uv run python -m trivision.data download` (empreinte vérifiée), puis `uv run python -m trivision.data cache --size 128x96`.
2. Explore le cache dans une session `uv run python`, et note tes chiffres : ils iront dans le README.

   ```python
   import torch
   from trivision.data import CLASSES, CachedImages, cache_path

   print(CLASSES)
   path = cache_path("/data/trivision", "128x96")
   for part in ("train", "val", "test"):
       data = CachedImages(path, part)
       counts = torch.bincount(data.labels, minlength=6).tolist()
       print(part, data.images.shape, data.images.dtype, counts)
   ```

   Chaque classe est-elle aussi fréquente dans les trois parties ? Laquelle est rare ?
3. Écris `augment_batch` (`augment.py`) : un miroir gauche-droite une fois sur deux, et un petit décalage. Puis `uv run python -m trivision.look --out figures/look.png` (le dossier `figures/` est créé s'il n'existe pas) et regarde l'image : une photo de chaque classe, puis trois versions augmentées de chacune. L'augmentation produit-elle des photos plausibles d'un tapis ?
4. Complète la CI : ruff (`check`, puis `format --check`) avant pytest. Ajoute deux tests à toi (par exemple : le bord du décalage reprend les pixels du bord ; un batch d'une seule image).

**Fini quand** : `uv run pytest tests/test_augment.py tests/test_config_data.py` est vert, tu as tes effectifs et `figures/look.png`, et la CI de ton push tourne : `ruff` passe, et `pytest` y échoue encore sur les fonctions des jalons suivants. Une CI **rouge** est normale jusqu'à la fin de J6 ; ce qui compte à ce stade, c'est que les étapes `ruff` soient vertes et que les tests de J1 passent dans le journal du job.

### J2 · Une boucle d'entraînement qui reprend et se trace (4 h)

1. `schedule.py` (`lr_factor` : warmup linéaire puis cosinus), `checkpoint.py` (écriture atomique par le seul processus principal, lecture sûre), `loop.py` (`train_one_epoch`, `evaluate`). Les tests de `test_schedule.py`, `test_checkpoint.py`, `test_loop.py` et `test_resume.py` (sauf le cas pré-entraîné, qui attend J3) doivent passer.
2. **Commite**, puis un premier vrai run, le petit CNN de P09 depuis zéro :

   ```bash
   uv run python -m trivision.train model.name=trinet train.lr=3e-3 train.epochs=15 run.name=trinet-128
   ```

   **Résultat attendu** (première ligne, sur la machine de génération, 2 vCPU) : `run runs/trinet-128: trinet 128x96, world 1 (cpu, 2 threads per rank), batch 32 per rank (global 32), lr 3.00e-03 (sqrt), 55 steps per epoch` ; puis une ligne par epoch. Sur `dev`, la ligne dit 12 threads. Ouvre `runs/trinet-128/history.csv`, `run.json` et `config.yaml` : que contient chacun ?

   Tes accuracies peuvent différer de quelques centièmes de celles de ce cahier des charges : un `augment_batch` qui tire ses nombres dans un autre ordre (les décalages avant le miroir, par exemple) produit d'autres images augmentées, tout aussi correctes. Ce qui doit être **identique**, c'est ton propre run relancé avec la même commande sur la même machine.

   > ⚠️ **Piège : un run d'une seule epoch** — Le warmup dure `train.warmup_epochs` (1 dans `conf/train.yaml`) et doit être plus court que le run : pour un essai rapide à une epoch, ajoute `train.warmup_epochs=0`, sinon la configuration est refusée avec un message qui le dit.
3. **La reprise.** Lance le même run sous un autre nom, arrêté après 5 epochs comme par une panne, puis reprends-le :

   ```bash
   uv run python -m trivision.train --stop-after 5 model.name=trinet train.lr=3e-3 train.epochs=15 run.name=trinet-cut
   uv run python -m trivision.train --resume runs/trinet-cut
   ```

   La reprise relit la configuration du run (`runs/trinet-cut/config.yaml`) : pas besoin de répéter les *overrides*. Compare ensuite les poids des deux `last.pt` :

   ```python
   import torch
   from trivision.checkpoint import load_checkpoint

   a = load_checkpoint("runs/trinet-128/last.pt")["model"]
   b = load_checkpoint("runs/trinet-cut/last.pt")["model"]
   print(len(a), "tensors, identical:", all(torch.equal(a[k], b[k]) for k in a))
   ```

   Ils doivent être **identiques** (`True`). Garde la sortie pour le README.
4. `tracking.py` (`log_run`). Vérifie le tunnel `services-mlflow` et la variable `MLFLOW_TRACKING_URI` (P05), puis `uv run python -m trivision.tracking runs/trinet-128`. Dans l'interface de MLflow, ouvre le run : une courbe par métrique, une valeur par epoch.
5. Ajoute deux tests à toi (par exemple : un `AdamW` rechargé fait le même pas suivant ; le planning avec un seul pas).

**Fini quand** : tous les tests du jalon passent, `trinet-128` est dans MLflow avec `git_dirty` à `false`, et tu as la preuve de la reprise exacte.

### J3 · Le transfer learning (3 h)

1. `models.py` : la branche `resnet18_pretrained` de `build_model` (le 🧩 du §1), `set_backbone_trainable`, `param_groups` ; puis `wilson_interval` dans `report.py` (la formule de PJ1), dont `compare` a besoin pour comparer les runs. Tout `uv run pytest` passe maintenant, sauf ce qui attend J6 : le reste de `test_report.py` et `test_evaluate_compare.py::test_evaluate_val_then_test_once`.
2. Les deux autres modèles, **commités** puis tracés comme au J2 :

   ```bash
   uv run python -m trivision.train model.name=resnet18 train.epochs=15 run.name=r18-128
   uv run python -m trivision.train run.name=r18p-128        # conf/train.yaml : pré-entraîné, 8 epochs
   ```

3. **Une ablation** (on retire ou change **un seul** élément d'une recette pour mesurer ce qu'il apporte) : une seule option change par rapport à `r18p-128` (par exemple `model.freeze_epochs=0`, ou `train.backbone_lr_factor=1.0`, ou `train.augment=false`). Prédis le résultat **avant**, puis compare les intervalles de Wilson (`uv run python -m trivision.compare runs/*`) et conclus en tenant compte du bruit.
4. Ajoute deux tests à toi (par exemple : les learning rates des deux groupes ; une backbone gelée ne bouge pas pendant un pas).

**Fini quand** : les trois modèles et l'ablation sont dans MLflow ; tu as le tableau de `compare` et ta conclusion.

### J4 · Vite, et à plusieurs sur le homelab (2 h 30)

1. **Le profil** de la configuration de `r18p-128` : `uv run python -m trivision.profile` (5 pas d'échauffement non mesurés, puis 20 pas mesurés, toute la backbone dégelée). Lis le tableau des opérateurs et la part des données. **Résultat attendu** (dernière ligne, machine de génération, 2 vCPU) : `resnet18_pretrained 128x96, batch 32, 2 threads: data 3.6 ms + step 451.9 ms (median of 20), data 1 % of the time, 70 images/s`. La trace est écrite dans `runs/profile/` sur `dev` ; pour l'ouvrir dans Perfetto (P09 §1), copie-la sur ton poste (`scp dev:trivision-train/runs/profile/trace_….json .`, depuis ton poste), puis glisse le fichier dans https://ui.perfetto.dev.
2. **Un réglage** : essaie `train.channels_last=true`, puis `train.num_workers=2` (et, si tu veux, `train.threads`), un seul à la fois, **deux mesures** chacun avec `profile`. Garde ce qui aide vraiment (un vrai run le confirme), abandonne le reste, et note les chiffres.
3. **DDP sur `dev`** : le run `r18p-128` (un processus ; `train.threads=0` lui donne les 12 threads de `dev`, sa première ligne le dit) contre le même à deux processus de 6 threads :

   ```bash
   uv run torchrun --standalone --nproc-per-node 2 -m trivision.train train.threads=6 run.name=r18p-128-ddp2
   ```

   `torchrun` affiche d'abord un avertissement (`Setting OMP_NUM_THREADS environment variable for each process to be 1 in default…`) : sans effet ici, puisque `train.threads` fixe lui-même les threads de chaque processus (la première ligne du run le confirme). Calcule l'accélération et l'efficacité (P10 §6) avec le débit de `summary.json`, compare les accuracies (le batch effectif a doublé : quel learning rate le run a-t-il pris ?), et explique. En option : le même run sur `worker-1` et `worker-2` (P10, lab, étape F).
4. Envoie ces runs dans MLflow.

> ⚠️ **Piège : geler avant DDP** — DDP ne synchronise que les paramètres qui demandent un gradient **au moment où on le construit**. Si l'on gèle la backbone, qu'on construit DDP, puis qu'on la dégèle, ses gradients ne sont jamais moyennés : chaque processus affine sa propre backbone, sans erreur ni avertissement. Mesuré sur la machine de génération, avec deux processus et une couche gelée avant DDP puis dégelée : `first layer identical on both ranks after one step: False`. C'est pourquoi `train.py` construit DDP avec toute la backbone dégelée, puis la gèle (lis la fonction `build`).

**Fini quand** : tu as, pour le README, le profil interprété, le réglage mesuré, et le tableau DDP ($S$, $E$, accuracy).

### J5 · 🚀 Sur deux GPU (2 h)

> 🚀 **GPU** — Plateforme : **Kaggle** (gratuit). Accélérateur : **GPU T4 x2**. Paquets : ceux de Kaggle (PyTorch, torchvision, PyYAML et matplotlib y sont ; n'installe rien, MLflow n'y sert pas). Durée : environ 1 h de session ; arrête-la à la fin. Limites de la T4 (BIBLE §4.2) : pas de bfloat16 natif, pas de FlashAttention 2 : la précision mixte se fait en float16, avec un `GradScaler`.

1. Nouveau notebook, **Settings → Accelerator → GPU T4 x2**, **Internet → On** (les deux exigent un compte Kaggle vérifié par téléphone, P09). Clone **ton** dépôt et prépare les données et un cache plus grand (le GPU a de la marge) :

   ```python
   !git clone https://github.com/<ton-identifiant>/trivision-train
   %cd trivision-train
   !PYTHONPATH=src python -m trivision.data download --root /kaggle/working/data
   !PYTHONPATH=src python -m trivision.data cache --root /kaggle/working/data --size 224x168
   ```

   `PYTHONPATH=src` rend ton paquet importable sans l'installer (Kaggle a Python 3.12 et son propre PyTorch : le code du kit marche avec les deux).
2. Prédis l'accélération à 2 GPU, puis lance le même run sur 1, puis 2 T4 :

   ```python
   !PYTHONPATH=src python -m trivision.train data.root=/kaggle/working/data data.size=224x168 train.amp=true train.num_workers=2 train.epochs=12 run.name=kaggle-1gpu
   !PYTHONPATH=src torchrun --standalone --nproc-per-node 2 -m trivision.train data.root=/kaggle/working/data data.size=224x168 train.amp=true train.num_workers=2 train.epochs=12 run.name=kaggle-2gpu
   ```

   La première ligne du second doit dire `world 2 (cuda, …)`. Calcule $S$ et $E$.
3. Rapatrie les deux runs sur `dev` :
   - dans une cellule : `!zip -r runs.zip runs -x "*/last.pt"` (les dossiers des deux runs, sans les checkpoints de reprise, inutiles et lourds) ;
   - télécharge `runs.zip` depuis le panneau **Output** du notebook (à droite, `/kaggle/working`), puis copie-le sur `dev` depuis ton poste : `scp runs.zip dev:trivision-train/` ;
   - sur `dev`, à la racine du dépôt : `python3 -m zipfile -e runs.zip .` (le module `zipfile` de Python décompresse sans rien installer ; les runs arrivent dans `runs/`), puis `uv run python -m trivision.tracking runs/kaggle-1gpu` et de même pour `kaggle-2gpu`. Le tag `platform` vaut déjà `kaggle` : `train.py` l'a écrit dans `run.json` sur Kaggle.

**Fini quand** : les deux runs de Kaggle sont dans MLflow, avec $S$, $E$ et ce que la T4 ne sait pas faire, notés pour le README.

### J6 · Le rapport (3 h 30)

1. `report.py` : `confusion_matrix`, `per_class_metrics`. Tout `uv run pytest` est vert. Complète la CI : le job `smoke` (le TODO l'explique).
2. **Écris la règle de choix du modèle final dans le README**, avant toute évaluation du test. Puis évalue les candidats sur la validation (`uv run python -m trivision.evaluate runs/<nom>`), choisis, et évalue le test **une fois** : `uv run python -m trivision.evaluate runs/<final> --split test`, puis `uv run python -m trivision.tracking runs/<final> --eval test`.
3. Les figures : `uv run python -m trivision.compare runs/... --plot figures/curves.png`, et copie dans `figures/` la matrice de confusion et `errors.png` du test.
4. Remplis `README.md` et `MODEL_CARD.md` avec tes chiffres réels ; commente les erreurs du test.
5. Relis-toi comme un recruteur : un inconnu peut-il cloner et reproduire ? Chaque chiffre a-t-il sa source et sa machine ? Les limites sont-elles honnêtes ?

**Fini quand** : la grille, appliquée par toi, ne laisse aucun point évident de côté.

## 7. La correction

Quand tu as fini (ou à la fin d'un jalon, pour un retour intermédiaire), demande une correction à Claude avec la demande C de `docs/METHODE.md`, en remplaçant le dossier par l'adresse de **ton** dépôt :

```text
Corrige mon projet PJ2 : https://github.com/<ton-identifiant>/trivision-train.
Utilise projets/PJ2_trivision/GRILLE.md de https://github.com/cemah2/WorkbookProdIA. Pour chaque critère :
ce qui est juste, ce qui manque, une piste pour l'améliorer, sans réécrire mon code à ma place.
Termine par une note sur 20 et trois exercices de remédiation si besoin.
Mes runs MLflow : <colle ici la sortie de uv run python -m trivision.compare runs/*>.
```

Ton serveur MLflow n'est pas visible depuis GitHub : colle le tableau de `compare` dans la demande (ou mets-le dans ton README).

## 8. Les ponts

> 🔗 **Pont** — workbookIA ch. 19, §19.8 : le warmup et la décroissance en cosinus du learning rate, et la règle de Goyal et coll. pour les grands batches.

> 🔗 **Pont** — workbookIA ch. 3 : la matrice de confusion, la precision et le recall par classe ; PJ1 : l'intervalle de Wilson d'une proportion.

> 🔗 **Pont** — WorkbookProdIA : P05 §3 à §5 (code, données et environnement figés, configuration, MLflow), P08 §1 à §3 (la boucle, l'évaluation, le checkpoint atomique), P09 §1 à §5 (profiler, chargement, précision mixte, `channels_last`), P10 §3 et §6 (DDP, `torchrun`, `DistributedSampler`, accélération et efficacité).
