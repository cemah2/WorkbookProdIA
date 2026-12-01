# PLAN DE WORKBOOKPRODIA — le contrat, module par module

> Ce document fait foi pour le contenu (la forme est dans `docs/BIBLE.md`). Il se relit et se modifie **avant** la génération des modules : c'est le moment de tout changer.
> Les exercices prévus sont des intentions ; leurs numéros (`P07.1`, `P07.2`…) sont fixés à la génération du module, et tout écart est noté dans `suivi/PROGRESS.md` § Écarts.

## Sommaire

1. [Vue d'ensemble](#1-vue-densemble)
2. [Parcours](#2-parcours)
3. [Synchronisation avec workbookIA et workbookMaths](#3-synchronisation-avec-workbookia-et-workbookmaths)
4. [Le fil rouge TriVision](#4-le-fil-rouge-trivision)
5. [Les modules](#5-les-modules)
6. [Les projets de portfolio](#6-les-projets-de-portfolio)

---

## 1. Vue d'ensemble

| Phase | Modules et projets | Durée | Métiers |
|---|---|---|---|
| **0 · Prise en main** | P00 Mode d'emploi du workbook | 1 h | tous |
| **1 · L'atelier de l'ingénieur** | P01 Ton homelab : Proxmox, Linux et accès distant · P02 Python et git de pro · P03 Docker et conteneurs | 28 h | tous |
| **2 · Données et premier modèle en production** | P04 Les données en pratique · P05 Des expériences reproductibles · P06 Servir un modèle · **PJ1** Un modèle tabulaire en production sur ton homelab | 38 h | MLE |
| **3 · PyTorch d'ingénieur** | P07 PyTorch sous le capot · P08 La boucle d'entraînement professionnelle et le débogage · P09 Entraîner vite · P10 Entraîner à plusieurs · **PJ2** TriVision 1 : entraîner le modèle | 53 h | MLE, R&D |
| **4 · Industrialiser** | P11 Optimiser l'inférence · P12 Servir et surveiller en production · P13 Keras 3, TensorFlow et JAX · P14 (option) Le C++ utile · **PJ3** TriVision 2 : en production | 46 h (+ 6 h) | MLE |
| **5 · R&D** | P15 Du papier au code · P16 Méthodologie expérimentale et stabilité d'entraînement · P17 Le Transformer moderne · P18 Apprentissage auto-supervisé et modèles de fondation en vision · P19 Écrire des kernels GPU · P20 Les LLM en production · **PJ4** Reproduire et étendre un papier | 68 h | R&D (P20 : MLE) |
| **6 · Option vision 3D et IA incarnée** | P21 Géométrie 3D et caméras · P22 Perception pour la robotique · P23 Apprentissage robotique en simulation · **PJ5** TriVision 3 : le bras trieur | 40 h | robotique |
| **7 · Entretiens** | P24 Préparer ses entretiens | 6 h | tous |

**Total** : environ 240 h pour le parcours complet, 286 h avec les deux options (P14 et la phase 6).

## 2. Parcours

| Parcours | Modules | Projets | Durée |
|---|---|---|---|
| **ML Engineer** (recommandé) | P00 à P13 (sauf P14), P20, P24 ; P15 et P16 conseillés | PJ1, PJ2, PJ3 | ≈ 180 h (+ 16 h) |
| **AI Research Engineer** | P00 à P03, P05, P07 à P10, P15 à P19, P24 | PJ2, PJ4 | ≈ 155 h |
| **Complet** | P00 à P20 (P14 en option), P24 | PJ1 à PJ4 | ≈ 240 h |
| **+ Option vision 3D et IA incarnée** | P21 à P23 | PJ5 | + 40 h |

Conseil : suis le parcours ML Engineer d'abord ; la phase 5 s'ajoute ensuite sans rien défaire.

## 3. Synchronisation avec workbookIA et workbookMaths

La règle : **quand tu atteins la ligne de gauche dans workbookIA, fais les modules de la ligne de droite** (les chapitres de workbookMaths se font, comme d'habitude, juste avant le chapitre de workbookIA qui porte leur numéro). Le rapport de volume est d'environ **1 h ici pour 7 h dans les deux autres workbooks**.

| Dans workbookIA | Dans WorkbookProdIA | Remarque |
|---|---|---|
| Pendant **0A**, après §100.1.3 (le terminal) | **P01** | P01 installe le homelab et le dépôt du workbook ; aucun Python requis, sauf ses katas, qui se font après 0A avec P00 |
| Après **0A** | **P00**, puis **P02** | P00 et P02 supposent Python, pytest et les bases de git de 0A |
| Pendant la **partie I** (après ch. 1) | **P03** | aucun ML requis |
| Après **CP1** | **P04** | |
| Après **ch. 9** | **P05** | P05 utilise validation, overfitting et régularisation (ch. 8 et 9) |
| Après **CP3** (ch. 15) | **P06**, puis **PJ1** | P06 sert un pipeline scikit-learn (ch. 15) |
| Après **ch. 20** | **P07** | pont : rétropropagation (ch. 18), autodiff (M18) |
| Après **ch. 23** | **P08** | |
| Après **ch. 24** | **P09**, **P10** | |
| Après **CP5** | **PJ2** | le transfer learning (B1) n'est pas encore vu : PJ2 en donne le minimum (🧩) |
| Pendant la **partie VI** (ch. 25 à 29) | **P11**, **P12**, **P13**, (**P14**), puis **PJ3** | pont : divergence KL (ch. 6) pour la distillation |
| Après **CP6** | **P15**, **P16** | pont : tests statistiques (M08) |
| Après **B3** | **P17**, **P18** | pont : rotations (MB3) pour RoPE, tokenisation (B2) |
| Après **B4** | **P19**, **P20**, puis **PJ4** | pont : LoRA (B4) |
| Au **B7** | — | tu as déjà pratiqué l'essentiel en P02, P05, P06, P11 et P12 : lis la fiche en accéléré, fais les exercices papier et les 💼, le notebook sert de révision |
| Après **B8** (option) | **P21**, **P22**, **P23**, puis **PJ5** | ponts : algèbre linéaire (M12a à M12c), gaussienne (M25a), PPO (B8) |
| Pendant le **projet final** | **P24** | |

## 4. Le fil rouge TriVision

**Le scénario.** Tu es ML engineer dans une PME qui trie des objets sur un tapis roulant. L'entreprise veut un modèle de vision qui :
- reconnaît la catégorie de chaque objet photographié (classification d'images, plusieurs classes) ;
- tourne sur un **PC industriel sans GPU**, sous un budget de latence fixé dans le cahier des charges (ton homelab joue ce rôle) ;
- se surveille et se met à jour sans casser la production.

**Le dataset** est choisi à la génération de P08, selon ces critères : images réelles, licence qui permet l'usage pédagogique (vérifiée et consignée en BIBLE §20), de 5 à 30 classes, entraînable sur CPU en mode rapide, et des objets qu'un bras simulé peut saisir (pour PJ5). Pistes à vérifier : déchets recyclables, fruits et légumes, pièces mécaniques. **Choix fait en P08 (BIBLE §20, D17)** : TrashNet (2 527 photos de déchets, 6 classes de matériaux, licence MIT), à une révision figée, avec un découpage figé versionné dans le kit de P08.

| Étape | Projet | Ce que tu ajoutes |
|---|---|---|
| 1 | PJ2 | un entraînement propre, rapide, reproductible et distribué, suivi dans MLflow |
| 2 | PJ3 | un modèle optimisé pour le CPU, servi, déployé sur k3s, surveillé |
| 3 | PJ4 (une des pistes proposées) | une étude de R&D : le pré-entraînement auto-supervisé aide-t-il quand on a peu d'étiquettes ? |
| 4 (option) | PJ5 | un bras simulé qui trie les objets grâce à ton modèle |

---

## 5. Les modules

Légende : 🖥️ homelab · 🚀 GPU sur Kaggle (gratuit) · 🚀⁺ extension facultative sur Colab Pro ou RunPod (BIBLE §4.2) · durée pour un novice, lecture comprise.

### Phase 0 · Prise en main

#### P00 · Mode d'emploi du workbook — 1 h
- **Quand** : après 0A, sur la VM `dev` créée en P01 (la fiche peut se lire avant).
- **Pourquoi** : apprendre la routine une fois pour toutes, sur des exercices très simples.
- **Notions** : organisation d'un module ; `start_module.py` et `mon_travail/` ; lancer les tests et lire ⏳ ❌ ✅ ; indices et solutions ; journal de séance ; demander de l'aide à Claude (`docs/METHODE.md`).
- **Exercices** : 🧠 ×3 (routine, règles d'or) ; 🔨 ×2 (`min_max_scale`, `accuracy`) ; 🐛 ×1 (`word_count`, une erreur à trouver) ; 🧪 ×1 (le cycle complet ⏳ → ❌ → ✅, puis un commit de ton travail) ; 💼 ×1 (présenter ta reconversion en 60 secondes).

### Phase 1 · L'atelier de l'ingénieur

#### P01 · Ton homelab : Proxmox, Linux et accès distant — 10 h 🖥️
- **Quand** : pendant 0A, après §100.1.3 ; ses katas (Python) après 0A, avec P00. **Métiers** : tous.
- **Pourquoi** : un ingénieur ML travaille surtout sur des serveurs Linux distants ; ton serveur Proxmox devient ton environnement de travail pour tout le workbook.
- **Notions** :
  1. Virtualisation : hyperviseur, machine virtuelle (VM), conteneur LXC, différence avec un conteneur Docker ; Proxmox (nœud, stockages, pont réseau, snapshots, sauvegardes).
  2. Créer la VM `dev` (Ubuntu Server 26.04 LTS) : image cloud ou ISO, cloud-init, type de CPU `host` (et pourquoi : l'AVX-512), disques sur NVMe et SSD.
  3. Le réseau minimal : adresse IP, port, DNS, NAT, pare-feu.
  4. SSH : clés publique et privée, `~/.ssh/config`, tunnel (redirection de port), copie de fichiers (`scp`, `rsync`).
  5. Linux pour l'ingénieur : arborescence, utilisateurs, `sudo`, droits, paquets (`apt`), processus et signaux, ressources (`htop`, `free`, `df`, `du`, `lscpu`, `nproc`), journaux (`journalctl`), services (`systemd`), `tmux`.
  6. Travailler à distance : VS Code Remote-SSH, JupyterLab en service derrière un tunnel.
  7. Sécurité et sauvegarde : désactiver la connexion SSH par mot de passe, `ufw`, `fail2ban`, mises à jour automatiques, VPN (WireGuard ou Tailscale) ; snapshot avant une opération risquée ; sauvegarde planifiée vers le HDD.
  8. Fin du module : installer `uv`, cloner le workbook, lancer `check_env.py` (P00 se fera après 0A).
- **Exercices** : 🧠 ×6 (VM ou conteneur, clé privée ou publique, rôle d'un port…) ; 🔨 ×3 (en Python : lire `/proc/cpuinfo` et détecter les jeux d'instructions ; analyser la sortie de `df` ; générer un bloc `~/.ssh/config`) ; 🐛 ×1 (un script bash de sauvegarde qui échoue) ; 🧪 ×4 (créer la VM `dev` ; SSH par clé et VS Code Remote ; durcir l'accès ; snapshot puis restauration après une « erreur » volontaire) ; 📏 ×1 avec 🔮 (un produit de matrices NumPy avec le type de CPU par défaut puis `host` : prédis le gain) ; 💼 ×3.

#### P02 · Python et git de pro — 10 h
- **Quand** : après 0A. **Métiers** : tous.
- **Pourquoi** : en entreprise, le code vit dans des paquets testés, relus et intégrés en continu, pas dans des notebooks.
- **Notions** :
  1. Environnements : pourquoi un environnement virtuel, `uv` (installer Python, créer un projet, ajouter une dépendance, verrouiller, synchroniser), `pyproject.toml`, bornes et verrou.
  2. Structure d'un projet : layout `src/`, paquet installable, imports, point d'entrée en ligne de commande (`argparse` puis `typer`).
  3. Qualité : annotations de type et vérificateur de types, `ruff` (lint et formatage), `pre-commit`.
  4. pytest avancé : fixtures, `parametrize`, `tmp_path`, marqueurs, couverture.
  5. `logging` plutôt que `print` ; configuration par variables d'environnement.
  6. git en équipe : branches, merge et rebase, résoudre un conflit, pull request et revue de code, tags, `.gitignore`, ce qu'on ne versionne jamais.
  7. Intégration continue avec GitHub Actions : un workflow, une matrice, des caches ; runner auto-hébergé sur le homelab (dépôt privé uniquement, BIBLE §17).
- **Exercices** : 🧠 ×6 ; 🔨 ×5 (un petit paquet `textstats` avec sa CLI ; des tests paramétrés ; une configuration de logging ; lire une variable d'environnement avec valeur par défaut et validation) ; 🐛 ×2 (un import qui ne marche qu'à la racine ; une CI rouge) ; 🧪 ×3 (créer un dépôt projet type avec CI verte ; une PR avec revue ; résoudre un conflit de merge) ; 💼 ×3.

#### P03 · Docker et conteneurs — 8 h 🖥️
- **Quand** : pendant la partie I. **Métiers** : tous.
- **Pourquoi** : « ça marche sur ma machine » ne suffit pas ; un conteneur emporte le code et tout son environnement.
- **Notions** :
  1. Image et conteneur, couches, registre ; installer Docker Engine sur la VM `dev`.
  2. Dockerfile : `FROM`, `RUN`, `COPY`, `WORKDIR`, `ENV`, `CMD` et `ENTRYPOINT` ; cache de build ; `.dockerignore`.
  3. Des images petites et sûres : images *slim*, build multi-étapes, utilisateur non root, analyse de vulnérabilités.
  4. Données et réseau : volumes, bind mounts, ports, réseaux, variables d'environnement et secrets.
  5. Docker Compose : plusieurs services, dépendances, santé (*healthcheck*).
  6. Un registre privé sur la VM `services`.
  7. Limites de ressources (CPU, mémoire) ; aperçu des conteneurs GPU (🚀, concept seulement).
- **Exercices** : 🧠 ×6 ; 🔨 ×3 (écrire un Dockerfile qui respecte un cahier des charges, vérifié par un test qui construit l'image ; un `compose.yaml` application + PostgreSQL ; un `.dockerignore`) ; 🐛 ×2 (un Dockerfile qui reconstruit tout à chaque modification ; un conteneur qui ne voit pas sa base de données) ; 🧪 ×2 (conteneuriser un script Python ; installer le registre privé) ; 📏 ×1 avec 🔮 (taille et temps de build avant et après multi-étapes et cache) ; 💼 ×3.

### Phase 2 · Données et premier modèle en production

#### P04 · Les données en pratique — 10 h 🖥️
- **Quand** : après CP1. **Métiers** : MLE.
- **Pourquoi** : la plus grande partie du travail d'un ingénieur ML porte sur les données : les lire vite, les interroger, les valider, les versionner.
- **Notions** :
  1. Formats : CSV, Parquet, Arrow (stockage en colonnes, compression, types) ; lire de gros fichiers sans saturer la mémoire.
  2. SQL : `SELECT`, `WHERE`, `GROUP BY`, `JOIN`, fonctions de fenêtre ; DuckDB (SQL sur des fichiers), puis PostgreSQL dans Docker.
  3. pandas performant et Polars (exécution paresseuse) ; quand changer d'outil.
  4. Valider les données : schéma, contraintes, tests de données (pandera).
  5. Versionner les données : DVC avec un stockage objet S3 (Garage) sur le homelab ; traçabilité ; fiche des données (🧩, le ch. 29 viendra plus tard).
- **Exercices** : 🧠 ×6 ; 🔨 ×6 (requêtes SQL vérifiées contre un résultat attendu ; un calcul pandas porté en Polars ; un schéma de validation ; une fonction de lecture par morceaux) ; 🐛 ×2 (un pipeline qui laisse passer des données corrompues ; une jointure qui duplique des lignes) ; 🧪 ×2 (PostgreSQL dans Docker et chargement d'un dataset ; DVC avec Garage) ; 📏 ×1 avec 🔮 (CSV ou Parquet : taille, temps de lecture d'une colonne) ; 💼 ×3.

#### P05 · Des expériences reproductibles — 8 h 🖥️
- **Quand** : après ch. 9. **Métiers** : MLE, R&D.
- **Pourquoi** : un résultat qu'on ne sait pas reproduire ne vaut rien ; une équipe doit retrouver qui a entraîné quoi, avec quelles données et quels réglages.
- **Notions** :
  1. Qu'est-ce qu'une expérience : code, données, configuration, environnement et graine en entrée ; métriques et artefacts en sortie.
  2. Reproductibilité : graines, déterminisme, versions figées, empreinte des données.
  3. Configuration : dataclasses, YAML, Hydra (composition, surcharges en ligne de commande, balayages).
  4. Suivi d'expériences avec MLflow : runs, paramètres, métriques, artefacts, registre de modèles ; un serveur MLflow sur la VM `services` (PostgreSQL + Garage, le stockage S3 installé en P04, Docker Compose).
  5. Recherche d'hyperparamètres : grille, aléatoire, Optuna (TPE, élagage) ; comparer honnêtement (pont : validation, ch. 8).
- **Exercices** : 🧠 ×6 ; 🔨 ×4 (`seed_everything` ; une configuration validée par dataclass ; journaliser un run dans MLflow, testé sur un stockage local ; un objectif Optuna) ; 🐛 ×1 (un script dont le résultat change à chaque exécution) ; 🧪 ×2 (déployer la pile MLflow et y suivre des entraînements configurés par Hydra ; un balayage Optuna sur un modèle scikit-learn, analysé dans l'interface MLflow, et un run reproduit) ; 🔮 ×1 avec 📏 (l'écart de score dû à la seule graine) ; 💼 ×3.

#### P06 · Servir un modèle — 8 h 🖥️
- **Quand** : après CP3. **Métiers** : MLE.
- **Pourquoi** : un modèle n'a de valeur que s'il répond à des requêtes, de façon fiable et rapide.
- **Notions** :
  1. Entraînement et inférence ; l'artefact du modèle (joblib, skops) et le danger de `pickle`.
  2. HTTP et API REST : verbes, codes de statut, JSON.
  3. FastAPI et pydantic : valider les entrées, documenter l'API, vérifications de santé.
  4. Tester une API (`TestClient`) ; conteneuriser l'API ; versionner le modèle servi (registre MLflow).
  5. Latence et débit : percentiles p50, p95, p99 ; test de charge (locust) ; nombre de workers.
  6. Inférence en ligne ou par lots.
- **Exercices** : 🧠 ×6 ; 🔨 ×4 (un endpoint `/predict` avec son schéma ; ses tests ; une fonction de percentiles de latence ; un chargement de modèle au démarrage) ; 🐛 ×2 (une API qui accepte des entrées invalides ; une API qui recharge le modèle à chaque requête) ; 🧪 ×1 (l'API conteneurisée sur la VM `services`) ; 📏 ×1 avec 🔮 (débit selon le nombre de workers) ; 💼 ×3.

### Phase 3 · PyTorch d'ingénieur

#### P07 · PyTorch sous le capot — 10 h
- **Quand** : après ch. 20. **Métiers** : MLE, R&D.
- **Pourquoi** : pour déboguer et optimiser, il faut savoir ce qu'est vraiment un tenseur et comment autograd calcule les gradients.
- **Notions** :
  1. Un tenseur = un stockage + une forme + des pas (*strides*) + un décalage ; vues et copies, `contiguous`, broadcasting.
  2. Types numériques (fp32, bf16, fp16, int8) et précision ; devices.
  3. Autograd : graphe dynamique, feuilles, accumulation des gradients, `no_grad` et `inference_mode`, `detach` ; pont : rétropropagation (ch. 18), différentiation automatique (M18).
  4. Une `torch.autograd.Function` personnalisée ; vérifier un gradient avec `gradcheck`.
  5. Hooks sur les tenseurs et les modules.
  6. `nn.Module` : paramètres, buffers, `state_dict`, modes `train` et `eval`, initialisation.
- **Exercices** : 🧠 ×6 ; 🔨 ×6 (prédire et vérifier des strides ; une `Function` personnalisée validée par `gradcheck` ; un module avec buffer ; un hook qui capture les activations ; compter les paramètres ; un estimateur *straight-through*) ; 🐛 ×2 (une opération en place qui casse autograd ; un `zero_grad` oublié) ; 🧪 ×1 avec 🔮 et 📏 (partage de mémoire entre vues ; coût de `contiguous`) ; 💼 ×3.

#### P08 · La boucle d'entraînement professionnelle et le débogage — 10 h 🖥️
- **Quand** : après ch. 23. **Métiers** : MLE, R&D.
- **Pourquoi** : la plupart des bugs de deep learning ne plantent pas : le modèle apprend mal, en silence. Il faut une boucle propre et une méthode de débogage.
- **Notions** :
  1. `Dataset` et `DataLoader` : *map-style* et itérables, `num_workers`, `pin_memory`, `collate_fn`, échantillonneurs.
  2. Une boucle d'entraînement et de validation propre ; métriques ; journalisation dans MLflow.
  3. Checkpoint complet (modèle, optimiseur, scheduler, états aléatoires, epoch) et reprise exacte ; arrêt anticipé (*early stopping*).
  4. Déboguer méthodiquement : regarder les données, loss initiale attendue ($\ln C$), surapprendre un seul batch, normes des gradients, NaN et infinis, recherche du learning rate.
  5. Tester du code ML : tests de formes, test de surapprentissage, test de reprise.
  6. Choix du dataset TriVision (§4), avec sa fiche et sa licence.
- **Exercices** : 🧠 ×6 ; 🔨 ×5 (un `Dataset` et un `collate_fn` pour des séquences de longueurs variables ; sauvegarder et reprendre au bit près ; la loss initiale attendue ; un test « surapprend un batch » ; une recherche de learning rate) ; 🐛 ×5 (étiquettes mélangées séparément des images ; évaluation sans `model.eval()` ; softmax suivi de `CrossEntropyLoss` ; images mal permutées ; learning rate trop grand) ; 🧪 ×2 (entraîner sur Fashion-MNIST avec suivi MLflow ; enquête « la loss ne baisse pas ») ; 💼 ×3.

#### P09 · Entraîner vite — 10 h 🖥️ 🚀
- **Quand** : après ch. 24. **Métiers** : MLE, R&D.
- **Pourquoi** : le temps de calcul coûte cher ; savoir où il passe permet souvent de diviser la durée d'un entraînement par deux ou plus.
- **Notions** :
  1. Où passe le temps : chargement des données, calcul, transferts ; `torch.profiler` et lecture d'une trace.
  2. Le goulot du `DataLoader` : workers, format, décodage.
  3. Précision mixte : fp16 et bf16, `autocast`, `GradScaler` (pourquoi mettre la loss à l'échelle) ; ce que le Xeon du homelab sait faire et ne sait pas faire (🔮) ; vitesse réelle en fp16 sur une T4 Kaggle 🚀 ; bf16 natif sur une L4 🚀⁺.
  4. La mémoire : activations, gradients, états de l'optimiseur (Adam garde deux valeurs par paramètre) ; accumulation de gradient ; *activation checkpointing*.
  5. `torch.compile` : capture de graphe, recompilations ; `channels_last`.
  6. Calcul ou bande passante : l'intuition du modèle *roofline*.
- **Exercices** : 🧠 ×6 ; 🔨 ×4 (estimer la mémoire d'un entraînement ; accumulation de gradient équivalente à un grand batch, testée ; un chronomètre correct avec échauffement et synchronisation ; compter les FLOPs d'une couche linéaire) ; 🐛 ×1 (un `DataLoader` lent) ; 🧪 ×2 (profiler et accélérer un entraînement sur le homelab ; précision mixte fp16 sur Kaggle 🚀) ; 📏 ×2 avec 🔮 (accélération de `torch.compile` ; bf16 sur le Xeon, sur une T4 où il est émulé, et sur une L4 🚀⁺) ; 💼 ×3.

#### P10 · Entraîner à plusieurs — 8 h 🖥️ 🚀
- **Quand** : après P09. **Métiers** : MLE, R&D.
- **Pourquoi** : les modèles actuels s'entraînent sur des dizaines ou des milliers de processeurs ; il faut comprendre comment ils coopèrent.
- **Notions** :
  1. Parallélisme de données, de modèle, de tenseurs, en pipeline.
  2. Communications collectives : *all-reduce*, *broadcast*, *all-gather* ; groupe de processus, *rank*, *world size* ; backends gloo (CPU) et NCCL (GPU).
  3. DDP : `torchrun`, `DistributedSampler` et `set_epoch`, synchronisation des gradients, batch effectif et learning rate, sauvegarde par le seul rang 0.
  4. Plusieurs nœuds sur le homelab : les VM `worker-1` et `worker-2`, le réseau, les ports.
  5. FSDP et ZeRO : découper paramètres, gradients et états de l'optimiseur ; surcouches (Accelerate, Lightning).
  6. Multi-GPU 🚀 : DDP sur les deux T4 de Kaggle, avec le backend NCCL.
- **Exercices** : 🧠 ×6 ; 🔨 ×4 (un *all-reduce* moyen avec `torch.distributed` sur gloo, testé en multi-processus ; vérifier la partition d'un `DistributedSampler` ; équivalence DDP et grand batch ; sauvegarde sûre en distribué) ; 🐛 ×2 (`set_epoch` oublié ; tous les rangs écrivent le checkpoint) ; 🧪 ×3 (DDP multi-processus sur la VM `dev` ; DDP sur deux VM avec `torchrun --nnodes=2` ; DDP sur deux GPU Kaggle 🚀) ; 📏 ×1 avec 🔮 (efficacité du passage à l'échelle) ; 💼 ×3.

### Phase 4 · Industrialiser

#### P11 · Optimiser l'inférence — 10 h 🖥️ 🚀
- **Quand** : pendant la partie VI. **Métiers** : MLE.
- **Pourquoi** : en production, on paie chaque milliseconde et chaque mégaoctet ; un modèle 4 fois plus léger peut changer le coût d'un produit.
- **Notions** :
  1. Mesurer : latence (p50, p95, p99), débit, mémoire, taille ; compromis taille de batch et latence ; un banc de mesure correct.
  2. Exporter : `torch.export`, ONNX ; ONNX Runtime (optimisations de graphe, fournisseurs d'exécution).
  3. Quantification : échelle et point zéro, int8 ; dynamique, statique avec calibration, entraînement conscient de la quantification (QAT) ; par tenseur ou par canal.
  4. Élagage (*pruning*) structuré et non structuré ; distillation (pont : divergence KL, ch. 6).
  5. Le CPU du homelab : AVX-512, OpenVINO ; TensorRT sur une T4 Kaggle 🚀.
  6. Vérifier qu'on n'a rien cassé : parité numérique, budget de perte d'accuracy.
- **Exercices** : 🧠 ×6 ; 🔨 ×5 (quantifier et déquantifier par tenseur et par canal, comparé à PyTorch ; un banc de mesure avec échauffement et percentiles ; la loss de distillation ; un contrôle de parité ONNX et PyTorch ; un élagage par magnitude) ; 🐛 ×1 (un export ONNX aux axes dynamiques oubliés) ; 🧪 ×2 (le modèle TriVision en fp32, ONNX Runtime, int8 et OpenVINO sur le Xeon ; TensorRT sur Kaggle 🚀) ; 📏 ×1 avec 🔮 (le tableau latence et accuracy) ; 💼 ×3.

#### P12 · Servir et surveiller en production — 10 h 🖥️
- **Quand** : après P11. **Métiers** : MLE.
- **Pourquoi** : déployer n'est que le début ; il faut tenir la charge, voir ce qui se passe et revenir en arrière sans casse.
- **Notions** :
  1. Modes de service : en ligne, par lots, en flux ; un serveur d'inférence (Triton : dépôt de modèles, batching dynamique, concurrence) ou une API maison.
  2. Observabilité : journaux structurés, métriques Prometheus, tableaux de bord Grafana, alertes.
  3. Dérive des données et du concept : PSI, test de Kolmogorov-Smirnov (pont : B7), boucle de réentraînement.
  4. Déployer sans casser : blue/green, canary, shadow, retour arrière.
  5. Kubernetes avec k3s sur les VM `worker-1` et `worker-2` : pods, deployments, services, mises à jour progressives.
  6. CI/CD complète : construire l'image, la pousser dans le registre, déployer.
- **Exercices** : 🧠 ×6 ; 🔨 ×4 (un détecteur de dérive PSI et KS, comparé à SciPy ; instrumenter une API pour Prometheus ; la logique d'une file de batching dynamique ; valider un manifeste Kubernetes) ; 🐛 ×2 (un manifeste qui ne démarre pas ; une alerte qui ne se déclenche jamais) ; 🧪 ×3 (Triton avec le modèle ONNX ; Prometheus et Grafana ; un cluster k3s, déploiement canary et retour arrière) ; 📏 ×1 avec 🔮 (débit avec et sans batching dynamique) ; 💼 ×3.

#### P13 · Keras 3, TensorFlow et JAX — 6 h
- **Quand** : pendant la partie VI. **Métiers** : MLE, R&D.
- **Pourquoi** : les offres citent souvent TensorFlow, et tu liras du code écrit avec d'autres frameworks que PyTorch.
- **Notions** :
  1. Le paysage : Keras 3 multi-backend, TensorFlow, JAX ; qui utilise quoi.
  2. Keras 3 : API séquentielle et fonctionnelle, `compile` et `fit`, callbacks ; `tf.data`.
  3. Exporter pour l'embarqué : SavedModel, LiteRT (ex-TensorFlow Lite).
  4. JAX : fonctions pures, `jit`, `grad`, `vmap`, clés aléatoires explicites.
  5. Traduire PyTorch ↔ Keras ↔ JAX : lire un dépôt inconnu.
- **Exercices** : 🧠 ×5 ; 🔨 ×4 (porter un modèle PyTorch en Keras 3 avec les mêmes poids et les mêmes sorties ; `jax.grad` d'une loss comparé à la dérivée calculée ; `vmap` ; un pipeline `tf.data`) ; 🧪 ×1 (TriVision en Keras 3, backend PyTorch puis JAX, export LiteRT) ; 📏 ×1 ; 💼 ×3.

#### P14 · (option) Le C++ utile — 6 h 🖥️
- **Quand** : après P11. **Métiers** : MLE, robotique.
- **Pourquoi** : l'inférence embarquée, les bibliothèques de calcul et la robotique s'écrivent souvent en C++ ; il faut savoir le lire et en écrire un peu.
- **Notions** : compiler et lier, CMake ; types, références, RAII et pointeurs intelligents, `std::vector` ; Eigen ; ONNX Runtime en C++ ; exposer du C++ à Python avec pybind11.
- **Exercices** : 🧠 ×4 ; 🔨 ×2 (une fonction C++ exposée par pybind11 et testée par pytest contre NumPy ; un prétraitement d'image en C++ à parité avec Python) ; 🧪 ×1 avec 📏 (inférence TriVision en C++ contre Python) ; 💼 ×2.

### Phase 5 · R&D

#### P15 · Du papier au code — 8 h
- **Quand** : après CP6. **Métiers** : R&D (conseillé MLE).
- **Pourquoi** : le cœur du métier d'ingénieur de recherche : lire un papier, le traduire en code et vérifier qu'on obtient la même chose.
- **Notions** :
  1. L'anatomie d'un papier ; la lecture en trois passes ; trouver les papiers (arXiv, OpenReview, Hugging Face Papers).
  2. Traduire une équation en code : notations, formes, détails cachés dans l'annexe.
  3. Réimplémenter ResNet depuis le papier ; vérifier contre torchvision (même nombre de paramètres, mêmes sorties avec les mêmes poids).
  4. Reproduire des « astuces » d'entraînement à petite échelle : label smoothing, mixup, warmup et cosinus.
  5. Pourquoi une reproduction échoue : les écarts typiques.
- **Exercices** : 🧠 ×5 ; 📄 ×2 (lecture guidée du papier ResNet ; trouver un hyperparamètre caché dans une annexe) ; 🔨 ×5 (le bloc résiduel et ResNet-18, chargés avec les poids de torchvision ; label smoothing comparé à PyTorch ; mixup ; un scheduler warmup + cosinus) ; 🧪 ×1 avec 🔮 (reproduire un tableau d'ablation sur un sous-ensemble de CIFAR-10) ; 💼 ×3.

#### P16 · Méthodologie expérimentale et stabilité d'entraînement — 8 h
- **Quand** : après P15. **Métiers** : R&D (conseillé MLE).
- **Pourquoi** : une amélioration de 0,5 point ne veut rien dire sans protocole ; et un entraînement qui diverge fait perdre des jours.
- **Notions** :
  1. Hypothèse, protocole écrit d'avance, baseline, ablation.
  2. Variance entre graines, intervalle de confiance (bootstrap), tests (Welch, permutation), comparaisons multiples ; pont : M08.
  3. Comparer à budget de calcul égal ; sensibilité aux hyperparamètres.
  4. Stabilité : initialisation, normalisations (BatchNorm, LayerNorm, RMSNorm), warmup, écrêtage du gradient, pics de loss, lecture des courbes.
  5. Optimiseurs récents (AdamW, Lion, Muon : principes) ; aperçu de µP (transférer les hyperparamètres d'un petit modèle à un grand).
  6. Écrire un rapport technique : structure, figures honnêtes, limites.
- **Exercices** : 🧠 ×5 ; 🔨 ×4 (intervalle de confiance bootstrap d'une différence de moyennes ; test de permutation comparé à SciPy ; écrêtage du gradient comparé à PyTorch ; l'optimiseur Lion d'après sa formule) ; 🧪 ×1 (une ablation sur TriVision avec 5 graines et son rapport) ; 🔮 ×1 (l'effet du retrait du warmup) ; 💼 ×3.

#### P17 · Le Transformer moderne — 10 h 🖥️ 🚀
- **Quand** : après B3. **Métiers** : R&D, MLE.
- **Pourquoi** : du mini-GPT de B3 aux LLM de 2026, l'architecture a changé sur une dizaine de points ; ce sont eux qu'on te demandera d'expliquer et d'implémenter.
- **Notions** :
  1. Pré-normalisation et RMSNorm ; SwiGLU.
  2. RoPE (pont : rotations, MB3) ; contexte long.
  3. Attention multi-requêtes et groupée (MQA, GQA) ; cache KV.
  4. Attention efficace : `scaled_dot_product_attention`, le principe de FlashAttention (tuiles, accès mémoire) ; FlashAttention 2 mesuré sur une L4 🚀⁺ (la T4 ne le gère pas).
  5. Mélange d'experts (MoE) : routage, équilibrage de charge.
  6. Entraîner un petit LLM sur le homelab (CPU, 128 Go), puis sur les T4 de Kaggle 🚀 ; perplexité.
  7. Lois d'échelle : paramètres et tokens, une mini-expérience.
- **Exercices** : 🧠 ×6 ; 🔨 ×6 (RMSNorm comparé à `torch.nn.RMSNorm` ; RoPE et sa propriété de position relative ; GQA comparée à l'attention de référence ; SwiGLU ; génération avec cache KV égale au recalcul complet ; un routeur MoE top-k avec sa loss d'équilibrage) ; 🧪 ×1 (entraîner le nano-LLM) ; 📏 ×2 avec 🔮 (mini loi d'échelle sur 4 tailles ; accélération du cache KV) ; 💼 ×3.

#### P18 · Apprentissage auto-supervisé et modèles de fondation en vision — 8 h 🖥️ 🚀
- **Quand** : après B3 (et B1). **Métiers** : R&D.
- **Pourquoi** : les étiquettes coûtent cher ; les modèles de fondation apprennent sur des images sans étiquettes, et on les réutilise partout.
- **Notions** :
  1. Pourquoi l'auto-supervisé ; apprentissage contrastif (SimCLR, InfoNCE, augmentations).
  2. Sans paires négatives (BYOL, DINO : professeur à moyenne mobile, centrage).
  3. Images masquées (MAE).
  4. Image et texte (CLIP) : classification sans exemple (*zero-shot*).
  5. Évaluer une représentation : sonde linéaire, k plus proches voisins, fine-tuning.
  6. Les modèles de fondation actuels en vision (liste vérifiée à la génération) ; leurs embeddings pour TriVision.
- **Exercices** : 🧠 ×5 ; 🔨 ×4 (la loss InfoNCE ; la mise à jour d'un professeur à moyenne mobile ; le masquage de MAE ; sonde linéaire et k-NN) ; 🧪 ×2 avec 🔮 (SimCLR sur les images TriVision sans étiquettes, puis sonde linéaire contre apprentissage supervisé avec 10 % des étiquettes ; zero-shot avec un modèle image-texte) ; 💼 ×3.

#### P19 · Écrire des kernels GPU — 6 h 🚀
- **Quand** : après P09 et P17. **Métiers** : R&D.
- **Pourquoi** : les gains de performance les plus importants viennent parfois d'un kernel écrit sur mesure ; savoir le faire distingue un profil R&D.
- **Notions** : architecture d'un GPU (SM, warps, mémoires globale, partagée, registres) ; opérations limitées par la mémoire ou par le calcul ; fusionner des opérations ; Triton (programmes, blocs, masques, `tl.load`, `tl.store`) ; addition de vecteurs, softmax fusionné, produit de matrices par tuiles ; lire un kernel CUDA ; le code Triton généré par `torch.compile`.
- **Exercices** : 🧠 ×4 ; 🔨 ×3 (kernels Triton testés contre PyTorch ; les tests tournent sur CPU grâce au mode interpréteur de Triton) ; 📏 ×1 avec 🔮 (softmax fusionné contre PyTorch sur une T4 Kaggle 🚀) ; 💼 ×2.

#### P20 · Les LLM en production — 8 h 🖥️ 🚀
- **Quand** : après B4. **Métiers** : MLE (et R&D).
- **Pourquoi** : servir un LLM pose des problèmes propres (mémoire, cache KV, débit) ; c'est une compétence très demandée en 2026.
- **Notions** :
  1. Les contraintes : mémoire = paramètres × octets par paramètre, taille du cache KV.
  2. Quantifier un LLM : int8 et int4, par groupes, GPTQ et AWQ (principes), le format GGUF.
  3. llama.cpp sur le Xeon du homelab (AVX-512, 128 Go de RAM) ; une API compatible OpenAI sur le homelab.
  4. Servir à grande échelle : vLLM, PagedAttention, batching continu (petit modèle sur une T4 Kaggle 🚀 ; modèle plus gros sur RunPod 🚀⁺).
  5. Fine-tuning efficace : LoRA et QLoRA (pont : B4).
  6. Évaluer un LLM : benchmarks, LLM juge et ses pièges ; garde-fous ; coûts.
- **Exercices** : 🧠 ×5 ; 🔨 ×4 (estimer la mémoire du cache KV ; quantification int4 par groupes et son erreur ; simuler un ordonnanceur de batching continu ; fusionner un adaptateur LoRA, résultat identique) ; 🧪 ×2 (llama.cpp et son API sur le homelab ; vLLM sur Kaggle 🚀) ; 📏 ×1 avec 🔮 (tokens par seconde selon la quantification et le nombre de threads) ; 💼 ×3.

### Phase 6 · Option vision 3D et IA incarnée

#### P21 · Géométrie 3D et caméras — 10 h
- **Quand** : après B8 (option). **Métiers** : robotique (utile en vision par ordinateur).
- **Pourquoi** : un robot vit dans un monde en 3D ; relier ce que voit la caméra à la position des objets demande des repères, des rotations et un modèle de caméra.
- **Notions** :
  1. Repères et rotations : matrices, angles d'Euler et blocage de cardan, axe-angle, quaternions ; pont : M12a à M12c, MB3.
  2. Transformations homogènes (SE(3)) : composer, inverser, arbre de repères.
  3. Le modèle sténopé : paramètres intrinsèques et extrinsèques, projection, distorsion ; calibration avec OpenCV.
  4. Homographie ; aperçu de la géométrie épipolaire ; stéréo et profondeur.
  5. Nuages de points (Open3D).
- **Exercices** : 🧠 ×5 ; 🔨 ×5 (quaternion ↔ matrice, comparé à SciPy ; composer et inverser des transformations ; projeter des points, comparé à OpenCV ; homographie par DLT, comparée à OpenCV ; profondeur à partir de la disparité) ; 🧪 ×2 (calibrer une caméra à partir d'images fournies ou de ta webcam ; rétroprojeter une carte de profondeur en nuage de points) ; 💼 ×3.

#### P22 · Perception pour la robotique — 10 h 🖥️ 🚀
- **Quand** : après P21. **Métiers** : robotique, MLE vision.
- **Pourquoi** : avant d'agir, un robot doit détecter, localiser et suivre les objets, en temps réel.
- **Notions** :
  1. Détection d'objets : boîtes, IoU, suppression des non-maxima (NMS), mAP ; détecteurs en une passe et à base de Transformers.
  2. Segmentation sémantique et d'instances ; modèles segmentables par invite (*promptable*).
  3. Profondeur monoculaire.
  4. Filtre de Kalman (prédiction, mise à jour ; pont : M25a) ; suivi multi-objets (SORT : Kalman + affectation hongroise).
  5. Fine-tuner un détecteur sur des données à soi ; temps réel sur CPU.
- **Exercices** : 🧠 ×5 ; 🔨 ×5 (IoU et NMS comparés à `torchvision.ops` ; mAP comparée à une référence ; un filtre de Kalman à vitesse constante ; l'affectation, comparée à SciPy ; un pas de suivi SORT) ; 🧪 ×2 (fine-tuner un détecteur sur les objets TriVision ; suivre des objets dans une vidéo) ; 📏 ×1 avec 🔮 (images par seconde sur le CPU) ; 💼 ×3.

#### P23 · Apprentissage robotique en simulation — 10 h 🖥️ 🚀
- **Quand** : après P22 et B8. **Métiers** : robotique, R&D.
- **Pourquoi** : la robotique apprise (imitation, renforcement, modèles vision-langage-action) est le point d'entrée naturel depuis le ML.
- **Notions** :
  1. Un simulateur physique : MuJoCo (modèle MJCF, pas de temps, contacts) ; espaces d'observation et d'action.
  2. Apprentissage par imitation : *behavior cloning*, dérive de distribution, DAgger ; aperçu d'ACT et de *diffusion policy*.
  3. Renforcement en simulation : PPO (pont : B8), conception de la récompense.
  4. Du simulé au réel : randomisation de domaine, écart sim2real.
  5. LeRobot (datasets, politiques pré-entraînées) ; aperçu des modèles vision-langage-action (liste vérifiée à la génération) ; ce qu'est ROS 2 et quand on en a besoin (présentation, sans lab).
- **Exercices** : 🧠 ×5 ; 🔨 ×4 (la loss de *behavior cloning* et un dataset de démonstrations ; une boucle DAgger sur un environnement jouet ; un wrapper Gymnasium de randomisation de domaine ; une fonction de récompense) ; 🧪 ×2 (une tâche d'atteinte dans MuJoCo : imitation d'un expert scripté contre PPO ; une politique pré-entraînée de LeRobot en simulation) ; 💼 ×3.

### Phase 7 · Entretiens

#### P24 · Préparer ses entretiens — 6 h
- **Quand** : pendant le projet final de workbookIA. **Métiers** : tous.
- **Notions** : le déroulé d'un recrutement (présélection, code, *ML coding*, *ML system design*, discussion de recherche, entretien comportemental) ; *ML coding* en 30 à 45 minutes (k-means, attention, convolution, boucle d'entraînement) ; *ML system design* avec une méthode (besoins, données, modèle, service, surveillance) et des études de cas (recommandation, détection de fraude, modération d'images, TriVision) ; discuter d'un papier ; CV et portfolio (README, démo, article de blog).
- **Exercices** : 🔨 ×4 (ML coding chronométré, tests fournis) ; 🧪 ×2 (entretien blanc de *system design* et entretien blanc de recherche, joués avec Claude d'après `docs/METHODE.md`) ; 💼 : la banque de toutes les questions des modules, triée par métier.

---

## 6. Les projets de portfolio

| Projet | Quand | Durée | Solution de référence | Ce qu'il montre à un recruteur |
|---|---|---|---|---|
| **PJ1** · Un modèle tabulaire en production sur ton homelab | après P06 | 12 h | oui | un cycle complet : données validées, entraînement suivi dans MLflow, registre, API conteneurisée, CI, déploiement |
| **PJ2** · TriVision 1 : entraîner le modèle | après P10 | 15 h | oui | un entraînement professionnel : configuration, reprise, profilage, distribué, rapport |
| **PJ3** · TriVision 2 : en production (projet ML Engineer) | après P12 | 20 h | non | un modèle optimisé sous budget de latence CPU, servi, déployé sur k3s, surveillé, avec runbook et model card |
| **PJ4** · Reproduire et étendre un papier (projet R&D) | après P19 | 20 h | non | une reproduction honnête, une ablation ou une extension originale, un rapport technique de 4 à 6 pages |
| **PJ5** · TriVision 3 : le bras trieur (option) | après P23 | 10 h | non | un bras simulé dans MuJoCo qui trie les objets grâce au modèle TriVision ; prolongement possible sur un bras réel SO-101 |

**PJ4, pistes proposées** (liste définitive à la génération, avec un budget de calcul vérifié) : le pré-entraînement auto-supervisé sur TriVision avec peu d'étiquettes ; une composante du Transformer moderne (RoPE, GQA ou SwiGLU) étudiée par ablation sur le nano-LLM de P17 ; la reproduction d'un tableau d'un papier d'optimisation (warmup, Lion) à petite échelle.
