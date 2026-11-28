# PROGRESS — état de la génération du workbook

> Tenu par Claude à chaque session (docs/BIBLE.md §19). L'apprenant y trouve ce qui est publié, ce qui reste à valider sur son homelab ou sur Kaggle, et l'historique.

## Ce que l'apprenant peut faire maintenant

- relire `docs/PLAN.md` (le contrat) et `docs/BIBLE.md` (les règles), et demander des changements avant la génération des modules suivants ;
- faire **P01** (pendant le chapitre 0A de workbookIA) : le lab monte le homelab et installe le dépôt sur la VM `dev` ;
- après 0A : P00, puis les katas de P01 (P01.12 à P01.15), puis **P02** (Python et git de pro) ;
- pendant la partie I de workbookIA : **P03** (Docker et conteneurs), qui crée aussi la VM `services` ;
- après le checkpoint CP1 de workbookIA : **P04** (les données en pratique), qui installe Garage sur la VM `services` ;
- lancer la génération de **P05** (demande G1 de `docs/METHODE.md`).

## État des modules

| Module ou projet | État | Session | Remarques |
|---|---|---|---|
| Spécification, plan, outillage | ✅ | 1 | BIBLE, PLAN, METHODE, conftest (`--impl`), `start_module.py`, `check_repo.py`, `check_env.py`, CI |
| P00 · Mode d'emploi du workbook | ✅ | 1 | 8 exercices (3 🧠, 2 🔨, 1 🐛, 1 🧪, 1 💼), 14 tests, 13 flashcards |
| P01 · Ton homelab : Proxmox, Linux et accès distant | ✅ | 3 | 18 exercices (6 🧠, 4 🧪, 1 📏 🔮, 3 🔨, 1 🐛, 3 💼), 33 tests (3 oracles : glibc, `shutil`, `ssh -G`), 18 flashcards, lab en 10 étapes (A à J) |
| P02 · Python et git de pro | ✅ | 4 | 19 exercices (6 🧠, 5 🔨, 2 🐛, 3 🧪, 3 💼), 60 tests (oracle `Counter`, six mutants pour le kata de tests), 20 flashcards, lab en 7 étapes (A à G, G facultative) sur un vrai projet `textstats` |
| P03 · Docker et conteneurs | ✅ | 5 | 17 exercices (6 🧠, 3 🔨, 2 🐛, 2 🧪, 1 📏 🔮, 3 💼), 21 tests dont 6 qui appellent Docker (BuildKit et `docker compose config` comme oracles), 20 flashcards, lab en 7 étapes (A à G) : `textstats` conteneurisé, `wordstore` et PostgreSQL avec Compose, registre privé sur la VM `services` |
| P04 · Les données en pratique | ✅ | 6 | 20 exercices (6 🧠, 6 🔨, 2 🐛, 1 📏 🔮, 2 🧪, 3 💼), 31 tests (oracles : pandas pour les requêtes SQL et le port Polars, dix tableaux corrompus pour le schéma, espion de `pd.read_csv`, partition abîmée), 20 flashcards, lab en 7 étapes (A à G) sur un journal synthétique de 2 millions d'événements : CSV et Parquet, DuckDB, Polars, pandera, PostgreSQL 18, DVC et Garage |
| P05 · Des expériences reproductibles | 📅 prochain | — | |
| P06 à P24, PJ1 à PJ5 | 📅 planifiés | — | voir `docs/PLAN.md` |

✅ publié · 🛠️ en cours · 📅 planifié

## À valider sur ton homelab ou sur Kaggle

| Module | Quoi | État |
|---|---|---|
| P00 | le lab P00.7 de bout en bout sur la VM `dev` (bilans attendus mesurés dans l'environnement de génération, Python 3.13) | à faire |
| P01 | tout le lab (étapes A à J) : commandes `qm` et interface de Proxmox VE 9.x, image Ubuntu 26.04, cloud-init, `sshd -T`, `ufw`, fail2ban, `unattended-upgrades`, sauvegarde `vzdump`, service JupyterLab ; rien de cela n'a pu être exécuté dans l'environnement de génération (pas de Proxmox) | à faire |
| P01 | P01.9 : `kernel` OpenBLAS et GFLOP/s sur la VM en `host` et en `x86-64-v2-AES` (référence de génération : 79,4 contre 18,4 GFLOP/s en un thread, variantes forcées par `OPENBLAS_CORETYPE`) | à faire |
| P01 | katas P01.12 à P01.15 sur la VM `dev` (test oracle glibc : niveau 4 attendu en `host`) | à faire |
| P02 | le lab sur la VM `dev` : clé SSH pour GitHub (`ssh -T git@github.com`), dépôt public `textstats`, **premier passage de la CI GitHub Actions** (matrice 3.13 et 3.14, `setup-uv@v10.4.0`, cache ; la matrice a été essayée en local avec `UV_PYTHON=3.14 uv sync --locked`), pull request avec revue et Squash and merge, ruleset de l'étape E1 ; tout le reste du lab (uv, ruff, mypy, pytest-cov, pre-commit, stats_report, conflits) a été exécuté dans l'environnement de génération | à faire |
| P02 | étape G facultative (runner auto-hébergé sur un dépôt privé) | à faire |
| P03 | étape A : installation de Docker Engine 29.x depuis le dépôt officiel sur Ubuntu 26.04 (`docker.sources`, groupe `docker`) ; `ss -tlnp` de l'étape B2 | à faire |
| P03 | étape G : VM `services` (clone 102, deux clés SSH dans cloud-init), Docker, registre `registry:3` sur la boucle locale, tunnel SSH depuis `dev` (`LocalForward`), `push` depuis `dev` et `pull` sur `services` ; le registre, le `push` et le `pull` ont été exécutés en local à la génération | à faire |
| P03 | durées des étapes C et D sur la VM `dev` (12 vCPU) : mesurées à la génération sur 2 vCPU (les tailles, mesurées sur les images de base officielles, doivent se retrouver) | à faire |
| P04 | étape G : Garage sur la VM `services` (kit copié par `scp`, `.env` créé sur place, image `dxflrs/garage:v2.6.0` tirée de Docker Hub), tunnel `services-s3` depuis `dev`, `ssh services 'grep …'` pour la clé ; Garage, DVC (`push`, `pull`, `checkout`) et les empreintes ont été exécutés en local à la génération | à faire |
| P04 | étapes A à F sur la VM `dev` : `/data/trivision` sur le SSD, durées sur 12 vCPU (mesurées à la génération sur 2 vCPU : les tailles, comptes, moyennes et empreintes doivent se retrouver), `uv tool install` de DVC et `~/.local/bin` dans le `PATH` d'Ubuntu 26.04 | à faire |
| P01 | `sudo` sans mot de passe pour l'utilisateur créé par cloud-init, et l'étape facultative H7 (fichier `/etc/sudoers.d/90-cloud-init-users`) ; messages exacts d'Ubuntu 26.04 (outils de base en Rust, `sudo-rs`) | à faire |

## Écarts par rapport au plan

- **P01** : les katas (P01.12 à P01.15) se font après le chapitre 0A et P00, et non pendant 0A comme le reste du module : ils demandent du Python et l'outil de tests de P00. Le plan (§3 et fiche de P01) le précise désormais.
- **Outillage** : la fixture `kata_file` (conftest) et `start_module.py` gèrent les katas qui ne sont pas du Python (script bash de P01.15, Dockerfile en P03).
- **P03** : durée annoncée 9 h au lieu de 8 h (le lab crée aussi la VM `services`) ; le 🐛 « un conteneur qui ne voit pas sa base » est une étape du lab (P03.13, critère observable) et non un kata, parce qu'il se comprend en lisant les journaux d'une vraie pile Compose ; Trivy tourne dans un conteneur tiré de `ghcr.io` (pas de paquet système à installer) ; le kit `wordstore` (service web minimal, bibliothèque standard et psycopg) a été créé pour ce module et resservira.
- **P02** : le kata 🔨 « des tests paramétrés » du plan est un kata de **conception de cas de test** (P02.9, l'apprenant écrit les cas, six mutants les éprouvent) ; le 🐛 « import qui ne marche qu'à la racine » est dans le lab (P02.14) et non un kata, parce qu'il dépend de la façon de lancer Python ; `typer` est présenté en variante d'argparse, sans exercice ; le runner auto-hébergé est une étape facultative (G), sur un dépôt privé.

- **P04** : le stockage S3 est **Garage** et non MinIO (décision D12 : MinIO communautaire archivé) ; le journal de TriVision est **synthétique** (`make_trivision.py`, déterministe), le vrai dataset d'images n'arrivant qu'en P08 ; le 🧪 « PostgreSQL dans Docker » commence par la validation du journal avec le kata P04.9 (lab, étape E) ; le 📏 🔮 couvre aussi DuckDB et Polars sur les mêmes fichiers (lab, étapes C et D) ; la fiche des données est un encadré 🧩 (le chapitre 29 de workbookIA vient bien plus tard) et non un 🔗 Pont ; la fiche dépasse la fourchette de la BIBLE (environ 11 000 mots hors code, contre 9 000 au plus) et le module dure 10 h 30 au lieu de 10 h : les cinq notions du plan y deviennent huit sections (PostgreSQL, Polars et le stockage objet demandent chacun une section complète), et la relecture novice a fait ajouter une trentaine de définitions (règle d'explication, BIBLE §9, prioritaire).

## Correctifs publiés

*(aucun)*

## Historique des sessions

### Session 6 (2026-11-28) : module P04

- Faits vérifiés par recherche : pandas 3.0.0 (21 janvier 2026 : type `str`, Copy-on-Write) ; Polars 2.0 (6 octobre 2026 : moteur en flux par défaut, ordre des lignes non garanti après `group_by` et `join`) ; DuckDB 2.0.0 LTS (21 octobre 2026, support jusqu'en octobre 2027, fichiers de base illisibles par les versions 1.x) ; MinIO communautaire (images arrêtées en octobre 2025, maintenance le 3 décembre 2025, dépôt archivé en février puis le 25 avril 2026), d'où Garage 2.6.0 (AGPL-3.0) ; versions : PyArrow 26.0.1, DuckDB 2.0.1, Polars 2.2.0, pandera 0.36.0, psycopg 3.3.9, DVC 3.67.1 et dvc-s3, PostgreSQL 18.7 ; *skip scan* des index B-tree depuis PostgreSQL 18 (`Index Searches`) (décision D12).
- Générateur `make_trivision.py` (journal synthétique déterministe : 2 001 988 événements sur 28 jours, cinq défauts plantés et des poids manquants légitimes).
- Tout le lab hors Proxmox exécuté : CSV 105,1 Mio contre Parquet 26,4 Mio (zstd) et 33,0 Mio (snappy) ; `read_csv` 1,25 s, 4,33 s avec `parse_dates`, 0,26 s avec `engine="pyarrow"` ; une colonne en 0,34 s (CSV) contre 0,011 s (Parquet) ; DuckDB 0,215 s contre 0,015 s ; plans de Polars ; validation pandera (7 201 lignes invalides) ; PostgreSQL 18 dans Compose (`COPY` de 2 millions de lignes en 2,2 s, refus de la clé primaire, `Seq Scan` 68 ms contre index 3,8 ms, table propre de 1 996 772 lignes avec contraintes) ; Garage en un nœud et DVC (`push`, perte et `pull`, deuxième version dédoublonnée, `checkout`). Mesures du cours : vectorisé 2,1 ms contre `apply` 254 ms ; `INSERT` 122 µs, `executemany` 11 µs, `COPY` 1 µs par ligne.
- Katas : `queries.py` (P04.7), `polars_port.py` (P04.8), `schema.py` (P04.9), `chunks.py` (P04.10), `formats.py` (P04.11), `dtypes.py` (P04.12), `clean_pipeline.py` (P04.13, 🐛), `join_bug.py` (P04.14, 🐛) ; référence verte (32 tests), chaque test échoue sur les stubs ; mutants vérifiés (lecture sans tri, `keep="last"`, borne de date sans fuseau).
- Relecture par un agent jouant l'apprenant novice (katas résolus sans la référence, lab A à G rejoué avec Docker, Garage en local) : 36 remarques, toutes traitées. Les bloquantes : la docstring de P04.7 promettait des requêtes valables sur PostgreSQL, où `ROUND(double precision, integer)` n'existe pas (promesse retirée, piège ajouté au cours §5) ; un indice de P04.12 affirmait qu'un `bool` est « entier » pour pandas. Les principales autres : `merge`, `CASE WHEN`, `count(*) FILTER`, `BETWEEN`, sous-requête et `parse_dates` expliqués au cours ; piège des dates avec fuseau dans pandera ; messages du test de schéma lisibles (règle qui plante détectée, colonne en faute vérifiée) ; tests renforcés (entrée mélangée pour `read_day`, première occurrence pour le nettoyage) ; rythme du journal et scénario de volume corrigés ; plan du *skip scan* remesuré juste après `ANALYZE` ; quatre indices trop complets réduits ; percentiles en 🔗 Pont vers workbookIA ch. 2 ; une vingtaine de termes définis.
- `.gitignore` : fichiers de mot de passe des labs exclus (`db_password.txt`, `*password*.txt`), l'apprenant commitant `mon_travail/`.

### Session 5 (2026-11-28) : module P03

- Faits vérifiés par recherche : Docker Engine supporte Ubuntu 26.04 (dépôt officiel, fichier `docker.sources`) ; containerd image store par défaut depuis Docker Engine 29.0 ; ports publiés qui contournent `ufw` (page d'installation de Docker) ; limites de Docker Hub (100 téléchargements par 6 h sans compte, 200 avec) ; changement du chemin des données de `postgres:18` (`/var/lib/postgresql`) ; motif d'usage de uv dans Docker ; incident de la chaîne d'approvisionnement de Trivy (19 mars 2026, source Wiz) ; versions : Docker Engine 29.10.1, Compose 5.8.1, Buildx 0.39.1, Distribution 3.1.2, PostgreSQL 18.7 et 19.0, Trivy 0.76.2, NVIDIA Container Toolkit 1.20.2, `nvidia/cuda:13.5.0-base-ubuntu24.04`, psycopg 3.3.9, uv 0.13.10 (décision D11).
- Environnement de génération : Docker 29.9.3 (démon lancé dans la session) ; les conteneurs y passent par un proxy qui intercepte TLS. Les builds ont utilisé des images de base `python:3.13*` locales enrichies du certificat du proxy ; les tailles publiées ont été remesurées sur les images officielles, le certificat n'étant monté que pendant les `RUN` (secret BuildKit), donc absent des images.
- Tout le lab hors Proxmox exécuté : `hello-world`, premiers pas, contexte de 107,96 Mo puis 128,86 ko, mesures des trois Dockerfiles de `textstats` (1,87 Go / 240 Mo / 176 Mo ; à froid 16 s / 4,0 s / 2,2 s ; rebuild 10 s / 0,6 s / 0,6 s, médianes de trois mesures), `wordstore` et PostgreSQL 18 avec Compose (bug `localhost`, course au démarrage sans `healthcheck`, secret illisible pour l'utilisateur 10001, persistance avec `down` et perte avec `down -v`), `docker stop` (10,1 s et code 137 sans gestionnaire de `SIGTERM`, 0,2 s avec), OOM à 64 Mo, Trivy (2 914 contre 233 vulnérabilités ; 6 graves corrigeables), secrets dans `docker history` et secret BuildKit, registre `registry:3` avec `push` et `pull`.
- Katas : `wordstore.Dockerfile` (P03.7), `.dockerignore` (P03.8, règles de Docker portées en Python et vérifiées contre BuildKit sur cinq variantes), `compose.yaml` (P03.9), `cache.Dockerfile` (P03.10) ; référence verte (21 tests), chaque test échoue sur les stubs. Le test de cache utilise des valeurs uniques à chaque lancement (sinon un ancien build en cache le faisait passer sur le stub, repéré par `check_repo.py`).
- Relecture par un agent jouant l'apprenant novice (katas résolus sans la référence, lab B à G rejoué avec Docker) : 26 remarques, toutes traitées. Les bloquantes : `wordstore` utilisé avant d'être présenté (présentation ajoutée au cours §1) ; un `ENTRYPOINT` passait le test statique de P03.7 mais cassait les tests dynamiques et l'étape E1 (contrat et test exigent un `CMD`, le test d'UID force `--entrypoint id`) ; la taille du contexte à l'étape C2 était un delta de BuildKit (`docker builder prune -af` ajouté et expliqué). Les principales autres : `docker stop` de 10 s en B3 annoncé ; options de uv et rôle de `README.md` expliqués au §3 ; `root` du conteneur = `root` de l'hôte (§4) ; le `compose.yaml` complet de la solution retiré de la fiche (exemple `notes-db` exécuté, plus des fragments validés par `docker compose config`) ; `CMD-SHELL`, `timeout` et `retries` expliqués ; `mem_limit` accepté ; `interval` exigé ; `psql` expliqué avec sa sortie ; consigne de Trivy pour retrouver les totaux ; renvois à la BIBLE remplacés ; listes d'exercices des sections ; tailles remesurées sur les images officielles (et piège de `docker images --tree`) ; une dizaine de termes définis ; deux flashcards (registre, `EXPOSE`).

### Session 4 (2026-11-27) : module P02

- Faits vérifiés par recherche (PyPI, dépôts GitHub) : uv 0.13.7 (3 novembre) puis 0.13.10 (24 novembre), Python 3.15 par défaut depuis uv 0.13.0 (9 octobre 2026) d'où `--python 3.13` partout ; ruff 0.17.6, mypy 2.4.1, pre-commit 4.7.0, pytest-cov 7.1.0, ty 0.0.112 (bêta, mentionné seulement) ; `actions/checkout@v7` (7.0.0 le 18 juin 2026) ; `astral-sh/setup-uv` en 10.4.0, sans étiquette mobile depuis la version 8 (décision D10) ; entrées `python-version` et `enable-cache: auto` de setup-uv ; hooks `pre-commit-hooks` v6.0.0 et `ruff-pre-commit` v0.17.6 (`ruff-check`, `ruff-format`).
- Lab exécuté de bout en bout dans l'environnement de génération (sauf GitHub) : `uv init --package`, `uv add --dev`, ruff, mypy strict, pytest-cov (89 %), pre-commit (commit refusé puis accepté), projet `stats_report` (trois échecs sur quatre, puis réparé), option `--exclude`, conflit résolu par merge et par rebase (git 2.43) ; sorties réelles citées dans le lab et la fiche.
- Katas : `textstats.py` (P02.7, P02.8), `slug_cases.py` (P02.9, mutation testing), `logs.py` (P02.10), `settings.py` (P02.11), `ci.yml` (P02.12, avec les pièges YAML) ; référence verte (60 tests), chaque test échoue sur les stubs.
- Relecture par un agent jouant l'apprenant novice (katas résolus sans la référence, lab rejoué hors GitHub) : 45 remarques, toutes traitées. Les bloquantes : la matrice de CI demandait Python 3.12 pour un projet `requires-python >=3.13` (le job échouait à l'installation, et la règle de l'étape E1 bloquait toute fusion ; matrice passée à 3.13 et 3.14) ; le `__init__.py` imposé déclenchait `F401` (ajout de `__all__`). Les principales autres : `main` et le `SystemExit` d'argparse (exemple dans la fiche, `isinstance` exigé par mypy, message de test « attendu un code renvoyé, obtenu SystemExit ») ; fonction de conversion, configuration de `logging`, workflow minimal commenté, encadré 🧩 TOML et YAML et `pre-commit install` montrés dans la fiche ; `pip` absent des environnements créés par uv (P02.2 réécrit, 🔗 Pont vers P01 §10) ; `deactivate` avant l'étape B ; marqueurs de conflit inversés pendant un rebase (sortie réelle dans la fiche et le lab) ; portée exacte du changement de uv 0.13 (Python 3.15 seulement quand uv télécharge) ; dossier ajouté à `sys.path` par la commande `pytest` ; filtres `-k` remplacés par les fichiers de tests ; pyright écrit en TypeScript ; messages du kata CI qui donnaient la réponse ; expérience pre-commit de l'étape C7 refaite (l'ancienne ne laissait rien à commiter) ; `git branch -D` après un squash ; durées recalculées ; `--min-length 0` spécifié et testé ; README et `uv.lock` ajoutés au projet de référence.
- `pyyaml==6.0.4` ajouté à `requirements.txt` (D9) ; CI du dépôt passée à `actions/checkout@v7` et `actions/setup-python@v7`.

### Session 3 (2026-11-27) : module P01

- Faits vérifiés par recherche : Proxmox VE 9.2 (mai 2026) ; type de CPU par défaut `x86-64-v2-AES` (niveau 2, sans AVX) ; image `ubuntu-26.04-server-cloudimg-amd64.img` dans `cloud-images.ubuntu.com/releases/resolute/release/` (avec une variante `amd64v3`) ; AVX-512 sur le E-2378G (fiche Intel).
- Mesure réelle (machine de génération, un thread, matrices 2000 × 2000) : `SkylakeX` 79,4 GFLOP/s, `Haswell` 55,2, `Nehalem` 18,4.
- Outillage : fixture `kata_file`, copie de tous les fichiers de `katas/`, contrôle des katas non Python dans `check_repo.py`, tests associés.
- Module P01 complet ; référence verte (33 tests), chaque test échoue sur les stubs.
- Relecture par un agent jouant l'apprenant novice (lecture seule, katas résolus dans une copie) : 53 remarques, toutes traitées. Les bloquantes : l'avertissement de départ désignait la mauvaise étape ; les numéros de VM 9000 et 101 étaient imposés sans vérifier qu'ils sont libres ; la création de `~/.ssh/config` pouvait produire `config.txt` sous Windows. Les principales autres : `sudo` sans mot de passe avec cloud-init (texte corrigé, étape facultative H7), prédiction 🔮 éventée par la fiche (chiffres retirés de la fiche), tunnel dans un alias à part (`dev-jupyter`), snapshots et type de stockage, Rollback qui laisse la VM arrêtée, codes de récupération de la double authentification, sous-section « Le shell en quelques gestes » (pipe, `grep`, `&&`, `nano`, `rm`, variables d'environnement, PATH), constructions bash du kata P01.15, unités Go et Gio, messages des tests (fixture `expect_error`, message de `test_backup`), test `df` sauté hors Linux.

### Session 2 (2026-11-27) : plateforme GPU

- Décision D7 (BIBLE §20) : **Kaggle par défaut** pour toutes les parties 🚀 (deux T4 gratuites, environ 30 h par semaine) ; extensions facultatives 🚀⁺ (bf16 natif, FlashAttention 2, fp8) sur Colab Pro (L4) ou RunPod. Raison : quelques dizaines d'heures de GPU sur tout le workbook, contre 550 à 600 € pour une carte fin 2026.
- Mis à jour : BIBLE §1, §4.2, §9.4, §10, §12 ; PLAN (légende, P09, P10, P11, P17, P19, P20) ; `00_setup/README.md` (mise en route de Kaggle) ; README ; P00 (encadrés) ; `annexes/ressources.md` ; message du marqueur `gpu` de `conftest.py`.
- Faits vérifiés par recherche (novembre 2026) : quota Kaggle d'environ 30 h par semaine et sessions de 12 h, retrait de la P100 le 15 septembre 2026 ; Colab Pro à 9,99 $ par mois pour 100 unités ; RunPod Community Cloud à partir de 0,22 $/h (RTX 3090) et 0,34 $/h (RTX 4090) ; prix d'une RTX 5060 Ti 16 Go en France autour de 550 à 620 €.

### Session 1 (2026-11-27) : mise en place

- Lecture de workbookIA et workbookMaths (structure, BIBLE, PARCOURS, B7) pour éviter les doublons et caler la synchronisation.
- Décisions D1 à D6 (BIBLE §20) : robotique en option compacte, filières MLE puis R&D, homelab Proxmox sans GPU, outillage léger, numérotation P/PJ, Python 3.13 et versions de workbookIA.
- `docs/BIBLE.md`, `docs/PLAN.md` (25 modules, 5 projets, synchronisation, parcours, fil rouge TriVision), `docs/METHODE.md`.
- Outillage : `conftest.py` (`--impl=learner|ref|stubs`, ⏳ pour `NotImplementedError`, bilan pour novice), `tools/start_module.py`, `tools/check_repo.py`, `00_setup/check_env.py`, CI GitHub Actions, tests de l'outillage (`tests/`).
- Module P00 complet ; référence verte, chaque test échoue sur les stubs, cycle ⏳ → ❌ → ✅ vérifié en mode apprenant.
- Faits vérifiés par recherche : AVX-512 sur le Xeon E-2378G (fiche Intel) ; ROS 2 Lyrical Luth, LTS sortie en mai 2026 (présentée seulement, option P23) ; bras SO-101 de LeRobot (prolongement facultatif de PJ5).
