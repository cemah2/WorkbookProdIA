# PROGRESS — état de la génération du workbook

> Tenu par Claude à chaque session (docs/BIBLE.md §19). L'apprenant y trouve ce qui est publié, ce qui reste à valider sur son homelab ou sur Kaggle, et l'historique.

## Ce que l'apprenant peut faire maintenant

- relire `docs/PLAN.md` (le contrat) et `docs/BIBLE.md` (les règles), et demander des changements avant la génération des modules suivants ;
- faire **P01** (pendant le chapitre 0A de workbookIA) : le lab monte le homelab et installe le dépôt sur la VM `dev` ;
- après 0A : P00, puis les katas de P01 (P01.12 à P01.15) ;
- lancer la génération de **P02** (demande G1 de `docs/METHODE.md`).

## État des modules

| Module ou projet | État | Session | Remarques |
|---|---|---|---|
| Spécification, plan, outillage | ✅ | 1 | BIBLE, PLAN, METHODE, conftest (`--impl`), `start_module.py`, `check_repo.py`, `check_env.py`, CI |
| P00 · Mode d'emploi du workbook | ✅ | 1 | 8 exercices (3 🧠, 2 🔨, 1 🐛, 1 🧪, 1 💼), 14 tests, 13 flashcards |
| P01 · Ton homelab : Proxmox, Linux et accès distant | ✅ | 3 | 18 exercices (6 🧠, 4 🧪, 1 📏 🔮, 3 🔨, 1 🐛, 3 💼), 33 tests (3 oracles : glibc, `shutil`, `ssh -G`), 18 flashcards, lab en 10 étapes (A à J) |
| P02 · Python et git de pro | 📅 prochain | — | |
| P03 à P24, PJ1 à PJ5 | 📅 planifiés | — | voir `docs/PLAN.md` |

✅ publié · 🛠️ en cours · 📅 planifié

## À valider sur ton homelab ou sur Kaggle

| Module | Quoi | État |
|---|---|---|
| P00 | le lab P00.7 de bout en bout sur la VM `dev` (bilans attendus mesurés dans l'environnement de génération, Python 3.13) | à faire |
| P01 | tout le lab (étapes A à J) : commandes `qm` et interface de Proxmox VE 9.x, image Ubuntu 26.04, cloud-init, `sshd -T`, `ufw`, fail2ban, `unattended-upgrades`, sauvegarde `vzdump`, service JupyterLab ; rien de cela n'a pu être exécuté dans l'environnement de génération (pas de Proxmox) | à faire |
| P01 | P01.9 : `kernel` OpenBLAS et GFLOP/s sur la VM en `host` et en `x86-64-v2-AES` (référence de génération : 79,4 contre 18,4 GFLOP/s en un thread, variantes forcées par `OPENBLAS_CORETYPE`) | à faire |
| P01 | katas P01.12 à P01.15 sur la VM `dev` (test oracle glibc : niveau 4 attendu en `host`) | à faire |
| P01 | `sudo` sans mot de passe pour l'utilisateur créé par cloud-init, et l'étape facultative H7 (fichier `/etc/sudoers.d/90-cloud-init-users`) ; messages exacts d'Ubuntu 26.04 (outils de base en Rust, `sudo-rs`) | à faire |

## Écarts par rapport au plan

- **P01** : les katas (P01.12 à P01.15) se font après le chapitre 0A et P00, et non pendant 0A comme le reste du module : ils demandent du Python et l'outil de tests de P00. Le plan (§3 et fiche de P01) le précise désormais.
- **Outillage** : la fixture `kata_file` (conftest) et `start_module.py` gèrent les katas qui ne sont pas du Python (script bash de P01.15, Dockerfile en P03).

## Correctifs publiés

*(aucun)*

## Historique des sessions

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
