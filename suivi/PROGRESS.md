# PROGRESS — état de la génération du workbook

> Tenu par Claude à chaque session (docs/BIBLE.md §19). L'apprenant y trouve ce qui est publié, ce qui reste à valider sur son homelab ou sur Colab, et l'historique.

## Ce que l'apprenant peut faire maintenant

- relire `docs/PLAN.md` (le contrat) et `docs/BIBLE.md` (les règles), et demander des changements **avant** la génération des modules ;
- installer le dépôt (`00_setup/README.md`) et lire P00 ;
- lancer la génération de **P01** (demande G1 de `docs/METHODE.md`).

## État des modules

| Module ou projet | État | Session | Remarques |
|---|---|---|---|
| Spécification, plan, outillage | ✅ | 1 | BIBLE, PLAN, METHODE, conftest (`--impl`), `start_module.py`, `check_repo.py`, `check_env.py`, CI |
| P00 · Mode d'emploi du workbook | ✅ | 1 | 8 exercices (3 🧠, 2 🔨, 1 🐛, 1 🧪, 1 💼), 14 tests, 13 flashcards |
| P01 · Ton homelab | 📅 prochain | — | |
| P02 à P24, PJ1 à PJ5 | 📅 planifiés | — | voir `docs/PLAN.md` |

✅ publié · 🛠️ en cours · 📅 planifié

## À valider sur ton homelab ou sur Colab

| Module | Quoi | État |
|---|---|---|
| P00 | le lab P00.7 de bout en bout sur la VM `dev` (bilans attendus mesurés dans l'environnement de génération, Python 3.13) | à faire |

## Écarts par rapport au plan

*(aucun)*

## Correctifs publiés

*(aucun)*

## Historique des sessions

### Session 1 (2026-11-27) : mise en place

- Lecture de workbookIA et workbookMaths (structure, BIBLE, PARCOURS, B7) pour éviter les doublons et caler la synchronisation.
- Décisions D1 à D6 (BIBLE §20) : robotique en option compacte, filières MLE puis R&D, homelab Proxmox sans GPU, outillage léger, numérotation P/PJ, Python 3.13 et versions de workbookIA.
- `docs/BIBLE.md`, `docs/PLAN.md` (25 modules, 5 projets, synchronisation, parcours, fil rouge TriVision), `docs/METHODE.md`.
- Outillage : `conftest.py` (`--impl=learner|ref|stubs`, ⏳ pour `NotImplementedError`, bilan pour novice), `tools/start_module.py`, `tools/check_repo.py`, `00_setup/check_env.py`, CI GitHub Actions, tests de l'outillage (`tests/`).
- Module P00 complet ; référence verte, chaque test échoue sur les stubs, cycle ⏳ → ❌ → ✅ vérifié en mode apprenant.
- Faits vérifiés par recherche : AVX-512 sur le Xeon E-2378G (fiche Intel) ; ROS 2 Lyrical Luth, LTS sortie en mai 2026 (présentée seulement, option P23) ; bras SO-101 de LeRobot (prolongement facultatif de PJ5).
