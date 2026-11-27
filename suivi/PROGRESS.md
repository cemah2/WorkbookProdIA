# PROGRESS — état de la génération du workbook

> Tenu par Claude à chaque session (docs/BIBLE.md §19). L'apprenant y trouve ce qui est publié, ce qui reste à valider sur son homelab ou sur Kaggle, et l'historique.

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

## À valider sur ton homelab ou sur Kaggle

| Module | Quoi | État |
|---|---|---|
| P00 | le lab P00.7 de bout en bout sur la VM `dev` (bilans attendus mesurés dans l'environnement de génération, Python 3.13) | à faire |

## Écarts par rapport au plan

*(aucun)*

## Correctifs publiés

*(aucun)*

## Historique des sessions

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
