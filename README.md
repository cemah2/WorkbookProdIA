# WorkbookProdIA : la pratique de l'ingénieur en IA

Un cahier d'exercices **pratique**, en français, pour apprendre les gestes du métier d'ingénieur en IA : entraîner un modèle proprement et vite, l'optimiser, le mettre en production et le surveiller, lire un papier et le reproduire. Tout se fait sur une vraie infrastructure : **ton serveur Proxmox**, transformé en homelab, avec Kaggle (gratuit) pour le GPU.

Il se suit **en parallèle** de deux workbooks plus théoriques, du même auteur :
- [workbookIA](https://github.com/cemah2/workbookIA) : le deep learning, de la théorie à la pratique ;
- [workbookMaths](https://github.com/cemah2/workbookMaths) : les mathématiques du machine learning.

Le workbook part d'un niveau **novice** : chaque notion, chaque outil et chaque commande y est expliqué.

## Les métiers visés

| Métier | Place | Ce que tu sauras faire |
|---|---|---|
| **Machine Learning Engineer** | filière principale | entraîner un modèle proprement et vite (profilage, précision mixte, distribué), l'optimiser pour l'inférence, le servir, le déployer et le surveiller ; lire du PyTorch, du Keras et du JAX |
| **AI Research Engineer** | filière secondaire | lire un papier et le traduire en code, reproduire un résultat, mener une ablation honnête, implémenter une architecture moderne, écrire un kernel GPU |
| **Ingénieur en robotique intelligente** | option | la part IA du métier : géométrie 3D et caméras, perception, apprentissage robotique en simulation |

Le détail, compétence par compétence : [`annexes/metiers.md`](annexes/metiers.md).

## Le plan

| Phase | Modules et projets | Durée |
|---|---|---|
| **0 · Prise en main** | [P00 Mode d'emploi du workbook](modules/P00_mode_emploi/01_cours.md) ✅ | 1 h |
| **1 · L'atelier de l'ingénieur** | [P01 Ton homelab : Proxmox, Linux et accès distant](modules/P01_homelab/01_cours.md) ✅ · [P02 Python et git de pro](modules/P02_python_git/01_cours.md) ✅ · [P03 Docker et conteneurs](modules/P03_docker/01_cours.md) ✅ | 28 h |
| **2 · Données et premier modèle en production** | [P04 Les données en pratique](modules/P04_donnees/01_cours.md) ✅ · [P05 Des expériences reproductibles](modules/P05_experiences/01_cours.md) ✅ · [P06 Servir un modèle](modules/P06_servir/01_cours.md) ✅ · [**PJ1** Un modèle tabulaire en production sur ton homelab](projets/PJ1_maintenance/README.md) ✅ | 38 h |
| **3 · PyTorch d'ingénieur** | [P07 PyTorch sous le capot](modules/P07_pytorch_capot/01_cours.md) ✅ · [P08 La boucle d'entraînement professionnelle et le débogage](modules/P08_boucle_entrainement/01_cours.md) ✅ · [P09 Entraîner vite](modules/P09_entrainer_vite/01_cours.md) ✅ · [P10 Entraîner à plusieurs](modules/P10_entrainer_plusieurs/01_cours.md) ✅ · [**PJ2** TriVision 1 : entraîner le modèle](projets/PJ2_trivision/README.md) ✅ | 53 h |
| **4 · Industrialiser** | [P11 Optimiser l'inférence](modules/P11_optimiser_inference/01_cours.md) ✅ · [P12 Servir et surveiller en production](modules/P12_servir_surveiller/01_cours.md) ✅ · [P13 Keras 3, TensorFlow et JAX](modules/P13_keras_tf_jax/01_cours.md) ✅ · [P14 (option) Le C++ utile](modules/P14_cpp_utile/01_cours.md) ✅ · [PJ3 TriVision 2 : en production](projets/PJ3_production/README.md) ✅ | 46 h (+ 6 h) |
| **5 · R&D** | [P15 Du papier au code](modules/P15_papier_code/01_cours.md) ✅ · [P16 Méthodologie expérimentale et stabilité d'entraînement](modules/P16_methodologie/01_cours.md) ✅ · [P17 Le Transformer moderne](modules/P17_transformer_moderne/01_cours.md) ✅ · [P18 Apprentissage auto-supervisé et modèles de fondation en vision](modules/P18_autosupervise/01_cours.md) ✅ · [P19 Écrire des kernels GPU](modules/P19_kernels_gpu/01_cours.md) ✅ · P20 Les LLM en production · **PJ4** Reproduire et étendre un papier | 68 h |
| **6 · Option vision 3D et IA incarnée** | P21 Géométrie 3D et caméras · P22 Perception pour la robotique · P23 Apprentissage robotique en simulation · **PJ5** TriVision 3 : le bras trieur | 40 h |
| **7 · Entretiens** | P24 Préparer ses entretiens | 6 h |

✅ publié · les autres modules sont générés au fil de ta progression, avec un ou deux modules d'avance. Le contenu détaillé de chaque module (notions, exercices prévus, prérequis) est dans [`docs/PLAN.md`](docs/PLAN.md) ; l'état de la génération dans [`suivi/PROGRESS.md`](suivi/PROGRESS.md).

| Parcours | Contenu | Durée |
|---|---|---|
| **ML Engineer** (recommandé) | P00 à P13, P20, P24 ; PJ1 à PJ3 | ≈ 180 h |
| **AI Research Engineer** | P00 à P03, P05, P07 à P10, P15 à P19, P24 ; PJ2, PJ4 | ≈ 155 h |
| **Complet** | P00 à P20, P24 ; PJ1 à PJ4 | ≈ 240 h |
| **+ Option robotique** | P21 à P23 ; PJ5 | + 40 h |

## Avancer en parallèle de workbookIA

**Quand tu atteins un point de workbookIA, fais les modules correspondants ici.** En moyenne : 1 h ici pour 7 h dans les deux autres workbooks.

| Dans workbookIA | Ici |
|---|---|
| pendant 0A (après §100.1.3) | P01 |
| après 0A | P00, P02 |
| partie I | P03 |
| après CP1 | P04 |
| après ch. 9 | P05 |
| après CP3 | P06, PJ1 |
| après ch. 20 / ch. 23 / ch. 24 | P07 / P08 / P09 et P10 |
| après CP5 | PJ2 |
| partie VI | P11, P12, P13, (P14), PJ3 |
| après CP6 | P15, P16 |
| après B3 / après B4 | P17 et P18 / P19, P20 et PJ4 |
| après B8 (option) | P21 à P23, PJ5 |
| projet final | P24 |

Le tableau complet, avec les remarques (ce qui est déjà acquis quand tu arrives au B7, par exemple), est dans [`docs/PLAN.md` §3](docs/PLAN.md#3-synchronisation-avec-workbookia-et-workbookmaths).

## Le fil rouge : TriVision

Une PME trie des objets sur un tapis roulant. Il lui faut un modèle de vision qui reconnaît les objets, tourne sur un **PC industriel sans GPU** sous un budget de latence, et reste fiable dans le temps. Tu l'entraînes (PJ2), tu le mets en production sur ton homelab (PJ3), tu mènes une étude de R&D dessus (PJ4), et, en option, un bras robotique simulé trie les objets grâce à lui (PJ5).

## Démarrer

1. Installe le dépôt : [`00_setup/README.md`](00_setup/README.md) (cinq commandes).
2. Lis [P00 · Mode d'emploi](modules/P00_mode_emploi/01_cours.md) : la routine d'un module en une heure.
3. Fais [P01](modules/P01_homelab/01_cours.md) dès que tu en es au §100.1.3 de workbookIA : il installe ton homelab et le dépôt sur la VM `dev`.

```bash
python tools/start_module.py P00            # copie tes fichiers de travail dans mon_travail/
python -m pytest modules/P00_mode_emploi -q # teste ton code : ⏳ pas encore fait · ❌ à corriger · ✅ réussi
```

## Ton homelab

| Machine (Proxmox) | Rôle | Créée au module |
|---|---|---|
| VM `dev` (Ubuntu Server 26.04 LTS) | développement, entraînement sur CPU, notebooks, Docker | P01 |
| VM `services` | registre d'images, stockage objet S3 (Garage), puis MLflow, PostgreSQL, Prometheus, Grafana | P03 (complétée en P04, P05 et P12) |
| VM `worker-1` et `worker-2` | entraînement distribué sur plusieurs nœuds, cluster Kubernetes (k3s) | P10, P12 |

Le serveur n'a pas de GPU : c'est réaliste (beaucoup de modèles tournent en production sur CPU), et les modules en tirent parti (AVX-512, ONNX Runtime, OpenVINO, llama.cpp). Les parties qui exigent un GPU NVIDIA sont marquées 🚀 et se font gratuitement sur Kaggle (deux GPU T4) ; quelques extensions facultatives (🚀⁺) demandent un GPU plus récent, sur Colab Pro ou RunPod.

## Structure du dépôt

```
WorkbookProdIA/
├── 00_setup/        installation, check_env.py
├── modules/         un dossier par module : 01_cours, 02_exercices, 03_lab, 04_indices, 05_solutions,
│                    06_mes_reponses, flashcards.csv, katas/, tests/, solutions/
├── projets/         les projets de portfolio PJ1 à PJ5
├── annexes/         métiers, ressources, glossaire
├── docs/            BIBLE.md (la spécification), PLAN.md (le contrat), METHODE.md (étudier, piloter Claude)
├── suivi/           PROGRESS.md (génération), modèles de ton journal et de ton tableau de bord
├── tools/           start_module.py, check_repo.py
└── mon_travail/     TON espace : tes copies, ton code, ton suivi (Claude n'y écrit jamais)
```

## Règles d'or

1. **Essaie vraiment avant de regarder une solution.** L'effort de chercher est ce qui fait apprendre.
2. **Règle des 15 minutes** : bloqué 15 min → indice 1 ; encore 5 min → indice 2, puis indice 3.
3. **Prédis avant d'exécuter** (🔮) : écris ton hypothèse, puis compare.
4. **Travaille uniquement dans `mon_travail/`** : le reste est mis à jour par `git pull`.
5. **Snapshot avant toute opération risquée** sur le homelab ; aucune interface web exposée sur Internet.
6. **Révise tes flashcards chaque jour**, même 10 minutes.
7. **Commite ton travail** à chaque séance : ton dépôt est ton portfolio.

## Versions

Python 3.13, et pour les paquets partagés exactement les versions de workbookIA (un seul environnement pour les trois dépôts) : [`requirements.txt`](requirements.txt). Les paquets propres à ce workbook sont figés à la génération du module qui les introduit ([`docs/BIBLE.md` §5](docs/BIBLE.md#5-stack-technique-et-versions)).

## Crédits

- Pas de livre de référence unique : chaque module renvoie à des ressources gratuites et officielles ([`annexes/ressources.md`](annexes/ressources.md)). Les fiches et les exercices sont originaux.
- L'organisation (fiches, exercices, indices, solutions, `mon_travail/`, flashcards) reprend celle de workbookIA et de workbookMaths, en plus léger.
- Les bibliothèques utilisées (NumPy, pandas, scikit-learn, PyTorch, pytest…) sont chacune sous leur propre licence ; les datasets et modèles pré-entraînés ont leur licence indiquée dans le module qui les utilise.
