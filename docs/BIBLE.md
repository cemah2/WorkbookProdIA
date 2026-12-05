# BIBLE DE WORKBOOKPRODIA — la spécification

> **Statut : document de référence.** Toute session de génération lit ce fichier en entier avant de produire quoi que ce soit, puis `docs/PLAN.md` (le contrat module par module) et `suivi/PROGRESS.md` (l'état).
> En cas de conflit entre un prompt et cette bible, **la bible l'emporte**, sauf si le prompt écrit « DÉROGATION ». Toute décision ou dérogation est consignée au §20.

---

## 1. Profil de l'apprenant

| Élément | Valeur | Conséquence pour la génération |
|---|---|---|
| Objectif | **Reconversion** vers les métiers d'ingénieur en IA (§2) | Compétences employables : portfolio GitHub, projets livrés, questions d'entretien, réflexes d'ingénieur |
| Niveau de départ | **Novice** en informatique de production, en ML et en deep learning | Chaque notion est **expliquée** (§9). Aucun terme, outil, sigle ou commande n'est utilisé sans avoir été présenté |
| Rythme | **En parallèle** de [workbookIA](https://github.com/cemah2/workbookIA) (la théorie du deep learning) et de [workbookMaths](https://github.com/cemah2/workbookMaths) (les maths) | Chaque module se fait à un moment précis de la progression de workbookIA (`docs/PLAN.md` §3) et ne suppose que les chapitres déjà faits (§3) |
| Matériel | **Serveur Proxmox** : Xeon E-2378G (8 cœurs / 16 threads, AVX-512), 128 Go de RAM, NVMe 2 To, SSD 2 To, HDD 2 To, **sans GPU** ; **Kaggle** (gratuit) pour le GPU, Colab Pro et RunPod en options payantes facultatives ; un ordinateur personnel | Le serveur devient le **homelab** du workbook (§4). Tout tourne sur CPU en mode rapide ; les parties qui exigent un GPU NVIDIA sont marquées 🚀 et tournent sur Kaggle (§4.2) |
| Langue | Explications en français, code en anglais | §6 |

## 2. Objectifs et métiers visés

Le workbook est **pratique** : il apprend à faire ce qu'un ingénieur fait au travail, sur des outils et une infrastructure réels. Il est **moins exhaustif** que workbookIA (environ 240 h contre 920 h), mais chaque sujet retenu est traité sérieusement, jusqu'à un livrable qui fonctionne.

| Métier | Place dans le workbook | Ce que l'apprenant doit savoir faire à la fin |
|---|---|---|
| **Machine Learning Engineer** | **filière principale** | concevoir et entraîner un modèle proprement ; l'entraîner vite (profilage, précision mixte, distribué) ; l'optimiser pour l'inférence ; le servir, le déployer et le surveiller ; lire du code PyTorch, Keras et JAX |
| **AI Research Engineer** | **filière secondaire** | lire un papier et le traduire en code ; reproduire un résultat ; mener une étude d'ablation honnête ; implémenter une architecture moderne ; optimiser un algorithme (jusqu'au kernel GPU) |
| **Ingénieur en robotique intelligente** | **option compacte** « vision 3D et IA incarnée » (P21 à P23, PJ5) | la part IA du métier : géométrie 3D et caméras, perception, apprentissage robotique en simulation. La mécanique, l'électronique, la commande et ROS 2 en profondeur sont **hors périmètre** (décision §20, D1) |

## 3. Articulation avec workbookIA et workbookMaths

- **La théorie est dans workbookIA et workbookMaths ; la pratique d'ingénieur est ici.** Un module ne réexplique pas en détail ce qu'un chapitre déjà fait de workbookIA enseigne : il en rappelle l'essentiel en quelques lignes dans un encadré 🔗 **Pont** (« ch. 18 de workbookIA, §18.3 ») et passe à la pratique.
- **Parallèle, pas après.** Chaque module a un point d'entrée dans la progression de workbookIA (`docs/PLAN.md` §3). Il ne suppose que les chapitres antérieurs à ce point. Quand une notion pas encore vue est indispensable, le module en donne une version autonome dans un encadré 🧩 **Le minimum à savoir** (5 à 15 lignes, juste assez pour le geste pratique), et renvoie au chapitre qui l'approfondira.
- **Pas de doublon.** Le chapitre B7 de workbookIA (« Du notebook à la production ») arrive à la fin du parcours ; les modules P02, P05, P06, P11 et P12 en pratiquent le contenu bien avant, sur une vraie infrastructure. Le plan dit, pour chaque chapitre de workbookIA concerné, ce qui sera déjà acquis (`docs/PLAN.md` §3, colonne « Remarque »).
- **Les dépôts restent séparés** : un environnement Python commun (mêmes versions pour les paquets partagés, §5), mais aucun import d'un dépôt à l'autre.

## 4. Matériel et budget d'exécution

### 4.1 Le homelab

Le serveur Proxmox est un vrai environnement de travail, comme en entreprise. Le module P01 le met en place ; les modules suivants s'en servent.

| Machine (Proxmox) | Rôle | Ressources indicatives |
|---|---|---|
| VM `dev` (Ubuntu Server 26.04 LTS) | développement, entraînement sur CPU, notebooks, Docker | 12 vCPU (type de CPU `host`, pour exposer l'AVX-512), 48 Go, disque système sur NVMe, `/data` sur le SSD |
| VM `services` (Ubuntu Server) | services partagés en Docker Compose : registre d'images, stockage objet S3 (Garage), MLflow + PostgreSQL, Prometheus + Grafana | 4 vCPU, 16 Go |
| VM `worker-1`, `worker-2` (à partir de P10) | entraînement distribué sur plusieurs nœuds, cluster k3s (P12) | 4 vCPU, 8 Go chacune |
| Stockage | NVMe : disques des VM ; SSD : jeux de données et caches ; HDD : sauvegardes Proxmox et archives | — |

Règles de sécurité, rappelées à chaque lab concerné : accès SSH par clé uniquement ; **aucune interface web (MLflow, Jupyter, Grafana…) exposée sur Internet** ; accès distant par VPN (WireGuard ou Tailscale) ou tunnel SSH ; secrets dans des fichiers `.env` jamais versionnés ; **snapshot Proxmox avant toute opération risquée**.

### 4.2 Le GPU

- Le serveur n'a pas de GPU : c'est une contrainte **et** une situation réaliste (beaucoup de modèles tournent en production sur CPU, sur un PC industriel ou en périphérie de réseau). Les modules en tirent parti : inférence optimisée sur CPU, AVX-512, ONNX Runtime, OpenVINO, llama.cpp.
- **Plateforme GPU par défaut : Kaggle** (notebooks gratuits, deux GPU NVIDIA T4 de 16 Go, environ 30 h par semaine, sessions de 12 h au maximum ; quota affiché dans les réglages du compte). **Toute partie 🚀 obligatoire doit tourner sur Kaggle, en version gratuite** : précision mixte fp16, TensorRT, kernels Triton, entraînement distribué sur deux GPU (NCCL), petits LLM avec vLLM.
- **Limites de la T4** (architecture Turing), à signaler dans chaque lab concerné : pas de bf16 natif (émulé, donc lent), pas de FlashAttention 2, pas de fp8. Ce qui en a besoin est une **extension facultative** 🚀⁺, avec ses résultats de référence dans la solution, réalisable sur :
  - **Colab Pro** (abonnement mensuel, sans engagement) : accès à une L4 (bf16, FlashAttention 2, fp8) ; utile surtout pour P09 et P17 ;
  - **RunPod** (location à l'heure, facturée à la seconde) : une vraie machine Linux avec SSH et Docker, quand un notebook ne suffit pas (projets PJ3 et PJ4, vLLM sur un modèle plus gros).
- **Secours gratuits** : Colab gratuit (GPU non garanti, souvent une T4) ; Modal (crédits mensuels gratuits, pour des scripts plutôt que des notebooks).
- Chaque lab 🚀 donne : la plateforme, le réglage de l'accélérateur (« GPU T4 x2 » sur Kaggle), l'installation des paquets dans la session, la durée et la consommation de quota estimées, et le résultat de référence pour qui ne peut pas l'exécuter.
- Les tarifs et quotas changent : chaque module qui cite un prix ou un quota le vérifie et le date.
- Si l'apprenant achète un jour un GPU pour son homelab (passthrough vers la VM `dev`), les parties 🚀 pourront s'y faire : la décision D7 (§20) sera alors revue.

### 4.3 Budget de temps des scripts

- Chaque kata se teste en moins de **30 s** sur la VM `dev` (`pytest` d'un fichier).
- Chaque lab a un **mode rapide** (par défaut) qui tient en moins de **10 min** sur la VM `dev`, et un mode complet documenté (durée sur CPU et, s'il y a lieu, sur GPU Kaggle).
- Graines fixées (`random`, NumPy, PyTorch) ; device : `cuda` si disponible, sinon `cpu`.

## 5. Stack technique et versions

- **Python 3.13**, installé avec `uv` (même version que Colab et que workbookIA).
- **Paquets partagés avec workbookIA : exactement les mêmes versions** (`requirements.txt`), pour qu'un seul environnement serve aux trois dépôts.
- **Paquets propres à ce workbook** (ruff, mlflow, onnxruntime, optuna, fastapi, jax, tensorflow, openvino, triton, mujoco…) : figés à la génération du module qui les introduit, après vérification de la dernière version stable et de sa compatibilité avec Python 3.13 ; consignés au §20 et dans `requirements.txt` (avec un commentaire indiquant le module).
- **Outils système** : Ubuntu Server 26.04 LTS dans les VM, Docker Engine (dépôt officiel), Proxmox VE (version installée par l'apprenant).
- **PyTorch** est le framework principal. Keras 3, TensorFlow et JAX sont enseignés pour **lire et porter** du code (P13), pas en parallèle de tout le reste.

## 6. Langue, terminologie et notations

- **Markdown** : français, tutoiement, ton clair et encourageant, phrases courtes.
- **Code** : identifiants, docstrings et commentaires en anglais, comme en entreprise.
- **Termes techniques** : on garde l'anglais quand c'est l'usage professionnel (dataset, batch, epoch, loss, learning rate, pipeline, container, deployment, benchmark, profiler, checkpoint…). À la première occurrence dans un module : « terme retenu (*autre langue*) » et une définition en une phrase. Les conventions de workbookIA (BIBLE §5) s'appliquent : en particulier, accuracy, precision et recall restent en anglais.
- **Sigles** : développés à la première occurrence de chaque module (SSH, VM, API, DDP, ONNX…).
- **Notations mathématiques** : celles de workbookIA (BIBLE §6) : scalaires $x$, vecteurs $\mathbf{x}$, matrices $\mathbf{W}$, prédiction $\hat{y}$, loss $L$, learning rate $\eta$.
- Tout nouveau terme va dans `annexes/glossaire.md` (terme, définition courte, anglais ↔ français, module).

## 7. Architecture du dépôt

```
WorkbookProdIA/
├── README.md               présentation, synchronisation avec workbookIA, démarrage
├── CLAUDE.md               consignes des sessions de génération
├── requirements.txt        versions figées (mêmes que workbookIA pour les paquets partagés)
├── pyproject.toml          configuration de pytest et de ruff
├── conftest.py             option --impl (learner, ref, stubs) et affichage ⏳ ❌ ✅ des tests
├── 00_setup/               installation, check_env.py
├── docs/
│   ├── BIBLE.md            ce document
│   ├── PLAN.md             le contrat : modules, exercices prévus, synchronisation, parcours
│   └── METHODE.md          comment étudier, et les demandes à faire à Claude
├── modules/
│   └── PNN_nom_court/      un dossier par module (§8)
├── projets/
│   └── PJN_nom_court/      projets de portfolio (§14)
├── annexes/                glossaire, ressources, métiers, entretiens
├── suivi/                  PROGRESS.md (tenu par Claude), modèles de journal et de tableau de bord
├── tools/                  start_module.py, check_repo.py
└── mon_travail/            ESPACE DE L'APPRENANT : Claude n'y écrit jamais
```

**Règles anti-conflit** (Claude et l'apprenant partagent le dépôt) :
- Claude **n'écrit jamais dans `mon_travail/`** ; il y lit seulement, pour corriger.
- `python tools/start_module.py P07` copie les katas à compléter, la feuille de réponses et le kit du lab dans `mon_travail/`, **sans jamais écraser** un fichier existant.
- Un kata publié ne change plus de signature. Une erreur dans un énoncé ou un stub se corrige en le signalant dans `suivi/PROGRESS.md` (§ Correctifs) et dans le module.

## 8. Format d'un module

```
modules/P07_pytorch_capot/
├── 01_cours.md            la fiche de cours (§9)
├── 02_exercices.md        tous les énoncés, numérotés P07.1, P07.2…
├── 03_lab.md              le ou les labs guidés, pas à pas
├── 04_indices.md          trois indices par exercice
├── 05_solutions.md        corrigés commentés de tous les exercices (et observations attendues des labs)
├── 06_mes_reponses.md     modèle de feuille de réponses (copié dans mon_travail/)
├── flashcards.csv         10 à 20 cartes Anki (§16)
├── katas/                 les stubs à compléter (signature, docstring, raise NotImplementedError)
├── tests/                 les tests pytest des katas
├── lab/depart/            le kit de départ du lab (copié dans mon_travail/), si besoin
├── solutions/katas/       l'implémentation de référence des katas
├── solutions/lab/         la référence du lab, si besoin
└── figures/               schémas et graphiques
```

**Taille d'un module** : 6 à 12 h de travail pour un novice, lecture comprise. Fiche : 5 000 à 9 000 mots (1 h 30 à 2 h 30 de lecture). 20 à 30 exercices en tout.

**Échafaudage dégressif** : de P01 à P06, chaque commande est donnée et expliquée ; de P07 à P13, l'énoncé donne le contrat et la méthode passe dans les indices ; à partir de P15, l'énoncé donne l'objectif et les critères de réussite.

## 9. Écrire pour un novice : les règles d'explication

C'est la règle la plus importante du workbook. Un module est réussi si un novice le suit **seul**, sans chercher ailleurs ce que veut dire un mot.

### 9.1 Le schéma d'une notion

Chaque notion nouvelle suit, dans cet ordre :
1. **Pourquoi** : le problème concret qu'elle résout, en une ou deux phrases (« sans conteneur, le modèle qui marche sur ta machine plante sur le serveur parce que… »).
2. **Intuition** : une image ou une analogie, signalée 💡, avec sa limite (« l'analogie s'arrête là : … »).
3. **Définition précise** : 📖, en une à trois phrases, avec le vocabulaire exact.
4. **Exemple minimal** : un exemple qui tourne (commande, code de 5 à 20 lignes), avec **sa sortie réelle** et l'explication de chaque ligne importante.
5. **Comment vérifier** : comment savoir que ça a marché (une commande, une valeur attendue, un écran).
6. **Pièges** : ⚠️, les erreurs fréquentes avec leur symptôme exact (message d'erreur) et leur remède.
7. **En entreprise** : 🏭, comment c'est fait en vrai, ce qu'un recruteur attend.

### 9.2 Les règles de détail

- **Aucun mot non défini.** Un terme est défini à sa première occurrence dans le module, même s'il l'a été dans un autre module (une phrase suffit, avec le renvoi).
- **Une commande = une explication.** Chaque commande montre ce qu'elle fait, explique chaque option utilisée, montre la sortie attendue, et dit comment revenir en arrière si elle modifie le système. Les commandes dangereuses (suppression, réseau, droits) sont précédées de ⚠️ et d'un conseil de snapshot.
- **Du concret avant l'abstrait** : l'exemple qui tourne vient avant la généralisation.
- **Des schémas** pour tout ce qui a une architecture (VM et conteneurs, client et serveur, flux de données, communication entre processus) : Mermaid dans le Markdown (rendu par GitHub) ou figure dans `figures/`.
- **Des chiffres mesurés**, jamais inventés : toute durée, taille ou accélération citée vient d'une exécution réelle (indiquer la machine), ou d'une source citée.
- **Le vocabulaire exact des messages d'erreur** : on recopie le vrai message, pour que l'apprenant le reconnaisse.
- **Pas de mur de texte** : paragraphes de 3 à 6 lignes, titres fréquents, tableaux pour comparer.

### 9.3 Structure de la fiche (`01_cours.md`)

1. En-tête : titre, durée estimée, métiers concernés, **quand faire ce module** (point de synchronisation), prérequis (chapitres de workbookIA et de workbookMaths, modules précédents), matériel (🖥️ homelab, 🚀 GPU).
2. **Ce que tu sauras faire** : 4 à 8 objectifs, avec des verbes d'action.
3. **L'essentiel en 10 lignes**.
4. Les sections du cours (schéma §9.1), numérotées `§1`, `§2`… (on les cite « P07 §3 », pour ne pas les confondre avec l'exercice P07.3) ; chaque section indique les exercices qui la pratiquent.
5. **Les pièges classiques** (récapitulatif).
6. **Auto-évaluation** : 5 à 8 questions « je sais… / je ne sais pas encore ».
7. **Pour aller plus loin** : 3 à 6 ressources gratuites, vérifiées (§17).

### 9.4 Les encadrés

| Encadré | Usage |
|---|---|
| 💡 **Intuition** | analogie ou image, avec sa limite |
| 📖 **Définition** | la définition exacte |
| ⚠️ **Piège** | erreur fréquente, symptôme, remède |
| 🔗 **Pont** | renvoi précis vers workbookIA ou workbookMaths (chapitre et section) |
| 🧩 **Le minimum à savoir** | version autonome d'une notion pas encore vue dans workbookIA |
| 🏭 **En entreprise** | la pratique professionnelle, les attentes d'un recruteur |
| 🖥️ **Homelab** | spécificités du serveur Proxmox (quelle VM, quelles ressources) |
| 🚀 **GPU** | partie à faire sur Kaggle (gratuit), avec le résultat de référence ; 🚀⁺ : extension facultative sur Colab Pro ou RunPod (§4.2) |
| 🕰️ **Mise à jour** | ce qui a changé récemment dans l'outil ou la pratique, avec la date et la source |

Format : `> 💡 **Titre de l'encadré** — texte.`

## 10. Types d'exercices

| Icône | Type | Où | Vérification |
|---|---|---|---|
| 🧠 | **Compréhension** : QCM, vrai ou faux justifié, question courte | `02_exercices.md` | corrigé dans `05_solutions.md` |
| 🔨 | **Kata** : une fonction ou une classe à coder, d'après un contrat | `katas/` | tests pytest (§11) |
| 🐛 | **Débogage** : du code, une configuration ou un entraînement cassés à réparer | `katas/` ou lab | tests pytest ou critère observable |
| 🧪 | **Lab** : une manipulation guidée sur le homelab ou sur Kaggle | `03_lab.md` | « Résultat attendu » et commande de vérification |
| 🔮 | **Prédiction** : écrire sa prédiction **avant** d'exécuter, puis comparer | dans les labs | corrigé avec la mesure de référence |
| 📏 | **Mesure** : un benchmark, un tableau de résultats et sa conclusion | dans les labs | ordre de grandeur de référence |
| 📄 | **Lecture** : trouver une information dans une documentation officielle ou un papier | `02_exercices.md` | corrigé |
| 💼 | **Entretien** : une question de recruteur, réponse en 60 secondes à voix haute, relances | `02_exercices.md` | réponse modèle |

Répartition indicative par module : 5 à 8 🧠, 6 à 10 🔨 et 🐛, 1 à 3 🧪 (contenant des 🔮 et des 📏), 0 à 2 📄, 3 à 5 💼. Chaque exercice indique : son numéro (`P07.4`), son type, sa difficulté (★ à ★★★), sa durée indicative, la section du cours qu'il pratique (« P07 §3 »).

## 11. Katas et tests

- **Stub** (`katas/<theme>.py`) : signature typée, docstring en anglais qui donne le contrat complet (entrées, sortie, formes des tableaux, cas limites, exemple), puis `raise NotImplementedError`. Une fonction fournie (outil, chargement) est marquée `Provided:` dans sa docstring et recopiée telle quelle dans la référence.
- **Référence** (`solutions/katas/<theme>.py`) : mêmes signatures, code lisible et commenté, de qualité professionnelle.
- **Tests** (`tests/test_<theme>.py`) : chargent le kata par la fixture `kata("<theme>")`, qui choisit la version selon `--impl` :
  - `--impl=learner` (défaut) : `mon_travail/<module>/katas/<theme>.py` ; fichier absent → test sauté (« lance `start_module.py` ») ; `NotImplementedError` → test sauté et affiché **⏳ pas encore fait** ;
  - `--impl=ref` : la référence, qui doit **tout réussir** ;
  - `--impl=stubs` : les stubs, sur lesquels **chaque test doit échouer** (un test qui passe sur un stub ne teste rien).
- **Un oracle** quand il existe : NumPy, SciPy, scikit-learn, PyTorch, ou un résultat calculé à la main dans le test. Sinon, des propriétés (formes, invariants, cas limites).
- **Des messages pour un novice** : la première ligne d'un échec dit ce qui était attendu et ce qui a été obtenu (pour une exception attendue, la fixture `expect_error` plutôt que `pytest.raises`, dont le message `DID NOT RAISE` est en anglais et sans « obtenu ») (« attendu : 0.75, obtenu : 0.6 ; as-tu compté les vrais négatifs ? »). Le test ne révèle jamais la solution.
- Tests qui exigent un outil absent (Docker, GPU, réseau) : marqués (`docker`, `gpu`, `network`) et sautés avec un message si l'outil manque.

## 12. Labs

- **Pas à pas numérotés**, chacun avec : ce qu'on fait et pourquoi, la commande ou le code, le **résultat attendu** (sortie réelle), et comment vérifier.
- En tête de lab : machine utilisée (VM `dev`, VM `services`, Kaggle…), durée en mode rapide, ce qui sera modifié sur le système, conseil de snapshot.
- Chaque 🔮 est posé **avant** l'exécution, avec une réponse attendue fermée (un nombre, un choix) ; chaque 📏 donne un tableau à remplir et l'ordre de grandeur de référence mesuré à la génération (machine indiquée).
- Une section **Nettoyage** en fin de lab (arrêter les services, libérer l'espace), sauf si un module suivant réutilise le résultat (le dire).
- Ce que Claude ne peut pas exécuter pendant la génération (Proxmox, multi-VM, GPU) est marqué **« à valider sur ton homelab »** ou **« à valider sur Kaggle »** dans `suivi/PROGRESS.md`.

## 13. Indices et solutions

- **Numérotation** : tous les exercices d'un module sont numérotés à la suite, quel que soit leur type (`P07.1`, `P07.2`…), et chacun a un titre de niveau 3 de la forme `### P07.4 — Titre` dans `02_exercices.md`, `04_indices.md` et `05_solutions.md` (`tools/check_repo.py` le vérifie).
- **Trois indices** par exercice, sauf les 💼 (`04_indices.md`), du plus vague au plus précis : (1) où chercher (section du cours, documentation) ; (2) la méthode ; (3) le squelette ou les deux ou trois lignes clés, jamais la solution complète, jamais l'issue d'un 🔮.
- **Solutions** (`05_solutions.md`) : la démarche, la réponse, les erreurs fréquentes, et une variante. Pour un 🔮 ou un 📏 : les valeurs mesurées à la génération, la machine, et l'explication.
- Règle d'étude rappelée partout : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**.

## 14. Projets de portfolio et fil rouge

- **Fil rouge : TriVision.** Une PME trie des objets sur un tapis roulant. Il lui faut un modèle de vision qui reconnaît les objets, tourne sur un PC industriel **sans GPU** sous un budget de latence, et reste fiable dans le temps. Le dataset (images réelles, licence compatible, entraînable sur CPU en mode rapide) est choisi et vérifié à la génération de P08 (§20). Le fil rouge traverse PJ2 (entraîner), PJ3 (mettre en production), PJ4 (étude de R&D) et, en option, PJ5 (un bras simulé qui trie).
- **Projets** (`projets/PJN_…/`) : `README.md` (cahier des charges : contexte, livrables, contraintes, jalons), `GRILLE.md` (critères observables, sur 20), `04_indices.md`, `depart/` (kit de départ). PJ1 et PJ2 ont une **solution de référence** (`solution/`) ; PJ3, PJ4 et PJ5 n'en ont pas (le projet est le tien) : seulement des exemples partiels, et une correction par Claude sur demande.
- **Chaque projet est une pièce de portfolio** : dépôt propre, README soigné (problème, résultats chiffrés, limites, comment reproduire), démo (capture ou vidéo), et une conclusion honnête.

## 15. Questions d'entretien

- 3 à 5 💼 par module : la question, une réponse modèle « en 60 secondes », deux ou trois relances probables du recruteur, et les erreurs qui coûtent cher.
- Le module P24 rassemble la banque de questions, des sessions de *ML coding* chronométrées et des études de cas de *ML system design*.

## 16. Flashcards

- 10 à 20 cartes par module, `flashcards.csv` au format de workbookIA : `front;back;tags`, HTML autorisé, tags `wpia::p07::<sujet>`.
- Une carte = une idée ; la réponse tient en une ou deux phrases ; pas de carte « liste de dix éléments ».

## 17. Sources, droits et sécurité

- Pas de livre de référence unique : chaque module renvoie à des **ressources gratuites et officielles** (documentation, cours libres, papiers sur arXiv), vérifiées à la génération (lien qui répond, contenu qui correspond). Liste générale : `annexes/ressources.md`.
- **Aucun passage recopié** d'une source : les fiches sont originales ; les citations sont courtes et attribuées.
- **Datasets** : licence vérifiée et indiquée (fiche dans le module ou le projet) ; données lourdes jamais versionnées (`.gitignore`) ; téléchargement reproductible avec empreinte (hash).
- **Modèles pré-entraînés** : téléchargés à une révision figée, licence indiquée, jamais versionnés.
- **Sécurité** : aucun secret dans le dépôt ; pas de `pickle` d'origine inconnue (expliqué en P06) ; les labs réseau rappellent les règles du §4.1. Le dépôt étant public, **pas de runner GitHub Actions auto-hébergé relié à ce dépôt** (un fork pourrait exécuter du code sur le homelab) : le lab de P02 utilise un dépôt privé.

## 18. Définition du « terminé » pour un module

- [ ] Tous les fichiers du §8 existent ; la fiche suit le §9 (schéma des notions, encadrés, structure).
- [ ] Les exercices correspondent à `docs/PLAN.md` (tout écart est noté dans `suivi/PROGRESS.md` § Écarts) ; chaque exercice a ses trois indices et son corrigé.
- [ ] `python -m pytest modules/<module> --impl=ref -q` : tout passe ; `python tools/check_repo.py` : aucun problème (chaque test échoue sur les stubs, structure complète).
- [ ] Les labs ont été exécutés dans l'environnement de génération quand c'est possible ; les chiffres cités viennent de ces exécutions ; le reste est listé « à valider » dans `suivi/PROGRESS.md`.
- [ ] Vérification indépendante : un sous-agent joue l'apprenant novice (lit la fiche, résout les katas sans la référence, signale chaque mot non défini et chaque étape floue) ; ses remarques sont traitées.
- [ ] Glossaire, ressources, `suivi/PROGRESS.md` et le tableau du README mis à jour ; commit `P07: …` ; push.

## 19. Méthode de génération

- **Un module par session** (deux pour les plus gros), dans l'ordre du plan, avec un ou deux modules d'avance sur l'apprenant. Les retours de l'apprenant sur le module N calibrent les suivants.
- Chaque session lit cette bible, `docs/PLAN.md` (section du module), `suivi/PROGRESS.md`, et les modules précédents dont elle réutilise le code.
- Les versions des nouveaux paquets et les faits datés (versions d'outils, état de l'art) sont vérifiés par recherche web à la génération.
- Les demandes types à faire à Claude (générer, corriger, tuteur, retour d'étude) sont dans `docs/METHODE.md`.

## 20. Décisions et dérogations

| # | Date | Décision |
|---|---|---|
| D1 | 2026-11-27 | La robotique devient une **option compacte** (P21 à P23, PJ5), centrée sur la part IA du métier (géométrie 3D, perception, apprentissage robotique en simulation). Raison : la filière complète (estimation d'état, SLAM, commande, ROS 2, C++ embarqué) demandait environ 110 h de notions sans lien avec les deux autres workbooks, et le métier exige aussi mécanique et électronique, hors périmètre. ROS 2 est présenté, pas pratiqué. |
| D2 | 2026-11-27 | Filière principale : **ML Engineer** ; filière secondaire : **AI Research Engineer**. |
| D3 | 2026-11-27 | Le serveur Proxmox (sans GPU) est le **homelab** du workbook ; le GPU passe par une plateforme en ligne (🚀, précisé par D7). |
| D4 | 2026-11-27 | Outillage **léger** par rapport à workbookIA : pas de vérification par empreintes ni de librairie construite au fil des chapitres ; des katas indépendants testés par pytest (`--impl`), des labs avec résultats attendus, des flashcards au format de workbookIA. |
| D5 | 2026-11-27 | Modules numérotés `P00` à `P24` et projets `PJ1` à `PJ5`, pour ne pas confondre avec les chapitres de workbookIA (`ch. 7`, `B7`) et de workbookMaths (`M07`). |
| D6 | 2026-11-27 | Python 3.13 et versions de workbookIA pour les paquets partagés (environnement commun aux trois dépôts). |
| D7 | 2026-11-27 | **GPU : Kaggle par défaut** (deux T4, gratuit) ; toute partie 🚀 obligatoire tourne sur Kaggle ; ce qui exige une architecture plus récente (bf16 natif, FlashAttention 2, fp8) est une extension facultative 🚀⁺ sur Colab Pro (L4) ou RunPod. Raison : quelques dizaines d'heures de GPU sur tout le workbook, gratuites ou à quelques euros, contre 550 à 600 € pour une carte (prix de fin 2026). Achat d'une carte possible plus tard (passthrough Proxmox) : D7 sera alors revue. |
| D8 | 2026-11-27 | `threadpoolctl==3.8.0` figé (lab de P01), déjà installé comme dépendance de scikit-learn 1.6.1. |
| D9 | 2026-11-27 | `pyyaml==6.0.4` figé (tests du kata P02.12, qui lisent un workflow YAML), déjà installé comme dépendance de jupyterlab. Les outils du projet du lab P02 (ruff, mypy, pre-commit, pytest-cov) n'entrent **pas** dans `requirements.txt` : l'apprenant les installe dans son propre projet avec `uv add --dev`, qui les verrouille dans son `uv.lock` (versions de référence le 27 novembre 2026 : uv 0.13.7, ruff 0.17.6, mypy 2.4.1, pre-commit 4.7.0, pytest-cov 7.1.0) ; seul pytest est imposé (`pytest==8.4.2`, la version de workbookIA). |
| D10 | 2026-11-27 | Actions GitHub des workflows du workbook : étiquette mobile officielle quand l'éditeur la maintient (`actions/checkout@v7`), sinon version complète (`astral-sh/setup-uv@v10.4.0` : setup-uv ne publie plus d'étiquette mobile depuis sa version 8). La fiche de P02 (§9) explique l'épinglage. |
| D11 | 2026-11-28 | Outils et images de P03, versions vérifiées le 27 novembre 2026 : Docker Engine depuis le dépôt officiel (29.10.1 publiée ; sorties de génération en 29.9.3, Compose 5.7.1), `python:3.13-slim` (Debian 13), `ghcr.io/astral-sh/uv:0.13.10` copié dans les images, `postgres:18` (18.7 ; la 19.0 vient de sortir), `registry:3` (Distribution 3.1.2), Trivy 0.76.2 lancé depuis `ghcr.io/aquasecurity/trivy:0.76.2` (évite les limites de Docker Hub), `psycopg[binary]` 3.3.9 dans le kit `wordstore` (verrouillé par son propre `uv.lock`, pas dans `requirements.txt`). Le registre privé de la VM `services` n'écoute que sur sa boucle locale et se joint par un tunnel SSH : ni certificat, ni `insecure-registries`. Les tests Docker des katas (marqueurs `docker`, `network`) tournent aussi dans la CI du dépôt. |
| D12 | 2026-11-28 | Module P04 : le stockage objet S3 du homelab est **Garage** (`dxflrs/garage:v2.6.0`, AGPL-3.0, un seul nœud, Docker Compose sur la VM `services`, API sur sa boucle locale, tunnel SSH depuis `dev`), et non MinIO comme prévu au plan : l'édition communautaire de MinIO n'a plus d'images ni de binaires depuis octobre 2025, est en maintenance depuis le 3 décembre 2025 et son dépôt est archivé (février puis 25 avril 2026). Les adresses d'écoute de Garage sont en IPv4 (`0.0.0.0`), l'IPv6 de sa documentation (`[::]`) échouant là où IPv6 est désactivé. Paquets ajoutés à `requirements.txt` (versions vérifiées le 28 novembre 2026) : `pyarrow==26.0.1`, `duckdb==2.0.1` (DuckDB 2.0 LTS), `polars==2.2.0` (Polars 2 : moteur en flux par défaut), `pandera==0.36.0` (import `pandera.pandas`), `psycopg[binary]==3.3.9`. pandas reste en 2.2.3 (version de workbookIA, D6), malgré pandas 3.0 (21 janvier 2026), présenté dans un encadré 🕰️. DVC 3.67.1 (avec `dvc-s3`) est un outil en ligne de commande, installé à part par `uv tool install "dvc[s3]==3.67.1"`, hors de `requirements.txt`. Le `.gitignore` exclut désormais les fichiers de mot de passe des labs (`db_password.txt`, `*password*.txt`), puisque l'apprenant commite `mon_travail/`. |
| D13 | 2026-11-28 | Module P05, versions vérifiées le 28 novembre 2026 : `mlflow==3.18.0`, `optuna==5.1.0` (Optuna 5 : TPE multivarié par défaut, arguments optionnels nommés), `hydra-core==1.3.8` (OmegaConf 2.3.1 en dépendance). MLflow entraîne FastAPI, uvicorn, pydantic, requests et tqdm : ils sont figés dans `requirements.txt` aux versions de workbookIA (`fastapi==0.141.1`, `uvicorn==0.53.0`, `pydantic==2.13.5`, `requests==2.32.4`, `tqdm==4.67.3`), conformément à D6. Le serveur MLflow de la VM `services` est construit par un `Dockerfile` du kit (`python:3.13-slim`, MLflow 3.18.0, `psycopg[binary]==3.3.9`, `boto3==1.44.13` ; image de 1,16 Go) plutôt que tiré de `ghcr.io/mlflow/mlflow` (ni pilote PostgreSQL ni client S3 ; variante `-full` de 2 Go) ; métadonnées dans PostgreSQL 18, artefacts dans un bucket Garage dédié avec une clé à moindre privilège, réseau Docker externe `services` partagé avec Garage (fichier `compose.override.yaml` dans le dossier de Garage), port 5001 sur la boucle locale (le 5000 est celui du registre de P03), tunnel SSH `services-mlflow`. Les modèles scikit-learn sont enregistrés au format skops (par défaut dans MLflow 3.18), avec `skops_trusted_types=["sklearn.tree._tree.Tree"]` pour les forêts. Jeu de données du module : les chiffres manuscrits de scikit-learn (`load_digits`, copie du jeu de test UCI « Optical Recognition of Handwritten Digits », Alpaydin et Kaynak 1998, CC BY 4.0), en attendant les images de TriVision (P08). `.gitignore` : `mlflow.db`. |
| D14 | 2026-11-28 | Module P06, versions vérifiées le 28 novembre 2026. Dans `requirements.txt` : `httpx2==2.16.2` (successeur de `httpx`, maintenu par l'équipe de pydantic : `TestClient` de Starlette 1.10 le préfère et avertit `StarletteDeprecationWarning` avec l'ancien `httpx`), `skops==0.16.0` et `joblib==1.6.0` (déjà présents comme dépendances de MLflow et de scikit-learn). FastAPI, uvicorn et pydantic restent aux versions de workbookIA (0.141.1, 0.53.0, 2.13.5 ; D6), malgré FastAPI 0.165.0 et uvicorn 0.55.0 publiés. locust 2.47.0 (test de charge) est installé à part, comme DVC (D12), par `uv tool install --python 3.13 locust==2.47.0` : il exige `requests>=2.33.1`, incompatible avec `requests==2.32.4` de workbookIA. L'image Docker de l'API est un environnement séparé, figé en entier (`requirements-api.in` pour les dépendances directes, `requirements-api.txt` produit par `uv pip compile`, transitives comprises, alignées sur l'environnement de génération ; uv emprunté par `RUN --mount=from=ghcr.io/astral-sh/uv:0.13.10…`, absent de l'image finale de 511 Mo) : mêmes versions que le workbook sauf **uvicorn 0.55.0**, parce qu'uvicorn 0.53.0 et 0.54.0, en mode multi-workers, créent leur socket d'écoute sans préciser le protocole TCP, si bien qu'asyncio n'active pas `TCP_NODELAY` sur les connexions : +40 ms par requête sur une connexion gardée ouverte (mesuré : p50 56,1 ms contre 11,7 ms ; corrigé en 0.55.0, p50 11,8 ms) ; sur la VM `dev`, on garde donc un seul worker. Le modèle servi est **embarqué dans l'image** (une étiquette `digits-vN` par version, exportée du registre MLflow par numéro de version) plutôt que chargé depuis le registre au démarrage : image reproductible, aucune dépendance au réseau au démarrage, retour arrière par l'étiquette ; l'autre stratégie est présentée dans la fiche. L'image passe par le registre privé de P03 (tunnel `services-registry`) et tourne sur la VM `services` (port 8000 sur la boucle locale, tunnel `services-api` vers le port 8001 de `dev`). `.gitignore` : `*.skops`, `mon_travail/*/lab/model/`, `mon_travail/*/lab/samples.json`, `mon_travail/*/lab/results_*.csv`. |
| D15 | 2026-11-28 | Projet PJ1, choix vérifiés le 28 novembre 2026. **Données** : *AI4I 2020 Predictive Maintenance Dataset* (UCI, id 601, S. Matzka 2020, licence CC BY 4.0, DOI 10.24432/C5HS5C), synthétique mais réaliste, 10 000 lectures, 3,4 % de pannes ; téléchargé depuis l'archive UCI et vérifié par l'empreinte SHA-256 du CSV qu'elle contient (`dc6630cd…8a8e` ; l'archive elle-même n'est pas empreintée, son zip pouvant être reconstruit) ; jamais versionné. Le fichier commence par un BOM (lu avec `utf-8-sig`) ; les cinq modes de panne sont exclus des entrées (fuite). **Problème** : classification avec un coût métier (10 par panne manquée, 1 par inspection inutile), seuil choisi par `TunedThresholdClassifierCV` en validation croisée sur l'entraînement, rangé dans les métadonnées du modèle MLflow ; le pipeline réglé (`estimator_`), et non le `TunedThresholdClassifierCV`, est sauvegardé (skops : trois types de confiance au lieu de neuf). L'API renvoie un `failure_score` et non une « probabilité » : les scores ne sont pas calibrés (seuil optimal 0,04 contre 1/11 pour des probabilités calibrées). **Projet** : un dépôt à part pour l'apprenant (`trivision-maintenance`), paquet `maintenance` en layout `src/`, backend `uv_build`, `uv.lock` propre ; dépendances par défaut = celles de l'API (versions du workbook, sauf uvicorn 0.55.0 comme l'image de P06, D14), groupes `train` (MLflow 3.18.0, pandera 0.36.0) et `dev` (pytest 8.4.2, httpx2 2.16.2, ruff 0.17.6, dernière version, avec les règles de P02 : `E, F, W, I, B, UP`), tous deux par défaut ; l'image (multi-étapes) s'installe avec `--no-default-groups` et retire `pip`, dont les copies d'urllib3 et de msgpack étaient les seules failles HIGH de Trivy hors Debian. Une étiquette d'image par version du modèle (`v2`), port 8010 sur la boucle locale de `services`, tunnel `services-maint`. Promotion `candidate` → `champion` par un script à trois règles (code commité, recall ≥ 0,8 sur le test comme contrôle d'acceptation, coût **en validation croisée** inférieur à celui du champion sur les mêmes données) : les modèles ne sont jamais départagés sur le test (P05 §6), qui n'évalue chacun qu'une fois. Les tableaux de la model card sortent d'un script (`maintenance.report`). Durée du projet : 16 h au lieu des 12 h du plan (estimation de la relecture novice, §18). Le README et la model card **de la solution** sont en anglais (pièces de portfolio, comme le code) ; le cahier des charges, la grille et les indices sont en français ; l'apprenant choisit la langue de son README. **Outillage** : `check_repo.py` vérifie aussi les projets (fichiers, total de la grille = 20, jalons du cahier des charges = titres des indices) ; un job `pj1-solution` de la CI du workbook rejoue la CI de la solution (uv, ruff, pytest, entraînement sans MLflow, image, test de fumée). |
| D16 | 2026-11-28 | Module P07 : **PyTorch 2.11.0**, la version de workbookIA (D6), malgré PyTorch 2.12 (13 mai 2026) et 2.14 (2 septembre 2026) publiées ; `torch==2.11.0` entre dans `requirements.txt`, mais la version **CPU** (`2.11.0+cpu`, sans les bibliothèques CUDA de plusieurs gigaoctets) s'installe **avant**, depuis `https://download.pytorch.org/whl/cpu` (setup, lab P07 étape A, CI du dépôt) ; `check_env.py` accepte l'étiquette locale `+cpu`. torchvision n'est pas encore ajouté (il arrivera avec le premier module qui en a besoin, à la version de workbookIA, 0.26.0). Les mesures du lab (types numériques) viennent d'un Xeon de génération Sapphire Rapids qui calcule bfloat16 et float16 nativement (`avx512_bf16`, `amx_bf16`, `avx512_fp16`), contrairement au Xeon E-2378G du homelab ; le lab donne donc aussi les mesures de la même machine privée de ces instructions (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI`, `MKL_ENABLE_INSTRUCTIONS=AVX512`), la meilleure prévision du homelab, à valider. À partir de P07, l'énoncé d'un kata donne le contrat et la méthode passe dans les indices (BIBLE §8). |
| D17 | 2026-12-01 | Module P08. **torchvision 0.26.0** (la version de workbookIA, D6), version CPU (`0.26.0+cpu`, 2 Mo) installée avec PyTorch **avant** `requirements.txt` (setup, lab P08 étape A, CI) ; `check_env.py` accepte `+cpu`. **Le dataset de TriVision est TrashNet** (G. Thung et M. Yang, projet du cours CS 229 de Stanford, 2016 ; licence MIT, Copyright (c) 2017 Gary Thung) : la version redimensionnée `dataset-resized.zip` (2 527 photos JPEG 512 × 384, un objet sur fond blanc, 6 classes de matériaux : cardboard, glass, metal, paper, plastic, trash) de la page Hugging Face de l'auteur (`garythung/trashnet`), à la **révision figée** `94cd17ebfd6702bf62281d3c89f22ff649815b46` (2 juin 2023), vérifiée par son SHA-256 (`c060e8ab…38b8c`, 42 834 870 octets), jamais versionnée. Choisi contre RealWaste (UCI, CC BY 4.0, 4 752 photos de décharge, 9 classes, 657 Mo) pour sa taille (entraînable sur le CPU du homelab), ses classes de matériaux (celles du journal de P04), son fond uniforme (proche d'un tapis) et sa licence simple ; RealWaste reste une piste pour mesurer un changement de distribution. La vérification du module trouve **3 photos présentes deux fois sous deux étiquettes** (glass115 = metal91, glass176 = plastic152, glass389 = plastic332), non signalées par les auteurs : les 6 fichiers sont exclus (2 521 images). **Découpage figé**, versionné dans le kit du lab (`trivision_split.csv`) : stratifié 70/15/15 par classe, graine 2026, 1 765 / 378 / 378 images ; un **cache** 64 × 48 en `uint8` (`cache_64x48.pt`, 23 Mo) sert aux entraînements rapides sur CPU ; tout vit dans `/data/trivision/` (archive, `images/`, cache). Fashion-MNIST est téléchargé par torchvision (empreintes MD5 vérifiées par torchvision) dans `/data/fashion-mnist`. Les runs du module vont dans l'expérience MLflow `P08-fashion-mnist` du serveur de P05 ; `train.py` n'évalue le test que sur demande (`--test`), pour le seul run final. |
| D18 | 2026-12-01 | Module P09. **Aucun nouveau paquet** (matplotlib, Pillow et NumPy sont déjà là). **Sur Kaggle**, on garde le PyTorch préinstallé (version non figée, affichée et notée par l'apprenant ; le kit tolère les versions sans `is_bf16_supported(including_emulation=…)`) ; le kit du lab GPU (`gpu_bench.py`, `data.py`) vient du dépôt **public** cloné dans la session, pas de `mon_travail/` : `gpu_bench.py` embarque donc son propre chronomètre (celui du kata P09.7) ; les images de TrashNet y sont téléchargées à la même révision et vérifiées par la même empreinte que dans P08 (D17), puis mises en cache en 256 × 192 et copiées une fois sur le GPU (pas de `DataLoader`). **Sur la VM `dev`**, `g++` est installé pour `torch.compile` (seule modification du système). Les vitesses de bfloat16 et de float16 sur le Xeon E-2378G sont **simulées** à la génération (instructions interdites à oneDNN et à MKL, comme en P07 ; la simulation ne copie que le jeu d'instructions) et à valider sur le homelab ; celles de la T4 et de la L4 ne sont pas mesurées par le workbook : le lab donne des ordres de grandeur tirés des fiches techniques de NVIDIA et de ses mesures publiées, et la validation est listée dans `suivi/PROGRESS.md`. Faits vérifiés le 1er décembre 2026 : T4 8,1 TFLOPS en float32, 65 en float16 mixte, 320 Go/s ; L4 30,3 en float32, 121 en bfloat16 (242 « avec parcimonie »), 300 Go/s ; sessions GPU de Kaggle annoncées à 4 cœurs et 29 Go de mémoire ; Perfetto lit les traces dans le navigateur, sans les envoyer. |
| D19 | 2026-12-01 | Module P10. **Aucun nouveau paquet** : `torch.distributed` (gloo, NCCL), `torchrun` et FSDP2 (`torch.distributed.fsdp.fully_shard`) sont dans PyTorch 2.11. **Les VM `worker-1` et `worker-2`** (§4.1) : numéros 103 et 104, clones complets du modèle 9000, 4 vCPU, 8 Go, 20 Gio de disque, adresses d'exemple `192.168.1.52` et `.53`, cloud-init avec deux clés (l'ordinateur et `dev`), durcies comme `services` (P01 H2 à H4) plus une règle `ufw allow from <l'autre worker>` (gloo ouvre des connexions sur des ports choisis par le système, au-delà du port du rendez-vous) ; environnement minimal hors du dépôt (`~/venv` : uv, Python 3.13, `torch==2.11.0`, `torchvision==0.26.0`, `numpy==2.1.3`, depuis l'index CPU de PyTorch, résolution vérifiée), kit, katas de l'apprenant et cache 128 × 96 copiés par `scp` depuis `dev` dans `~/p10` ; `GLOO_SOCKET_IFNAME` toujours exporté (le nom d'hôte peut désigner `127.0.1.1`). Elles restent pour P12 (k3s), arrêtées entre-temps. À la génération, les deux nœuds sont **simulés** par deux `torchrun` sur la même machine (`--master-addr 127.0.0.1`) ; le vrai réseau entre VM est « à valider sur ton homelab ». **Sur Kaggle**, le dépôt public est cloné et l'organisation `p10/lab` + `p10/katas` reconstruite dans `/kaggle/working` ; les katas P10.9 et P10.10 de l'apprenant (que `train_ddp.py` importe) y sont écrits par `%%writefile`, ceux du dépôt public étant des squelettes ; PyTorch de Kaggle non figé (comme D18) ; NCCL non mesuré (à valider), `NCCL_P2P_DISABLE=1` en secours seulement. **Tests multi-processus** des katas : processus `spawn`, groupes gloo initialisés par fichier (pas de réseau), délai de 20 s, dossier du kata importable pendant son chargement (un kata peut en importer un autre), `NotImplementedError` remontée au parent pour que les squelettes échouent proprement. Durée annoncée 12 h 15 (relecture novice), au lieu des 8 h du plan. `train_ddp.py` règle lui-même les threads (cœurs / processus de la machine) et recale le learning rate par la racine carrée par défaut (AdamW). Faits vérifiés le 1er décembre 2026 : Accelerate 1.16.0 et Lightning 2.6.6, dernières versions sur PyPI (citées, non installées) ; T4 en PCIe 3.0 x16 (32 Go/s annoncés, sans NVLink) ; délai d'un rendez-vous incomplet **mesuré** à 900 s (`DistStoreError`), délai par défaut d'un groupe gloo 30 min (`default_pg_timeout`), NCCL 10 min (documentation). |
| D20 | 2026-12-03 | Projet PJ2. **Le dépôt de l'apprenant** s'appelle `trivision-train` (paquet `trivision`, layout `src/`, backend `uv_build`, `uv.lock` propre), sur le modèle de PJ1 (D15) : kit (`depart/`) avec le code « tuyauterie » fourni (configuration YAML et *overrides* `section.clé=valeur` typés et vérifiés, données, `distributed.py`, `train.py` qui orchestre chargeurs, DDP, reprise et dossier du run, `profile.py`, `evaluate.py`, `compare.py`, `look.py`) et treize fonctions à écrire (augmentation, planning, checkpoint, boucle, tracking, modèle pré-entraîné, gel, groupes de paramètres, rapport ; `wilson_interval` au jalon J3, parce que `compare` en a besoin), 54 cas de test de contrat ; solution de référence avec 61 tests. Les commandes acceptent options et *overrides* dans n'importe quel ordre (`parse_intermixed_args`) ; le test à deux processus a une échéance (180 s, puis échec clair) et la CI un `timeout-minutes`, après un blocage observé une fois sur douze lancements sous pytest, jamais reproduit seul. **Dépendances** : `torch==2.11.0` et `torchvision==0.26.0` en version CPU depuis l'index de PyTorch (`[tool.uv.sources]`, index `explicit`), `numpy==2.1.3`, `pillow==11.3.0`, `pyyaml==6.0.4`, `matplotlib==3.10.0` ; groupe `train` : `mlflow==3.18.0` ; groupe `dev` : `pytest==8.4.2`, `ruff==0.17.6`, `scikit-learn==1.6.1` (oracle des tests du rapport) ; verrou limité à Linux x86-64 (`environments`) ; `requires-python >= 3.12` et ruff en `py312`, parce que Kaggle exécute Python 3.12 (depuis décembre 2025) : sur Kaggle, rien n'est installé, `PYTHONPATH=src` suffit. **Poids pré-entraînés** : ResNet-18 de torchvision (`IMAGENET1K_V1`, `resnet18-f37072fd.pth`, 46,8 Mo), épinglés par leur SHA-256 complet (`f37072fd…07ec`), téléchargés dans `~/.cache/trivision`, jamais versionnés ; licence : code BSD-3, mais la documentation de torchvision prévient que les poids peuvent hériter des conditions d'ImageNet (recherche non commerciale) : dit dans le cahier des charges et à reporter dans le README. Le transfer learning (B1 de workbookIA, pas encore vu) est donné en 🧩. **Reproductibilité** : tout le hasard de l'entraînement dérive de `(seed, epoch, rang)` (`DistributedSampler.set_epoch`, générateur d'augmentation recréé à chaque epoch) : une reprise à une frontière d'epoch est exacte sans sauvegarder d'états aléatoires (vérifié : 122 tenseurs identiques après arrêt et reprise, 2 vCPU). **Suivi différé** : chaque run écrit son dossier `runs/<nom>/` (configuration résolue, `run.json`, `history.csv`, `last.pt`, `best.pt`, `summary.json`), puis `trivision.tracking` l'envoie dans MLflow (expérience `pj2-trivision`), depuis `dev` ; un run de Kaggle (qui ne peut pas joindre le homelab) est rapatrié puis envoyé de la même façon. Les poids sont des artefacts (`best.pt`, un dictionnaire de tenseurs et de valeurs simples, `state_dict`, epoch et configuration, lu avec `weights_only=True`), pas un modèle MLflow `pytorch` (pickle) ni une entrée du registre : PJ3 exportera le modèle (ONNX) et l'enregistrera. **DDP et gel** : DDP est construit backbone dégelée, `find_unused_parameters` pendant le gel (vérifié : une couche gelée avant DDP puis dégelée diverge entre rangs sans erreur). **Protocole** : `evaluate --split test` refuse une seconde évaluation sans `--force`. **Durée : 18 h** au lieu des 15 h du plan : la relecture par un apprenant novice simulé (BIBLE §18) a estimé 19 à 22 h ; les jalons J1 à J4 et J6 gagnent chacun 30 min (écart noté dans `suivi/PROGRESS.md`). Job `pj2-solution` dans la CI du workbook (la CI de la solution : tests, puis données réelles, cache 64 × 48, deux epochs, évaluation). |
| D21 | 2026-12-04 | Module P11. **Paquets** (versions vérifiées le 4 décembre 2026, non partagés avec workbookIA, résolus avec tout `requirements.txt` : protobuf 7.36.2 convient à MLflow 3.18) : `onnx==1.23.2` (6 octobre 2026), `onnxscript==0.7.2` (9 septembre 2026, exigé par `torch.onnx.export(dynamo=True)`), `onnxruntime==1.32.0` (13 novembre 2026), `openvino==2026.5.0` (30 novembre 2026). **TensorRT** n'entre pas dans `requirements.txt` : il s'installe dans la session Kaggle (`tensorrt-cu12==11.5.0.63` ou `tensorrt-cu13==11.5.0.63`, 17 novembre 2026, selon la version de CUDA de `nvidia-smi` ; la matrice de compatibilité de TensorRT 11.5 inclut la T4, SM 7.5) ; TensorRT 11 n'a plus que des réseaux fortement typés (`BuilderFlag.FP16` et `INT8`, `IInt8Calibrator` retirés) : le float16 vient d'un fichier ONNX converti (`onnxruntime.transformers.float16`), l'int8 d'un fichier QDQ **symétrique** ; le script `trt_bench.py` demande `STRONGLY_TYPED` quand le drapeau existe (TensorRT 10) et embarque sa propre copie du banc (comme D18). **Quantification** : avec les outils d'ONNX Runtime, sur le fichier exporté, parce que `torch.ao.quantization` est déprécié au profit de torchao (non installé) ; seuls les opérateurs de base `torch.quantize_per_tensor`, `quantize_per_channel` et `fake_quantize_per_tensor_affine` servent d'oracles aux tests. **Export** : exportateur `dynamo=True` (défaut depuis PyTorch 2.9), `dynamic_shapes` en tuple, `external_data=False` (un seul fichier sous 2 Go) ; le modèle servi (`Deployable`) contient la conversion et la normalisation et reçoit des images `uint8` (N, 3, 96, 128) ; pour TensorRT, une variante à entrée float32. **Modèle du lab** : le `best.pt` de PJ2 de l'apprenant, ou le run `r18p-128-nofreeze` de la solution de PJ2, reproduit à l'identique à la génération (0,892). **Banc** (`bench_cpu.py`) : un processus par variante (mémoire de pointe par `ru_maxrss`), lancés avant que le parent n'importe quoi que ce soit (un enfant créé par *fork* hérite du pic de mémoire du parent : 330 Mo affichés partout à la première version) ; référence de l'accord fixée (`--reference`, PyTorch float32 par défaut, mesurée en premier) ; OpenVINO en `INFERENCE_PRECISION_HINT=f32` (sinon bfloat16 par défaut sur un processeur qui l'a). **Machine de génération** : Xeon de génération Sapphire Rapids avec AMX et bfloat16, absents du Xeon E-2378G ; les lignes OpenVINO sont aussi données en simulation du homelab (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI`, honoré par oneDNN dans OpenVINO) ; ONNX Runtime n'a pas d'équivalent (ses lignes int8 restent celles d'un processeur avec AMX, à valider). Mesure retenue contre la recommandation par défaut de la documentation d'ONNX Runtime (S8S8) : sur cette machine, S8S8 n'est pas plus rapide que float32, U8S8 l'est 2,1 fois ; la fiche dit « mesurer sur la cible ». Faits vérifiés : Rocket Lake (E-2378G) a AVX-512 et VNNI ; parcimonie 2:4 depuis Ampere ; TensorRT exige des points zéro nuls. `.gitignore` : `*.onnx.data` et les dossiers `models/`, `models_*/`, `results/`, `results_*/`, `students/`, `kaggle_upload/` des labs. **Durée** : 12 h 50 au lieu des 10 h du plan (relecture novice : environ 13 h ; le lab ajoute l'élagage et la distillation). |
| D22 | 2026-12-05 | Module P12. **Paquet** : `prometheus-client==0.26.0` (24 juillet 2026, sans dépendance) dans `requirements.txt`. **Images** (versions vérifiées le 4 décembre 2026) : Triton `nvcr.io/nvidia/tritonserver:26.11-py3` (Triton 2.75.0 ; 9,8 Go compressés en 46 couches, somme lue dans son manifeste ; NVIDIA ne publie pas d'image CPU seule), Prometheus `quay.io/prometheus/prometheus:v3.13.5` (ligne LTS 3.13, maintenue jusqu'en juillet 2027, plutôt que la 3.16.0, plus récente mais maintenue quelques semaines), Alertmanager `quay.io/prometheus/alertmanager:v0.35.1` (quay.io, où le projet publie aussi ses images : Docker Hub a répondu `429 Too Many Requests` à la génération), Grafana `grafana/grafana:13.2.7`, `python:3.13-slim` pour le récepteur d'alertes ; k3s `v1.37.3+k3s1` (canal stable), `kubectl` v1.37.3 vérifié par son empreinte. **Architecture du lab** : Triton sur `dev` (ports 8100 et 8102 de la boucle locale, 8000 et 8001 pouvant servir aux tunnels de P06) ; l'API, Prometheus, Alertmanager, Grafana et `alert-log` en Compose sur `services` (8020, 9090, 9093, 3000, boucle locale, tunnels SSH) ; k3s avec le serveur sur `worker-1` et un agent sur `worker-2`, Traefik désactivé, pare-feu selon la documentation de k3s (6443 depuis `dev`, réseaux 10.42.0.0/16 et 10.43.0.0/16, NodePort 30080 depuis `dev`). Les images vont sur les nœuds par `docker save | ssh <nœud> sudo k3s ctr images import -` et non par un registre ouvert sur le réseau local : le registre de P03 reste sur sa boucle locale (un port publié par Docker contourne `ufw`). **API du lab** : FastAPI et ONNX Runtime, les deux fichiers de P11 (v1 float32, v2 int8 U8S8), les katas de l'apprenant dans l'image (métriques P12.8, regroupement P12.9, PSI P12.7), configuration par variables d'environnement, injection de pannes (`TRIVISION_FAULT_RATE`), dérive de la luminosité et du contraste contre les 1 765 images d'entraînement (les 200 dernières images, recalculé toutes les 50) ; uvicorn 0.55.0 dans l'image (D14). Le trafic des clients est fait des images de **validation** (le test reste intact, PJ2). Les tests du kata P12.12 lancent `promtool` dans l'image de Prometheus (marqueurs `docker` et `network`). **Génération** : Triton n'a pas pu tourner dans son image (pas 20 Go libres) : son programme, ses bibliothèques et le backend ONNX Runtime, avec `libcudart`, `libcupti`, `libdcgm` et `libb64`, ont été extraits des couches de l'image officielle et lancés sur Ubuntu 24.04 (la base de l'image) ; la création d'un cluster local (k3d) a été refusée dans l'environnement de génération : les étapes F à I (k3s) n'ont pas de résultat de référence mesuré (écart à la BIBLE §12, noté dans `suivi/PROGRESS.md`). **Durée** : 16 h 05 au lieu des 10 h du plan (six domaines nouveaux ; la relecture novice l'estimait à 15 h – 16 h 30), écart noté dans `suivi/PROGRESS.md`. **Après la relecture novice** : `alert_log.py` affiche aussi les étiquettes autres que `alertname` et `severity` (la règle de dérive crée une alerte par variable : `feature=brightness`, `feature=contrast`) ; le 🔮 de dérive du lab assombrit à 0,75, pour que le tableau de la fiche (0,85, 0,7, 0,6) ne donne pas la réponse ; les commandes `ssh <nœud> sudo …` supposent `sudo` sans mot de passe sur les workers (réglage de cloud-init), avec un contournement pour qui a fait l'étape facultative H7 de P01 (`ssh -t`, ou une règle sudoers limitée à `/usr/local/bin/k3s ctr images import -`) ; le jeton de k3s se saisit par `read -rs` ; `kubectl get endpointslices` remplace `kubectl get endpoints` (l'objet Endpoints est déprécié depuis Kubernetes 1.33). |
| D23 | 2026-12-05 | Module P13. **Paquets** (versions vérifiées le 5 décembre 2026, résolues avec tout `requirements.txt`) : `keras==3.16.0` (3 décembre 2026), `tensorflow-cpu==2.22.0` (30 novembre 2026 ; la variante sans code GPU, suffisante pour `tf.data`, SavedModel et LiteRT, et plus légère), `jax==0.11.2` et `jaxlib==0.11.2` (17 septembre 2026 ; **pas 0.12.x**, qui exige numpy >= 2.2 alors que workbookIA fige numpy 2.1.3), `ai-edge-litert==2.4.1` (26 novembre 2026, le runtime LiteRT qui remplace `tf.lite.Interpreter`, déprécié). **Tests des katas** : backend JAX par défaut (`os.environ.setdefault("KERAS_BACKEND", "jax")` avant l'import de Keras, dans `test_port.py`) ; l'absence de boucle Python dans les fonctions `vmap` se vérifie par la longueur du jaxpr à deux tailles de lot ; `manual_grads` est testée avec `jax.grad` et ses cousins interdits (monkeypatch) ; le mélange de `tf.data` se teste sur des données rangées dans l'ordre. `pyproject.toml` filtre deux avertissements de bibliothèques importées par Keras et TensorFlow (pas du code du workbook). **Lab** : TriVision (données de PJ2, cache 64 × 48) en Keras 3, entraîné sous PyTorch puis comparé sous les trois backends (📏), un `.keras` rechargé sous les trois, export SavedModel et LiteRT (float32, int8 dynamique, int8 entier) **sous le backend TensorFlow** (le chemin le plus simple, quel que soit le backend d'entraînement), puis une étape JAX pure qui réutilise les katas P13.7 et P13.8. **Trouvaille devenue leçon** : `model.export(format="tf_saved_model")` sans réglage garde `RandomFlip` actif (son `call` a `training=True` par défaut), donc un SavedModel non déterministe ; le lab exporte aussi par `keras.export.ExportArchive` avec un point d'entrée `training=False`. Un modèle entraîné sous JAX se recharge sous PyTorch avec `load_model(compile=False)` (sinon `jit_compile=True` déclenche `torch.compile` et ses recompilations). **Durée** : 9 h 35 au lieu des 6 h du plan (chiffrée exercice par exercice après la relecture novice ; écart noté dans `suivi/PROGRESS.md`). **Relecture novice** (§18) : corrections de fond (le sens du momentum de la batchnorm, la place de l'epsilon d'Adam, la portée de `TF_CPP_MIN_LOG_LEVEL`), exemples de la fiche qui ne dévoilent plus les 🔮 du lab (petit modèle séquentiel entraîné et exporté à part), tests renforcés. |
