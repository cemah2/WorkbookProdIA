# PJ2 · Grille d'évaluation (sur 20)

> Chaque critère est **observable** dans ton dépôt, ton historique MLflow ou les sorties que tu colles dans la demande de correction. Applique-la toi-même avant de demander une correction (cahier des charges, §7). Un critère rempli en partie reçoit la moitié des points de sa ligne, sauf quand la colonne « Partiel » donne une autre valeur entre parenthèses ; elle dit aussi ce qu'est un critère rempli en partie.

## Code, tests et CI — 4 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Le contrat du kit | 1 | `uv run pytest` entièrement vert : les tests du kit passent tous, sans `skip` ajouté ni test modifié pour passer | un ou deux tests du kit échouent encore |
| Des tests à toi | 1 | **au moins six** tests de ton cru (deux par jalon de code : J1, J2, J3), qui échoueraient si le code était faux ; aucun accès au réseau ni aux vraies données dans les tests | trois à cinq tests à toi |
| Une CI verte | 1 | sur le dernier commit de `main` : le job de tests (`uv sync --locked`, `ruff check`, `ruff format --check`, `pytest`), puis un job qui télécharge les vraies données (empreinte vérifiée), entraîne quelques epochs et évalue | seul le job de tests existe |
| Un dépôt propre | 1 | ni données, ni poids, ni dossier `runs/`, ni checkpoint dans **tout** l'historique (`git log --all --stat`) ; `uv.lock` versionné ; des commits aux messages clairs, au fil des jalons | des commits fourre-tout, ou un fichier lourd retiré après coup (il reste dans l'historique) |

## Un entraînement reproductible et tracé — 4 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Tout passe par la configuration | 0,5 | aucun hyperparamètre écrit en dur hors de `conf/train.yaml` ; chaque run du README se relance par une commande donnée (avec ses *overrides*) | une commande manque ou ne redonne pas le run |
| Une reprise exacte | 1 | un run arrêté (`--stop-after`) puis repris (`--resume`) finit **identique** à un run d'une traite : la sortie de la comparaison des poids est dans le README, avec la machine | reprise faite, identité non vérifiée |
| Des runs complets dans MLflow | 1,5 | chaque run comparé dans le README est dans l'expérience `pj2-trivision` : paramètres, une valeur par epoch des métriques, tags (`git_commit`, `git_dirty` à `false`, `cache_sha256`, versions, appareil, nombre de rangs), `best.pt` et l'historique en artefacts ; les runs de Kaggle y sont aussi (tag `platform` à `kaggle`) | runs incomplets (1) ; runs comparés absents de MLflow ou faits sur du code non commité (0,5) |
| Un protocole honnête | 1 | les modèles sont départagés sur la **validation** ; la règle de choix du modèle final est écrite **avant** de regarder le test ; le test est évalué **une seule fois**, pour le seul modèle final (un seul dossier `eval_test`, ou un `--force` expliqué) | le test sert à choisir entre deux modèles (0) |

## Le transfer learning — 3 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Trois modèles comparés | 1,5 | TriNet, ResNet-18 depuis zéro et ResNet-18 pré-entraîné, sur les mêmes données et le même découpage : un tableau avec l'accuracy de validation **et son intervalle de Wilson**, le nombre d'epochs, la durée et la machine | un des trois manque, ou pas d'intervalle |
| Une ablation | 1 | une seule chose change (geler la backbone ou non, son learning rate, l'augmentation…), le reste est fixé ; la conclusion tient compte du bruit (deux intervalles qui se chevauchent ne départagent rien) | conclusion qui ignore le bruit |
| Les poids pré-entraînés, proprement | 0,5 | poids téléchargés et vérifiés par leur SHA-256, jamais versionnés ; la normalisation d'ImageNet utilisée avec eux ; leur licence discutée dans le README | — |

## La vitesse, à plusieurs — 5 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Un profil lu | 1 | une sortie de `trivision.profile` citée et **interprétée** : la part du chargement des données, les opérateurs qui coûtent le plus, ce qui limite le débit | profil cité sans interprétation |
| Un réglage mesuré | 1 | au moins un changement essayé (`channels_last`, `num_workers`, threads, taille du batch…) avec son débit avant et après, mesuré deux fois ; gardé s'il aide, abandonné s'il n'aide pas, et dit | une seule mesure de chaque côté |
| DDP sur le homelab | 1 | un entraînement à 2 processus ou plus sur `dev` (ou sur les VM `worker-1` et `worker-2`) : accélération $S$ et efficacité $E$ calculées, l'écart à 100 % expliqué, l'accuracy comparée (le learning rate recalé pour le batch effectif) | $S$ et $E$ sans explication |
| 🚀 Deux GPU sur Kaggle | 1,5 | un run sur 1 T4 et un run sur 2 T4 (DDP, NCCL, précision mixte float16), même configuration ; $S$ et $E$ ; les deux runs rapatriés dans MLflow | un seul run GPU (0,5) ; deux runs, pas dans MLflow (1) |
| Les limites du matériel | 0,5 | ce que la T4 ne fait pas (bfloat16 natif, FlashAttention 2), et pourquoi le homelab n'accélère pas en ajoutant des VM sur le même processeur | — |

## Le rapport — 4 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Un README de portfolio | 1,5 | problème, schéma de la chaîne d'entraînement, tableau des runs (`trivision.compare`), courbes d'apprentissage, résultats chiffrés **avec la machine**, instructions de reproduction qui marchent sur un clone neuf | une section du plan manque ou reste vague (1) ; deux ou plus (0,5) |
| Le test, lu de près | 1,5 | accuracy de test avec son intervalle ; tableau par classe (precision, recall avec intervalle, F1, effectif) ; matrice de confusion ; les erreurs (`errors.png`) regardées et **commentées** (quelles confusions, pourquoi, qu'en ferait-on) | tableaux sans analyse des erreurs |
| Une model card et des limites honnêtes | 1 | `MODEL_CARD.md` remplie (usage prévu et exclu, données, entraînement, résultats, limites) ; au moins quatre limites, chacune avec sa conséquence (dont : 378 images de test, photos sur fond blanc, licence des poids) | moins de quatre limites, ou sans conséquences |

> ⚠️ **Note plafonnée** — Un secret (mot de passe, jeton) dans l'historique git plafonne la note à 10/20, quel que soit le reste : sur un vrai dépôt public, il faudrait le révoquer immédiatement. De même, un modèle **choisi** sur le test plafonne la note à 12/20 : tous les chiffres du rapport deviennent optimistes.
