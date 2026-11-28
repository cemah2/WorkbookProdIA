# PJ1 · Grille d'évaluation (sur 20)

> Chaque critère est **observable** dans ton dépôt, ton historique MLflow ou les sorties que tu colles dans la demande de correction. Applique-la toi-même avant de demander une correction (cahier des charges, §7). Les points se donnent par moitiés : la moitié des points d'une ligne quand le critère est rempli en partie (la colonne « Partiel » dit comment).

## Données — 3 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Données vérifiées et validées | 1 | l'empreinte SHA-256 est contrôlée avant usage ; `validate` (pandera) est appelé dans l'entraînement, **avant** le découpage ; les bornes de `RANGES` sont plus larges que les données et justifiées (README ou commentaire) | schéma présent mais non appelé, ou bornes copiées sur les minimums et maximums du fichier |
| Pas de fuite | 1 | aucun mode de panne (`twf`…`rnf`) ni identifiant (`udi`, `product_id`) dans les entrées du modèle, et **un test le prouve** | entrées correctes, sans test |
| Exploration rapportée | 1 | le README donne le taux de pannes, la répartition réelle des types (et l'écart avec la fiche UCI), les pannes sans mode et les modes sans panne, le BOM | deux de ces faits seulement |

## Modèle et suivi — 4 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Un pipeline complet, comparé à une baseline | 1 | features, encodage et classifieur dans **un** `Pipeline` sauvegardé ; une régression logistique et un modèle plus fort, entraînés par le **même** code (`--kind`) | baseline absente, ou une étape de préparation hors du pipeline |
| Un protocole honnête | 1 | seuil choisi par validation croisée sur l'entraînement ; jeu de test stratifié, graine fixe, qui **évalue** chaque modèle une fois mais ne les départage pas (comparaison sur le coût en validation croisée) ; le seuil voyage avec le modèle (métadonnées MLflow) | modèles départagés sur le test (0,5) ; seuil choisi sur le test ou laissé à 0,5 (0) |
| Objectif atteint | 0,5 | coût < 200 et recall ≥ 0,80 sur le test (sortie de l'entraînement) | — |
| Runs complets dans MLflow | 1 | paramètres, métriques (dont `cv_cost`), modèle skops avec ses types de confiance **examinés** (un verdict écrit pour chacun : d'où il vient, ce qu'il contient), tags `git_commit`, `git_dirty`, `data_sha256`, `python_version`, `sklearn_version` | un des quatre groupes manque, ou des types acceptés sans examen |
| Promotion par règles | 0,5 | `promote.py` applique les règles (code commité, recall minimal, coût en validation croisée inférieur à celui du champion sur les mêmes données), et une sortie montre une version **refusée** | — |

## API — 4 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Une validation stricte, à source unique | 1,5 | nombres réels exigés (`strict`), bornes lues dans `schema.RANGES` (pas recopiées), champs inconnus refusés, lots de 1 à 1 000 ; un 422 qui liste les problèmes | une des quatre propriétés manque (1) ; deux ou plus (0,5) |
| Un service bien construit | 1 | modèle chargé une fois dans la lifespan ; une seule prédiction par lot ; `/health` renvoie la version et le seuil ; refus d'un modèle d'une autre version de scikit-learn | chargement à chaque requête, ou version absente de `/health` |
| Des tests utiles | 1 | les tests du kit, plus **au moins six** tests à toi, qui échoueraient si le code était faux (pas seulement « le code s'exécute ») ; aucun réseau dans les tests | trois à cinq tests à toi |
| Cohérence entraînement-service | 0,5 | la sortie de `check_serving` (sur `services`) redonne exactement les erreurs et le coût de l'évaluation | — |

## Image et déploiement — 3 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Une image de production | 1 | multi-étapes, `--locked`, sans les groupes `dev` ni `train`, utilisateur non root, modèle dans l'image, étiquette = version du modèle, moins de 1 Go, rien de secret | deux défauts au plus |
| Image analysée | 0,5 | rapport Trivy (HIGH, CRITICAL, corrigeables) cité, chaque faille corrigée ou expliquée | — |
| Déploiement sur `services` | 0,5 | Compose, port sur la boucle locale, vérification de santé, `.env` hors du dépôt et `.env.example` présent | — |
| Mesures et retour arrière | 1 | p99 < 50 ms (300 requêtes successives sur `services`) ; un test de charge locust rapporté et **interprété** (loi de Little) ; un retour arrière essayé, avec sa durée | une des trois mesures manque |

## CI — 2 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Le job de tests | 1 | verte sur le dernier commit de `main` : `uv sync --locked`, `ruff check`, `ruff format --check`, `pytest` | verte, mais sans ruff ou sans `--locked` |
| Le job d'image | 1 | dépend du job de tests ; entraîne un vrai modèle sans MLflow, construit l'image, démarre le conteneur, échoue si `/health` ou `/predict` ne répond pas | image construite, jamais démarrée |

## Documentation — 3 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Un README de portfolio | 1,5 | problème et coûts, tableau de résultats (baseline comprise), latence et charge **avec la machine**, schéma du cycle, démo réelle, instructions de reproduction qui marchent sur un clone neuf | une section du plan manque ou reste vague (1) ; deux ou plus (0,5) |
| Des limites honnêtes | 0,5 | au moins quatre, chacune avec sa conséquence (dont : données synthétiques, petit nombre de pannes au test) | — |
| Une model card | 1 | usage prévu et exclu, données et exclusions, métriques avec l'incertitude du recall, résultats par mode de panne et par type, calibration des scores et conséquence sur le seuil ; les tableaux sortent d'un script du dépôt | résultats par sous-groupe ou calibration absents, ou chiffres sans script qui les produit |

## Hygiène du dépôt — 1 point

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Un dépôt propre | 1 | ni données, ni modèle, ni `.env` dans **tout** l'historique (`git log --all --stat`) ; `uv.lock` versionné ; des commits aux messages clairs, au fil des jalons | des commits fourre-tout, ou un fichier lourd retiré après coup (il reste dans l'historique) |

> ⚠️ **Note plafonnée** — Un secret (mot de passe, jeton) dans l'historique git plafonne la note à 10/20, quel que soit le reste : sur un vrai dépôt public, il faudrait le révoquer immédiatement.
