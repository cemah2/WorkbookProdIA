# P05 · Des expériences reproductibles — indices

> Mode d'emploi : bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3. La solution (`05_solutions.md`) seulement après.

### P05.1 — Entrée, sortie, ou rien du tout ?
1. P05 §1 : la définition d'une expérience et son schéma ; §3 : le tableau « Ce qu'on enregistre avec chaque run ».
2. Une entrée est quelque chose qui, s'il change, peut changer le résultat ; une sortie est produite par l'entraînement.
3. Pour g) : la couleur de ton éditeur peut-elle changer un nombre calculé ? Pour j) : la durée est produite par l'exécution ; est-ce une métrique utile ?

### P05.2 — Où se cache le hasard ?
1. P05 §2 : le tableau de `random_state`, le paragraphe « Le hasard caché » et les pièges.
2. Chaque bibliothèque a son propre générateur ; sans `random_state`, scikit-learn tire dans le générateur global de NumPy (le tableau du §2), pas dans le module `random`. Python lit `PYTHONHASHSEED` à un moment précis.
3. Pour e) : un `RandomState` est un générateur qui **avance** à chaque utilisation. Pour f) : relis le dernier piège du §2.

### P05.3 — Que vaut la configuration finale ?
1. P05 §4 : la définition de Hydra, la liste qui suit l'arborescence du lab, et le tableau des pièges de YAML.
2. `model=…` choisit un fichier du groupe ; `model.clé=…` surcharge une valeur, **après** la composition. Un balayage lance une exécution par combinaison.
3. Pour d) : multiplie le nombre de valeurs de chaque liste. Pour f) : PyYAML suit YAML 1.1 (un nombre en notation scientifique doit contenir un point et un signe dans l'exposant ; `no` est un booléen ; le « rien » s'écrit `null`).

### P05.4 — Le vocabulaire de MLflow
1. P05 §5 : la définition (run, paramètre, métrique, tag, artefact, modèle, registre, alias) et l'exemple minimal.
2. Un paramètre est un réglage écrit une fois ; une métrique est un nombre, éventuellement une valeur par étape ; un fichier est un artefact ; une étiquette libre est un tag.
3. Pour b) : regarde l'argument `step` de `log_metric`. Pour f) : `models:/nom@…`. Pour g) : le paragraphe « Le serveur de l'équipe ».

### P05.5 — Grille, hasard ou TPE ?
1. P05 §6 : « Grille ou hasard », « Les échelles », « L'élagage », « La reproductibilité d'une recherche ».
2. Une grille fait le produit des nombres de valeurs ; une échelle logarithmique répartit les tirages de façon égale entre les **ordres de grandeur**.
3. Pour c) : sur l'échelle linéaire, la proportion sous 10⁻³ vaut (10⁻³ − 10⁻⁵) / (10⁻¹ − 10⁻⁵) ; sur l'échelle logarithmique, compte les puissances de 10 de chaque côté de 10⁻³. Pour e) : dans quel ordre les résultats arrivent-ils à l'échantillonneur ?

### P05.6 — Comparer honnêtement
1. P05 §6, les quatre règles de « Comparer honnêtement » ; §3, le premier piège.
2. Pour chaque cas, demande-toi : sur quelles données a-t-on choisi ? Combien de hasard dans l'écart ? Les deux modèles ont-ils eu le même effort ? Le code est-il retrouvable ?
3. Pour b) : compare l'écart annoncé à l'écart-type dû à la graine. Pour d) : la « malédiction du vainqueur ».

### P05.7 — `seed_everything`
1. P05 §2 : la définition de `seed_everything`, et l'exemple des quatre générateurs ; la docstring du kata (l'ordre des quatre étapes).
2. Vérifie d'abord le type et l'intervalle de `seed` ; puis `random.seed`, `np.random.seed`, `os.environ[...]`, et PyTorch dans un `try`/`except ImportError`.
3. `isinstance(seed, bool) or not isinstance(seed, int)` détecte un mauvais type (un `bool` est un `int` pour Python) ; la valeur d'une variable d'environnement est toujours un texte : `str(seed)` ; `import torch` à l'intérieur de la fonction, dans le `try`.

### P05.8 — Une configuration validée par dataclasses
1. P05 §4 : la dataclass `OptimizerConfig` et son `__post_init__` ; le paragraphe sur YAML ; la docstring du kata.
2. Écris une petite fonction de vérification des entiers (type, puis minimum), utilisée par les trois `__post_init__`. Pour `load_config`, pars d'un dictionnaire imbriqué des valeurs par défaut (`dataclasses.asdict(TrainConfig())`), écris-y les valeurs du fichier puis des surcharges, en refusant les clés absentes, et construis enfin les dataclasses.
3. `item.partition("=")` coupe `"model.max_depth=8"` en `("model.max_depth", "=", "8")` (le séparateur est vide s'il n'y a pas de `=`) ; `yaml.safe_load("8")` donne `8` ; `dotted.split(".")` donne le chemin dans le dictionnaire ; `raise KeyError(dotted)` met le nom pointé dans le message.

### P05.9 — Enregistrer un run dans MLflow
1. P05 §5 : l'exemple minimal (`set_tracking_uri`, `set_experiment`, `with start_run`, `log_*`) et le paragraphe « Journaliser un modèle scikit-learn ».
2. `flatten_params` est récursive : pour une valeur qui est elle-même un dictionnaire, rappelle-toi avec `prefix=nom + "."`. Dans `log_training_run`, tout ce qui écrit dans le run va **dans** le bloc `with`.
3. Les tags et le nom du run se donnent à `start_run` (attention : `tags` peut valoir `None`) ; l'identifiant à renvoyer se lit sur l'objet du `with … as run` ; `log_dict` écrit un dictionnaire en YAML ; `skops_trusted_types` attend une **liste**, et `trusted_types` est un tuple.

### P05.10 — L'objectif d'une recherche Optuna
1. P05 §6 : l'exemple minimal d'Optuna, « Les échelles », « L'élagage », et le premier piège (Optuna 5) ; workbookIA ch. 8, §8.5 (la validation croisée).
2. `make_objective` prépare les folds, puis définit et **renvoie** une fonction interne `objective(trial)`. Dans celle-ci : les quatre `suggest_*`, dans l'ordre de la docstring, puis une boucle sur les folds qui entraîne, note, rapporte la moyenne courante et teste l'élagage.
3. `trial.suggest_int("max_depth", 2, 32, log=True)` ; `for k, (train_idx, val_idx) in enumerate(folds.split(X, y)):` ; `trial.report(float(np.mean(scores)), step=k)` ; `if trial.should_prune(): raise optuna.TrialPruned()`.

### P05.11 — Le score qui change à chaque exécution
1. P05 §2 : le tableau de `random_state`, et « Le hasard caché » (l'ordre d'un `set`).
2. Lance les tests : le premier échoue dans un seul processus (deux sources) ; le dernier échoue encore quand les deux premières sont corrigées. Cherche dans le code chaque endroit qui tire au hasard, et chaque endroit dont l'ordre dépend du processus.
3. Deux appels de scikit-learn n'ont pas de `random_state` ; et `set(df.columns)` ne garde pas l'ordre des colonnes de `df`.

### P05.12 — Ce que vaut la graine, à elle seule
1. P05 §2, « Combien pèse la graine ? » ; le lab, étape C.
2. Une forêt de 100 arbres est une moyenne de beaucoup d'arbres : le hasard s'y atténue, sans disparaître. Le test contient 450 images : un point d'accuracy, c'est environ 4,5 images.
3. Raisonne en images : combien d'images sur 450 une autre forêt pourrait-elle classer différemment, parmi les cas difficiles ?

### P05.13 — Déployer MLflow et y suivre des entraînements
1. P05 §5, « Le serveur de l'équipe » ; le lab, étapes A, B et D.
2. Si le conteneur `mlflow` redémarre en boucle, lis `docker compose logs mlflow` : la dernière ligne nomme presque toujours la cause (pilote absent, mot de passe faux, Garage injoignable). Si les runs n'arrivent pas, vérifie le tunnel (`curl http://127.0.0.1:5001/health`) et `echo $MLFLOW_TRACKING_URI`.
3. Un script qui semble bloqué plusieurs minutes, puis `Max retries exceeded … (Caused by ResponseError('too many 500 error responses'))` au premier artefact, avec dans `docker compose logs mlflow` la ligne `botocore.exceptions.EndpointConnectionError: Could not connect to the endpoint URL: "http://garage:3900/…"` : Garage n'est pas sur le réseau `services` (étape B2). `FATAL:  password authentication failed for user "mlflow"` dans les journaux : le mot de passe de `.env` a changé après la création du volume de la base, qui garde l'ancien (remets l'ancien, ou efface la base avec `docker compose down -v` puis relance : les runs sont perdus).

### P05.14 — Une recherche Optuna dans MLflow, et un run reproduit
1. P05 §5 et §6 ; le lab, étapes E et F.
2. Dans l'interface, sélectionne seulement les runs enfants terminés avant de comparer. Pour la seconde question de l'étape E2, relis la règle 2 de « Comparer honnêtement ».
3. Pour `reproduce.py`, l'identifiant du run est dans la sortie de `train.py` (`run …:`) ou dans l'interface (onglet du run, champ *Run ID*). Si une ligne affiche `DIFFERENT`, c'est exactement l'information que le script te donne : laquelle des entrées a changé ?
