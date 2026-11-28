# P05 · Des expériences reproductibles — solutions

> À lire **après** avoir cherché (règle : 15 min, indice 1 ; 5 min, indice 2, puis indice 3). Les mesures citées viennent de la machine de génération du module (2 vCPU, 8 Gio de mémoire) : tes durées seront différentes, tes scores identiques (tout est fixé par des graines).

### P05.1 — Entrée, sortie, ou rien du tout ?

- **Entrées** : a) le commit (le code) ; c) la graine ; e) la version de scikit-learn (l'environnement : un changement d'algorithme entre deux versions peut changer le score) ; f) l'empreinte des données ; i) `n_estimators` (la configuration).
- **Sorties** : b) une **métrique** ; d) un **artefact** ; h) un artefact ; j) une sortie aussi : une métrique (MLflow note de plus la durée de chaque run), utile pour comparer des coûts, mais pas pour refaire le résultat.
- **Ni l'un ni l'autre** : g) la couleur du thème de l'éditeur ne change aucun calcul.

**Erreur fréquente** : ranger la version de scikit-learn dans « rien du tout ». La même graine avec deux versions peut donner deux forêts différentes : c'est une entrée, qu'on enregistre en tag et qu'on fige dans `uv.lock`.

### P05.2 — Où se cache le hasard ?

a) **Faux** : sans `random_state`, le découpage change à chaque appel.
b) **Faux** : avec `random_state=None`, scikit-learn tire dans le générateur **global** de NumPy (le tableau du §2), pas dans le module `random` de Python. `np.random.seed(0)` juste avant le rendrait reproductible, mais fragile (un tirage ajouté ailleurs décale tout) ; la bonne réponse reste `random_state=0`.
c) **Faux** : Python lit `PYTHONHASHSEED` **au démarrage** ; la changer dans le script n'agit que sur les processus qu'il lance ensuite.
d) **Faux** : beaucoup d'opérations sur GPU additionnent dans un ordre variable ; les derniers chiffres changent, sauf en mode déterministe (P07).
e) **Faux** : le `RandomState` avance pendant le premier `fit` ; le second part d'un autre état (mesure du cours : 0,9756 puis 0,9733). Il faut un entier.
f) **Faux** : la graine rend le score **reproductible**, pas **représentatif** : une autre graine donnerait un autre score (étape C du lab).

### P05.3 — Que vaut la configuration finale ?

a) `n_estimators` 100, `max_depth` None, `seed` 0.
b) 20, 8, 2 : le groupe `model` prend `forest_fast.yaml`, et `seed=2` surcharge la valeur de `config.yaml`.
c) 50, 8, 0 : d'abord la composition (`forest_fast`), ensuite la surcharge de la valeur.
d) **6** exécutions : (seed 0, 100), (0, 300), (1, 100), (1, 300), (2, 100), (2, 300), chacune avec son dossier `multirun/<date>/<heure>/0` à `5`.
e) Hydra refuse avant de lancer quoi que ce soit : `Could not override 'model.max_depht'.`, `Key 'max_depht' is not in struct`. Aucun run n'est créé.
f) `'1e-4'` (un texte), `False`, `2.1`, `'None'` (un texte).

**Erreur fréquente** : croire que `model=forest_fast model.n_estimators=50` donne 20 parce que « le fichier gagne ». Les surcharges de valeurs s'appliquent après la composition.

### P05.4 — Le vocabulaire de MLflow

a) Paramètre : `mlflow.log_param("lr", 0.01)`.
b) Métrique avec étape : `mlflow.log_metric("loss", value, step=epoch)`, une fois par epoch ; l'historique se relit avec `MlflowClient().get_metric_history(run_id, "loss")`.
c) Artefact : `mlflow.log_figure(fig, "confusion.png")` pour une figure Matplotlib, ou `mlflow.log_artifact("confusion.png")` pour un fichier.
d) Tag : `mlflow.set_tag("git_commit", "…")` (ou `tags=` de `start_run`).
e) Modèle journalisé avec le run : `mlflow.sklearn.log_model(model, name="model")`, avec `registered_model_name="…"` pour l'inscrire aussi au registre (une nouvelle version).
f) Un **alias** du registre : le service charge `models:/trivision-digits@champion` ; on le pose avec `MlflowClient().set_registered_model_alias("trivision-digits", "champion", version)`.
g) Paramètres, métriques, tags et registre : dans **PostgreSQL** (le service `mlflow-db`, le *backend store*) ; le fichier du modèle et les autres artefacts : dans le bucket **`mlflow` de Garage** (l'*artifact store*), envoyés par le serveur MLflow.

### P05.5 — Grille, hasard ou TPE ?

a) 5⁴ = **625** entraînements ; 6⁵ = 7 776 combinaisons, × 5 folds = **38 880** entraînements.
b) Grille 3 × 3 : **3** valeurs de l'hyperparamètre qui compte (chacune répétée 3 fois, pour 3 valeurs de celui qui ne sert à rien). Hasard : **9** valeurs différentes (presque sûrement).
c) Échelle linéaire : (10⁻³ − 10⁻⁵) / (10⁻¹ − 10⁻⁵) ≈ 0,0099, soit **0,2 tirage** sur 20 en moyenne : on n'explore presque jamais les petites valeurs. Échelle logarithmique : de 10⁻⁵ à 10⁻¹, il y a 4 ordres de grandeur, dont 2 sous 10⁻³ : la moitié, soit **10 tirages** sur 20.
d) **Oui** : l'élagueur est actif (plus de 5 essais terminés, et `step=1` n'est pas avant `n_warmup_steps=1`) ; la meilleure valeur rapportée par l'essai jusque-là, 0,91, est en dessous de la médiane des essais terminés au même fold (0,95) : l'essai est arrêté. Avec `n_warmup_steps=2`, **non** : l'élagueur ne regarde pas les étapes 0 et 1 ; l'essai continue au moins jusqu'au fold 2, où il sera jugé sur sa meilleure valeur et la médiane à cette étape.
e) Avec plusieurs processus, l'**ordre** dans lequel les résultats arrivent dépend des durées des essais, qui varient ; TPE propose chaque nouvel essai d'après les résultats déjà connus à cet instant, donc la suite des essais change. (Optuna 5 utilise en plus le « menteur constant » pour les essais en cours, ce qui ne supprime pas cette dépendance à l'ordre.)

### P05.6 — Comparer honnêtement

a) **Sélection sur le test** : 0,985 est le meilleur de 100 essais notés sur le test, donc optimiste ; le test ne mesure plus rien. Refaire la recherche en validation croisée sur la partie entraînement, et évaluer le modèle choisi **une fois** sur le test.
b) **Dans le bruit** : 0,4 point est plus petit que l'écart-type dû à la graine (0,45 point). Lancer chaque réglage sur plusieurs graines (5 à 10), comparer les moyennes et les écarts-types (un test statistique, module P16, tranchera).
c) **Budget inégal** : on mesure surtout l'effort de réglage. Donner le même budget de recherche à la référence, ou comparer les deux avec leurs valeurs par défaut.
d) **Pas de bug** : c'est la malédiction du vainqueur. Le meilleur de 30 essais a eu, en partie, de la chance sur ses folds ; son vrai score est un peu plus bas. Un écart de 0,6 point est cohérent avec le bruit mesuré à l'étape C. Un écart de 10 points ferait soupçonner une fuite ou un découpage différent.
e) **Code non retrouvable** : le commit enregistré ne contient pas le code qui a tourné. Commiter, relancer l'entraînement, promouvoir le nouveau run ; beaucoup d'équipes le rendent obligatoire (une vérification automatique avant toute promotion).

### P05.7 — `seed_everything`

```python
MAX_SEED = 2**32 - 1


def seed_everything(seed: int) -> np.random.Generator:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
    return np.random.default_rng(seed)
```

- Le `bool` est testé **avant** l'`int` : `isinstance(True, int)` vaut `True`.
- Le `else` d'un `try` s'exécute seulement si aucune exception n'a été levée : PyTorch n'est appelé que s'il existe.
- `torch.manual_seed` fixe le CPU et tous les GPU ; le déterminisme complet sur GPU demande plus (P07).

**Erreurs fréquentes** : `os.environ["PYTHONHASHSEED"] = seed` (`TypeError: str expected, not int`) ; `import torch` en haut du fichier (le kata ne marche plus sans PyTorch) ; renvoyer `np.random` (le module) au lieu d'un générateur.

**Variante** : renvoyer aussi un `torch.Generator` quand PyTorch est là, pour les `DataLoader` (P07).

### P05.8 — Une configuration validée par dataclasses

```python
def _check_int(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__} {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class ModelConfig:
    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_leaf: int = 1

    def __post_init__(self) -> None:
        _check_int("model.n_estimators", self.n_estimators, 1)
        if self.max_depth is not None:
            _check_int("model.max_depth", self.max_depth, 1)
        _check_int("model.min_samples_leaf", self.min_samples_leaf, 1)
```

`DataConfig.__post_init__` refuse un `bool` ou un non-nombre pour `test_size`, puis exige `0 < test_size < 1`, et un `bool` pour `stratify` ; `TrainConfig.__post_init__` appelle `_check_int("seed", self.seed, 0)`. Pour `load_config` :

```python
def load_config(path: Path | None = None, overrides: Sequence[str] = ()) -> TrainConfig:
    tree = asdict(TrainConfig())  # the defaults, as nested dicts
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text()) or {}
        for dotted, value in _flatten(loaded).items():
            _set(tree, dotted, value)  # KeyError(dotted) if the key does not exist
    for item in overrides:
        dotted, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"an override is 'key=value', got {item!r}")
        _set(tree, dotted.strip(), yaml.safe_load(raw))
    return TrainConfig(
        seed=tree["seed"], data=DataConfig(**tree["data"]), model=ModelConfig(**tree["model"])
    )
```

- `asdict` transforme les dataclasses imbriquées en dictionnaires imbriqués : un modèle de toutes les clés permises.
- `_set` descend dans le dictionnaire selon le chemin pointé et lève `KeyError(dotted)` si une clé manque ; `_flatten` transforme le YAML lu en clés pointées (la solution complète est dans `solutions/katas/config.py`).
- `yaml.safe_load(raw)` donne à chaque valeur de surcharge le bon type : `"8"` → `8`, `"null"` → `None`, `"many"` → `'many'` (que `__post_init__` refusera ensuite).
- La validation a lieu **une seule fois**, dans les constructeurs : pas de vérification en double.

**Erreurs fréquentes** : `isinstance(value, int)` sans exclure `bool` (`max_depth=true` passe) ; `float(raw)` au lieu de `yaml.safe_load` (`null` et `true` cassent) ; accepter une clé inconnue en silence (une faute de frappe devient un réglage ignoré) ; `item.split("=")` (casse sur une valeur qui contient `=`).

**Variante** : pydantic (module P06) fait cette validation à partir des annotations seules ; Hydra la fait avec des *structured configs*.

### P05.9 — Enregistrer un run dans MLflow

```python
def flatten_params(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten_params(value, prefix=name + "."))
        else:
            flat[name] = value
    return flat


def log_training_run(
    config, metrics, model, *, tracking_uri, experiment, run_name=None, tags=None, trusted_types=()
):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name, tags=dict(tags or {})) as run:
        mlflow.log_params(flatten_params(config))
        mlflow.log_metrics(dict(metrics))
        mlflow.log_dict(dict(config), "config.yaml")
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=list(trusted_types))
        return run.info.run_id
```

- Un sous-dictionnaire vide ne produit aucune entrée : la boucle ne tourne pas.
- `return` à l'intérieur du `with` : le bloc se ferme quand même (le run passe `FINISHED`) avant que la valeur soit rendue.
- MLflow enregistre les paramètres en **texte** : `None` devient `'None'`, `0.25` devient `'0.25'` (le test le vérifie).

**Erreurs fréquentes** : `mlflow.start_run()` puis `mlflow.end_run()` sans `with` ni `finally` (le test d'erreur trouve un run resté `RUNNING`) ; `log_param` en boucle au lieu de `log_params` (marche, mais un appel au serveur par paramètre) ; oublier `skops_trusted_types` (le test de la forêt échoue avec `Untrusted types found in the file`).

**Variante** : `mlflow.sklearn.autolog()` enregistre automatiquement paramètres, métriques et modèle à chaque `fit` ; pratique pour explorer, moins pour contrôler exactement ce qui est noté.

### P05.10 — L'objectif d'une recherche Optuna

```python
def make_objective(X, y, *, n_folds=5, cv_seed=0):
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cv_seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 32, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
        scores = []
        for k, (train_idx, val_idx) in enumerate(folds.split(X, y)):
            model = RandomForestClassifier(**params, random_state=cv_seed, n_jobs=1)
            model.fit(X[train_idx], y[train_idx])
            scores.append(model.score(X[val_idx], y[val_idx]))
            trial.report(float(np.mean(scores)), step=k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    return objective
```

- `make_objective` est une **fabrique** : la fonction interne `objective` « se souvient » de `X`, `y` et `folds` (une **fermeture**, *closure*), et n'a besoin que de `trial`, comme Optuna l'exige.
- On rapporte la **moyenne courante**, comparable d'un essai à l'autre à la même étape ; le score du dernier fold seul serait plus bruité.
- `n_jobs=1` : la recherche reste reproductible et la machine n'est pas saturée par des forêts parallèles dans des essais parallèles.
- L'**ordre** des `suggest_*` fait partie du contrat : l'échantillonneur tire les valeurs dans l'ordre où l'objectif les demande, au moins pendant ses premiers essais aléatoires. À la génération, le même balayage avec l'ordre inverse donne 2 essais élagués au lieu de 4 et un autre meilleur essai (0,9777 avec 150 arbres, profondeur 19, contre 0,9792) : même espace, autre recherche.

**Erreurs fréquentes** : `suggest_int("n_estimators", 50, 300, 50)` (`TypeError`, Optuna 5) ; les `suggest_*` dans un autre ordre (le test d'ordre échoue, et le lab ne retrouve pas les mêmes essais) ; `step=k + 1` (les étapes ne correspondent plus aux attentes du test) ; `return` au lieu de `raise optuna.TrialPruned()` (l'essai est noté `COMPLETE` avec une valeur partielle) ; créer les folds **dans** l'objectif sans `random_state` (chaque essai a d'autres folds : les comparaisons deviennent bruitées).

**Variante** : `optuna.integration.OptunaSearchCV` (paquet `optuna-integration`) enveloppe tout cela dans l'interface de scikit-learn.

### P05.11 — Le score qui change à chaque exécution

Les trois sources de hasard :

| Ligne fautive | Pourquoi | Correction |
|---|---|---|
| `features = list(set(df.columns) - {"label"})` | l'ordre d'un `set` de chaînes dépend de `PYTHONHASHSEED`, différent dans chaque processus : les colonnes de `X` changent d'ordre, donc les tirages de features de la forêt | `[c for c in df.columns if c != "label"]` |
| `train_test_split(…)` sans `random_state` | un autre découpage à chaque appel | `random_state=seed` |
| `RandomForestClassifier(…)` sans `random_state` | d'autres tirages à chaque `fit` | `random_state=seed` |

Seule la première explique pourquoi le score reste constant **dans** un processus mais change **entre** deux processus : c'est ce que le dernier test isole. À la génération, avec les deux `random_state` corrigés mais le `set` gardé, le test donne `[0.9622, 0.9622, 0.9644, 0.9644]` : stable dans chaque processus, différent entre les deux.

**Variante écartée** : `sorted(set(df.columns) - {"label"})` corrige aussi l'instabilité, mais range les colonnes par ordre alphabétique de leurs noms, et non dans l'ordre de `df` que demande le contrat ; le test `test_features_follow_the_column_order` le détecte en renommant les colonnes sans changer leur ordre (à la génération : 0,9711 contre 0,9667).

### P05.12 — Ce que vaut la graine, à elle seule

**Réponse 🔮** : **c) de 0,5 à 2 points** pour la graine de la forêt, **d) plus de 2 points** pour celle du découpage, qui varie le plus. Mesure de génération : de 0,9644 à 0,9822, soit **1,78 point** d'écart (écart-type 0,45 point) entre vingt forêts qui ne diffèrent que par leur graine ; **2,67 points** (écart-type 0,65) entre vingt découpages. Sur 450 images de test, 1,78 point, ce sont 8 images classées autrement.

**Conclusion attendue** : une différence d'un point entre deux réglages, mesurée sur un seul run chacun, n'est pas une preuve ; il faut plusieurs graines (et plusieurs découpages, ou la validation croisée) et comparer les moyennes au regard de l'écart-type.

### P05.13 — Déployer MLflow et y suivre des entraînements

**Ce qui est attendu** : les deux services `healthy`, le port publié sur `127.0.0.1:5001` seulement, `Invalid Host header - possible DNS rebinding attack detected` pour la requête au faux en-tête, six runs dans `p05-train` (dont deux identiques à 0,976241, le run de l'étape D1 et celui à 100 arbres du balayage), et `ValueError: model.n_estimators must be >= 1, got 0` à l'étape D4.

**Pourquoi un réseau partagé et un fichier d'ajout** : chaque projet Compose a son propre réseau ; un conteneur ne voit pas ceux d'un autre projet. Un réseau créé à part (`external: true`) peut être rejoint par les deux ; `compose.override.yaml` rattache Garage sans modifier son fichier de P04.

**Erreurs fréquentes** : le pilote PostgreSQL absent (`No module named 'psycopg'`) ; Garage pas rattaché au réseau `services` (erreur `EndpointConnectionError` dans les journaux au premier artefact) ; le mot de passe de `.env` changé après le premier démarrage (`password authentication failed`) ; `MLFLOW_TRACKING_URI` pas défini dans le terminal (les runs partent dans un `mlflow.db` local) ; le tunnel fermé (`Connection refused` sur `127.0.0.1:5001`).

### P05.14 — Une recherche Optuna dans MLflow, et un run reproduit

**Étape E2** : `min_samples_leaf` compte le plus : les dix meilleurs essais ont tous `min_samples_leaf = 1` (à la génération : 0,9771 de moyenne pour les 11 essais terminés à 1, 0,9527 pour les 3 essais à 7), et l'importance calculée le confirme (0,55, contre 0,32 pour `n_estimators`). Des feuilles plus grandes simplifient trop les arbres sur ce petit jeu de données. `test_accuracy` (0,9733) est plus basse que `best cv_accuracy` (0,9792) pour deux raisons : le meilleur de 30 essais est optimiste (malédiction du vainqueur), et le test est un autre échantillon, avec son propre bruit (de l'ordre de l'écart mesuré à l'étape C).

**Étape F** : si les katas ont été commités avant l'étape D1 et que rien n'a changé depuis, toutes les lignes `same` ; une feuille de réponses modifiée (ou commitée) après D1 donne `DIFFERENT` sur `git_dirty` (ou `git_commit`), sans effet sur le calcul. Dans tous les cas : `cv_accuracy recorded 0.976241, recomputed 0.976241: identical`. Pour F2 : un run `git_dirty = true` a été produit par un code qui n'existe dans aucun commit ; si on le promeut, personne ne pourra le refaire, ni savoir exactement ce qui tourne en production. D'où la règle : on commite, on relance, on promeut.

**Variante** : `optuna-dashboard` affiche les études en direct, et `optuna.visualization.plot_parallel_coordinate(study)` trace le même graphique que MLflow, à partir de l'étude elle-même.

### P05.15 — « Un collègue n'arrive pas à reproduire votre résultat »

**Réponse modèle (60 s)** : « Je compare d'abord les entrées, une par une, à partir de ce que mon run a enregistré : le commit du code, et s'il y avait des modifications non commitées ; l'empreinte des données ; la configuration complète ; les versions des bibliothèques ; les graines. En général, l'une d'elles diffère : des données régénérées, une version de scikit-learn différente, ou une graine non fixée quelque part, souvent le découpage. Si tout est identique, je cherche le hasard caché : l'ordre d'un set, des threads, le GPU. Et je relativise l'écart : si la graine seule fait bouger le score de près d'un point, 0,8 point de différence n'est peut-être que du bruit, et mon 97,9 était peut-être une graine favorable : je rapporte alors une moyenne sur plusieurs graines. Pour que ça ne se reproduise pas : tout run passe par le suivi d'expériences, avec commit, empreinte des données, configuration et versions, le code est commité avant l'entraînement, les dépendances sont verrouillées. »

**Relances probables** : « et si c'est un entraînement sur GPU ? » (modes déterministes de PyTorch, plus lents, ou accepter une petite variation et raisonner en moyenne) ; « comment prouvez-vous que les données sont les mêmes ? » (une empreinte du fichier ou la version DVC, enregistrée avec le run).

**Erreur qui coûte cher** : défendre le 97,9 comme « le vrai score » sans savoir ce que pèse la graine.

### P05.16 — « Comment choisissez-vous vos hyperparamètres ? »

**Réponse modèle (60 s)** : « Je mets d'abord le jeu de test de côté ; la recherche ne se fait que sur l'entraînement, par validation croisée ou un jeu de validation. Avec six hyperparamètres et dix minutes par entraînement, une grille est impossible : j'utilise une recherche bayésienne, par exemple TPE avec Optuna, avec des intervalles raisonnables, une échelle logarithmique pour le learning rate, et de l'élagage pour arrêter tôt les essais sans avenir, en rapportant le score à chaque epoch. Je fixe un budget, j'enregistre chaque essai dans MLflow, et je regarde l'importance des hyperparamètres pour resserrer la recherche. Pour savoir si le réglage est vraiment meilleur, je compare au même budget que la référence, sur plusieurs graines, avec la moyenne et l'écart-type ; j'évalue enfin le modèle choisi une seule fois sur le test, en m'attendant à un score un peu plus bas que la validation. »

**Relances probables** : « pourquoi pas la recherche aléatoire ? » (très bonne référence, surtout si peu d'hyperparamètres comptent ; TPE gagne quand le budget permet d'apprendre des essais passés) ; « et si un essai prend dix heures ? » (moins d'essais, un échantillon des données, des méthodes à fidélité multiple comme Hyperband, ou des valeurs connues de la littérature).

**Erreur qui coûte cher** : régler sur le test, ou annoncer le meilleur score de validation comme score final.

### P05.17 — « Comment votre équipe suit-elle ses expériences et ses modèles ? »

**Réponse modèle (60 s)** : « Chaque entraînement est un run MLflow, sur un serveur partagé : les métadonnées dans PostgreSQL, les artefacts dans un stockage S3. Le script enregistre automatiquement la configuration complète, en paramètres et en fichier, les métriques, et des tags : commit git, indicateur de modifications non commitées, empreinte ou version DVC des données, versions des bibliothèques. Le modèle est sauvegardé avec le run. Quand un modèle est retenu, il entre dans le registre de modèles avec un numéro de version ; on lui donne un alias, par exemple champion, et le service de prédiction charge le modèle par cet alias. Promouvoir un nouveau modèle, c'est déplacer l'alias ; revenir en arrière, c'est le remettre sur l'ancienne version. Le serveur n'est accessible que par le réseau interne ou un tunnel, et chaque service a des droits limités sur le stockage. »

**Relances probables** : « qui a le droit de promouvoir un modèle ? » (une revue, des vérifications automatiques : métriques minimales, run sans `git_dirty`, tests sur un jeu de référence) ; « et les données personnelles dans les artefacts ? » (ne pas y mettre de données brutes, des règles de conservation).

**Erreur qui coûte cher** : « on garde les modèles dans un dossier partagé avec la date dans le nom ».
