# P05 · Lab — un serveur MLflow, des entraînements configurés et une recherche Optuna (exercices P05.12 à P05.14)

| | |
|---|---|
| **Machines** | 🖥️ la VM `services` (étape B), la VM `dev` (étapes A et C à F), et ton ordinateur pour l'interface de MLflow |
| **Durée** | 3 h environ, en trois séances possibles : A et B (1 h 15), C et D (50 min), E et F (1 h) |
| **Ce qui change** | sur `services` : un réseau Docker `services`, Garage relié à ce réseau, un bucket et une clé pour MLflow, une image `trivision-mlflow:3.18.0` (1,16 Go), deux conteneurs (MLflow et sa base PostgreSQL) et un volume ; sur `dev` : trois paquets Python de plus (MLflow, Optuna, Hydra, et leurs dépendances), un bloc dans `~/.ssh/config`, une ligne dans `~/.bashrc` ; sur ton ordinateur : un bloc dans `~/.ssh/config` |
| **Prérequis** | P03 (Compose, tunnel SSH, VM `services`), P04 (Garage sur `services`, étape G) ; les katas P05.7 à P05.9 pour l'étape D, P05.10 pour l'étape E |
| **Snapshot conseillé** | de la VM `services` avant l'étape B |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération du module (2 vCPU, 8 Gio de mémoire, Python 3.13, Docker Engine 29.9.3, MLflow 3.18.0, Optuna 5.1.0, Hydra 1.3.8, scikit-learn 1.6.1). Tout ce qui dépend des graines est **déterministe** : tu dois retrouver exactement les mêmes scores, les mêmes hyperparamètres et la même empreinte des données. Les identifiants (runs, clés, buckets), les dates et les durées diffèrent ; ta VM `dev` (12 vCPU) sera plus rapide.

> ⚠️ **Une commande à la fois** — Colle les commandes une par une et lis le résultat de chacune. Si une commande affiche une erreur, arrête-toi et corrige avant de continuer.

---

## Étape A · Préparer la VM `dev` (P05.13, 15 min)

**A1. Les paquets et le module.** Dans la VM `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
uv pip install -r requirements.txt
python tools/start_module.py P05
python -c "import mlflow, optuna, hydra; print(mlflow.__version__, optuna.__version__, hydra.__version__)"
```

`requirements.txt` ajoute MLflow, Optuna et Hydra (`# P05` en commentaire), et fixe aux versions de workbookIA les paquets partagés qu'ils entraînent (FastAPI, uvicorn, pydantic, requests, tqdm).

**Résultat attendu** : une longue liste de paquets installés (MLflow en apporte plusieurs dizaines), la liste des fichiers copiés dans `mon_travail/P05_experiences/` (cinq katas, la feuille de réponses, le dossier `lab/`), puis `3.18.0 5.1.0 1.3.8`.

---

## Étape B · 🧪 La pile MLflow sur la VM `services` (P05.13, 1 h)

*Cours §5.*

```mermaid
flowchart LR
    subgraph DEV["VM dev"]
        S["train.py, sweep.py<br/>MLFLOW_TRACKING_URI=http://127.0.0.1:5001"]
    end
    PC["ton ordinateur<br/>navigateur : http://127.0.0.1:5001"]
    subgraph SRV["VM services (Docker)"]
        M["mlflow (port 5000,<br/>publié sur 127.0.0.1:5001)"]
        P[("mlflow-db<br/>PostgreSQL 18")]
        G[("garage (P04)<br/>bucket mlflow")]
        M -- "runs, paramètres, métriques" --> P
        M -- "artefacts (réseau Docker services)" --> G
    end
    S -- "tunnel SSH services-mlflow" --> M
    PC -- "tunnel SSH" --> M
```

**B1. Snapshot et kit.** Dans Proxmox : **VM 102 (`services`) → Snapshots → Take Snapshot**, nom `avant-mlflow`. Puis, **sur `dev`**, copie le kit sur `services` :

```bash
cd ~/WorkbookProdIA/mon_travail/P05_experiences/lab
scp -r mlflow services:~/
scp garage/compose.override.yaml services:~/garage/
ssh services
```

- le dossier `mlflow/` contient le `Dockerfile` du serveur, son `compose.yaml` et un modèle de fichier de secrets, `.env.example` ;
- `compose.override.yaml` va **à côté** du `compose.yaml` de Garage (P04) : Compose fusionne automatiquement un fichier de ce nom avec `compose.yaml` (cours §5).

**B2. Un réseau partagé.** MLflow (dans son propre projet Compose) doit joindre Garage (dans le sien). On crée un réseau Docker commun, puis on y rattache Garage. Sur `services` :

```bash
docker network create services
cd ~/garage
cat compose.override.yaml
docker compose up -d
docker inspect garage-garage-1 --format '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}'
```

- `docker network create services` : un réseau créé **hors** de tout fichier Compose (`external: true` dans les fichiers qui l'utilisent), donc partagé entre projets ;
- `docker compose up -d` voit que la configuration de Garage a changé (un réseau de plus) et **recrée** son conteneur ; les données sont dans des volumes, elles restent ;
- `docker inspect … --format` affiche les réseaux du conteneur (`{{range}}` parcourt la liste).

**Résultat attendu** : un long identifiant (le réseau), le contenu du fichier, puis `Container garage-garage-1 Recreate`, `Recreated`, `Starting`, `Started`, et enfin `garage_default services`.

**B3. Un bucket et une clé pour MLflow.** Une clé **propre** à MLflow, qui n'a accès qu'à son bucket : si elle fuit, tes données DVC (`trivision-data`) restent protégées (principe du moindre privilège, cours §5) :

```bash
docker compose exec garage /garage bucket create mlflow
docker compose exec garage /garage key create mlflow-server
docker compose exec garage /garage bucket allow --read --write mlflow --key mlflow-server
```

**Résultat attendu** (après les lignes `INFO … Connected to 127.0.0.1:3901` de chaque commande) : `Bucket: …` et `Created: …` ; puis la clé :

```text
Key ID:              GKba03754dea1d5b1dc2ab2154
Key name:            mlflow-server
Secret key:          (64 caractères hexadécimaux, masqués ici)
```

et enfin `RW  GKba03754dea1d5b1dc2ab2154  mlflow-server` sous `==== KEYS FOR THIS BUCKET ====` (`RW` : lecture et écriture). **Garde ce terminal ouvert** : tu as besoin de `Key ID` et `Secret key` à l'étape suivante (les tiens sont différents).

**B4. Les secrets.** Dans un second terminal sur `services` :

```bash
cd ~/mlflow
cp .env.example .env && chmod 600 .env
openssl rand -hex 16
nano .env
```

Dans `nano`, remplace les trois valeurs : `MLFLOW_DB_PASSWORD` par la chaîne que vient d'afficher `openssl`, `GARAGE_MLFLOW_KEY_ID` par le `Key ID` et `GARAGE_MLFLOW_SECRET` par le `Secret key` de l'étape B3. Enregistre (Ctrl+O, Entrée) et quitte (Ctrl+X). Compose lit ce fichier pour remplacer les `${…}` de `compose.yaml` (cours §5). Vérifie sans afficher les valeurs : `sed 's/=.*/=…/' .env` doit montrer les trois noms.

**B5. Construire et démarrer.** Lis `Dockerfile` et `compose.yaml` (leurs commentaires expliquent chaque instruction nouvelle), puis :

```bash
docker compose up -d --build --wait
docker compose ps --format "table {{.Name}}\t{{.Status}}\t{{.Ports}}"
docker compose logs mlflow | grep -E "Creating initial|Security middleware|startup complete"
curl -s http://127.0.0.1:5001/health; echo
curl -s http://127.0.0.1:5001/version; echo
```

- `--build` construit l'image `trivision-mlflow:3.18.0` (1 à 3 minutes la première fois : MLflow et ses dépendances) ; `--wait` attend que les deux services soient en bonne santé (leur `healthcheck`) ;
- `/health` et `/version` sont deux adresses de l'API de MLflow (*Application Programming Interface* : les adresses qu'un programme appelle, par opposition aux pages de l'interface web), faites pour ces vérifications.

**Résultat attendu** (après le journal de construction ; environ 45 s d'attente à la génération, le temps que les quatre processus du serveur démarrent ; le message `Security middleware` est expliqué au cours §5) :

```text
 Container mlflow-mlflow-db-1 Healthy 
 Container mlflow-mlflow-1 Healthy 
NAME                 STATUS                    PORTS
mlflow-mlflow-1      Up 45 seconds (healthy)   127.0.0.1:5001->5000/tcp
mlflow-mlflow-db-1   Up 48 seconds (healthy)   5432/tcp
mlflow-1  | … INFO mlflow.store.db.utils: Creating initial MLflow database tables...
mlflow-1  | [MLflow] Security middleware enabled with default settings (localhost-only). To allow connections from other hosts, use --host 0.0.0.0 and configure --allowed-hosts and --cors-allowed-origins.
mlflow-1  | … INFO:     Application startup complete.
OK
3.18.0
```

(`Application startup complete` apparaît quatre fois : une par processus du serveur.) `docker images trivision-mlflow` doit afficher environ `1.16GB`. `exit` pour revenir sur `dev`.

> ⚠️ **`ModuleNotFoundError: No module named 'psycopg'`** dans `docker compose logs mlflow`, et un conteneur qui redémarre en boucle — L'image n'a pas le pilote PostgreSQL que SQLAlchemy 2.1 utilise pour une adresse `postgresql://` (psycopg, version 3). C'est ce qui arrive avec l'image officielle `ghcr.io/mlflow/mlflow:v3.18.0`, ou avec `psycopg2-binary` à la place de `psycopg[binary]` dans le `Dockerfile`.

**B6. Les tunnels.** Sur **`dev`**, ajoute à `~/.ssh/config` un bloc réservé au tunnel (comme `services-registry` en P03 et `services-s3` en P04) :

```text
Host services-mlflow
    HostName 192.168.1.51
    User ml
    IdentityFile ~/.ssh/id_ed25519
    LocalForward 127.0.0.1:5001 127.0.0.1:5001
    ExitOnForwardFailure yes
```

```bash
ssh -fN services-mlflow
curl -s http://127.0.0.1:5001/health; echo
echo 'export MLFLOW_TRACKING_URI=http://127.0.0.1:5001' >> ~/.bashrc
source ~/.bashrc
echo $MLFLOW_TRACKING_URI
```

`MLFLOW_TRACKING_URI` est la variable d'environnement que MLflow lit pour savoir où envoyer les runs ; l'écrire dans `~/.bashrc` la définit dans chaque nouveau terminal. **Résultat attendu** : `OK`, puis `http://127.0.0.1:5001`.

Sur **ton ordinateur**, ajoute le même bloc à ton `~/.ssh/config` (là où se trouve déjà `Host services`, P03 étape G2), lance `ssh -fN services-mlflow` (sous Windows, `ssh -N services-mlflow` dans un terminal que tu laisses ouvert), puis ouvre **http://127.0.0.1:5001** dans ton navigateur. **Résultat attendu** : l'interface de MLflow, avec une expérience `Default`, vide.

**Vérifier** : la protection contre les hôtes inconnus (cours §5). Depuis `dev`, la même requête de l'API (la liste des expériences), d'abord avec un faux en-tête `Host`, puis sans :

```bash
curl -s -H "Host: evil.example.com" "http://127.0.0.1:5001/api/2.0/mlflow/experiments/search?max_results=10"; echo
curl -s "http://127.0.0.1:5001/api/2.0/mlflow/experiments/search?max_results=10"; echo
```

- `-H "Host: …"` remplace l'en-tête `Host` que `curl` enverrait (`127.0.0.1:5001`) par celui d'un site étranger, comme le ferait une page malveillante ;
- `?max_results=10` est un paramètre de la requête (au plus 10 expériences) : sans lui, MLflow refuse la requête.

**Résultat attendu** : `Invalid Host header - possible DNS rebinding attack detected` pour la première ; pour la seconde, la liste des expériences au format JSON (*JavaScript Object Notation*, un format de texte pour les données structurées) :

```text
{
  "experiments": [
    {
      "experiment_id": "0",
      "name": "Default",
      "artifact_location": "mlflow-artifacts:/0",
      …
```

---

## Étape C · 🔮 La graine, à elle seule (P05.12, 15 min)

*Cours §2 et §6.*

**C1. 🔮 Prédis.** Une forêt aléatoire de 100 arbres, sur les chiffres manuscrits (cours §1). Deux expériences de 20 runs chacune : 1) un découpage entraînement et test **fixe**, et seule la graine de la forêt change (`random_state`, de 0 à 19) ; 2) une forêt **fixe**, et seule la graine du découpage change. Écris dans ta feuille (P05.12), pour chacune, ta prédiction de l'écart entre la meilleure et la pire accuracy de test : a) moins de 0,1 point ; b) de 0,1 à 0,5 point ; c) de 0,5 à 2 points ; d) plus de 2 points (un point = 0,01 d'accuracy) ; et laquelle des deux variera le plus. **Ne lis la suite qu'après.**

**C2. Mesurer.** Lis `seed_spread.py`, puis :

```bash
cd ~/WorkbookProdIA/mon_travail/P05_experiences/lab
python seed_spread.py
```

<details>
<summary><b>Résultat attendu</b> (ouvre après avoir écrit ta prédiction)</summary>

```text
model seed only   min 0.9644  max 0.9822  gap 1.78 pts  std 0.45 pts
split seed only   min 0.9622  max 0.9889  gap 2.67 pts  std 0.65 pts
(10.8 s)
```

</details>

Compare à ta prédiction. La seconde ligne garde la forêt fixe et change le découpage : l'écart est plus grand encore. Retiens l'ordre de grandeur : sur ce jeu de données, une « amélioration » d'un point obtenue en changeant un hyperparamètre, mesurée avec une seule graine, peut n'être que du hasard (cours §6).

---

## Étape D · Configurer avec Hydra, suivre avec MLflow (P05.13, 35 min)

*Cours §3 à §5 · Il te faut les katas P05.7, P05.8 et P05.9 réussis : `python -m pytest modules/P05_experiences/tests/test_seeds.py modules/P05_experiences/tests/test_config.py modules/P05_experiences/tests/test_tracking.py -q`.*

**D1. Un premier run.** Lis `conf/config.yaml`, `conf/model/forest.yaml`, `common.py` et `train.py`. Le script valide la configuration avec **tes** dataclasses (P05.8), fixe les graines avec **ton** `seed_everything` (P05.7), mesure l'accuracy en validation croisée sur la partie entraînement (le test reste de côté), et enregistre tout avec **ton** `log_training_run` (P05.9), avec en tags l'empreinte des données, le commit git et les versions.

Le tag `git_dirty` vaut `true` dès que `git status --porcelain` liste quelque chose dans le dépôt, fichiers non suivis compris (cours §3) : or tes katas et le kit du lab, copiés par `start_module.py`, n'ont encore jamais été commités. **Commite-les d'abord**, sinon le commit noté dans le run ne contient pas le code qui a tourné :

```bash
cd ~/WorkbookProdIA
git add mon_travail/P05_experiences
git commit -m "P05: katas et kit du lab"
git status --short
cd mon_travail/P05_experiences/lab
python train.py
```

`git status --short` ne doit rien afficher ; s'il liste un fichier ailleurs dans le dépôt, commite-le aussi (ou mets-le de côté) avant de lancer `train.py`.

**Résultat attendu** (après les lignes du commit) :

```text
… INFO mlflow.tracking.fluent: Experiment with name 'p05-train' does not exist. Creating a new experiment.
… WARNING mlflow.utils.environment: Failed to resolve installed pip version. ``pip`` will be added to conda.yaml environment spec without a version specifier.
🏃 View run forest-100-seed0 at: http://127.0.0.1:5001/#/experiments/1/runs/97f015eec3844236b2501dff8198e719
🧪 View experiment at: http://127.0.0.1:5001/#/experiments/1
run 97f015eec3844236b2501dff8198e719: cv_accuracy 0.9762 ± 0.0087
```

(L'avertissement `pip` vient de l'environnement créé par uv, sans `pip` : MLflow note les versions des paquets pour pouvoir recréer l'environnement du modèle, et ne trouve pas celle de `pip`. Il est sans conséquence ici.) Dans ton navigateur, ouvre l'expérience `p05-train`, puis le run : l'onglet **Overview** montre les paramètres (`model.n_estimators`, `seed`…), les métriques et les tags (`data_sha256`, `git_commit`, `git_dirty`, les versions) ; l'onglet **Artifacts** contient `config.yaml`, et le modèle apparaît dans la liste des modèles journalisés (*logged models*) du run (il n'est pas inscrit au registre : ce sera l'étape E).

**D2. Surcharger, composer.**

```bash
python train.py model.n_estimators=300 seed=1
python train.py model=forest_fast
ls outputs/*/
cat outputs/*/*/.hydra/overrides.yaml
```

- `model.n_estimators=300 seed=1` : deux **surcharges** (cours §4), sans toucher aux fichiers ;
- `model=forest_fast` : un autre fichier du **groupe** `model` (`conf/model/forest_fast.yaml`) ;
- Hydra crée un dossier par exécution, `outputs/<date>/<heure>/`, avec un journal (`train.log`) et, dans `.hydra/`, la configuration finale (`config.yaml`), les surcharges reçues (`overrides.yaml`) et les réglages de Hydra lui-même (`hydra.yaml`). Ici, `train.log` reste **vide** : Hydra y recopie les messages du module `logging` de Python, et `train.py` se contente de `print`.

**Résultat attendu** : `run …: cv_accuracy 0.9777 ± 0.0052`, puis `run …: cv_accuracy 0.9547 ± 0.0055`, trois dossiers d'heures (`13-59-16`, `13-59-34`, `13-59-48` à la génération), et trois fichiers de surcharges : `[]` (aucune, pour le run de l'étape D1), puis `- model.n_estimators=300` et `- seed=1`, puis `- model=forest_fast`. (`outputs/` est ignoré par git : règle du `.gitignore` du workbook.)

**D3. Un balayage.**

```bash
python train.py -m model.n_estimators=50,100,200
```

`-m` (*multirun*) lance une exécution par combinaison des valeurs données. **Résultat attendu** :

```text
[… ][HYDRA] Launching 3 jobs locally
[… ][HYDRA] 	#0 : model.n_estimators=50
run 095163d98bca44aebc3b4b60588fd3c7: cv_accuracy 0.9673 ± 0.0132
[… ][HYDRA] 	#1 : model.n_estimators=100
run 5b20dc937be4478e86942a557f50a163: cv_accuracy 0.9762 ± 0.0087
[… ][HYDRA] 	#2 : model.n_estimators=200
run a78390d55ac942389c1e7d80e20be262: cv_accuracy 0.9770 ± 0.0104
```

Le run à 100 arbres redonne **exactement** le 0.9762 de l'étape D1 : même configuration, mêmes graines, même résultat. Les dossiers vont cette fois dans `multirun/<date>/<heure>/0`, `1`, `2`.

**D4. Les erreurs de configuration.** Essaie une faute de frappe, puis une valeur absurde :

```bash
python train.py model.n_estimator=10
python train.py model.n_estimators=0
```

**Résultat attendu** : pour la première, Hydra refuse une clé qui n'existe pas :

```text
Could not override 'model.n_estimator'.
To append to your config use +model.n_estimator=10
Key 'n_estimator' is not in struct
    full_key: model.n_estimator
    object_type=dict
```

Pour la seconde, Hydra laisse passer (0 est un entier), mais **tes** dataclasses l'arrêtent : `ValueError: model.n_estimators must be >= 1, got 0`. Aucune des deux ne crée de run.

**D5. Interroger MLflow depuis Python.** Les runs se lisent aussi par programme. Lance `python` dans le dossier `lab` (celui de `train.py`), puis colle les lignes :

```python
import mlflow

runs = mlflow.search_runs(experiment_names=["p05-train"], order_by=["metrics.cv_accuracy DESC"])
print(
    runs[
        ["tags.mlflow.runName", "params.model.n_estimators", "params.seed", "metrics.cv_accuracy"]
    ].to_string(index=False)
)
```

**Résultat attendu** :

```text
tags.mlflow.runName params.model.n_estimators params.seed  metrics.cv_accuracy
   forest-300-seed1                       300           1             0.977728
   forest-200-seed0                       200           0             0.976979
   forest-100-seed0                       100           0             0.976241
   forest-100-seed0                       100           0             0.976241
    forest-50-seed0                        50           0             0.967330
    forest-20-seed0                        20           0             0.954713
```

`search_runs` renvoie un `DataFrame` pandas, une ligne par run, avec des colonnes `params.…`, `metrics.…` et `tags.…`. Note que le premier run diffère du troisième par **deux** choses (le nombre d'arbres et la graine) : le comparer ne dit pas ce qui a joué (cours §6).

---

## Étape E · 🧪 Une recherche Optuna, analysée dans MLflow (P05.14, 45 min)

*Cours §5 et §6 · Il te faut le kata P05.10 réussi.*

**E1. Lancer la recherche.** Lis `sweep.py`. Il découpe les données (le test est mis de côté), lance 30 trials Optuna avec l'échantillonneur TPE et l'élagage médian, enregistre **un run parent** pour la recherche et **un run enfant** par trial, calcule l'importance des hyperparamètres, puis entraîne le modèle final avec les meilleurs hyperparamètres, l'évalue **une seule fois** sur le test, l'inscrit au registre de modèles sous le nom `trivision-digits` et pose l'alias `champion` sur cette version :

```bash
python sweep.py
```

**Résultat attendu** (un peu plus d'une minute à la génération ; entre les lignes ci-dessous, 31 paires de lignes `🏃 View run … at: …` et `🧪 View experiment at: …`, une par run fermé, et l'avertissement `pip` de l'étape D1) :

```text
… INFO mlflow.tracking.fluent: Experiment with name 'p05-sweep' does not exist. Creating a new experiment.
Successfully registered model 'trivision-digits'.
… INFO mlflow.store.model_registry.abstract_store: Waiting up to 300 seconds for model version to finish creation. Model name: trivision-digits, version 1
Created version '1' of model 'trivision-digits'.
30 trials (4 pruned) in 76 s
best cv_accuracy 0.9792 with {'n_estimators': 250, 'max_depth': 14, 'min_samples_leaf': 1, 'max_features': 'log2'}
importances: {'min_samples_leaf': 0.55, 'n_estimators': 0.32, 'max_depth': 0.07, 'max_features': 0.06}
test_accuracy of the final model: 0.9733
registered: trivision-digits version 1, alias champion
```

**E2. Analyser dans l'interface.** Dans ton navigateur, expérience `p05-sweep` :
- le run parent `sweep-tpe-30` porte les paramètres de la recherche, les `best.*`, les importances et `test_accuracy` ; dépliant le parent, tu vois ses 30 runs enfants (`trial-000` à `trial-029`) ;
- les 4 trials élagués ont le statut **Killed** et le tag `optuna_state = PRUNED` ;
- sélectionne les runs enfants terminés, puis **Compare** : le graphique en **coordonnées parallèles** (*parallel coordinates*) trace une ligne par trial, à travers un axe par hyperparamètre et un axe pour `cv_accuracy`. Repère où passent les meilleures lignes sur l'axe `min_samples_leaf`.

Réponds dans ta feuille (P05.14) : quel hyperparamètre semble compter le plus, et l'importance calculée par Optuna le confirme-t-elle ? Pourquoi `test_accuracy` (0,9733) est-elle **plus basse** que `best cv_accuracy` (0,9792) ?

**E3. Le registre.** Onglet **Models** : le modèle `trivision-digits`, sa version 1 et son alias `@champion`. Charge-le depuis `dev`, **par son alias**, comme le fera le service du module P06 (dans `python` lancé depuis le dossier `lab`, pour que `from common import …` trouve `common.py`) :

```python
import mlflow
from common import load_data, split

X, y = load_data()
_, X_test, _, y_test = split(X, y, test_size=0.25, seed=0)
model = mlflow.sklearn.load_model("models:/trivision-digits@champion")
print(type(model).__name__, model.predict(X_test[:10]), y_test[:10])
```

**Résultat attendu** : `RandomForestClassifier [2 0 4 9 4 1 2 4 6 7] [2 0 4 9 4 1 2 4 6 7]` (et une barre `Downloading artifacts`).

**E4. Relancer.** `python sweep.py` une seconde fois. **Résultat attendu** : exactement les mêmes trials élagués, le même meilleur score, les mêmes hyperparamètres et la même `test_accuracy` ; le modèle devient la version 2, et l'alias `champion` se déplace sur elle. La recherche elle-même est reproductible, parce que l'échantillonneur, les folds et les forêts ont une graine, et que les trials s'exécutent un par un (cours §6).

**Mode complet (facultatif).** `python sweep.py --trials 100` lance 100 trials au lieu de 30 : 4 min 23 s à la génération (2 vCPU), 5 trials élagués, et **le même** meilleur essai (0,9792, `test_accuracy` 0,9733) : les 70 trials de plus n'ont rien trouvé de mieux. Il inscrit une version de plus de `trivision-digits` et y déplace l'alias `champion`.

---

## Étape F · Reproduire un run (P05.14, 15 min)

*Cours §3.*

**F1. Rejouer.** `reproduce.py` relit un run dans MLflow, compare ce qui a été enregistré (empreinte des données, commit, versions) avec l'état actuel, retélécharge `config.yaml`, la relit avec ton `load_config` (P05.8), et recalcule le score. Avec l'identifiant de ton run de l'étape D1 (dans l'interface, ou la sortie de `train.py`) :

```bash
python reproduce.py 97f015eec3844236b2501dff8198e719
```

**Résultat attendu** (après une barre `Downloading artifacts`) :

```text
data_sha256      1769f08a937ec155 same
git_commit       e2cbf82aebf6dd89 same
git_dirty        false            same
python_version   3.13.18          same
numpy_version    2.1.3            same
sklearn_version  1.6.1            same
cv_accuracy recorded 0.976241, recomputed 0.976241: identical
```

L'empreinte complète des données vaut `1769f08a937ec15531233d442f3c54d556a9de4c278c0d65b24830b3e8121212` : tu dois retrouver exactement celle-ci. Ton commit et ta version de Python diffèrent de ceux de la génération ; ce qui compte, c'est `same` à droite : chaque ligne compare ce qu'a noté **le run** à l'état **actuel** de ta VM et de ton dépôt. Si tu as commité ou modifié un fichier depuis l'étape D1 (ta feuille de réponses à l'étape E2, par exemple), `git_commit` ou `git_dirty` affichent `DIFFERENT (recorded …)` : ce n'est pas grave ici (ta feuille ne change pas le calcul), et c'est justement la limite de ces tags : ils disent « quelque chose a changé », pas quoi. La dernière ligne, elle, doit dire `identical`.

**F2. Un changement non commité.** Ajoute une ligne de commentaire dans ton kata `katas/config.py`, **sans commiter**, puis relance `python train.py` et `python reproduce.py` avec l'identifiant de ce nouveau run. **Résultat attendu** : le tag `git_dirty` du nouveau run vaut `true` ; le commit enregistré ne suffit plus à retrouver le code exact. `reproduce.py` affiche pourtant `git_dirty  true  same` : il compare au présent (ta copie est toujours modifiée), pas à un état propre, et le contenu de ta modification n'est enregistré nulle part. Retire ensuite la ligne (ou commite-la), et explique dans ta feuille pourquoi une équipe refuse souvent d'inscrire au registre (et de mettre en production) un modèle venu d'un run `git_dirty = true`.

---

## Récapitulatif et nettoyage

À la fin du lab :
- un serveur MLflow 3.18 tourne sur `services`, avec ses métadonnées dans PostgreSQL et ses artefacts dans Garage, joignable par tunnel SSH seulement ;
- chaque entraînement de `train.py` y est enregistré avec sa configuration, ses métriques, son modèle, l'empreinte des données, le commit et les versions ;
- une recherche Optuna reproductible a choisi les hyperparamètres d'une forêt, dont le modèle final est dans le registre sous l'alias `champion`.

**Nettoyage** (sur `dev`) :

```bash
pkill -f "ssh -fN services-mlflow"
rm -rf ~/WorkbookProdIA/mon_travail/P05_experiences/lab/outputs ~/WorkbookProdIA/mon_travail/P05_experiences/lab/multirun
```

**Garde** la pile MLflow sur `services` : le module P06 sert le modèle `trivision-digits@champion`, et le projet PJ1 y suit ses entraînements. Rouvre le tunnel avec `ssh -fN services-mlflow` quand tu en as besoin. Supprime le snapshot `avant-mlflow` quand tout fonctionne.
