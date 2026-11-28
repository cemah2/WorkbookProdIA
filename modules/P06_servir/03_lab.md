# P06 · Lab — l'API du modèle de chiffres, de la VM `dev` à la VM `services` (exercices P06.13 et P06.14)

| | |
|---|---|
| **Machines** | 🖥️ la VM `dev` (étapes A à E), la VM `services` (étape F), et ton ordinateur pour la documentation de l'API (étape B5) |
| **Durée** | 3 h environ, en trois séances possibles : A, B et C (1 h), D et E (1 h 05), F (55 min) |
| **Ce qui change** | sur `dev` : trois petits paquets Python (httpx2 et ses dépendances), l'outil locust (installé à part par uv), un dossier `model/` de 17 Mo, une image Docker `trivision-api` par version du modèle (511 Mo, couches communes partagées), un bloc dans `~/.ssh/config` ; dans MLflow : l'alias `champion` déplacé puis remis (étape F4) ; sur `services` : un dossier `~/trivision-api` et un conteneur (environ 340 Mio de mémoire) |
| **Prérequis** | P03 (registre privé sur `services` et tunnel `services-registry`, étape G), P05 (serveur MLflow sur `services`, tunnel `services-mlflow`, modèle `trivision-digits` avec l'alias `champion`, étapes B et E) ; les katas P06.7 et P06.10 pour l'étape B, P06.9 pour l'étape C |
| **Snapshot conseillé** | aucun : rien de risqué pour le système (le pare-feu et les services existants ne changent pas) |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération du module (2 vCPU, 8 Gio de mémoire, Python 3.13, Docker Engine 29.9.3, FastAPI 0.141.1, uvicorn 0.53.0 sur la VM et 0.55.0 dans l'image, locust 2.47.0). Elle n'a ni Proxmox ni plusieurs VM : le serveur MLflow y était remplacé par un stockage local, et la VM `services` par le même Docker. Les prédictions, les versions, les tailles de fichiers et d'images doivent se retrouver ; les latences et les débits dépendent de la machine (ta VM `dev` a des cœurs plus rapides) : compare les **rapports** entre tes mesures (1 image contre 100, 1 worker contre 2), pas les valeurs.

> ⚠️ **Une commande à la fois** — Colle les commandes une par une et lis le résultat de chacune. Si une commande affiche une erreur, arrête-toi et corrige avant de continuer.

```mermaid
flowchart LR
    subgraph SRV["VM services (Docker)"]
        M["MLflow (P05)<br/>registre de modèles"]
        R[("registre d'images (P03)<br/>localhost:5000")]
        A["trivision-api<br/>127.0.0.1:8000"]
        R -- "docker compose pull" --> A
    end
    subgraph DEV["VM dev"]
        E["export_model.py<br/>→ model/"]
        B["docker build<br/>trivision-api:digits-vN"]
        C["curl, bench_latency.py,<br/>locust"]
        E --> B
    end
    M -- "tunnel services-mlflow (5001)" --> E
    B -- "tunnel services-registry (5000) : docker push" --> R
    C -- "tunnel services-api (8001)" --> A
```

---

## Étape A · Préparer la VM `dev` (P06.13, 15 min)

**A1. Les paquets et le module.** Dans la VM `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
uv pip install -r requirements.txt
python tools/start_module.py P06
python -c "import fastapi, httpx2, skops; print(fastapi.__version__, httpx2.__version__, skops.__version__)"
```

`requirements.txt` ajoute `httpx2` (le client HTTP dont se sert `TestClient`, cours §4), et fige `skops` et `joblib` (cours §1), déjà installés avec MLflow et scikit-learn. **Résultat attendu** : trois paquets installés (`httpcore2`, `httpx2` et `truststore`), la liste des fichiers copiés dans `mon_travail/P06_servir/` (six katas, la feuille de réponses, le dossier `lab/`), puis `0.141.1 2.16.2 0.16.0`.

**A2. locust, à part.** L'outil de test de charge (cours §5) s'installe comme un outil indépendant, avec son propre environnement Python, comme DVC en P04 :

```bash
uv tool install --python 3.13 locust==2.47.0
locust --version
```

Pourquoi à part : locust 2.47.0 exige une version de `requests` plus récente que celle du workbook (figée sur workbookIA, BIBLE §5). L'installer dans l'environnement du workbook mettrait `requests` à jour en silence ; l'ajouter à `requirements.txt` est refusé par uv (extrait ; la mise en page dépend de la version d'uv) : `Because locust==2.47.0 depends on requests>=2.33.1 and you require locust==2.47.0, we can conclude that you require requests>=2.33.1. And because you require requests==2.32.4, we can conclude that your requirements are unsatisfiable.` **Résultat attendu** : `locust 2.47.0 from /home/ml/.local/share/uv/tools/locust/… (Python 3.13.…)`.

**A3. Le serveur MLflow.** Le modèle à servir est dans le registre de P05. Rouvre le tunnel et vérifie (P05, étape B6) :

```bash
ssh -fN services-mlflow
curl -s http://127.0.0.1:5001/health; echo
echo $MLFLOW_TRACKING_URI
```

**Résultat attendu** : `OK`, puis `http://127.0.0.1:5001`. Si le tunnel est déjà ouvert, `ssh` répond `bind [127.0.0.1]:5001: Address already in use` : ce n'est pas grave, le `curl` doit quand même répondre `OK`.

---

## Étape B · L'API sur la VM `dev` (P06.13, 30 min)

*Cours §1 à §4 · Il te faut les katas P06.7 et P06.10 réussis : `python -m pytest modules/P06_servir/tests/test_predict_api.py modules/P06_servir/tests/test_startup.py -q`.*

**B1. Exporter le modèle du registre.** Lis `export_model.py`, puis :

```bash
cd ~/WorkbookProdIA/mon_travail/P06_servir/lab
python export_model.py
cat model/version.json
```

Le script demande au registre quelle version porte l'alias `champion`, télécharge **cette version** (par son numéro, pas par l'alias, qui pourrait bouger entre les deux appels) dans `model/`, et y ajoute `version.json`. **Résultat attendu** (après une barre de progression `Downloading artifacts: 100%|…| 7/7` ; le numéro de version est celui de ton registre : 2 si tu as lancé deux fois `sweep.py` en P05) :

```text
trivision-digits@champion = version 2 (run dffdcbba16b146ec9d2ca88a2639b47b)
exported to model/: MLmodel, conda.yaml, input_example.json, model.skops, python_env.yaml, requirements.txt, serving_input_example.json, version.json
```

puis le contenu de `version.json` (nom, version, alias, identifiant du run). `model.skops` pèse 17 Mo : il n'est **pas** versionné (le `.gitignore` du workbook exclut `mon_travail/*/lab/model/`). `MLmodel` est la fiche du modèle écrite par MLflow : `cat model/MLmodel` montre, entre autres, `serialization_format: skops`, `sklearn_version: 1.6.1` et `skops_trusted_types: - sklearn.tree._tree.Tree`, que lit `model_loader.py`. Les autres fichiers servent à recréer l'environnement d'entraînement (`conda.yaml`, `python_env.yaml`, `requirements.txt` : les paquets et leurs versions) et à montrer des exemples d'entrée (`input_example.json`, `serving_input_example.json`) ; l'API n'en a pas besoin.

**B2. Des images de test.** `python samples.py` écrit `samples.json` : les 450 images de test de P05 (même découpage, même graine) et leurs étiquettes, que liront les clients des étapes suivantes. **Résultat attendu** : `samples.json: 450 images of 64 pixels`.

**B3. Démarrer l'API.** Lis `model_loader.py` et `serve.py` : ils assemblent **tes** katas (l'application de P06.10, qui charge le modèle au démarrage, et le routeur de P06.7). Dans un **second terminal** sur `dev` :

```bash
cd ~/WorkbookProdIA/mon_travail/P06_servir/lab
source ~/WorkbookProdIA/.venv/bin/activate
uvicorn serve:app --host 127.0.0.1 --port 8000
```

- `serve:app` : l'objet `app` du fichier `serve.py` ;
- `--host 127.0.0.1` : écouter sur la boucle locale de `dev` seulement (personne d'autre ne peut joindre l'API) ; `--port 8000` : le port d'écoute.

**Résultat attendu** : le serveur ne rend pas la main (laisse ce terminal ouvert) et affiche :

```text
INFO:     Started server process [2544]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Entre `Waiting for application startup` et `Application startup complete`, ta fonction *lifespan* (P06.10) a chargé le modèle : environ 0,2 s.

**B4. L'interroger.** Dans le **premier** terminal :

```bash
curl -i -s http://127.0.0.1:8000/health; echo
python -c "import json; print(json.dumps({'images': json.load(open('samples.json'))['images'][:2]}))" \
  | curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @-; echo
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"images": [[1, 2, 3]]}'; echo
curl -s -i http://127.0.0.1:8000/predict; echo
```

- `curl -i` affiche aussi la ligne de statut et les en-têtes de la réponse (cours §2) ;
- la deuxième commande fabrique le corps JSON des deux premières images de test avec Python, et le passe à `curl` par un tube : `-d @-` lit le corps sur l'entrée standard ; `-X POST` choisit la méthode, `-H` ajoute l'en-tête qui dit que le corps est du JSON ;
- la troisième envoie une image de 3 pixels ; la quatrième fait un `GET` sur `/predict`.

**Résultat attendu** :

```text
HTTP/1.1 200 OK
date: Sat, 28 Nov 2026 15:32:22 GMT
server: uvicorn
content-length: 52
content-type: application/json

{"status":"ok","model_version":"trivision-digits/2"}
{"predictions":[2,0],"model_version":"trivision-digits/2"}
{"detail":[{"type":"too_short","loc":["body","images",0],"msg":"List should have at least 64 items after validation, not 3","input":[1,2,3],"ctx":{"field_type":"List","min_length":64,"actual_length":3}}]}
HTTP/1.1 405 Method Not Allowed
date: Sat, 28 Nov 2026 15:32:22 GMT
server: uvicorn
allow: POST
content-length: 31
content-type: application/json

{"detail":"Method Not Allowed"}
```

Les deux premières images de test sont un 2 et un 0 (`python -c "import json; print(json.load(open('samples.json'))['labels'][:2])"` affiche `[2, 0]`). L'image de 3 pixels est refusée par **ton schéma** avant d'atteindre le modèle (code 422, cours §3) ; le `GET` reçoit 405 et l'en-tête `allow: POST`. Dans le second terminal, uvicorn note chaque requête : `"POST /predict HTTP/1.1" 200 OK`, `422 Unprocessable Content`, `405 Method Not Allowed`.

**B5. La documentation de l'API.** FastAPI la génère à partir de tes schémas (cours §3). Pour la voir dans ton navigateur, ouvre un tunnel **depuis ton ordinateur** vers le port 8000 de `dev` :

```bash
ssh -N -L 8000:127.0.0.1:8000 dev
```

`-L 8000:127.0.0.1:8000` : le port 8000 de ton ordinateur mène au port 8000 de `dev` (comme `LocalForward` en P01) ; `-N` : pas de commande, seulement le tunnel ; le terminal reste occupé (Ctrl+C pour fermer). Ouvre **http://127.0.0.1:8000/docs**. **Résultat attendu** : la page *Swagger UI* de « TriVision digits », avec `GET /health` et `POST /predict` ; déplie `POST /predict`, puis **Schemas → PredictRequest** : les contraintes de ton schéma y sont (`[1…100] items`, `[64…64] items`, `>= 0`, `<= 16`). **Try it out** permet d'envoyer une requête depuis la page. La même description, en JSON, est à l'adresse `/openapi.json`.

---

## Étape C · 📏 La latence, une requête après l'autre (P06.14, 15 min)

*Cours §5 et §6 · Il te faut le kata P06.9 réussi.*

**C1. Une image par requête.** Lis `bench_latency.py` : il envoie 300 requêtes d'une image, l'une après l'autre, mesure chaque latence et les résume avec **ton** `summarize` (P06.9). L'API de l'étape B tourne toujours :

```bash
python bench_latency.py
```

**Résultat attendu** (machine de génération) :

```text
300 requests of 1 image(s), one after the other, in 3.8 s
p50 11.8 ms  p95 16.5 ms  p99 26.7 ms  max 33.8 ms  mean 12.7 ms
throughput 78.9 requests/s = 79 images/s
```

La moitié des requêtes répond en moins de 11,8 ms, 1 % prend plus de 26,7 ms : la « queue » de la distribution (cours §5).

**C2. Cent images par requête.**

```bash
python bench_latency.py --batch 100 --requests 30
```

**Résultat attendu** :

```text
30 requests of 100 image(s), one after the other, in 0.6 s
p50 20.8 ms  p95 29.2 ms  p99 31.8 ms  max 32.7 ms  mean 20.3 ms
throughput 49.2 requests/s = 4921 images/s
```

Cent fois plus d'images, moins de deux fois plus de temps : 0,21 ms par image au lieu de 11,8. L'essentiel du coût d'une requête d'une image est fixe (HTTP, validation, et surtout le passage dans les 250 arbres de la forêt, qui coûte presque autant pour 1 image que pour 100). Note ces deux lignes dans ta feuille (P06.14), puis **arrête l'API** : Ctrl+C dans le second terminal (`Shutting down`, `Application shutdown complete`).

---

## Étape D · L'image Docker (P06.13, 25 min)

*Cours §4.*

**D1. Lire.** Ouvre `lab/Dockerfile`, `lab/Dockerfile.dockerignore`, `lab/requirements-api.in` et `lab/requirements-api.txt`. Cinq choses nouvelles par rapport à P03 :
- le **contexte** de construction est le dossier parent, `mon_travail/P06_servir`, pour que l'image puisse recevoir tes katas (`katas/`) et le kit (`lab/`) ; `-f lab/Dockerfile` dit où est le `Dockerfile` ;
- `Dockerfile.dockerignore` est un fichier d'exclusion **propre à ce Dockerfile** (BuildKit le lit quand il porte le nom du Dockerfile suivi de `.dockerignore`) : `*` exclut tout, puis chaque `!…` réinclut un fichier dont l'image a besoin ;
- le modèle est **dans** l'image (`COPY lab/model/ ./model/`) : une image = une version du modèle, écrite dans son étiquette (`digits-v2`) ;
- `requirements-api.in` liste les dépendances directes de l'API, aux versions du workbook sauf uvicorn 0.55.0 (cours §5, piège des workers) ; `requirements-api.txt` en est la version **complète**, dépendances des dépendances comprises, toutes figées, produite par `uv pip compile requirements-api.in -o requirements-api.txt --python-version 3.13` (une commande d'uv qui résout les dépendances et écrit la liste exacte, comme le fait `uv lock` en P02) : c'est elle que l'image installe ;
- `RUN --mount=from=ghcr.io/astral-sh/uv:0.13.10,source=/uv,target=/bin/uv …` emprunte le programme `uv` à son image officielle **le temps de cette seule commande** : uv installe les paquets, puis disparaît, sans alourdir l'image (le même effet qu'une construction en plusieurs étapes, P03).

**D2. Construire.** Remplace `2` par **ta** version (celle de l'étape B1) :

```bash
cd ~/WorkbookProdIA/mon_travail/P06_servir
docker build -f lab/Dockerfile -t trivision-api:digits-v2 .
docker images trivision-api
```

**Résultat attendu** : le journal de construction (une vingtaine de secondes la première fois), avec `transferring context: 17.36MB` (le modèle, et rien d'autre de lourd : le fichier d'exclusion a fait son travail), puis :

```text
IMAGE                     ID             DISK USAGE   CONTENT SIZE   EXTRA
trivision-api:digits-v2   7ea46b011650        511MB          116MB
```

`DISK USAGE` est la place occupée sur le disque, une fois l'image décompressée (511 Mo, contre 1,16 Go pour celle de MLflow en P05 : ni MLflow ni Jupyter dedans) ; `CONTENT SIZE` est la taille compressée des couches, celle qui voyage vers le registre. L'identifiant diffère chez toi.

**D3. Essayer l'image sur `dev`.**

```bash
docker run -d --rm --name api-test -p 127.0.0.1:8000:8000 -e WEB_CONCURRENCY=2 trivision-api:digits-v2
sleep 10
docker logs api-test
curl -s http://127.0.0.1:8000/health; echo
docker stop api-test
```

- `-e WEB_CONCURRENCY=2` : la variable d'environnement que lit uvicorn pour son nombre de workers (cours §5) ;
- `sleep 10` : laisse aux deux workers le temps de démarrer et de charger chacun le modèle.

**Résultat attendu** : l'identifiant du conteneur (une longue suite hexadécimale, affichée par `docker run -d`), puis un processus parent et **deux** processus serveurs, chacun avec son démarrage, la réponse de `/health`, et enfin `api-test`, le nom du conteneur arrêté :

```text
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started parent process [1]
INFO:     Started server process [8]
INFO:     Waiting for application startup.
INFO:     Started server process [9]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Application startup complete.
{"status":"ok","model_version":"trivision-digits/2"}
```

---

## Étape E · 📏 🔮 Le débit selon le nombre de workers (P06.14, 40 min)

*Cours §5 et §6.*

**E1. 🔮 Prédis.** L'image de l'étape D tourne sur **2 cœurs** seulement (`--cpuset-cpus 0,1`) ; locust simule **16 utilisateurs** qui envoient chacun une image, puis la suivante dès la réponse reçue, pendant 30 s. Écris dans ta feuille (P06.14), avant de mesurer :
- en passant de 1 à 2 workers, le débit (requêtes par seconde) est multiplié par : a) environ 1 ; b) environ 2 ; c) plus de 2 ;
- en passant de 2 à 4 workers : a) environ 1 (pas mieux) ; b) environ 2.

**Ne lis la suite qu'après.**

**E2. Mesurer.** Lis `locustfile.py`. Pour chaque nombre de workers, un conteneur limité aux cœurs 0 et 1, et locust sur les **autres** cœurs de `dev` :

```bash
cd ~/WorkbookProdIA/mon_travail/P06_servir/lab
for w in 1 2 4; do
  docker run -d --rm --name api-bench --cpuset-cpus 0,1 -p 127.0.0.1:8000:8000 \
    -e WEB_CONCURRENCY=$w trivision-api:digits-v2
  sleep 15
  echo "== workers=$w"
  taskset -c 2-11 locust -f locustfile.py --host http://127.0.0.1:8000 --headless \
    -u 16 -r 16 -t 30s --csv results_w$w --only-summary 2>&1 | grep -E "^POST"
  docker stop api-bench
done
```

- `--cpuset-cpus 0,1` : le conteneur n'a le droit qu'aux cœurs 0 et 1 (une option de `docker run`) ;
- `taskset -c 2-11` : lance locust sur les cœurs 2 à 11, pour qu'il ne prenne pas de calcul à l'API (`taskset` vient avec Ubuntu) ;
- `--headless` : sans interface web ; `-u 16 -r 16` : 16 utilisateurs, tous lancés dans la première seconde ; `-t 30s` : pendant 30 s ; `--csv results_w$w` : les chiffres dans des fichiers `results_w1_stats.csv`… ; `--only-summary` : seulement le bilan final ;
- `grep -E "^POST"` garde les deux lignes de `/predict` : la première donne le nombre de requêtes, les échecs, la moyenne, le minimum, le maximum, la médiane (en ms) et le débit (`req/s`) ; la seconde, les percentiles 50, 66, 75, 80, 90, 95, 98, 99, 99,9, 99,99 et 100.

<details>
<summary><b>Résultat attendu</b> (ouvre après avoir écrit ta prédiction)</summary>

Machine de génération ; elle n'a que 2 cœurs : locust y partageait les cœurs de l'API, sans `taskset`.

```text
== workers=1
POST     /predict      1191     0(0.00%) |    399     128     730    390 |   39.72        0.00
POST     /predict       390    430    450    470    510    550    600    620    690    730    730   1191
== workers=2
POST     /predict      4548     0(0.00%) |    105      16     333     97 |  151.65        0.00
POST     /predict        97    120    130    140    170    190    220    240    280    330    330   4548
== workers=4
POST     /predict      4445     0(0.00%) |    107      10     672    100 |  148.26        0.00
POST     /predict       100    130    140    150    180    200    240    270    570    670    670   4445
```

</details>

(Les colonnes sont resserrées ici ; chez toi, le nom de la requête est suivi de beaucoup d'espaces, et chaque bloc est précédé de l'identifiant du conteneur lancé et suivi de `api-bench`, le nom du conteneur arrêté. La seconde ligne de chaque bloc finit par le nombre de requêtes.) Remplis le tableau de ta feuille : débit, p50, p95 et p99 pour 1, 2 et 4 workers, puis compare à ta prédiction. Vérifie chaque ligne avec la **loi de Little** (cours §5) : 16 utilisateurs ÷ débit doit donner, à peu près, la latence moyenne (la colonne `Avg`, en millisecondes).

**E3. La mémoire.** Chaque worker est un processus avec **sa** copie du modèle :

```bash
for w in 1 2 4; do
  docker run -d --rm --name api-mem -e WEB_CONCURRENCY=$w trivision-api:digits-v2
  sleep 15
  echo "workers=$w $(docker stats --no-stream --format '{{.MemUsage}}' api-mem)"
  docker stop api-mem
done
```

`docker stats --no-stream` affiche une seule mesure de la consommation du conteneur ; `--format '{{.MemUsage}}'` n'en garde que la mémoire. **Résultat attendu** (entre les lignes, l'identifiant de chaque conteneur lancé et `api-mem`, son nom, à l'arrêt) : `workers=1 153.3MiB / …`, `workers=2 337.1MiB / …`, `workers=4 639MiB / …` (le total de la mémoire de la VM vient après le `/`) : environ 150 Mio de plus par worker.

**E4. Et sans API ?** L'inférence **par lots** (cours §6) : `batch_predict.py` note les 450 images de test d'un seul appel, avec le même chargeur que l'API, et écrit un fichier Parquet (P04) avec, pour chaque image, l'étiquette, la prédiction et la version du modèle :

```bash
python batch_predict.py
```

**Résultat attendu** :

```text
450 images scored by trivision-digits/2 in 20.0 ms = 22475 images/s; accuracy 0.9733
predictions.parquet written: label, prediction, model_version
```

L'accuracy est celle du test de P05 (0,9733) : c'est bien le même modèle. (D'une exécution à l'autre, la durée varie de quelques millisecondes : 19,4 à 22,5 ms à la génération.) Range dans ta feuille les quatre débits en images par seconde (C1, C2, E2 avec 2 workers, E4), et conclus en deux phrases.

---

## Étape F · 🧪 L'API sur la VM `services` (P06.13, 55 min)

*Cours §4.*

**F1. Envoyer l'image dans le registre.** Le registre privé de P03 n'écoute que sur la boucle locale de `services` : on y pousse depuis `dev` par le tunnel `services-registry` (P03, étape G5). Sur `dev` (remplace `2` par ta version, partout dans cette étape) :

```bash
ssh -fN services-registry
docker tag trivision-api:digits-v2 localhost:5000/trivision-api:digits-v2
docker push localhost:5000/trivision-api:digits-v2
curl -s localhost:5000/v2/trivision-api/tags/list; echo
```

**Résultat attendu** : une ligne `Pushed` par couche, `digits-v2: digest: sha256:… size: 856`, puis `{"name":"trivision-api","tags":["digits-v2"]}`.

**F2. Le service Compose.** Copie le fichier Compose et le modèle de `.env` sur `services`, puis connecte-toi :

```bash
ssh services mkdir -p trivision-api
scp compose.yaml .env.example services:~/trivision-api/
ssh services
```

Lis `compose.yaml` (`cat ~/trivision-api/compose.yaml`) : l'image vient du registre local de `services`, son étiquette de la variable `API_TAG`, que Compose lit dans le fichier `.env` du dossier (comme les secrets de P05) ; deux workers ; le port publié sur la boucle locale ; une vérification de santé (`healthcheck`) sur `/health`. Puis, sur `services` :

```bash
cd ~/trivision-api
cp .env.example .env
sed -i 's/API_TAG=.*/API_TAG=digits-v2/' .env
cat .env
docker compose up -d --wait
docker compose ps --format "table {{.Name}}\t{{.Status}}\t{{.Ports}}"
curl -s http://127.0.0.1:8000/health; echo
```

`sed -i 's/API_TAG=.*/API_TAG=digits-v2/' .env` remplace la ligne `API_TAG=…` du fichier (`-i` : dans le fichier même ; `s/avant/après/` : remplacer ; `.*` : n'importe quelle suite de caractères). **Résultat attendu** : `API_TAG=digits-v2`, puis Compose **tire** l'image (`Image localhost:5000/trivision-api:digits-v2 Pulling`, `Pulled`), crée le réseau et le conteneur, attend sa santé (`Container trivision-api-api-1 Healthy`, quelques secondes) ; enfin :

```text
NAME                  STATUS                   PORTS
trivision-api-api-1   Up 5 seconds (healthy)   127.0.0.1:8000->8000/tcp
{"status":"ok","model_version":"trivision-digits/2"}
```

`exit` pour revenir sur `dev`.

**F3. Le tunnel `services-api`.** Sur `dev`, ajoute à `~/.ssh/config` (comme `services-mlflow` en P05) :

```text
Host services-api
    HostName 192.168.1.51
    User ml
    IdentityFile ~/.ssh/id_ed25519
    LocalForward 127.0.0.1:8001 127.0.0.1:8000
    ExitOnForwardFailure yes
```

Le port **8001** de `dev` (le 8000 sert à tes essais locaux) mène au port 8000 de `services`. Puis :

```bash
ssh -fN services-api
curl -s http://127.0.0.1:8001/health; echo
cd ~/WorkbookProdIA/mon_travail/P06_servir/lab
python bench_latency.py --url http://127.0.0.1:8001 --requests 200
```

**Résultat attendu** : `{"status":"ok","model_version":"trivision-digits/2"}`, puis un résumé de latence du même ordre qu'à l'étape C1, plus le trajet entre les deux VM (sur la machine de génération, sans réseau entre les deux : `p50 12.6 ms  p95 24.9 ms  p99 29.4 ms`).

**F4. Revenir en arrière, puis repartir en avant.** Le registre de modèles dit quelle version est en service ; l'image la porte. Pour revenir à la version précédente (remplace `1` par ta version précédente, et `2` par ta version actuelle), sur `dev` :

```bash
python -c "
from mlflow import MlflowClient
client = MlflowClient()
client.set_registered_model_alias('trivision-digits', 'champion', 1)
print(client.get_model_version_by_alias('trivision-digits', 'champion').version)"
python export_model.py
cd ..
docker build -q -f lab/Dockerfile -t localhost:5000/trivision-api:digits-v1 .
docker push localhost:5000/trivision-api:digits-v1
```

**Résultat attendu** : `1`, `trivision-digits@champion = version 1 (run …)`, l'identifiant de l'image (`-q` : construction silencieuse, seul l'identifiant s'affiche), puis `digits-v1: digest: sha256:…`. Puis sur `services` :

```bash
ssh services
cd ~/trivision-api
sed -i 's/API_TAG=.*/API_TAG=digits-v1/' .env
docker compose up -d --wait
curl -s http://127.0.0.1:8000/health; echo
```

**Résultat attendu** : Compose tire la nouvelle image : presque toutes les couches sont déjà là (`Already exists`), seule celle du modèle voyage ; il **recrée** le conteneur (`Recreate`, `Recreated`, … `Healthy`), puis `{"status":"ok","model_version":"trivision-digits/1"}`. Pour repartir en avant, l'image `digits-v2` est déjà sur `services` :

```bash
sed -i 's/API_TAG=.*/API_TAG=digits-v2/' .env
time docker compose up -d --wait
curl -s http://127.0.0.1:8000/health; echo
exit
```

**Résultat attendu** : quelques secondes (6,4 s à la génération), puis `trivision-digits/2`. Remets enfin l'alias à sa place, sur `dev` (`client.set_registered_model_alias('trivision-digits', 'champion', 2)` avec la commande `python -c` ci-dessus) et réexporte (`cd lab && python export_model.py`) : le registre et le service disent de nouveau la même chose. Explique dans ta feuille (P06.13) pourquoi l'étiquette de l'image porte le numéro de version du modèle.

---

## Récapitulatif et nettoyage

À la fin du lab :
- ton API (tes katas P06.7 et P06.10) sert le modèle `trivision-digits` sur `services`, dans une image qui porte sa version, joignable par tunnel SSH seulement ;
- tu as mesuré la latence (p50, p95, p99) d'une requête d'une image et d'un lot de 100, le débit selon le nombre de workers, la mémoire par worker et le débit d'une inférence par lots ;
- tu sais revenir à la version précédente du modèle en quelques secondes.

**Nettoyage** (sur `dev`) :

```bash
pkill -f "ssh -fN services-api"
pkill -f "ssh -fN services-registry"
docker image rm trivision-api:digits-v2 localhost:5000/trivision-api:digits-v1 localhost:5000/trivision-api:digits-v2
rm -f ~/WorkbookProdIA/mon_travail/P06_servir/lab/predictions.parquet
```

Le tunnel `services-mlflow` peut rester ouvert. Sur `services`, l'API peut continuer de tourner (environ 340 Mio de mémoire) ; pour l'arrêter : `cd ~/trivision-api && docker compose down`. Le projet PJ1 construira sa propre API sur ce modèle.
