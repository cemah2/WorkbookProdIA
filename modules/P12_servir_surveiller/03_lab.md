# P12 · Lab — TriVision en production : Triton, surveillance, k3s, canary (exercices P12.13 à P12.16)

| | |
|---|---|
| **Machines** | 🖥️ la VM `dev` (étapes A à D, I), la VM `services` (E), les VM `worker-1` et `worker-2` (F à I), le serveur Proxmox (F1, J) ; pas de GPU |
| **Durée** | 6 h 15 environ, en trois séances possibles : A à D (2 h 15), E (1 h 05), F à J (2 h 55) |
| **Ce qui change** | un paquet Python (`prometheus-client`, par `requirements.txt`) ; sur `dev` : l'image de Triton (9,8 Go à télécharger), deux images `trivision-api`, `kubectl` dans `/usr/local/bin` ; sur `services` : cinq conteneurs (Compose) et deux volumes ; sur `worker-1` et `worker-2` : k3s (un service système, des règles de pare-feu) ; le dossier `mon_travail/P12_servir_surveiller/` |
| **Prérequis** | la fiche ; les katas P12.7 à P12.9 **réussis** avant l'étape C (l'API importe tes fonctions), P12.12 avant E, P12.10 et P12.11 avant G ; les fichiers `teacher.onnx` et `teacher_u8_channel.onnx` de P11 (étape J de P11 : tu les as gardés) ; le cache `/data/trivision/cache_128x96.pt` de P09 ; les VM `services` (P03 à P06) et `worker-1`, `worker-2` (P10) |
| **Snapshot conseillé** | des VM `worker-1` et `worker-2` avant l'étape F (k3s modifie le réseau et le pare-feu) |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération : **2 vCPU**, sans Proxmox ni seconde VM. Les étapes A à E y ont été exécutées (Triton hors de son image Docker, faute de place disque : la seule différence, le lancement, est signalée à l'étape B). **Les étapes F à I (k3s) n'ont pas pu l'être** : la création d'un cluster local y a été refusée. Leurs résultats sont donnés sous leur **forme attendue** ; tes sorties en tiendront lieu (envoie-les avec ton retour d'étude, demande E de `docs/METHODE.md`). Adresses d'exemple, comme dans les modules précédents : `dev` 192.168.1.50, `services` .51, `worker-1` .52, `worker-2` .53.

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille (`06_mes_reponses.md`) **avant** de lancer la commande. Les références sont repliées : ouvre-les après ta mesure.

```mermaid
flowchart LR
  subgraph dev["dev 192.168.1.50"]
    T["Triton :8100"]
    A["API :8080"]
    C["clients<br>load_test, send_traffic,<br>canary_check, deploy.sh"]
  end
  subgraph services["services 192.168.1.51"]
    S["API :8020"] --- P["Prometheus :9090"] --- G["Grafana :3000"]
    P --- AM["Alertmanager :9093"]
  end
  subgraph workers["k3s"]
    W1["worker-1 .52<br>serveur"]
    W2["worker-2 .53<br>agent"]
  end
  C --> T & A
  C -->|"tunnel SSH :8020"| S
  C -->|"kubectl :6443"| W1
  C -->|"NodePort :30080"| W1 & W2
  O["ton ordinateur"] -->|"tunnel SSH :3000 :9090 :9093"| services
```

---

## Étape A · Préparer (15 min)

**A1. Le paquet et le module.** Sur `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
uv pip install -r requirements.txt
python -c "import prometheus_client; print('ok')"
python tools/start_module.py P12
cd mon_travail/P12_servir_surveiller/lab
```

`uv pip install -r requirements.txt` ajoute `prometheus-client` 0.26.0, la bibliothèque officielle de Prometheus pour Python (P02 §2). **Résultat attendu** : `ok`, puis une ligne `✅ créé` par fichier copié : six katas (quatre en Python, deux en YAML), ta feuille de réponses, et le kit du lab (`prepare.py`, `triton_client.py`, `load_test.py`, `send_traffic.py`, `check_k8s.py`, `canary_check.py`, `deploy.sh`, les dossiers `api/`, `triton/`, `monitoring/`, `k8s/`).

**A2. Les données.**

```bash
python prepare.py --cache /data/trivision/cache_128x96.pt
```

**Résultat attendu** (référence, à l'identique) :

```text
data/val.npz: images uint8 (378, 3, 96, 128), labels per class [60, 75, 61, 89, 72, 21]
api/model/reference.npz: 1765 training images; brightness 0.639 ± 0.081, contrast 0.189 ± 0.061
```

`val.npz` : les 378 images de validation, le « trafic de production » des étapes suivantes (les images de test restent intactes, comme en PJ2). `reference.npz` : la luminosité et le contraste des 1 765 images d'**entraînement**, la référence du détecteur de dérive (fiche §3), qui voyagera dans l'image de l'API.

**A3. Les modèles de P11.** Le dépôt de Triton prend les deux fichiers de P11 comme versions 1 et 2 ; la variante sans regroupement, l'int8 :

```bash
P11=../../P11_optimiser_inference/lab/models
mkdir -p triton/model_repository/trivision/1 triton/model_repository/trivision/2 triton/model_repository/trivision_nobatch/1
cp $P11/teacher.onnx triton/model_repository/trivision/1/model.onnx
cp $P11/teacher_u8_channel.onnx triton/model_repository/trivision/2/model.onnx
cp $P11/teacher_u8_channel.onnx triton/model_repository/trivision_nobatch/1/model.onnx
find triton -type f | sort
```

`P11=…` crée une **variable** du shell (un nom pour un chemin, réutilisé par `$P11`). **Résultat attendu** : les deux `config.pbtxt` du kit et les trois `model.onnx`. Si les fichiers de P11 manquent, refais les étapes B et D2 de P11 (`export.py`, `quantize_onnx.py`).

---

## Étape B · 🧪 Triton sur la VM `dev` (55 min, P12.13)

**B1. L'image.** Elle est grosse : vérifie la place, puis télécharge-la (de 10 à 30 min selon ta connexion) :

```bash
df -h / /var/lib/docker
docker pull nvcr.io/nvidia/tritonserver:26.11-py3
```

`df -h` affiche l'espace libre de chaque disque, en unités lisibles. Il faut une vingtaine de Go libres sur le disque de Docker (9,8 Go compressés à télécharger, davantage une fois décompressés). `nvcr.io` est le registre de NVIDIA (NGC, *NVIDIA GPU Cloud*, son catalogue d'images et de modèles) ; l'étiquette `26.11` est le mois de publication (novembre 2026), qui contient Triton 2.75.0. Pas besoin de compte NVIDIA pour cette image.

**B2. Lire la configuration.** `cat triton/model_repository/trivision/config.pbtxt` : compare chaque ligne avec la fiche (§1). Puis `diff triton/model_repository/trivision/config.pbtxt triton/model_repository/trivision_nobatch/config.pbtxt` (`diff` affiche les lignes qui diffèrent : `<` pour le premier fichier, `>` pour le second). Tu y verras aussi des commentaires, et deux lignes dont seul le commentaire change (`max_batch_size`, `instance_group`) ; les **réglages** qui diffèrent vraiment sont le nom, la politique de versions (absente : la valeur par défaut, la plus haute version) et le bloc `dynamic_batching`.

**B3. Lancer le serveur.**

```bash
docker run -d --rm --name triton \
  -p 127.0.0.1:8100:8000 -p 127.0.0.1:8102:8002 \
  -v "$PWD/triton/model_repository:/models:ro" \
  nvcr.io/nvidia/tritonserver:26.11-py3 tritonserver --model-repository=/models
docker logs -f triton
```

- `-d --rm --name triton` : en arrière-plan, supprimé à l'arrêt, avec un nom ;
- `-p 127.0.0.1:8100:8000` : le port HTTP de Triton (8000 dans le conteneur) publié sur le port 8100 de la **boucle locale** de `dev` (8000 et 8001 servent peut-être déjà à tes tunnels de P06) ; `8102:8002` : ses métriques ;
- `-v …:/models:ro` : ton dépôt de modèles, monté en lecture seule ;
- `docker logs -f` : suit le journal ; **Ctrl-C** arrête l'affichage, pas le serveur.

**Résultat attendu** : une bannière, un avertissement sur l'absence de pilote NVIDIA (normal : pas de GPU), quelques lignes `CUDA` sans conséquence (dont une qui commence par `E`, pour erreur : `"CudaDriverHelper has not been initialized."` ; normale aussi, sans GPU), puis (référence, Triton 2.75.0 lancé hors de son image à la génération : la fin du journal est la même) :

```text
I1204 22:19:54.402452 1190 model_lifecycle.cc:478] "loading: trivision_nobatch:1"
I1204 22:19:54.402483 1190 model_lifecycle.cc:478] "loading: trivision:2"
I1204 22:19:54.466274 1190 model_lifecycle.cc:854] "successfully loaded 'trivision'"
I1204 22:19:54.502768 1190 model_lifecycle.cc:854] "successfully loaded 'trivision_nobatch'"
| trivision         | 2       | READY  |
| trivision_nobatch | 1       | READY  |
I1204 22:19:54.506448 1190 http_server.cc:5022] "Started HTTPService at 0.0.0.0:8000"
I1204 22:19:54.547617 1190 http_server.cc:421] "Started Metrics Service at 0.0.0.0:8002"
```

La version 1 n'est pas chargée : la politique `latest: { num_versions: 1 }` ne sert que la plus haute.

**B4. L'interroger.**

```bash
python triton_client.py health
python triton_client.py metadata
python triton_client.py config | grep -A8 '"dynamic_batching"'
python triton_client.py predict --n 378 --batch 8
curl -s localhost:8102/metrics | grep -E "^nv_inference_(count|exec_count)"
```

**Résultat attendu** (référence) :

```text
GET /v2/health/live: 200
GET /v2/health/ready: 200
GET /v2/models/trivision/ready: 200
378 validation images in requests of 8: logits (378, 6) float32; accuracy 0.894
first 5: ['cardboard', 'cardboard', 'cardboard', 'cardboard', 'cardboard'] true: ['cardboard', 'cardboard', 'cardboard', 'cardboard', 'cardboard']
nv_inference_count{model="trivision",version="2"} 378
nv_inference_exec_count{model="trivision",version="2"} 48
```

`metadata` montre l'entrée `images` `UINT8 [-1, 3, 96, 128]` (le `-1` : le batch, libre). `config` rend la configuration **complétée** (80 lignes de JSON) ; `grep -A8 motif` n'en garde que la ligne qui contient le motif et les 8 suivantes. Tu y trouves `"preferred_batch_size": [32]`, que tu n'as pas écrit (référence) :

```text
 "dynamic_batching": {
  "preferred_batch_size": [
   32
  ],
  "max_queue_delay_microseconds": 2000,
  "preserve_ordering": false,
  "priority_levels": 0,
  "default_priority_level": 0,
  "priority_queue_policy": {}
```

 Les métriques : 378 images calculées en 48 exécutions du modèle (47 requêtes de 8 et une de 2).

**B5. Deux erreurs à reconnaître.** Dans ta feuille, note le statut et le message de Triton pour une image en float32 et pour une image de 64 × 48. La requête suit le format binaire de la fiche (§1) : un en-tête JSON qui décrit le tenseur (`binary_data_size` : le nombre d'octets qui suivent), puis les octets ; l'en-tête HTTP `Inference-Header-Content-Length` dit où le JSON s'arrête :

```bash
python -c "
import json, numpy as np, requests
x = np.load('data/val.npz')['images'][:2]
for arr, dtype in ((x.astype(np.float32), 'FP32'), (x[:, :, :48, :64].copy(), 'UINT8')):
    raw = arr.tobytes()
    head = json.dumps({'inputs': [{'name': 'images', 'shape': list(arr.shape), 'datatype': dtype, 'parameters': {'binary_data_size': len(raw)}}]}).encode()
    r = requests.post('http://localhost:8100/v2/models/trivision/infer', data=head + raw, headers={'Inference-Header-Content-Length': str(len(head))})
    print(r.status_code, r.text[:160])
"
```

<details>
<summary>Référence (à ouvrir après)</summary>

```text
400 {"error":"[request id: <id_unknown>] inference input 'images' data-type is 'FP32', but model 'trivision' expects 'UINT8'"}
400 {"error":"[request id: <id_unknown>] unexpected shape for input 'images' for model 'trivision'. Expected [-1,3,96,128], got [2,3,48,64]. NOTE: Setting a non-zero max_batch_size in the model config requires a batch dimension to be prepended to each input shape. If you want to specify the full shape i
```

</details>

Laisse Triton tourner pour l'étape C.

---

## Étape C · 📏 🔮 Le regroupement dynamique, avec et sans (40 min, P12.16)

**C1. 🔮 Prédis** pour ta VM (12 vCPU), dans ta feuille : (a) avec **un** client, Triton avec regroupement sera-t-il plus rapide, aussi rapide ou plus lent que sans ? (b) avec 16 clients ? (c) combien d'images par appel du modèle avec 16 clients et un délai de 2 ms ? (d) l'écart avec et sans regroupement sera-t-il plus grand ou plus petit que sur la machine de génération (2 vCPU) ?

**C2. Triton.**

```bash
python load_test.py triton --model trivision_nobatch --concurrency 1,4,16
python load_test.py triton --model trivision --concurrency 1,4,16
```

Chaque niveau dure 10 s : 16 clients (des threads), qui envoient chacun une image, attendent la réponse, recommencent. La dernière colonne vient des métriques de Triton : images calculées divisées par appels du modèle.

<details>
<summary>Référence (machine de génération, 2 vCPU partagés entre clients et serveur)</summary>

```text
triton trivision_nobatch: 10 s per level, one image per request
clients | requests | errors | req/s | p50 ms | p99 ms | images per model call
      1 |     3626 |      0 |   363 |    2.7 |    4.1 | 1.00
      4 |     5287 |      0 |   528 |    7.5 |    9.3 | 1.00
     16 |     4677 |      0 |   466 |   34.3 |   39.6 | 1.00
triton trivision: 10 s per level, one image per request
clients | requests | errors | req/s | p50 ms | p99 ms | images per model call
      1 |     1904 |      0 |   190 |    5.2 |    6.3 | 1.00
      4 |     5058 |      0 |   506 |    7.7 |   12.9 | 2.05
     16 |     5331 |      0 |   532 |   30.6 |   43.7 | 5.79
```

Avec un client, le regroupement coûte les 2 ms d'attente de chaque requête : la latence double presque et le débit est divisé par deux. Avec 16 clients, il forme des batches de 5,8 images en moyenne et gagne 14 % de débit, avec une p50 plus basse ; mais sur 2 vCPU, les clients prennent eux-mêmes une bonne part du calcul, et une première série avait donné 472 contre 495 : l'écart à 16 clients est à peine plus grand que le bruit. Sur tes 12 vCPU, les clients pèsent moins : l'écart devrait être plus net.

</details>

**C3. Ton batcher dans l'API.** Arrête Triton (`docker stop triton`) pour libérer le processeur. Dans un **second terminal** sur `dev` (`ssh dev`, puis `cd ~/WorkbookProdIA && source .venv/bin/activate && cd mon_travail/P12_servir_surveiller/lab/api`), lance l'API sans regroupement, avec le modèle int8 :

```bash
cp ../../../P11_optimiser_inference/lab/models/teacher_u8_channel.onnx model/model.onnx
TRIVISION_MODEL_VERSION=v2 uvicorn app:app --host 127.0.0.1 --port 8080 --no-access-log
```

`VARIABLE=valeur commande` donne une variable d'environnement à cette seule commande : l'API lit sa configuration ainsi (lis l'en-tête de `api/app.py`). Dans le premier terminal :

```bash
python load_test.py api --concurrency 1,4,16
```

Puis, dans le second, **Ctrl-C**, et relance avec `TRIVISION_BATCHING=1` devant la commande ; dans le premier, la même mesure. Arrête l'API à la fin (Ctrl-C).

<details>
<summary>Référence (les deux mesures à la suite, mêmes conditions)</summary>

```text
api http://localhost:8080: 10 s per level, one image per request
clients | requests | errors | req/s | p50 ms | p99 ms | images per model call
      1 |     2366 |      0 |   237 |    3.8 |    9.2 | - (no batcher)
      4 |     3330 |      0 |   333 |   11.4 |   24.1 | - (no batcher)
     16 |     3272 |      0 |   326 |   47.2 |   88.3 | - (no batcher)
api http://localhost:8080: 10 s per level, one image per request
clients | requests | errors | req/s | p50 ms | p99 ms | images per model call
      1 |     1668 |      0 |   167 |    5.8 |    8.5 | 1.00
      4 |     2965 |      0 |   296 |   12.8 |   26.0 | 2.97
     16 |     4423 |      0 |   441 |   35.2 |   63.4 | 7.32
```

À 16 clients, ton batcher fait mieux que l'API sans regroupement (441 contre 326 requêtes par seconde, +35 %), et Triton avec regroupement reste devant (532, étape C2) : sans lui, l'API calcule une image à la fois dans un seul processus et attend Python entre deux ; avec lui, un seul appel du modèle sert 7 requêtes. Une mesure plus ancienne avait donné 395 contre 490 : comme pour Triton, regarde l'ordre de grandeur. Le prix est le même : une requête seule attend 2 ms de plus.

</details>

Dans ta feuille (P12.16) : le tableau de tes mesures, puis, en trois lignes, quand activer le regroupement pour TriVision (une image à la fois au rythme du tapis) et pour un service qui reçoit des rafales de 50 images.

---

## Étape D · 🧪 L'image de l'API (25 min, P12.14)

**D1. Deux versions, deux images.** Depuis `mon_travail/P12_servir_surveiller` (le contexte de construction contient `katas/` et `lab/`, comme en P06) :

```bash
cd ~/WorkbookProdIA/mon_travail/P12_servir_surveiller
cp ../P11_optimiser_inference/lab/models/teacher.onnx lab/api/model/model.onnx
docker build -q -f lab/api/Dockerfile --build-arg MODEL_VERSION=v1 -t trivision-api:v1 .
cp ../P11_optimiser_inference/lab/models/teacher_u8_channel.onnx lab/api/model/model.onnx
docker build -q -f lab/api/Dockerfile --build-arg MODEL_VERSION=v2 -t trivision-api:v2 .
docker images trivision-api
```

`--build-arg MODEL_VERSION=v1` remplit l'`ARG` du Dockerfile : l'étiquette de l'image et la version que l'API annonce (`X-Model-Version`) ne font qu'une. Le fichier `lab/api/Dockerfile.dockerignore` limite ce qui part au constructeur (tes trois katas et `lab/api/`), pas les 14 Mo de `data/` ni les modèles de Triton. **Résultat attendu** (référence) : `docker images` (Docker 29) affiche deux tailles. `DISK USAGE` est la place prise sur le disque, où chaque couche est gardée deux fois (compressée et décompressée) : `trivision-api:v1` 617 Mo (modèle float32), `trivision-api:v2` 552 Mo (int8) ; c'est elle que compte `df`. `CONTENT SIZE` est la taille compressée, celle d'un téléchargement : 169 et 137 Mo. Le double compte explique les 65 Mo d'écart de `DISK USAGE` pour des modèles qui diffèrent de 33 Mo.

**D2. L'essayer.**

```bash
docker run -d --rm --name api-v2 -p 127.0.0.1:8090:8080 trivision-api:v2
sleep 5
curl -s localhost:8090/health/ready; echo
cd lab && python load_test.py api --url http://localhost:8090 --concurrency 4 --duration 5
docker logs api-v2 2>&1 | tail -2
docker stats --no-stream api-v2
curl -s localhost:8090/metrics | grep -E "^trivision_(http_requests_total|input_psi|model_info)"
docker stop api-v2
```

**Résultat attendu** : `{"status":"ready","model_version":"v2"}` ; puis des lignes JSON, une par prédiction, par exemple (référence) :

```text
{"ts": 1796427722.553, "level": "INFO", "event": "prediction", "request_id": "6c60afc70b26", "model_version": "v2", "label": "plastic", "confidence": 0.7848, "model_ms": 11.03}
```

Une ligne `[W:onnxruntime:Default, telemetry_1ds.cc:613 operator()] Failed to persist telemetry device ID` apparaît au démarrage : ONNX Runtime ne peut pas écrire un identifiant de télémétrie (l'utilisateur `api` n'a pas de dossier personnel) ; sans conséquence. La mémoire, sous charge (référence) : 122 Mio pour la v2. Refais la mesure avec la v1 (les mêmes commandes, `trivision-api:v1` et le nom `api-v1` à la place de `trivision-api:v2` et `api-v2`) : 209 Mio (référence). Note les tiennes : l'étape G fixe les limites de mémoire des pods d'après elles.

---

## Étape E · 🧪 Prometheus, Grafana et les alertes sur `services` (1 h 05, P12.14)

**E1. Tes règles d'alerte.** Les règles de la pile sont celles du kata P12.12 : réussis-le d'abord (`python -m pytest modules/P12_servir_surveiller/tests/test_alerts_bug.py`, depuis `~/WorkbookProdIA`), puis copie ta version corrigée :

```bash
cd ~/WorkbookProdIA/mon_travail/P12_servir_surveiller/lab
cp ../katas/alerts_bug.yml monitoring/alerts.yml
```

**E2. L'image dans le registre, la pile sur `services`.** Comme en P06 (étape F) :

```bash
ssh -fN services-registry
docker tag trivision-api:v2 localhost:5000/trivision-api:v2
docker push localhost:5000/trivision-api:v2
scp -r monitoring services:~/p12-monitoring
ssh services
```

Puis, **sur `services`** :

```bash
cd ~/p12-monitoring
cp .env.example .env
nano .env                       # choisis GRAFANA_PASSWORD ; API_TAG=v2
docker compose up -d --wait
docker compose ps --format "table {{.Service}}\t{{.Status}}\t{{.Ports}}"
```

`nano` est un éditeur de texte simple (Ctrl-O pour enregistrer, Ctrl-X pour quitter). Lis `compose.yaml` : cinq services, tous publiés sur la **boucle locale** de `services` seulement : comme depuis P03, aucune interface n'est ouverte sur le réseau, on y accède par des tunnels SSH (E3). Prometheus et Alertmanager viennent de `quay.io` (le registre où les publie le projet Prometheus, sans les limites de téléchargement de Docker Hub), Grafana de Docker Hub. **Résultat attendu** (référence) :

```text
SERVICE        STATUS                    PORTS
alert-log      Up 52 seconds
alertmanager   Up 50 seconds             127.0.0.1:9093->9093/tcp
api            Up 47 seconds (healthy)   127.0.0.1:8020->8080/tcp
grafana        Up 45 seconds             127.0.0.1:3000->3000/tcp
prometheus     Up 54 seconds             127.0.0.1:9090->9090/tcp
```

> ⚠️ **Le mot de passe de Grafana n'est lu qu'au premier démarrage** — Grafana l'enregistre alors dans sa base, dans le volume `grafana-data`. Changer ensuite `GRAFANA_PASSWORD` dans `.env` ne change rien, et la connexion échoue (`401`, « Invalid username or password »). Pour fixer un nouveau mot de passe sans perdre la base, sur `services`, dans `~/p12-monitoring` : `read -rs PW` (tape-le ; rien ne s'affiche, et il ne reste pas dans l'historique du shell), puis `printf '%s' "$PW" | docker compose exec -T grafana grafana cli admin reset-admin-password --password-from-stdin` ; la commande répond `Admin password changed successfully ✔` (référence).

Quitte `services` (`exit`).

**E3. Les interfaces, par tunnel.** Sur **ton ordinateur** :

```bash
ssh -N -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 -L 9093:127.0.0.1:9093 services
```

`-L 3000:127.0.0.1:3000` relie le port 3000 de ton ordinateur au port 3000 de la boucle locale de `services` (P01) ; `-N` : aucune commande, seulement les tunnels ; la commande reste ouverte tant que tu les utilises. Ouvre dans ton navigateur :
- `http://localhost:9090/targets` (Prometheus, *Status → Targets*) : `trivision-api` et `prometheus`, tous deux `UP` ;
- `http://localhost:9090/alerts` : les trois règles, `Inactive` ;
- `http://localhost:3000` (Grafana ; utilisateur `admin`, ton mot de passe) : *Dashboards → TriVision → TriVision API*, six graphiques encore vides ;
- `http://localhost:9093` (Alertmanager) : aucune alerte.

**E4. Du trafic normal.** Sur `dev`, un tunnel vers l'API de `services`, puis 4 minutes de trafic :

```bash
ssh -fN -L 8020:127.0.0.1:8020 services
python send_traffic.py --url http://localhost:8020 --rate 20 --minutes 4
```

`-f` met le tunnel en arrière-plan. **Résultat attendu** : une ligne toutes les 30 s, sans erreur (`600 sent, 0 errors | paper …`). Dans Grafana, les graphiques se remplissent : environ 20 requêtes par seconde, une p99 de quelques dizaines de millisecondes, un PSI le plus souvent sous 0,1 (référence : de 0,01 à 0,15 ; les pointes au-dessus de 0,1 sont le hasard d'une fenêtre de 200 images, fiche §3). Fais une capture du tableau de bord pour ta feuille.

**E5. 🔮 Une lampe qui faiblit.** Prédis, dans ta feuille : (a) le PSI de la luminosité et celui du contraste avec des images assombries à 75 % (`--darken 0.75`), d'après le tableau de la fiche (§3) ; (b) l'accuracy du modèle sur ces images ; (c) combien de lignes `FIRING` de `TriVisionInputDrift` affichera `alert-log`, et pourquoi (relis l'expression de la règle dans `monitoring/alerts.yml`). Puis :

```bash
python send_traffic.py --url http://localhost:8020 --rate 20 --minutes 4 --darken 0.75
```

Pendant ce temps, regarde la page *Alerts* de Prometheus (l'alerte passe `Pending`, puis `Firing`) et le graphique du PSI dans Grafana ; note les deux délais depuis le début (jusqu'à `Pending`, jusqu'à `Firing`). Dès la fin, relance 3 minutes de trafic normal (la commande de E4, `--minutes 3`) : l'alerte doit se **résoudre** ; note combien de temps après le retour d'images normales elle quitte la page *Alerts*. Sur `services`, `docker compose logs alert-log` montre ce qu'aurait reçu l'équipe.

<details>
<summary>Référence (à ouvrir après ta mesure)</summary>

Hors ligne, sur les 378 images assombries à 0,75 : PSI de 6,09 pour la luminosité et 0,93 pour le contraste (entre les lignes 0,85 et 0,7 du tableau de la fiche) ; accuracy 0,868 au lieu de 0,894, confiance médiane 0,810. En direct, sur les fenêtres de 200 images, la jauge a varié de 5,9 à 6,6 pour la luminosité et de 0,76 à 1,42 pour le contraste ; la confiance médiane estimée par Prometheus valait 0,813 (0,860 avant la dérive).

L'alerte est passée en attente moins de 30 s après le début (le PSI, recalculé toutes les 50 images sur les 200 dernières, franchit 0,25 dès que quelques dizaines d'images sombres sont dans la fenêtre ; Prometheus le lit toutes les 15 s), s'est déclenchée 2 min 27 s après le début (`for: 2m`), et a quitté la page *Alerts* 31 s après le retour d'images normales (10 s pour renouveler la fenêtre de 200 images, puis une lecture et une évaluation de la règle). `alert-log` reçoit les lignes plus tard : Alertmanager attend `group_wait` (10 s) avant le premier envoi d'un groupe d'alertes, puis n'envoie les changements qu'à chaque `group_interval` (1 min ; lis `monitoring/alertmanager.yml`). La ligne `RESOLVED` arrive donc de quelques secondes à environ une minute après la résolution : ici 37 s après le retour d'images normales, 1 min 19 s lors d'une autre mesure.

**Deux** alertes, pas une : `max by (feature) (…)` garde une série par variable, et le contraste (environ 1) dépasse lui aussi 0,25. `alert-log` affiche l'étiquette `feature` de chacune :

```text
FIRING   TriVisionInputDrift severity=ticket feature=brightness since=2026-12-05T00:51:51 | The inputs drift from the training images
FIRING   TriVisionInputDrift severity=ticket feature=contrast since=2026-12-05T00:51:51 | The inputs drift from the training images
RESOLVED TriVisionInputDrift severity=ticket feature=brightness since=2026-12-05T00:51:51 | The inputs drift from the training images
RESOLVED TriVisionInputDrift severity=ticket feature=contrast since=2026-12-05T00:51:51 | The inputs drift from the training images
```

Si les deux variables franchissent le seuil à des moments différents, Alertmanager envoie le groupe une fois à chaque changement, avec toutes ses alertes : tu verras trois lignes `FIRING` (c'est arrivé lors d'une autre mesure, avec un assombrissement à 0,6).

</details>

**E6. 🔮 Une version qui plante.** 20 % des requêtes vont échouer. Prédis, dans ta feuille : (a) la part d'erreurs que rendra la requête de l'alerte 30 s après le début des pannes, puis 2 min après ; (b) le délai entre la réparation et la ligne `RESOLVED` dans `alert-log` (sers-toi de ce que tu as vu en E5). Puis, sur `services`, injecte les pannes :

```bash
cd ~/p12-monitoring
sed -i 's/^FAULT_RATE=.*/FAULT_RATE=0.2/' .env
docker compose up -d --wait api
```

`sed -i 's/avant/après/' fichier` remplace un texte dans un fichier (P01). Sur `dev`, 5 minutes de trafic normal (E4, `--minutes 5`) ; regarde la part d'erreurs dans Prometheus (onglet *Query*, la requête de l'alerte), la page *Alerts*, Alertmanager, puis `docker compose logs alert-log` sur `services`. Enfin, répare : remets `FAULT_RATE=0`, `docker compose up -d --wait api`, et 3 minutes de trafic : l'alerte se résout. Essaie aussi la requête de l'alerte avec `status="5xx"` au lieu de `status=~"5.."` : c'est le bug du kata P12.12, vivant.

<details>
<summary>Référence</summary>

La part d'erreurs n'atteint pas 0,2 d'un coup : 0,09 au premier calcul, 0,13 trente secondes après le début, 0,19 au bout d'une minute, puis de 0,19 à 0,22 (20 % tirés au hasard). La série `status="500"` naît avec la première panne, et `rate()` ne compte pas sa première valeur : il lui faut une fenêtre entière pour rattraper. Le seuil de 0,05 est franchi tout de suite : l'alerte passe en attente 32 s après le début, se déclenche 2 min 28 s après le début (`for: 2m`). Après la réparation, l'API redémarre avec des compteurs neufs, sans série `500` : la requête ne rend plus rien, l'alerte quitte la page *Alerts* environ 40 s plus tard, et la ligne `RESOLVED` arrive 1 min 32 s après la réparation (le prochain envoi d'Alertmanager, `group_interval`) :

```text
FIRING   TriVisionHighErrorRate severity=page since=2026-12-05T00:59:06 | More than 5 % of the /predict requests fail
RESOLVED TriVisionHighErrorRate severity=page since=2026-12-05T00:59:06 | More than 5 % of the /predict requests fail
```

Avec `status="5xx"`, la requête rend un résultat **vide** : pas d'erreur, pas d'alerte. Le journal de l'API contient les pannes : `{"level": "ERROR", "event": "error", "model_version": "v2", "error": "RuntimeError('injected fault (TRIVISION_FAULT_RATE)')"}`.

</details>

La pile reste en place pour PJ3. Ferme le tunnel de ton ordinateur (Ctrl-C) ; celui de `dev` vers l'API (`ssh -fN`, E4) se ferme à l'étape J.

---

## Étape F · 🧪 Un cluster k3s sur `worker-1` et `worker-2` (45 min, P12.15)

> ⚠️ **Snapshot** — Dans l'interface de Proxmox, démarre les VM 103 et 104 (`qm start 103` et `qm start 104` dans le Shell du serveur), puis prends un snapshot de chacune (`qm snapshot 103 avant-k3s`, idem pour 104). k3s installe un service système et modifie le réseau : en cas de problème, `qm rollback 103 avant-k3s` remet la VM dans son état d'avant.

> ⚠️ **`sudo` à travers `ssh`** — Plusieurs commandes de F à I lancent `sudo` sur un nœud depuis `dev`, sans terminal (`ssh worker-1 sudo …`). Elles ne marchent que si `sudo` ne demande pas de mot de passe sur ce nœud : c'est le réglage de cloud-init (P01, étape F1). Si tu as fait l'étape facultative H7 de P01 sur les workers, `sudo` répond `a terminal is required to read the password`. Alors : pour une commande dont tu lis la sortie à l'écran, ajoute `-t` (`ssh -t worker-1 sudo k3s crictl images`) ; pour F4, copie d'abord le fichier dans ton dossier (`ssh -t worker-1 'sudo install -m 600 -o ml -g ml /etc/rancher/k3s/k3s.yaml ~/k3s.yaml'`), puis lis-le sans `sudo` (`ssh worker-1 cat k3s.yaml`) et efface-le ; pour G1 et `deploy.sh`, qui envoient une archive par un tube, autorise cette seule commande sans mot de passe, sur chaque nœud : `echo 'ml ALL=(root) NOPASSWD: /usr/local/bin/k3s ctr images import -' | sudo tee /etc/sudoers.d/k3s-import`, puis `sudo chmod 440 /etc/sudoers.d/k3s-import` et `sudo visudo -c` (qui doit répondre `parsed OK`).

**F1. Le serveur, sur `worker-1`.** Télécharge le script d'installation, lis-le, puis lance-le avec une version fixée :

```bash
ssh worker-1
curl -sfL https://get.k3s.io -o install-k3s.sh
less install-k3s.sh             # q pour quitter
sudo INSTALL_K3S_VERSION=v1.37.3+k3s1 sh install-k3s.sh server \
  --disable traefik --node-ip 192.168.1.52
sudo k3s kubectl get nodes
```

- `INSTALL_K3S_VERSION` : la version de k3s (la dernière stable le 4 décembre 2026) ; sans elle, le script prendrait la plus récente du jour ;
- `server` : ce nœud porte le plan de contrôle ; `--disable traefik` : pas de routeur HTTP (Traefik), inutile ici ; `--node-ip` : l'adresse à annoncer aux autres nœuds.

**Résultat attendu** (forme ; non exécuté à la génération) : des lignes `[INFO]` puis `systemd: Starting k3s`, et `worker-1   Ready    control-plane   …   v1.37.3+k3s1`. Pour revenir en arrière : `sudo /usr/local/bin/k3s-uninstall.sh`.

**F2. Le pare-feu.** Toujours sur `worker-1`, les règles que demande la documentation de k3s, limitées à tes machines :

```bash
sudo ufw allow from 192.168.1.50 to any port 6443 proto tcp    # kubectl, depuis dev
sudo ufw allow from 10.42.0.0/16 to any                         # les pods
sudo ufw allow from 10.43.0.0/16 to any                         # les services
sudo ufw allow from 192.168.1.50 to any port 30080 proto tcp   # le NodePort, depuis dev
sudo cat /var/lib/rancher/k3s/server/node-token
exit
```

Le trafic entre `worker-1` et `worker-2` est déjà ouvert (P10, étape F). Le **jeton** (*token*) affiché est le secret qui permet à un agent de rejoindre le cluster : copie-le pour F3, ne l'écris dans aucun fichier du dépôt.

**F3. L'agent, sur `worker-2`.**

```bash
ssh worker-2
curl -sfL https://get.k3s.io -o install-k3s.sh
read -rs K3S_TOKEN               # colle le jeton, puis Entrée : rien ne s'affiche
sudo INSTALL_K3S_VERSION=v1.37.3+k3s1 K3S_URL=https://192.168.1.52:6443 K3S_TOKEN="$K3S_TOKEN" \
  sh install-k3s.sh agent --node-ip 192.168.1.53
unset K3S_TOKEN
sudo ufw allow from 10.42.0.0/16 to any
sudo ufw allow from 10.43.0.0/16 to any
sudo ufw allow from 192.168.1.50 to any port 30080 proto tcp
exit
```

`read -rs K3S_TOKEN` lit une ligne dans une variable sans l'afficher (`-s`, *silent*) : le jeton n'apparaît ni à l'écran ni dans l'historique du shell (`~/.bash_history`), comme il le ferait s'il était écrit dans la commande ; `unset` efface la variable. **Résultat attendu** (forme) : des lignes `[INFO]`, puis `systemd: Starting k3s-agent`.

**F4. `kubectl` sur `dev`.** L'outil, vérifié par son empreinte, puis le fichier de connexion copié depuis `worker-1` :

```bash
cd /tmp
curl -LO https://dl.k8s.io/release/v1.37.3/bin/linux/amd64/kubectl
curl -LO https://dl.k8s.io/release/v1.37.3/bin/linux/amd64/kubectl.sha256
echo "$(cat kubectl.sha256)  kubectl" | sha256sum --check
sudo install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl
mkdir -p ~/.kube
ssh worker-1 sudo cat /etc/rancher/k3s/k3s.yaml | sed 's/127.0.0.1/192.168.1.52/' > ~/.kube/config
chmod 600 ~/.kube/config
kubectl get nodes -o wide
cd ~/WorkbookProdIA/mon_travail/P12_servir_surveiller/lab
```

`sha256sum --check` doit répondre `kubectl: OK` (P04) ; `install` copie le programme avec ses droits ; `sed` remplace l'adresse locale du serveur par celle de `worker-1` ; `chmod 600` : ce fichier donne tous les droits sur le cluster, toi seul le lis. **Résultat attendu** (forme) : deux nœuds `Ready`, `worker-1` avec le rôle `control-plane`, leurs adresses `192.168.1.52` et `.53`, la version `v1.37.3+k3s1`.

---

## Étape G · 🧪 Déployer sur k3s, et un manifeste qui ne démarre pas (50 min, P12.15)

**G1. Les images sur les nœuds.** Pas de registre ouvert sur le réseau : on copie les images directement dans le moteur de conteneurs de chaque nœud :

```bash
for node in worker-1 worker-2; do
  docker save trivision-api:v1 trivision-api:v2 | ssh $node sudo k3s ctr images import -
done
ssh worker-1 sudo k3s crictl images | grep trivision
```

`docker save` écrit les images dans une archive, envoyée par le tube `|` à `ssh`, qui la passe à `k3s ctr images import -` sur le nœud (`-` : lire l'entrée standard). `ctr` est l'outil en ligne de commande de **containerd**, le moteur de conteneurs que k3s embarque (le pendant de `docker`, en plus rudimentaire) ; `crictl`, celui que Kubernetes utilise pour parler au moteur. `crictl images` liste donc les images que voit Kubernetes : `docker.io/library/trivision-api` en `v1` et `v2`.

**G2. Vérifier, puis appliquer.**

```bash
python check_k8s.py k8s/trivision.yaml
kubectl apply -f k8s/trivision.yaml
kubectl -n trivision get pods -o wide --watch
```

**Résultat attendu** : `3 documents (Deployment, Namespace, Service): 0 problem(s)` (ton kata P12.10 ; référence), puis `namespace/trivision created`, `deployment.apps/trivision-api created`, `service/trivision-api created`, et trois pods qui passent de `ContainerCreating` à `Running`, `READY 0/1`, puis `1/1` une fois leur sonde de disponibilité réussie (forme ; Ctrl-C pour arrêter `--watch`). Regarde la colonne `NODE` : l'ordonnanceur a réparti les pods sur les deux nœuds.

**G3. Le Service, et l'auto-réparation.**

```bash
kubectl -n trivision get endpointslices -l kubernetes.io/service-name=trivision-api
python canary_check.py --url http://192.168.1.52:30080 --n 30 --expect v1
kubectl -n trivision delete pod <le nom d'un des pods>
kubectl -n trivision get pods --watch
```

Un **EndpointSlice** est la liste, tenue à jour par Kubernetes, des adresses des pods **prêts** derrière un Service ; `-l kubernetes.io/service-name=…` choisit celle du Service. Sa colonne `ENDPOINTS` doit montrer les trois adresses de pods (10.42.x.x). L'ancienne commande `kubectl get endpoints` marche encore, avec un avertissement : l'objet *Endpoints* est déprécié depuis Kubernetes 1.33. Le test de fumée doit dire `smoke test v1: OK`. Après la suppression, un nouveau pod apparaît aussitôt, avec un autre nom : le Deployment maintient 3 pods. `--watch` affiche une nouvelle ligne à chaque changement d'état ; note dans ta feuille la colonne `AGE` du nouveau pod quand il passe `1/1` (le temps qu'il a mis), puis Ctrl-C.

**G4. 🐛 Le manifeste de P12.11.** Applique la version **d'origine** du kata (avant ta correction), puis lis les symptômes un par un :

```bash
cp ../../../modules/P12_servir_surveiller/katas/k8s_bug.yaml /tmp/k8s_bug.yaml
python check_k8s.py /tmp/k8s_bug.yaml
kubectl apply -f /tmp/k8s_bug.yaml
```

1. `kubectl apply` refuse le Deployment : lis le message (il contient `` `selector` does not match template `labels` ``). Corrige le sélecteur dans `/tmp/k8s_bug.yaml`, réapplique.
2. Les pods redémarrent en boucle : `kubectl -n trivision get pods -l app=trivision-bug` montre `OOMKilled` puis `CrashLoopBackOff`, et `RESTARTS` qui monte. Le conteneur est tué pendant le chargement du modèle, avant même que le serveur écoute. Tu verras peut-être aussi `Readiness probe failed: … connection refused` dans les événements : c'est normal tant que le serveur démarre, et ce n'est pas la cause. Pour trancher, `kubectl -n trivision describe pod -l app=trivision-bug | grep -A4 "Last State"` : `Reason: OOMKilled` et `Exit Code: 137` désignent la mémoire. Corrige-la d'après ta mesure de D2, réapplique.
3. Les pods tournent (`Running`, `RESTARTS` ne monte plus), mais restent `0/1` : `kubectl -n trivision describe pod -l app=trivision-bug | tail -15` montre encore `Readiness probe failed: … connection refused`, cette fois sans fin. Le serveur écoute, mais pas là où la sonde frappe. Corrige le port, réapplique : deux pods `1/1`.

Compare avec ta correction du kata, puis nettoie : `kubectl delete -f /tmp/k8s_bug.yaml`.

---

## Étape H · 🔮 Canary, promotion et retour arrière (40 min, P12.15)

**H1. 🔮 Prédis** : (a) la part des requêtes servies par le canary v2 (1 pod contre 3) ; (b) la décision de `canary_check.py` pour la v2 (l'int8 de P11) ; (c) la décision si le canary échoue sur 20 % des requêtes.

**H2. Le canary.**

```bash
python check_k8s.py k8s/trivision.yaml k8s/canary.yaml
kubectl apply -f k8s/canary.yaml
kubectl -n trivision rollout status deployment/trivision-api-canary
python canary_check.py --url http://192.168.1.52:30080 --n 400
```

`canary_check.py` ouvre une connexion par requête : le Service choisit un pod à chaque connexion. **Résultat attendu** (forme) :

```text
version | answers | share | errors | error rate | p95 ms
v1      |     ... |  ~75% |      0 |       0.0% |    ...
v2      |     ... |  ~25% |      0 |       0.0% |    ...
decision: PROMOTE v2 (errors 0.0% vs 0.0%, p95 … vs … ms)
```

**H3. Un mauvais canary.** Fais échouer le canary, puis remesure :

```bash
kubectl -n trivision set env deployment/trivision-api-canary TRIVISION_FAULT_RATE=0.2
kubectl -n trivision rollout status deployment/trivision-api-canary
python canary_check.py --url http://192.168.1.52:30080 --n 400
```

`set env` change une variable du modèle de pod : Kubernetes remplace le pod canary. La décision doit être `ROLL BACK v2` (environ 20 % d'erreurs contre 0). Remets `TRIVISION_FAULT_RATE=0` de la même façon, et vérifie que la décision redevient `PROMOTE`.

**H4. Promouvoir, puis revenir en arrière.**

```bash
kubectl -n trivision set image deployment/trivision-api api=trivision-api:v2
kubectl -n trivision rollout status deployment/trivision-api
kubectl delete -f k8s/canary.yaml
kubectl -n trivision rollout history deployment/trivision-api
time (kubectl -n trivision rollout undo deployment/trivision-api && kubectl -n trivision rollout status deployment/trivision-api)
python canary_check.py --url http://192.168.1.52:30080 --n 30 --expect v1
kubectl -n trivision rollout undo deployment/trivision-api
```

- `set image` : la mise à jour progressive (`maxSurge: 1, maxUnavailable: 0`) remplace les pods un à un ; `rollout status` attend la fin ;
- `rollout history` : les révisions gardées (`revisionHistoryLimit: 5`) ;
- `rollout undo` : revient à la révision précédente (v1), par une mise à jour progressive elle aussi ; le second `undo` repasse en v2.

`time ( … && … )` chronomètre les deux commandes ensemble : `undo` rend la main aussitôt, c'est `rollout status` qui attend la fin. Note dans ta feuille la ligne `real` (la durée du retour arrière) : c'est ce que coûte une mauvaise livraison quand on sait revenir en arrière.

---

## Étape I · Une chaîne de livraison qui revient en arrière seule (30 min, P12.15)

**I1. Lire le script.** `cat deploy.sh` : retrouve les cinq étapes de la fiche (§6), et les deux endroits où il revient en arrière.

**I2. 🔮 Une livraison ratée.** Prédis ce que verront les utilisateurs pendant la livraison d'une version dont le modèle est **corrompu**. Puis fabrique-la : le fichier du modèle tronqué à 100 000 octets.

```bash
cp api/model/model.onnx /tmp/good_model.onnx
head -c 100000 /tmp/good_model.onnx > api/model/model.onnx
./deploy.sh v3
```

Pendant que le script attend (`rollout status`, jusqu'à 180 s), dans un second terminal sur `dev` (`ssh dev`, puis `cd ~/WorkbookProdIA && source .venv/bin/activate && cd mon_travail/P12_servir_surveiller/lab`) : `kubectl -n trivision get pods` (un nouveau pod en `CrashLoopBackOff`, les trois anciens `1/1`), `kubectl -n trivision logs <nouveau pod>`, et `python canary_check.py --url http://192.168.1.52:30080 --n 50` : toutes les réponses viennent encore de la v2, sans erreur.

<details>
<summary>Référence (l'erreur du conteneur, mesurée avec docker run à la génération ; le reste, forme attendue)</summary>

```text
onnxruntime.capi.onnxruntime_pybind11_state.InvalidProtobuf: [ONNXRuntimeError] : 7 : INVALID_PROTOBUF : Load model from /app/model/model.onnx failed:Protobuf parsing failed.

ERROR:    Application startup failed. Exiting.
```

Le script affiche `rollout not finished in 180 s: rolling back`, revient à la v2 et se termine avec le code 1 (`echo $?`). Les utilisateurs n'ont rien vu : `maxUnavailable: 0` a gardé les trois pods v2 en service.

</details>

**I3. La bonne livraison.** Remets le modèle, et livre une **nouvelle** étiquette (une étiquette ne désigne qu'une seule image : `v3` restera la version cassée) :

```bash
cp /tmp/good_model.onnx api/model/model.onnx
./deploy.sh v4
```

**Résultat attendu** (forme) : les vérifications, `imported` pour chaque nœud, la mise à jour, `smoke test v4: OK`, puis `deployed trivision-api:v4`.

---

## Étape J · Nettoyage (10 min, P12.15)

PJ3 réutilisera le cluster k3s, la pile de surveillance et les images : garde-les. Libère seulement ce qui ne sert plus :

```bash
docker rm -f triton 2>/dev/null
docker image rm trivision-api:v3
for node in worker-1 worker-2; do ssh $node sudo k3s crictl rmi docker.io/library/trivision-api:v3; done
pkill -f "ssh -fN"            # les tunnels lancés en arrière-plan (E2, E4)
kubectl -n trivision get all
```

`crictl rmi` retire la version cassée du moteur de conteneurs de chaque nœud (`-t` après `ssh` si `sudo` te demande un mot de passe) ; `pkill -f motif` arrête les processus dont la commande contient le motif : ici, les tunnels SSH ouverts avec `-fN`. Garde l'image de Triton si tu as la place (`df -h`) : PJ3 peut servir par Triton. Sinon, `docker image rm nvcr.io/nvidia/tritonserver:26.11-py3` libère plus de 10 Go, à retélécharger pour PJ3.

Arrête les VM `worker-1` et `worker-2` quand tu ne t'en sers pas (`qm shutdown 103` et `104` sur le serveur), et supprime leurs snapshots une fois sûr de toi (`qm delsnapshot 103 avant-k3s`). Sur `services`, la pile s'arrête avec `docker compose stop` (dans `~/p12-monitoring`) et repart avec `docker compose start`.
