# P12 · Servir et surveiller en production — fiche de cours

| | |
|---|---|
| **Durée** | 16 h 05 : lecture 3 h 15, questions 1 h 50, katas 4 h 30, lab 6 h 15, entretiens 15 min |
| **Métiers** | ML Engineer |
| **Quand** | pendant la partie VI de workbookIA (chapitres 25 à 29), après P11 |
| **Prérequis** | workbookIA ch. 6 (§6.9 : la divergence KL), ch. 8 (§8.6 : hypothèse nulle et p-valeur) ; P03 (images, Compose, registre privé, VM `services`), P06 (§5 : latence, débit, loi de Little ; §6 : en ligne ou par lots), P10 (les VM `worker-1` et `worker-2`), P11 (§1 : mesurer ; §6 : le budget fixé d'avance ; les fichiers `teacher.onnx` et `teacher_u8_channel.onnx`) |
| **Matériel** | 🖥️ la VM `dev` (Triton, mesures, construction des images), la VM `services` (Prometheus, Grafana, Alertmanager), les VM `worker-1` et `worker-2` (k3s) ; pas de GPU |

## Ce que tu sauras faire

1. **Choisir** un mode de service (en ligne, par lots, en flux) et **servir** un modèle ONNX avec Triton : dépôt de modèles, configuration, regroupement dynamique ; **mesurer** ce que le regroupement change (§1).
2. **Instrumenter** une API (métriques Prometheus, journaux JSON), **interroger** les métriques en PromQL, **construire** un tableau de bord Grafana et des **alertes testées** (§2).
3. **Détecter** une dérive des données avec le PSI et le test de Kolmogorov-Smirnov, et **décider** d'une action (§3).
4. **Déployer** une nouvelle version sans casser : mise à jour progressive, canary, blue/green, shadow, retour arrière (§4).
5. **Faire tourner** un service sur Kubernetes (k3s) et **diagnostiquer** un pod qui ne démarre pas (§5).
6. **Automatiser** la livraison : vérifier, construire, livrer, déployer, contrôler, revenir en arrière (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Un **serveur d'inférence** (Triton) sert des modèles rangés dans un **dépôt**, chacun décrit par un fichier de configuration ; il parle un protocole standard (KServe v2) et expose ses métriques (§1).
2. Le **regroupement dynamique** attend quelques millisecondes pour calculer plusieurs requêtes ensemble : il coûte de la latence quand le trafic est faible et rapporte du débit quand il est fort (§1).
3. On observe un service par ses **journaux** (un événement par ligne JSON), ses **métriques** (des séries de nombres lues par Prometheus) et ses **alertes** (des requêtes PromQL qui restent vraies trop longtemps) (§2).
4. Une métrique se compte (**compteur**), se lit (**jauge**) ou se répartit dans des seaux (**histogramme**) ; ses étiquettes ne prennent jamais une valeur par requête (§2).
5. Une alerte se **teste** comme du code (`promtool test rules`) : une alerte jamais déclenchée ne protège rien (§2).
6. Un modèle se dégrade sans changer : les entrées **dérivent**. Le **PSI** mesure l'ampleur d'un changement de distribution, le **test KS** dit s'il peut être dû au hasard (§3).
7. Une dérive des entrées n'est pas forcément une perte d'accuracy : on la surveille sans étiquettes, on vérifie la performance avec (§3).
8. On déploie **progressivement** : un **canary** reçoit une petite part du trafic, une règle écrite d'avance décide de la promotion ou du **retour arrière** (§4).
9. **Kubernetes** maintient le nombre de pods demandé ; un **Service** répartit les requêtes entre les pods **prêts** ; les **sondes** et les **ressources** décident de qui reçoit du trafic et de qui est tué (§5).
10. Une **chaîne de livraison** (CI/CD) vérifie, construit une image étiquetée par sa version, la livre, la déploie, la contrôle, et revient en arrière seule si quelque chose échoue (§6).

Le chemin d'une image, du lab à la production :

```mermaid
flowchart LR
  subgraph dev["VM dev"]
    K["tes katas<br>+ api/app.py"] --> I["image<br>trivision-api:v2"]
    T["Triton<br>(étapes B et C)"]
  end
  subgraph services["VM services"]
    A["API (Compose)"] --> P["Prometheus"] --> G["Grafana"]
    P --> AM["Alertmanager"] --> L["alert-log"]
  end
  subgraph k3s["k3s : worker-1 et worker-2"]
    D["Deployment<br>3 pods v1 + canary v2"] --> S["Service<br>port 30080"]
  end
  I -->|"registre privé (P03)"| A
  I -->|"docker save | ssh … import"| D
```

---

## §1 · Servir : en ligne, par lots, en flux, et un serveur d'inférence

*Exercices : P12.1, P12.2, P12.9, P12.13, P12.16.*

**Pourquoi.** En P06, tu as écrit une API maison pour un petit modèle. Elle suffit souvent. Mais quand une équipe sert dix modèles, dans trois formats, sur des CPU et des GPU, réécrire à chaque fois le chargement, le regroupement des requêtes, les métriques et les versions coûte cher, et chaque API a ses bugs. Un **serveur d'inférence** fait ce travail une fois pour toutes.

> 🔗 **Pont** — P06 §6 : l'inférence **en ligne** répond à chaque requête dès qu'elle arrive ; l'inférence **par lots** note un grand ensemble d'un coup, à un moment choisi ; le **regroupement dynamique** (*dynamic batching*) attend quelques millisecondes pour calculer ensemble les requêtes qui arrivent. P11 §1 : un batch plus grand augmente le débit **et** la latence de chaque appel.

> 📖 **Définitions**
> - **Inférence en flux** (*streaming*) : les données arrivent comme une suite d'**événements** dans un journal partagé (Apache Kafka est le plus répandu : un service qui garde, dans l'ordre, les messages publiés par des producteurs, et que des consommateurs lisent à leur rythme) ; un consommateur note chaque événement au fil de l'eau et publie le résultat. Ni requête qui attend une réponse, ni lot de la nuit : un débit continu, une latence de quelques secondes.
> - **Serveur d'inférence** (*inference server*) : un programme qui charge des modèles et les sert par un protocole standard, avec regroupement, versions et métriques intégrés. **Triton Inference Server** (NVIDIA, licence BSD-3) en est l'exemple le plus répandu ; il sert des modèles ONNX, PyTorch, TensorRT, OpenVINO ou Python, sur CPU comme sur GPU.
> - **Dépôt de modèles** (*model repository*) : un dossier par modèle, qui contient un fichier de configuration `config.pbtxt` et un sous-dossier numéroté par **version** (`1/`, `2/`), chacun avec le fichier du modèle.
> - **Protocole KServe v2** : l'API HTTP (et gRPC, un protocole d'appel à distance de Google, plus compact que HTTP avec du JSON) commune à Triton et à d'autres serveurs : `GET /v2/health/ready`, `GET /v2/models/<modèle>` (ses entrées et sorties), `POST /v2/models/<modèle>/infer`.

| Il faut… | Mode |
|---|---|
| une réponse pendant que la machine attend (le bras du tapis) | en ligne |
| noter tout l'historique avec le nouveau modèle | par lots |
| réagir à chaque événement d'un journal, en quelques secondes | en flux |
| servir plusieurs modèles et formats avec les mêmes outils | un serveur d'inférence, en ligne |

**Un exemple qui tourne : le dépôt de TriVision.** Le kit du lab range les deux fichiers de P11 comme deux versions d'un même modèle :

```text
model_repository/
└── trivision/
    ├── config.pbtxt
    ├── 1/model.onnx      # teacher.onnx de P11 (float32, 44,8 Mo)
    └── 2/model.onnx      # teacher_u8_channel.onnx de P11 (int8 U8S8, 11,4 Mo)
```

Le fichier de configuration est au format texte de **protobuf** (le format de données de Google, P11 §2) :

```text
name: "trivision"
backend: "onnxruntime"
max_batch_size: 32
input [ { name: "images", data_type: TYPE_UINT8, dims: [ 3, 96, 128 ] } ]
output [ { name: "logits", data_type: TYPE_FP32, dims: [ 6 ] } ]
version_policy: { latest: { num_versions: 1 } }
instance_group [ { count: 1, kind: KIND_CPU } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }
```

- `backend: "onnxruntime"` : le **backend**, la bibliothèque qui exécute le modèle (ici ONNX Runtime, celui de P11) ;
- `max_batch_size: 32` : le modèle accepte un batch ; les `dims` ne décrivent **qu'une** image, Triton ajoute la dimension du batch devant ;
- `version_policy` : quelles versions servir. `latest: { num_versions: 1 }` sert la plus haute (ici, la 2) ; `specific: { versions: [ 1, 2 ] }` sert exactement celles de la liste ; `all: {}` les sert toutes ;
- `instance_group` : combien de **copies** (*instances*) du modèle tournent en parallèle, et où (`KIND_CPU`). Chaque copie garde ses propres poids en mémoire (deux copies : deux fois 11,4 Mo de poids, plus leurs tampons), et toutes se partagent les mêmes cœurs : sur 2 vCPU, une deuxième copie aide seulement si la première laisse des cœurs inoccupés ;
- `dynamic_batching` : regrouper les requêtes, en attendant au plus 2 000 µs (2 ms).

**Résultat** (machine de génération, Triton 2.75.0 ; le serveur a été lancé hors de son image Docker, faute de place disque : voir le lab, étape B). Au démarrage, le journal se termine par le tableau des modèles et les trois ports : HTTP (8000), gRPC (8001), métriques (8002) :

```text
| trivision         | 2       | READY  |
| trivision_nobatch | 1       | READY  |
"Started GRPCInferenceService at 0.0.0.0:8001"
"Started HTTPService at 0.0.0.0:8000"
"Started Metrics Service at 0.0.0.0:8002"
```

Puis le client du kit (`triton_client.py`) interroge le serveur :

```text
GET /v2/health/live: 200
GET /v2/health/ready: 200
GET /v2/models/trivision/ready: 200
378 validation images in requests of 8: logits (378, 6) float32; accuracy 0.894
```

Le serveur répond par la version 2, l'int8 : on retrouve les 0,894 d'accuracy de P11 §3. La requête porte les pixels en **octets bruts** après un court en-tête JSON (l'extension *binary data* de Triton) : 36 864 octets par image, contre 181 333 en JSON (une liste de nombres écrits en texte), 4,9 fois plus. Pour que le serveur sache où le JSON s'arrête, le client donne sa longueur dans l'en-tête HTTP `Inference-Header-Content-Length`, et, dans le JSON, la taille en octets de chaque tenseur qui suit (`"binary_data_size"`).

> ✅ **Comment vérifier** — `GET /v2/models/trivision/ready` répond 200 ; `GET /v2/models/trivision/config` rend la configuration **complétée** par Triton (le lab te la fait lire) ; une prédiction sur des images dont tu connais la classe redonne l'accuracy de P11.

**Le regroupement dynamique, mesuré.** Les requêtes d'une image arrivent une à une. Le **planificateur** de Triton les met dans une **file** ; quand une copie du modèle est libre, il forme un batch avec ce qui attend, en patientant au plus `max_queue_delay_microseconds` pour le compléter. Triton compte, sur sa page de métriques (port 8002), les images calculées (`nv_inference_count`) et les appels du modèle (`nv_inference_exec_count`) : leur rapport est le nombre moyen d'images par appel, 1 sans regroupement. Le kata P12.9 écrit la même logique de file en **asyncio**, et l'API du lab s'en sert.

> 🧩 **Le minimum à savoir — asyncio** — `asyncio` est le module de Python pour faire avancer plusieurs attentes à la fois dans un seul thread. Une **coroutine** (`async def`) est une fonction qui peut se mettre en pause sur un `await` ; la **boucle d'événements** fait alors avancer une autre coroutine. Une **tâche** (`asyncio.create_task(coro)`) fait tourner une coroutine en fond. Un **futur** (`loop.create_future()`) est une boîte vide qu'on attend (`await future`) jusqu'à ce que quelqu'un y mette un résultat (`future.set_result(x)`) ou une erreur (`future.set_exception(e)`). `asyncio.Queue` est une file : `await queue.get()` attend un élément ; `asyncio.wait_for(…, délai)` lève `TimeoutError` si le délai passe. `await asyncio.to_thread(f, x)` exécute la fonction **bloquante** `f` dans un thread, sans bloquer la boucle. `asyncio.run(coro)` lance une boucle, exécute la coroutine et la ferme. FastAPI (P06) fait tourner ses routes `async def` dans une telle boucle : un calcul long qui bloque la boucle bloque toutes les requêtes.

> 💡 **Intuition** — Une navette d'aéroport. Si elle part dès qu'un voyageur monte, chacun attend peu, mais elle transporte un passager par trajet. Si elle attend deux minutes, elle se remplit : plus de passagers par heure, mais le premier monté patiente. L'analogie s'arrête là : une navette pleine met autant de temps qu'une vide, alors qu'un batch de 8 images coûte plus qu'une image seule, seulement bien moins que 8 fois plus.

`load_test.py` lance N **clients** (des threads) qui envoient chacun une image, attendent la réponse, puis recommencent, pendant 10 s par niveau. Il lit aussi, sur la page de métriques du serveur, combien d'images ont été calculées par appel du modèle. Mesures de génération (2 vCPU ; les clients tournent sur les mêmes cœurs que le serveur et lui prennent du calcul ; chaque paire avec et sans regroupement est mesurée à la suite, dans les mêmes conditions) :

| serveur | clients | req/s | p50 (ms) | p99 (ms) | images par appel |
|---|---|---|---|---|---|
| Triton, sans regroupement | 1 | 363 | 2,7 | 4,1 | 1,00 |
| Triton, sans regroupement | 4 | 528 | 7,5 | 9,3 | 1,00 |
| Triton, sans regroupement | 16 | 466 | 34,3 | 39,6 | 1,00 |
| Triton, regroupement (2 ms) | 1 | 190 | 5,2 | 6,3 | 1,00 |
| Triton, regroupement (2 ms) | 4 | 506 | 7,7 | 12,9 | 2,05 |
| Triton, regroupement (2 ms) | 16 | 532 | 30,6 | 43,7 | 5,79 |
| API du lab, sans regroupement | 1 | 237 | 3,8 | 9,2 | — |
| API du lab, sans regroupement | 16 | 326 | 47,2 | 88,3 | — |
| API du lab, ton kata P12.9 (2 ms, 8 au plus) | 1 | 167 | 5,8 | 8,5 | 1,00 |
| API du lab, ton kata P12.9 (2 ms, 8 au plus) | 16 | 441 | 35,2 | 63,4 | 7,32 |

Trois leçons. **Seul, on paie l'attente** : avec un client, chaque requête attend les 2 ms de la file pour rien : le débit est presque divisé par deux pour Triton, réduit de 30 % pour l'API. **À plusieurs, on gagne** : avec 16 clients, les batches montent à 6 ou 7 images, et l'API du lab passe de 326 à 441 requêtes par seconde (+35 %), avec une queue plus courte (p99 63 ms au lieu de 88). **Le gain dépend du modèle et du matériel** : en P11, ce modèle int8 calculait 836 images/s en batches de 32, contre environ 570 une par une (1 000 ms / 1,76 ms, sa latence médiane pour une image : 1,5 fois moins) ; sur un GPU, l'écart est bien plus grand (P06 §6). Sur 2 vCPU partagés, deux mesures du même réglage ont différé de 20 % (395 puis 326 requêtes par seconde pour l'API sans regroupement) : on compare des écarts francs, pas des décimales (P11 §1).

> ⚠️ **Pièges**
> - **L'image de Triton fait 9,8 Go à télécharger** (la somme de ses 46 couches compressées, lue dans la fiche descriptive de l'image sur le registre : son *manifeste d'image*, sans rapport avec les manifestes Kubernetes du §5) : elle contient CUDA, TensorRT, PyTorch… Prévois l'espace disque (`df -h`) et le temps, et garde-la pour le projet PJ3 (TriVision 2 en production, après ce module) plutôt que de la retélécharger.
> - **Le batch dans `dims`** : avec `max_batch_size` non nul, les `dims` décrivent un seul exemple. Écrire `dims: [ -1, 3, 96, 128 ]` ferait attendre au serveur un tenseur à cinq dimensions.
> - **Le mauvais type ou la mauvaise forme** : Triton refuse la requête avec un statut 400 et un message précis, recopié du lab : `inference input 'images' data-type is 'FP32', but model 'trivision' expects 'UINT8'`, ou `unexpected shape for input 'images' for model 'trivision'. Expected [-1,3,96,128], got [2,3,48,64]`.
> - **La configuration complétée en silence** : Triton ajoute ce que tu n'as pas écrit. Ici, `preferred_batch_size: [32]`, choisi par le backend ONNX Runtime. Lis toujours `GET /v2/models/<modèle>/config`.
> - **Un délai de regroupement trop long** : il s'ajoute à la latence de chaque requête quand le trafic est faible. Règle de départ : une fraction du temps de calcul d'un batch (ici, 2 ms pour 2 à 5 ms de calcul), puis la mesure.

> 🏭 **En entreprise** — Triton est souvent déployé derrière une API maison qui fait l'authentification et la logique métier, et appelle Triton en gRPC. On règle le nombre d'instances et le délai de regroupement avec l'outil de mesure de NVIDIA (*Performance Analyzer*), on garde plusieurs versions chargées pour revenir en arrière sans redémarrage. Les grands modèles de langue ont leurs propres serveurs (vLLM, P20), qui regroupent token par token. Un recruteur attend que tu saches dire quand une API maison suffit, et ce que coûte le regroupement.

---

## §2 · Observer : journaux, métriques, tableaux de bord, alertes

*Exercices : P12.3, P12.8, P12.12, P12.14.*

**Pourquoi.** Un service en production tourne la nuit, sans personne devant. Quand il ralentit, renvoie des erreurs ou se met à mal classer, il faut l'apprendre **avant** les utilisateurs, et pouvoir comprendre ce qui s'est passé après coup. Sans mesures, on ne peut ni l'un ni l'autre.

> 💡 **Intuition** — Le tableau de bord d'une voiture et la boîte noire d'un avion. Les **métriques** sont les cadrans (vitesse, température : quelques nombres, en continu) ; les **alertes**, les voyants qui s'allument quand un cadran sort de sa zone ; les **journaux**, la boîte noire (chaque événement, avec ses détails, qu'on relit après l'incident). L'analogie s'arrête là : un voyant de voiture est réglé à l'usine ; tes seuils d'alerte, c'est toi qui les choisis, et ils peuvent être faux.

> 📖 **Définitions**
> - **Journal structuré** (*structured log*) : un événement par ligne, au format JSON (des paires clé et valeur), avec un **identifiant de requête** (*request id*) qui relie les lignes d'une même requête. Un outil de collecte (Loki, Elasticsearch) peut alors filtrer « toutes les prédictions de la version v2 sous 0,5 de confiance ».
> - **Métrique** : une **série temporelle**, c'est-à-dire une suite de valeurs datées, identifiée par un **nom** et des **étiquettes** (*labels*) : `trivision_http_requests_total{route="/predict", status="500"}`. Trois types : le **compteur** (*counter*), qui ne fait que monter (des requêtes, des erreurs) ; la **jauge** (*gauge*), qui monte et descend (une mémoire, un PSI) ; l'**histogramme** (*histogram*), qui range chaque observation dans des **seaux** (*buckets*) cumulés, `le="0.01"` comptant les durées inférieures ou égales à 10 ms.
> - **Prometheus** : la base de données de métriques de référence (projet libre de la CNCF, la *Cloud Native Computing Foundation*, une fondation qui héberge des logiciels d'infrastructure, dont Kubernetes du §5). Il **vient lire** (*scrape*), toutes les 15 s ici, la page `/metrics` de chaque **cible**, et garde les valeurs 15 jours. **PromQL** est son langage de requêtes.
> - **Grafana** : l'outil de **tableaux de bord** : des graphiques, chacun défini par une requête PromQL.
> - **Règle d'alerte** : une requête PromQL et une durée `for` ; quand la requête rend une valeur, l'alerte est **en attente** (*pending*) ; si elle en rend une pendant toute la durée `for`, elle **se déclenche** (*firing*). **Alertmanager** reçoit les alertes déclenchées, les regroupe, et les envoie à un **destinataire** (un e-mail, une messagerie, un outil d'astreinte) ; ici, par un **webhook** (une requête HTTP `POST` envoyée à une adresse choisie à chaque alerte) vers `alert-log`, un petit service qui les affiche.

**Un exemple qui tourne : la page `/metrics` de l'API.** Ton kata P12.8 ajoute à l'API un intergiciel (*middleware* : une fonction qui entoure le traitement de chaque requête) qui compte chaque requête et chronomètre sa durée. Extrait réel, après 4 244 requêtes, dont 820 en panne (des pannes injectées exprès, voir plus bas) :

```text
# TYPE trivision_http_requests_total counter
trivision_http_requests_total{method="POST",route="/predict",status="200"} 3424.0
trivision_http_requests_total{method="POST",route="/predict",status="500"} 820.0
trivision_http_request_duration_seconds_bucket{le="0.005",method="POST",route="/predict"} 2464.0
trivision_http_request_duration_seconds_bucket{le="0.01",method="POST",route="/predict"} 4139.0
trivision_http_request_duration_seconds_bucket{le="0.025",method="POST",route="/predict"} 4242.0
trivision_http_request_duration_seconds_bucket{le="+Inf",method="POST",route="/predict"} 4244.0
trivision_input_psi{feature="brightness"} 0.045575671462167594
```

Lis les seaux : 2 464 requêtes ont pris 5 ms au plus, 4 139 au plus 10 ms, toutes moins de 25 ms sauf deux. Les seaux sont **cumulés** : chacun contient les précédents. Le compteur, lui, ne sert à rien tel quel (« 3 424 depuis le démarrage ») : PromQL en tire un **débit** avec `rate()`.

**PromQL, l'essentiel.** Trois fonctions suffisent pour un service :

| requête | ce qu'elle rend (mesure de génération, avec 20 % de pannes injectées) |
|---|---|
| `sum by (status) (rate(trivision_http_requests_total{route="/predict"}[1m]))` | requêtes par seconde de chaque statut : `200` 15,9 ; `500` 4,1 |
| `sum(rate(…{route="/predict", status=~"5.."}[1m])) / sum(rate(…{route="/predict"}[1m]))` | la part d'erreurs : 0,206 |
| `histogram_quantile(0.99, sum by (le) (rate(trivision_http_request_duration_seconds_bucket{route="/predict"}[1m])))` | la p99, estimée par les seaux : 0,018 s |

- `rate(x[1m])` : l'augmentation moyenne par seconde d'un compteur sur la dernière minute ; il lui faut **au moins deux** valeurs dans la fenêtre ;
- `sum by (status) (…)` : additionne les séries, en gardant l'étiquette `status` ;
- `status=~"5.."` : une **expression régulière** (un motif de texte) : trois caractères qui commencent par 5 ;
- `histogram_quantile(0.99, …)` : retrouve un percentile en supposant les valeurs réparties uniformément dans chaque seau ; c'est une **estimation**, aussi bonne que les seaux sont fins.

**Les signaux à suivre.** Pour un service, la méthode **RED** : le débit (*Rate*), les erreurs (*Errors*), la durée (*Duration*). Pour un modèle, en plus, trois signaux : la distribution des **classes prédites** (`trivision_predictions_total`, un compteur dont l'étiquette `label` vaut le nom de la classe), la **confiance** du modèle (l'histogramme `trivision_prediction_confidence` : la probabilité de la classe choisie) et la **dérive des entrées** (la jauge `trivision_input_psi`, §3), car un modèle qui se trompe répond toujours 200. Le tableau de bord du kit (6 graphiques) les montre tous.

**Les alertes, mesurées.** Le lab injecte 20 % de pannes dans l'API (`TRIVISION_FAULT_RATE=0.2`, l'**injection de pannes** : provoquer exprès une panne pour vérifier que la surveillance la voit). La règle `TriVisionHighErrorRate` (part d'erreurs > 5 % pendant 2 min) passe en attente de 20 à 35 s après le début des pannes (le temps que deux lectures voient les erreurs), se déclenche 2 min plus tard, et `alert-log` affiche :

```text
FIRING   TriVisionHighErrorRate severity=page since=2026-12-04T23:53:51 | More than 5 % of the /predict requests fail
```

**Une alerte se teste.** `promtool` (l'outil de contrôle livré avec Prometheus) rejoue des séries écrites à la main contre tes règles : `promtool test rules alerts_test.yml`. Le kata P12.12 te donne des règles qui ne se déclenchent jamais ; promtool dit lesquelles :

```text
  FAILED:
    alertname: TriVisionHighErrorRate, time: 15m,
        exp:[ 0: Labels:{alertname="TriVisionHighErrorRate", severity="page"} … ],
        got:[]
```

> ✅ **Comment vérifier** — Dans Prometheus, la page *Status → Targets* doit montrer chaque cible `up` ; la page *Alerts*, chaque règle `inactive` au repos. Puis provoque la panne que l'alerte doit voir, et attends-la : une alerte qu'on n'a jamais vue se déclencher n'est pas une alerte.

> ⚠️ **Pièges**
> - **L'explosion de cardinalité** : une étiquette qui prend une valeur par requête (l'URL brute `/items/123`, un identifiant de client) crée une série par valeur ; Prometheus garde chacune en mémoire et finit par saturer. Les étiquettes prennent quelques valeurs connues d'avance ; l'identifiant va dans le **journal**.
> - **Une étiquette mal écrite** : `status="5xx"` ne correspond à aucune série (les valeurs sont `"500"`, `"503"`…) ; la requête ne rend rien, l'alerte ne se déclenche jamais, sans aucune erreur. Mesuré : la même requête avec `status=~"5.."` rend 4,1 par seconde, avec `status="5xx"` un résultat vide.
> - **Une fenêtre trop courte** : `rate(…[15s])` avec une lecture toutes les 15 s ne contient qu'une valeur ; `rate()` ne rend rien. Règle : une fenêtre d'au moins **4 fois** l'intervalle de lecture.
> - **Une moyenne de latences** : elle cache la queue (P06 §5). Remède : les seaux et `histogram_quantile`.
> - **Trop d'alertes** : une alerte qui sonne pour rien apprend à l'ignorer. On n'**appelle** une personne (`severity: page`) que pour ce qui touche les utilisateurs ; le reste ouvre un ticket.

> 🏭 **En entreprise** — Les équipes écrivent un **SLO** (P11 §1) et alertent sur sa consommation : « à ce rythme d'erreurs, le budget du mois sera épuisé dans 6 heures » (le *burn rate* du livre *Site Reliability Engineering* de Google). Les journaux vont dans Loki ou Elasticsearch, les traces de requêtes (le chemin d'une requête à travers plusieurs services) dans un outil de **traçage** décrit par la norme OpenTelemetry. Un recruteur attend RED, les trois signaux propres à un modèle, et une alerte que tu as vue se déclencher.

---

## §3 · La dérive : quand le monde change sous le modèle

*Exercices : P12.4, P12.7, P12.14.*

**Pourquoi.** Le modèle de TriVision ne change pas une fois déployé ; le tapis, si. Une lampe faiblit, la caméra est remplacée, un fournisseur livre des emballages d'une nouvelle couleur. Les images ne ressemblent plus à celles de l'entraînement, et le modèle continue de répondre, sans erreur, avec assurance. C'est l'échec **silencieux** des systèmes de ML : il faut le rendre **bruyant**.

> 💡 **Intuition** — Un correcteur qui a appris sur des copies écrites au stylo bleu reçoit des copies au crayon gris pâle. Il corrige toujours, avec la même assurance, mais lit mal certains mots. On peut voir que l'encre a changé **sans** relire les copies (la dérive des entrées) ; savoir s'il corrige plus mal demande de **revérifier** quelques copies à la main (les étiquettes). L'analogie s'arrête là : le correcteur s'adapterait au crayon ; le modèle, jamais, tant qu'on ne le réentraîne pas.

> 📖 **Définitions**
> - **Dérive des données** (*data drift*, ou *covariate shift*) : la distribution des **entrées** change (des images plus sombres). **Dérive des classes** (*label shift*) : les proportions des classes changent (plus de métal ce mois-ci). **Dérive du concept** (*concept drift*) : la **relation** entre l'entrée et la bonne réponse change (un nouveau plastique qui ressemble à du verre) ; seule celle-là exige des étiquettes pour être vue.
> - **Référence** : les valeurs qu'avait la variable à l'entraînement (ici, la luminosité et le contraste des 1 765 images d'entraînement) ; **fenêtre** : les dernières valeurs de production (ici, les 200 dernières images).
> - **PSI** (*Population Stability Index*, indice de stabilité de la population) : on découpe la référence en intervalles de même effectif (ses **quantiles** : 10 intervalles de 10 % chacun), on mesure la part $p_i$ de la référence et la part $q_i$ de la fenêtre dans chaque intervalle, et $\mathrm{PSI} = \sum_i (q_i - p_i)\ln(q_i/p_i)$. Usage : sous 0,1, stable ; de 0,1 à 0,25, à surveiller ; au-dessus de 0,25, une dérive nette.

> 🔗 **Pont** — workbookIA ch. 6, §6.9 : la divergence de Kullback-Leibler $\mathrm{KL}(q \parallel p) = \sum_i q_i \ln(q_i/p_i)$, nulle si $q = p$ et pas symétrique. Le PSI est la somme des deux sens : $\mathrm{PSI} = \mathrm{KL}(q \parallel p) + \mathrm{KL}(p \parallel q)$ (développe $(q_i - p_i)\ln(q_i/p_i)$ pour le voir). C'est pourquoi il ne dépend pas de l'ordre de $p$ et $q$, et pourquoi une part nulle le rend infini : le kata la remplace par un petit $\varepsilon$.

> 🧩 **Le minimum à savoir — le test de Kolmogorov-Smirnov** — La **fonction de répartition empirique** d'un échantillon, $F(x)$, est la part de ses valeurs inférieures ou égales à $x$ : elle monte par marches de 0 à 1. Le test de **Kolmogorov-Smirnov** à deux échantillons (KS) compare deux échantillons par le plus grand écart vertical entre leurs fonctions de répartition, $D = \max_x |F_{\text{réf}}(x) - F_{\text{fen}}(x)|$, entre 0 (identiques) et 1 (sans aucun recouvrement). Sous l'hypothèse nulle « les deux échantillons viennent de la même loi » (workbookIA ch. 8, §8.6), la loi de $D$ est connue : la **p-valeur** dit à quel point un écart aussi grand serait rare par hasard. Avec beaucoup de données, un écart minuscule devient « significatif » ; avec peu, un grand écart peut ne pas l'être. Le kata P12.7 calcule $D$ et prend la p-valeur dans SciPy ; le chapitre B7 de workbookIA y reviendra.

**Un exemple qui tourne : assombrir les images.** Simulons une lampe qui faiblit : chaque pixel des 378 images de validation est multiplié par un facteur. Avec tes fonctions du kata P12.7 et le modèle int8 (mesures de génération) :

| facteur | accuracy | confiance médiane | PSI luminosité | PSI contraste |
|---|---|---|---|---|
| 1 (images normales) | 0,894 | 0,867 | 0,02 | 0,02 |
| 0,85 | 0,886 | 0,842 | 2,65 | 0,28 |
| 0,7 | 0,865 | 0,795 | 7,20 | 1,61 |
| 0,6 | 0,815 | 0,731 | 8,28 | 3,21 |

Ces PSI comparent les 378 images à la référence. Sur une fenêtre de 200 images tirées au hasard, comme au lab, ils varient d'une fenêtre à l'autre : à 0,6, celui du contraste a valu de 3,2 à 3,8 selon les mesures.

Deux leçons. **La dérive n'est pas la perte** : à 0,85, le PSI de la luminosité est énorme (2,65) alors que l'accuracy ne perd que 0,8 point ; le modèle, entraîné avec des variations, tolère ce changement. Une alerte de dérive dit « les entrées ont changé, va voir », pas « le modèle se trompe ». **Des signaux sans étiquettes** : la **confiance** du modèle (sa plus grande probabilité) baisse avec l'accuracy (0,867 puis 0,731), et la répartition des classes prédites change (à 0,6 : 89 images classées `plastic` au lieu de 74, 76 `paper` au lieu de 90). Ces signaux se lisent en production, tout de suite ; l'accuracy, il faut attendre les étiquettes.

**Au lab, l'alerte complète.** L'API calcule le PSI des 200 dernières images toutes les 50 images, et l'expose (la jauge `trivision_input_psi`, une série par variable). À la génération, avec des images assombries à 0,6, la règle `TriVisionInputDrift` (PSI > 0,25 pendant 2 min) est passée en attente 14 s après le début, s'est déclenchée 2 min plus tard, et s'est résolue moins d'une minute après le retour d'images normales (le temps que la fenêtre de 200 images se renouvelle, 10 s à 20 images/s, et que Prometheus relise la jauge). Le lab te fait vivre la même scène, avec un autre facteur.

**Deux tests valent mieux qu'un.** Le kata déclare une dérive quand le changement est **grand** (PSI ≥ 0,25) **et** **peu probable par hasard** (p-valeur KS < 0,01). Sur une fenêtre de 12 valeurs tirées de la même loi que la référence, le PSI dépasse 0,25 presque à chaque fois par le seul hasard (996 tirages sur 1 000, médiane 2,3), mais la p-valeur reste grande : pas d'alerte. Sur 200 000 valeurs décalées de 0,05 écart type, la p-valeur est minuscule, mais le PSI reste sous 0,25 : pas d'alerte non plus. Les deux tests du kata (P12.7) vérifient ces deux cas.

**La boucle de réentraînement.** Détecter ne suffit pas, il faut décider (P11 §6 : une règle écrite d'avance) :

```mermaid
flowchart LR
  M["surveiller<br>PSI, confiance, classes"] -->|"alerte de dérive"| E["examiner<br>quelles images ? quelle cause ?"]
  E -->|"cause matérielle<br>(lampe, caméra)"| F["réparer la ligne"]
  E -->|"le monde a changé"| L["étiqueter un échantillon<br>récent"]
  L --> R["réentraîner<br>(PJ2) sur anciennes + nouvelles"]
  R --> V["valider<br>budget fixé d'avance"]
  V --> C["déployer en canary (§4)"]
  C --> M
```

> ✅ **Comment vérifier** — Le PSI d'une fenêtre tirée de la même loi que la référence doit rester le plus souvent sous 0,1 (au lab, sur des fenêtres de 200 images de validation : de 0,01 à 0,10, avec des pointes vers 0,15 ; c'est le hasard d'une petite fenêtre, et la règle d'alerte, à 0,25 pendant 2 min, n'y réagit pas) ; puis provoque une dérive connue (images assombries) et vérifie que la jauge et l'alerte la voient.

> ⚠️ **Pièges**
> - **Une fenêtre trop petite** : sur 20 images, le PSI saute au hasard. Remède : une fenêtre de quelques centaines, et la p-valeur KS en garde-fou.
> - **Une référence mal choisie** : la référence est ce que le modèle a **appris** (l'entraînement), pas une journée de production quelconque.
> - **Des intervalles fixés sur la fenêtre** au lieu de la référence : ils bougent avec la dérive qu'ils doivent mesurer. Remède : les quantiles de la **référence**, calculés une fois.
> - **Une dérive confondue avec une panne** : une caméra en panne envoie des images noires ; c'est un problème d'entrée à traiter tout de suite (§2), pas un réentraînement.
> - **Journaliser les images elles-mêmes** sans raison : ce sont des données, parfois personnelles (un visage dans le champ de la caméra). On garde des statistiques, et un échantillon d'images seulement si la politique de l'entreprise (et le RGPD, le règlement européen sur les données personnelles) le permet.

> 🏭 **En entreprise** — Des bibliothèques comme Evidently ou NannyML calculent ces tests sur des dizaines de variables et estiment même la performance sans étiquettes. Les équipes surveillent la dérive des entrées **et** des sorties, font étiqueter chaque semaine un petit échantillon par des humains pour mesurer la vraie accuracy, et réentraînent selon un calendrier ou sur alerte, avec la même validation qu'au premier entraînement. Un recruteur attend la différence entre dérive des données et dérive du concept, et ce qu'on fait **après** l'alerte.

---

## §4 · Déployer sans casser

*Exercices : P12.5, P12.15, P12.18.*

**Pourquoi.** Chaque nouvelle version est un risque : un bug, un modèle moins bon sur une classe, un temps de chargement plus long. Remplacer d'un coup l'ancienne version par la nouvelle, c'est parier toute la production à chaque livraison. On veut l'inverse : exposer d'abord **peu** d'utilisateurs, **mesurer**, et pouvoir **revenir en arrière** en quelques secondes.

> 💡 **Intuition** — Un nouveau plat au restaurant. On ne remplace pas toute la carte un samedi soir : on le propose d'abord à une table sur quatre (canary), ou on le fait goûter en cuisine sans le servir (shadow), ou on prépare la nouvelle salle à côté et on y bascule tout le monde d'un coup, en gardant l'ancienne prête (blue/green). L'analogie s'arrête là : en cuisine on goûte ; en production, on mesure, avec une règle écrite d'avance.

> 📖 **Définitions**
> - **Recréer** (*recreate*) : arrêter l'ancienne version, démarrer la nouvelle. Simple ; une coupure.
> - **Mise à jour progressive** (*rolling update*) : remplacer les copies une par une ; jamais de coupure si les nouvelles copies ne reçoivent du trafic qu'une fois **prêtes**. C'est le comportement par défaut de Kubernetes (§5).
> - **Blue/green** : deux environnements complets ; le trafic passe de l'ancien (bleu) au nouveau (vert) d'un seul coup, en changeant l'aiguillage ; on revient en arrière par le même aiguillage. Coûte le double de machines pendant la bascule.
> - **Canary** (le canari des mineurs, qui signalait le gaz avant les hommes) : la nouvelle version reçoit une **petite part** du trafic ; on compare ses mesures à celles de l'ancienne, puis on la **promeut** (elle prend tout le trafic) ou on la **retire**.
> - **Shadow** (miroir) : la nouvelle version reçoit une **copie** des requêtes, mais ses réponses ne sont pas renvoyées ; on compare ses prédictions à celles de la version en service (l'accord de P11 §6), sans aucun risque pour les utilisateurs.
> - **Retour arrière** (*rollback*) : revenir à la version précédente, qu'on garde prête (une image étiquetée, une révision Kubernetes).

| stratégie | risque pour les utilisateurs | coût | ce qu'elle permet de mesurer |
|---|---|---|---|
| recréer | tous, et une coupure | aucun | rien avant la panne |
| mise à jour progressive | tous, peu à peu | une copie de plus | que la version démarre (sondes) |
| blue/green | tous, d'un coup | le double, le temps de la bascule | rien de plus ; mais un retour instantané |
| canary | une part (25 % au lab) | une copie | erreurs, latence, prédictions, sur du vrai trafic |
| shadow | aucun | la nouvelle version entière, à blanc | l'accord des prédictions, la latence |

**Un exemple qui tourne (lab, étape H).** Au lab, trois pods servent la version v1 (le modèle float32 de P11), et un pod **canary** sert la v2 (l'int8) ; le Service de Kubernetes envoie chaque nouvelle connexion à l'un des quatre pods prêts, soit environ un quart du trafic au canary. Le script `canary_check.py` envoie 400 images, lit l'en-tête `X-Model-Version` de chaque réponse, puis applique la règle écrite **avant** le déploiement :

```text
the canary may be promoted if its error rate is at most the stable one + 1 point,
and its p95 at most 1.2 times the stable one (at least 30 answers each).
```

Cette partie du lab n'a pas pu être exécutée à la génération (voir le lab, étape F) ; sa forme est donnée, tes mesures en tiendront lieu. Le lab te fait ensuite livrer une version **défaillante** (20 % de pannes injectées dans le canary) : la règle doit dire `ROLL BACK`, et l'alerte d'erreurs de §2 se déclencherait aussi.

```mermaid
flowchart LR
  U["requêtes"] --> S["Service<br>trivision-api"]
  S -->|"≈ 75 %"| A["3 pods v1<br>track: stable"]
  S -->|"≈ 25 %"| B["1 pod v2<br>track: canary"]
  B -.->|"règle écrite d'avance"| D{"promouvoir<br>ou retirer ?"}
```

> ✅ **Comment vérifier** — La part du canary est proche de 1/(nombre de pods) ; sa version est lisible dans chaque réponse ; le retour arrière se répète **avant** d'en avoir besoin (le lab le fait), et il se mesure en secondes.

> ⚠️ **Pièges**
> - **Juger un canary sur 20 requêtes** : une erreur de plus, et la règle bascule. Remède : un minimum de réponses par version (30 au lab, bien plus en production), et une fenêtre de temps.
> - **Décider de la règle après avoir vu les chiffres** : on trouve toujours une raison de promouvoir (P11 §6). La règle est écrite avant.
> - **Une nouvelle version incompatible** : un nouveau modèle qui attend un autre format d'entrée casse les clients ; ni le canary ni le retour arrière ne réparent un contrat d'API rompu. Remède : un contrat versionné (P06), et une parité vérifiée (P11 §6).
> - **Un retour arrière jamais essayé** : la vieille image a été supprimée du registre, ou la vieille révision n'est plus gardée. Remède : des images étiquetées qu'on ne supprime pas, `revisionHistoryLimit` (§5).

> 🏭 **En entreprise** — Le canary est automatisé par des outils comme Argo Rollouts ou Flagger, qui font monter la part du trafic par paliers (5 %, 25 %, 50 %) et interrogent Prometheus à chaque palier : la règle de `canary_check.py`, écrite en PromQL. Pour un modèle, le shadow précède souvent le canary : on compare les prédictions sans risque, puis on expose. Un recruteur attend que tu choisisses la stratégie selon le risque, et que tu parles de la règle de décision.

---

## §5 · Kubernetes avec k3s

*Exercices : P12.6, P12.10, P12.11, P12.15, P12.19.*

**Pourquoi.** Avec Compose (P03), tu as lancé des conteneurs sur **une** machine. Si elle tombe, le service tombe ; si la charge double, il faut tout refaire à la main ailleurs. Un **orchestrateur** répartit les conteneurs sur plusieurs machines, en relance quand ils meurent, en ajoute quand on le demande, et remplace une version par une autre sans coupure.

> 💡 **Intuition** — Un chef d'équipe qui a une consigne écrite : « 3 caisses ouvertes, avec la version v1 du logiciel ». Il vérifie sans cesse que la réalité suit la consigne : une caissière part, il en appelle une autre ; on change la consigne pour v2, il remplace les caisses une à une. Tu n'écris jamais « ouvre la caisse 2 » : tu écris **l'état voulu**, il se charge du reste. L'analogie s'arrête là : le chef ne sait pas si un client est content ; Kubernetes ne sait que ce que lui disent les sondes.

> 📖 **Définitions**
> - **Kubernetes** (souvent écrit **k8s**) : l'orchestrateur de conteneurs de référence. On lui décrit l'état voulu dans des **manifestes** YAML (des fichiers de description d'objets, sans rapport avec le manifeste d'une image Docker du §1) ; ses contrôleurs le maintiennent. **k3s** : une distribution légère et complète de Kubernetes, en un seul programme de moins de 100 Mo, faite pour les petits serveurs ; elle embarque ce qu'il faut autour (le moteur de conteneurs containerd, un réseau entre pods, un DNS interne, le service qui traduit les noms des Services en adresses, une base d'état SQLite).
> - **Nœud** (*node*) : une machine du cluster ; ici, `worker-1` (le **serveur** k3s, qui porte aussi le **plan de contrôle**, le cerveau du cluster : l'API, la base d'état, l'ordonnanceur) et `worker-2` (un **agent**, qui fait seulement tourner des conteneurs).
> - **Pod** : la plus petite unité que Kubernetes lance : un ou quelques conteneurs qui partagent une adresse IP. Un pod est jetable : quand il meurt, un autre le remplace, avec une autre adresse.
> - **Deployment** : la consigne « N pods de ce modèle » (*template*), et la façon de passer d'une version à l'autre (`strategy`). Il crée un **ReplicaSet** par version, qui crée les pods.
> - **Service** : une adresse stable devant un ensemble de pods choisis par leurs **étiquettes** (`selector`) ; il répartit les connexions entre ceux qui sont **prêts**. Le type `NodePort` l'ouvre sur un port de chaque nœud (30080 au lab).
> - **Sondes** (*probes*) : la **readiness probe** dit si le pod peut recevoir du trafic (le modèle est chargé) ; la **liveness probe** dit s'il vit encore (sinon, Kubernetes le redémarre).
> - **Ressources** : `requests`, ce que l'ordonnanceur réserve sur un nœud pour placer le pod ; `limits`, le plafond : un conteneur qui dépasse sa limite de **mémoire** est tué par le noyau (**OOMKilled**, *out of memory*).
> - **Espace de noms** (*namespace*, un objet de type `Namespace`) : un dossier qui isole les objets d'un projet ; ici, `trivision`. Presque toutes les commandes du lab prennent `-n trivision`.
> - **`kubectl`** : l'outil en ligne de commande qui parle à l'API de Kubernetes, avec le fichier de connexion `~/.kube/config` (le **kubeconfig**).

```mermaid
flowchart TB
  subgraph cluster["cluster k3s"]
    subgraph w1["worker-1 (serveur : API, état, ordonnanceur)"]
      P1["pod v1"]
      P2["pod v1"]
    end
    subgraph w2["worker-2 (agent)"]
      P3["pod v1"]
      P4["pod v2 (canary)"]
    end
    D["Deployment trivision-api<br>replicas: 3"] -.->|"ReplicaSet"| P1 & P2 & P3
    S["Service trivision-api<br>selector: app=trivision-api"] --> P1 & P2 & P3 & P4
  end
  K["kubectl sur dev"] -->|"port 6443"| w1
  C["clients"] -->|"port 30080 d'un nœud"| S
```

**Un exemple qui tourne : le manifeste du lab** (`k8s/trivision.yaml`, extrait du Deployment) :

```yaml
spec:
  replicas: 3
  selector:
    matchLabels: {app: trivision-api, track: stable}
  strategy:
    type: RollingUpdate
    rollingUpdate: {maxSurge: 1, maxUnavailable: 0}
  template:
    metadata:
      labels: {app: trivision-api, track: stable}
    spec:
      containers:
        - name: api
          image: trivision-api:v1
          ports: [{name: http, containerPort: 8080}]
          resources:
            requests: {cpu: 500m, memory: 384Mi}
            limits: {memory: 768Mi}
          readinessProbe:
            httpGet: {path: /health/ready, port: http}
```

- `selector.matchLabels` doit être inclus dans les `labels` du `template` : c'est ainsi que le Deployment reconnaît **ses** pods ;
- `maxSurge: 1, maxUnavailable: 0` : pendant une mise à jour, au plus un pod de plus que 3, et jamais moins de 3 pods prêts ;
- `500m` : 500 milli-CPU, la moitié d'un cœur ; `384Mi` : 384 mébioctets ($384 \times 2^{20}$ octets) ;
- `port: http` : une sonde peut viser un port par son **nom** ;
- le manifeste complet ajoute `revisionHistoryLimit: 5` : Kubernetes garde les ReplicaSets des 5 dernières versions, ceux vers lesquels `kubectl rollout undo` peut revenir (§4).

Ton kata P12.10 vérifie ces cohérences avant `kubectl apply` ; sur les deux manifestes du kit (`trivision.yaml` et `canary.yaml`), il ne trouve aucun problème (`4 documents (Deployment, Namespace, Service): 0 problem(s)`), et sur le manifeste défaillant du kata P12.11, deux sur trois :

```text
PROBLEM Deployment/trivision-bug: selector-mismatch
PROBLEM Deployment/trivision-bug: probe-port
2 documents (Deployment, Service): 2 problem(s)
```

Le troisième défaut (une limite de mémoire de 64 Mi) ne se voit qu'à l'exécution : la vérification statique ne remplace pas l'essai.

**Les commandes de tous les jours.** `kubectl apply -f fichier.yaml` (créer ou mettre à jour), `kubectl get pods -o wide` (les pods et leur nœud), `kubectl describe pod <nom>` (l'état détaillé et les **événements** : c'est là que se lisent les causes), `kubectl logs <pod>`, `kubectl rollout status|history|undo deployment/<nom>`, `kubectl set image …`, `kubectl scale --replicas=N …`, `kubectl delete pod <nom>`. Toutes prennent `-n trivision` (l'espace de noms).

**Les états à reconnaître.** La colonne `STATUS` de `kubectl get pods` et la colonne `READY` (« 1/1 » : 1 conteneur prêt sur 1) disent ce qui se passe :

| ce que tu vois | ce que c'est | où chercher |
|---|---|---|
| `Pending` | aucun nœud n'a assez de ressources libres pour la demande | `describe pod`, événement `FailedScheduling` |
| `ErrImagePull`, `ImagePullBackOff` | l'image n'est pas sur le nœud, et ne se télécharge pas | le nom et l'étiquette de l'image |
| `Running` mais `0/1` | la readiness probe échoue : le pod ne reçoit pas de trafic | `describe pod`, événement `Unhealthy` |
| `CrashLoopBackOff` | le conteneur meurt et redémarre en boucle, de plus en plus lentement | `logs --previous` ; `describe` : `OOMKilled` ? |

> ✅ **Comment vérifier** — `kubectl get nodes` montre les deux nœuds `Ready` ; `kubectl -n trivision get pods` montre 3 pods `1/1 Running` ; `kubectl -n trivision get endpointslices -l kubernetes.io/service-name=trivision-api` liste leurs adresses (les pods prêts que le Service sert ; l'ancienne commande `get endpoints` est dépréciée depuis Kubernetes 1.33) ; un `curl` sur le port 30080 d'un nœud répond.

> ⚠️ **Pièges**
> - **Un sélecteur qui ne correspond pas aux étiquettes du template** : le serveur d'API refuse le Deployment, avec un message qui contient `` `selector` does not match template `labels` `` (message du code de Kubernetes, à retrouver au lab).
> - **Une sonde sur le mauvais port** : les pods tournent, aucun n'est prêt, le Service n'a aucun point d'entrée ; `describe` montre `Readiness probe failed: … connection refused`.
> - **Une limite de mémoire trop basse** : `OOMKilled`, puis `CrashLoopBackOff`. Mesure d'abord la mémoire réelle (`docker stats`, lab étape D), puis fixe la limite avec une marge.
> - **L'étiquette `latest`** : deux nœuds peuvent avoir deux images différentes sous le même nom, et un retour arrière ne sait pas vers quoi revenir. Remède : une étiquette par version (le kata P12.10 la refuse).
> - **Le pare-feu** : `ufw` bloque le trafic entre pods si on ne lui ouvre pas les réseaux internes de k3s ; la documentation de k3s donne les trois règles nécessaires (lab, étape F).

> 🏭 **En entreprise** — Les clusters de production sont gérés par le fournisseur de cloud (EKS chez Amazon, GKE chez Google, AKS chez Microsoft) ou par une équipe plateforme ; les manifestes sont produits par des outils de modèles (Helm, Kustomize) et appliqués par un outil GitOps (§6). Pour les modèles, KServe ajoute à Kubernetes un objet « service d'inférence » (canary et mise à l'échelle compris) qui sait lancer Triton. Un recruteur attend pods, Deployment, Service, sondes et ressources, et la lecture de `kubectl describe`.

---

## §6 · Livrer en continu : de la modification au déploiement

*Exercices : P12.15, P12.18.*

**Pourquoi.** Au lab, une livraison enchaîne une douzaine de commandes : tests, construction, copie de l'image sur deux nœuds, mise à jour, attente, contrôle. À la main, on finit par en oublier une, un vendredi soir. Écrite une fois dans un script ou un **pipeline**, elle se refait à l'identique, et s'arrête d'elle-même au premier problème.

> 🔗 **Pont** — P02 §9 : l'**intégration continue** (CI, *continuous integration*) rejoue les vérifications (ruff, tests) à chaque poussée sur GitHub Actions. P03 : une image se construit, s'étiquette et se pousse dans un registre. P06 : l'étiquette de l'image porte la version du modèle.

> 📖 **Définitions**
> - **Livraison continue** (CD, *continuous delivery*) : chaque modification validée produit un **artefact** prêt à déployer (ici, une image étiquetée) ; **déploiement continu** (*continuous deployment*) : il est aussi déployé sans intervention humaine. « CI/CD » désigne la chaîne entière.
> - **Pipeline** : la suite d'étapes, chacune condition de la suivante : vérifier, construire, livrer, déployer, contrôler.
> - **Déploiement poussé** (*push*) : la chaîne envoie la nouvelle version au cluster (`kubectl` depuis la CI, ou le script du lab). **Déploiement tiré** (*pull*, ou **GitOps**) : un agent dans le cluster (Argo CD, Flux) lit les manifestes dans un dépôt git et applique tout changement ; le dépôt devient la vérité, et un retour arrière est un `git revert`.
> - **Test de fumée** (*smoke test*) : quelques requêtes réelles juste après le déploiement, pour vérifier que l'essentiel marche.

```mermaid
flowchart LR
  A["1. vérifier<br>manifestes (P12.10)<br>tests des katas"] --> B["2. construire<br>trivision-api:vN"]
  B --> C["3. livrer<br>sur chaque nœud"]
  C --> D["4. déployer<br>rolling update"]
  D --> E["5. contrôler<br>test de fumée"]
  D -->|"pods jamais prêts"| R["retour arrière<br>rollout undo"]
  E -->|"échec"| R
```

**Un exemple qui tourne : `deploy.sh`.** Le script du lab suit ces cinq étapes avec `set -euo pipefail` (s'arrêter à la première commande qui échoue, à la première variable non définie, à la première erreur dans un tube `|`). Deux de ses lignes portent toute la prudence :

```bash
if ! kubectl -n trivision rollout status deployment/trivision-api --timeout=180s; then
  kubectl -n trivision rollout undo deployment/trivision-api; exit 1
fi
```

`rollout status` attend que tous les nouveaux pods soient **prêts** ; s'ils ne le sont pas en 180 s (un modèle qui ne se charge pas, une image absente), le script revient à la révision précédente. Grâce à `maxUnavailable: 0`, les anciens pods n'ont jamais cessé de servir : les utilisateurs n'ont rien vu. Au lab (étape I), tu livres exprès une version au modèle corrompu pour voir ce retour arrière automatique.

**Livrer depuis GitHub.** Ton dépôt du projet PJ3 construira l'image dans la CI et la poussera dans le registre de GitHub (GHCR, *GitHub Container Registry*), à chaque étiquette git `v…`. Exemple, non exécuté ici (il pousse une image publique ou privée sur ton compte) :

```yaml
name: image
on:
  push:
    tags: ["v*"]                 # git tag v3 && git push --tags
permissions:
  contents: read
  packages: write                # pour pousser dans ghcr.io
jobs:
  image:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v7
      - run: |
          echo "${{ secrets.GITHUB_TOKEN }}" | docker login ghcr.io -u "${{ github.actor }}" --password-stdin
          IMAGE="ghcr.io/${{ github.repository_owner }}/trivision-api:${GITHUB_REF_NAME}"
          docker build -f lab/api/Dockerfile -t "$IMAGE" .
          docker push "$IMAGE"
```

- `GITHUB_TOKEN` : un jeton temporaire créé par GitHub pour chaque exécution ; `permissions` lui donne le droit d'écrire des paquets, et rien d'autre ;
- `GITHUB_REF_NAME` : le nom de l'étiquette git (`v3`), qui devient celle de l'image : la version du code, de l'image et du modèle ne font qu'une.

Le déploiement, lui, reste sur le homelab : la CI d'un dépôt public ne doit pas pouvoir agir sur tes machines (P02 §9 : pas de *runner* auto-hébergé, c'est-à-dire de machine du homelab branchée sur la CI, pour un dépôt public). Sur ton homelab, un outil GitOps (Flux, Argo CD) qui **tire** les nouvelles versions serait la suite logique ; le lab s'en tient au script.

> ✅ **Comment vérifier** — Une livraison réussie se termine par `deployed trivision-api:vN` et un test de fumée où **toutes** les réponses portent la nouvelle version ; une livraison ratée se termine par un retour arrière et un code de sortie non nul (`echo $?` affiche 1).

> ⚠️ **Pièges**
> - **Déployer `latest`** : impossible de savoir ce qui tourne, impossible de revenir en arrière vers « l'avant-dernier latest ».
> - **Un secret dans le dépôt** (un mot de passe de registre, un kubeconfig) : le dépôt est public. Remède : les *secrets* de GitHub, et des droits minimaux.
> - **Un pipeline qui ne vérifie pas l'état final** : `kubectl apply` répond `configured` dès que le manifeste est accepté, même si aucun pod ne démarre ensuite. Remède : `rollout status` puis un test de fumée.
> - **Un nom d'image en majuscules** : GHCR exige des minuscules (`ghcr.io/Cemah2/…` est refusé).

> 🏭 **En entreprise** — La chaîne type : une *pull request* déclenche les tests ; la fusion construit l'image et la pousse ; un outil GitOps la déploie en recette (*staging*), puis en production après validation, souvent en canary automatique (§4). Pour un modèle, la chaîne ajoute l'évaluation sur un jeu figé et les contrôles de parité (P11 §6). Un recruteur attend que tu décrives ces étapes, et ce qui arrête la chaîne.

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| Triton répond 400 `data-type is 'FP32', but model … expects 'UINT8'` | le client envoie le mauvais type | le type du `config.pbtxt` (§1) |
| débit plus bas **avec** regroupement dynamique | trafic trop faible : chaque requête attend le délai pour rien | regrouper seulement sous charge ; délai court (§1) |
| Prometheus sature sa mémoire | étiquette à valeurs infinies (URL brute, identifiant) | gabarit de route ; identifiant dans le journal (§2) |
| une alerte ne se déclenche jamais | étiquette mal écrite, fenêtre `rate` trop courte | `promtool test rules` ; la requête dans Prometheus (§2) |
| PSI énorme, accuracy presque intacte | dérive des entrées que le modèle tolère | examiner, puis décider ; vérifier avec des étiquettes (§3) |
| le canary « passe » sur 20 requêtes | échantillon trop petit | un minimum par version, une règle écrite d'avance (§4) |
| `kubectl apply` refuse le Deployment | sélecteur absent des étiquettes du template | aligner `matchLabels` et `labels` (§5) |
| pods `Running` mais `0/1`, Service sans point d'entrée | readiness probe sur le mauvais port ou le mauvais chemin | `describe pod`, le port des sondes (§5) |
| `CrashLoopBackOff`, `OOMKilled` | limite de mémoire trop basse | mesurer, puis limite avec marge (§5) |
| `ImagePullBackOff` | image absente du nœud, étiquette mal écrite | importer l'image ; vérifier l'étiquette (§5, §6) |
| un déploiement « réussi » qui ne sert rien | pipeline qui ne vérifie pas l'état final | `rollout status`, test de fumée, retour arrière (§6) |

## Auto-évaluation

- [ ] Je sais choisir entre en ligne, par lots et en flux, et dire quand un serveur d'inférence vaut mieux qu'une API maison (§1).
- [ ] Je sais écrire le `config.pbtxt` d'un modèle ONNX, et dire ce que coûtent et rapportent le délai de regroupement et le nombre d'instances (§1).
- [ ] Je sais choisir le type d'une métrique, écrire `rate`, `sum by` et `histogram_quantile`, et éviter l'explosion de cardinalité (§2).
- [ ] Je sais écrire une règle d'alerte, la tester avec promtool, et la voir se déclencher (§2).
- [ ] Je sais calculer un PSI, lire un test KS, et distinguer dérive des données, des classes et du concept (§3).
- [ ] Je sais choisir entre rolling update, blue/green, canary et shadow, et écrire une règle de promotion avant de mesurer (§4).
- [ ] Je sais lire un manifeste (Deployment, Service, sondes, ressources) et diagnostiquer `Pending`, `ImagePullBackOff`, `0/1` et `CrashLoopBackOff` (§5).
- [ ] Je sais décrire une chaîne de livraison qui s'arrête et revient en arrière seule (§6).

## Pour aller plus loin

- **La documentation de Triton** : [le dépôt de modèles](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html) et [la configuration d'un modèle](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html) (regroupement dynamique, instances).
- **La documentation de Prometheus** : [les types de métriques](https://prometheus.io/docs/concepts/metric_types/), [les bases de PromQL](https://prometheus.io/docs/prometheus/latest/querying/basics/) et [les tests unitaires des règles](https://prometheus.io/docs/prometheus/latest/configuration/unit_testing_rules/).
- **La documentation de Kubernetes** : [les Deployments](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) et [les sondes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/) ; celle de [k3s](https://docs.k3s.io/) (installation, prérequis réseau).
- **B. Beyer et coll., *Site Reliability Engineering*** (Google, 2016, lisible en ligne gratuitement) : [la surveillance des systèmes distribués](https://sre.google/sre-book/monitoring-distributed-systems/) (les quatre signaux) et les objectifs de niveau de service.
- **S. Rabanser, S. Günnemann, Z. Lipton, « Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift »**, NeurIPS 2019, [arXiv:1810.11953](https://arxiv.org/abs/1810.11953) : comparer des tests de dérive, dont KS.
