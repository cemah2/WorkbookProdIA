# P12 · Servir et surveiller en production — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P12_servir_surveiller/06_mes_reponses.md` (créée par `python tools/start_module.py P12`, étape A du lab), et tes katas dans `mon_travail/P12_servir_surveiller/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`. Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**.
> **Ordre conseillé** : les questions P12.1 à P12.6 au fil de la lecture de la fiche ; les katas P12.7 à P12.12 ; puis le lab, qui se sert de tes katas (l'API importe P12.7, P12.8 et P12.9 ; la pile de surveillance charge tes règles corrigées de P12.12 ; `check_k8s.py` et `deploy.sh` appellent P12.10) ; les entretiens (P12.17 à P12.19) à la fin.
> L'énoncé d'un kata donne le **contrat** ; la méthode est dans les indices (BIBLE §8). Lis d'abord la docstring (ou l'en-tête du fichier YAML) en entier. Le test de P12.12 lance promtool dans l'image Docker de Prometheus : Docker doit tourner (P03), et le premier lancement télécharge l'image (environ 110 Mo à télécharger, 360 Mo une fois sur le disque).

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P12.1 | Choisir un mode de service | 🧠 | ★ | 15 min |
| P12.2 | Lire une configuration et des métriques de Triton | 🧠 | ★★ | 25 min |
| P12.3 | Métriques et PromQL | 🧠 | ★★ | 20 min |
| P12.4 | Un PSI à la main, et trois dérives | 🧠 | ★★ | 20 min |
| P12.5 | Choisir une stratégie de déploiement | 🧠 | ★★ | 15 min |
| P12.6 | Lire un manifeste et l'état des pods | 🧠 | ★★ | 15 min |
| P12.7 | Un détecteur de dérive : PSI et KS | 🔨 | ★★ | 50 min |
| P12.8 | Instrumenter une API pour Prometheus | 🔨 | ★★ | 1 h |
| P12.9 | Une file de regroupement dynamique | 🔨 | ★★★ | 1 h 20 |
| P12.10 | Vérifier des manifestes Kubernetes | 🔨 | ★★ | 50 min |
| P12.11 | Un manifeste qui ne démarre pas | 🐛 | ★★ | 15 min |
| P12.12 | Des alertes qui ne se déclenchent jamais | 🐛 | ★★ | 15 min |
| P12.13 | Triton avec le modèle ONNX | 🧪 | ★★ | 1 h 10 |
| P12.14 | Une API observable : Prometheus, Grafana, alertes | 🧪 🔮 | ★★ | 1 h 30 |
| P12.15 | Un cluster k3s : déployer, canary, retour arrière | 🧪 🔮 | ★★★ | 2 h 55 |
| P12.16 | Le débit avec et sans regroupement dynamique | 📏 🔮 | ★★ | 40 min |
| P12.17 | « Comment surveillez-vous un modèle en production ? » | 💼 | ★★ | 5 min |
| P12.18 | « Comment déployez-vous un nouveau modèle sans risque ? » | 💼 | ★★ | 5 min |
| P12.19 | « Kubernetes : qu'est-ce qu'un pod, un Deployment, un Service ? » | 💼 | ★★ | 5 min |

---

## 🧠 Compréhension

### P12.1 — Choisir un mode de service 🧠 ★ ⏱️ 15 min
*P12 §1*

Pour chaque besoin, choisis **en ligne**, **par lots** ou **en flux**, et dis si une API maison suffit ou si un serveur d'inférence s'impose. Une phrase de justification chacun.

a) Chaque nuit, recalculer la classe des 2 millions d'images archivées avec le nouveau modèle.
b) Le bras de TriVision doit savoir où pousser l'objet 40 ms après la photo.
c) Les capteurs de vingt machines publient une mesure par seconde dans Kafka ; il faut détecter une panne en moins de 10 s.
d) Une équipe sert 12 modèles (ONNX, PyTorch, TensorRT), sur des CPU et des GPU, et veut les mêmes métriques pour tous.
e) Un stagiaire veut montrer son modèle à son équipe cet après-midi.

### P12.2 — Lire une configuration et des métriques de Triton 🧠 ★★ ⏱️ 25 min
*P12 §1*

Voici le dépôt d'un collègue et sa configuration :

```text
models/
└── defects/
    ├── config.pbtxt
    ├── 3/model.onnx
    ├── 4/model.onnx
    └── 7/model.onnx
```

```text
name: "defects"
backend: "onnxruntime"
max_batch_size: 16
input [ { name: "image", data_type: TYPE_UINT8, dims: [ 1, 224, 224 ] } ]
output [ { name: "score", data_type: TYPE_FP32, dims: [ 2 ] } ]
version_policy: { specific: { versions: [ 4, 7 ] } }
instance_group [ { count: 2, kind: KIND_CPU } ]
dynamic_batching { max_queue_delay_microseconds: 5000 }
```

a) Quelles versions sont chargées ? Quelle forme a le tenseur d'entrée d'une requête de 3 images ?
b) Combien de batches le serveur peut-il calculer en même temps ? Que coûte une instance de plus ?
c) Entre deux lectures de ses métriques, `nv_inference_count` est passé de 12 000 à 18 000 et `nv_inference_exec_count` de 2 000 à 2 600. Combien d'images par exécution en moyenne ? Le regroupement fonctionne-t-il ?
d) Le trafic de nuit tombe à une requête toutes les 2 secondes. Que coûte alors le réglage `max_queue_delay_microseconds: 5000` à chaque requête ?
e) Le client envoie une image en `FP32`. Que répond Triton ?

### P12.3 — Métriques et PromQL 🧠 ★★ ⏱️ 20 min
*P12 §2*

a) Pour chaque grandeur, choisis le type (compteur, jauge, histogramme) : le nombre de prédictions ; la mémoire du processus ; la durée de chaque requête ; le nombre de requêtes en cours ; la confiance de chaque prédiction.
b) Un collègue propose l'étiquette `image_id` (l'identifiant de chaque photo) sur `trivision_predictions_total`. Que réponds-tu ? Où mettre cet identifiant ?
c) Écris la requête PromQL du nombre de prédictions par seconde de chaque classe, sur les 5 dernières minutes.
d) Les seaux d'un histogramme de durée valent, sur la dernière minute (en requêtes par seconde) : `le="0.01"` 50, `le="0.025"` 90, `le="0.05"` 99, `le="+Inf"` 100. Entre quelles bornes est la p95 ? Que donnerait `histogram_quantile(0.95, …)` (interpolation linéaire dans le seau) ?
e) Une règle `rate(x[30s]) > 0` ne se déclenche jamais, alors que `x` augmente. Prometheus lit toutes les 30 s. Pourquoi ?

### P12.4 — Un PSI à la main, et trois dérives 🧠 ★★ ⏱️ 20 min
*P12 §3*

a) La luminosité de référence est découpée en 4 intervalles de 25 % chacun. Dans la fenêtre de production, les parts sont 10 %, 20 %, 30 %, 40 %. Calcule le PSI (logarithme népérien). Est-ce une dérive selon les seuils d'usage ?
b) Montre que le PSI est symétrique : échanger les parts de la référence et de la fenêtre ne le change pas.
c) Pour chaque situation, dis s'il s'agit d'une dérive des données, des classes ou du concept, et si on peut la voir **sans** étiquettes : (1) une nouvelle caméra donne des images plus contrastées ; (2) un client livre surtout du verre ce mois-ci ; (3) un nouveau plastique transparent ressemble au verre, et les opérateurs le trient en plastique.
d) Au lab, assombrir les images à 85 % donne un PSI de 2,65 et une accuracy de 0,886 (contre 0,894). Faut-il réentraîner ? Que fais-tu de l'alerte ?
e) Pourquoi le détecteur du kata exige-t-il un PSI élevé **et** une p-valeur faible ?

### P12.5 — Choisir une stratégie de déploiement 🧠 ★★ ⏱️ 15 min
*P12 §4*

Pour chaque cas, choisis recréer, mise à jour progressive, blue/green, canary ou shadow, et dis ce que tu mesures avant de décider.

a) Un modèle int8 (P11) qui doit répondre comme le modèle float32 en service ; on veut le comparer sans aucun risque.
b) Une correction d'une ligne dans le code de l'API, le modèle inchangé.
c) Un nouveau modèle, meilleur hors ligne de 2 points, à exposer à de vrais clients avec prudence.
d) Un changement de base de données incompatible avec l'ancienne version de l'API ; une coupure de 5 minutes la nuit est acceptable.
e) Un service critique où il faut pouvoir revenir en arrière en une seconde, et où les machines ne manquent pas.

### P12.6 — Lire un manifeste et l'état des pods 🧠 ★★ ⏱️ 15 min
*P12 §5*

Avec le manifeste `k8s/trivision.yaml` du lab (fiche §5) :

a) Pendant une mise à jour de v1 vers v2, combien de pods peuvent exister au plus ? Combien de pods prêts au moins ?
b) Le Service sélectionne `app: trivision-api`. Pourquoi le canary (`track: canary`) reçoit-il du trafic, et pas les pods d'un autre projet ?
c) Que signifient `requests: {cpu: 500m, memory: 384Mi}` et `limits: {memory: 768Mi}` ? Combien de ces pods un nœud de 4 vCPU et 8 Go peut-il accueillir, d'après les seules demandes de CPU ?
d) Pour chaque état, la cause la plus probable et la commande pour la confirmer : (1) `Pending` depuis 5 minutes ; (2) `ImagePullBackOff` ; (3) `Running` et `0/1` ; (4) `CrashLoopBackOff`, `RESTARTS` 7.
e) Pourquoi deux sondes, `readinessProbe` et `livenessProbe` ? Que se passerait-il si la liveness visait `/health/ready` et que le chargement du modèle prenait 2 minutes ?

---

## 🔨 Katas

### P12.7 — Un détecteur de dérive : PSI et KS 🔨 ★★ ⏱️ 50 min
*P12 §3 · `katas/drift.py` · tests : `test_drift.py`*

Écris `psi` (intervalles aux quantiles de la référence, bords extérieurs ouverts, parts bornées par `eps`), `ks_statistic` (le plus grand écart entre deux fonctions de répartition empiriques), `ks_test` (la statistique et sa p-valeur asymptotique) et `drift_report` (une ligne par variable, dérive si le PSI est grand **et** la p-valeur petite). Les tests comparent ton PSI à un calcul indépendant (deux divergences KL, SciPy), ta statistique KS à `scipy.stats.ks_2samp`, et vérifient les cas limites : valeurs hors de la plage de référence, données discrètes aux quantiles égaux, petites et très grandes fenêtres. L'API du lab calcule sa jauge de dérive avec ton `psi`.

### P12.8 — Instrumenter une API pour Prometheus 🔨 ★★ ⏱️ 1 h
*P12 §2 · `katas/metrics.py` · tests : `test_metrics.py`*

Écris `instrument` : il crée cinq métriques dans un registre donné, ajoute un intergiciel qui compte et chronomètre chaque requête (avec le **gabarit** de la route, jamais l'URL brute), et la route `GET /metrics`. Les tests construisent une petite application FastAPI, l'appellent avec le `TestClient` de P06, et relisent `/metrics` avec le lecteur officiel du format de Prometheus (`prometheus_client.parser`). L'API du lab est instrumentée par ta fonction.

### P12.9 — Une file de regroupement dynamique 🔨 ★★★ ⏱️ 1 h 20
*P12 §1 · `katas/batching.py` · tests : `test_batching.py`*

Écris la classe `DynamicBatcher` : `submit` met chaque élément en file et attend son résultat ; une tâche de fond forme des lots (pleins, ou au bout du délai), appelle le modèle **dans un thread**, et rend à chaque appelant son résultat ou son erreur. Les tests pilotent des appels simultanés avec asyncio (la boucle d'événements de P06 §5) et un faux modèle qui note la taille de chaque lot : `[4, 4, 2]` pour 10 appels et des lots de 4, l'attente d'un appel seul, un retardataire, une erreur partagée par tout un lot, un modèle qui ne bloque pas la boucle. Si asyncio t'est nouveau, lis d'abord l'encadré 🧩 de l'indice 1.

### P12.10 — Vérifier des manifestes Kubernetes 🔨 ★★ ⏱️ 50 min
*P12 §5 · `katas/manifest.py` · tests : `test_manifest.py`*

Écris `check_deployment` (sélecteur, étiquette d'image, ressources, sonde de disponibilité, port des sondes), `check_service` (des pods à servir, le bon port cible) et `check_manifests` (tous les documents d'un ou plusieurs fichiers YAML). Chaque problème a un **code** fixé par la docstring. Les tests partent d'un manifeste correct et y introduisent une erreur à la fois. Au lab, `check_k8s.py` appelle ta fonction avant chaque `kubectl apply` (étapes G et H), et `deploy.sh` avant chaque livraison (étape I).

---

## 🐛 Débogage

### P12.11 — Un manifeste qui ne démarre pas 🐛 ★★ ⏱️ 15 min
*P12 §5 · `katas/k8s_bug.yaml` · tests : `test_k8s_bug.py`*

Lis l'en-tête du fichier : appliqué à k3s, ce Deployment et son Service ne servent jamais une seule requête. Passe d'abord ton kata P12.10 dessus (`python lab/check_k8s.py katas/k8s_bug.yaml`, depuis `mon_travail/P12_servir_surveiller`) : que trouve-t-il, et que ne trouve-t-il pas ? Puis corrige le fichier. Les tests refont, en Python, les contrôles du serveur d'API, des sondes et du noyau. Au lab (étape G4), tu appliques la version d'origine à ton cluster et tu vois les trois symptômes pour de vrai.

### P12.12 — Des alertes qui ne se déclenchent jamais 🐛 ★★ ⏱️ 15 min
*P12 §2 · `katas/alerts_bug.yml` · tests : `test_alerts_bug.py` et `alerts_test.yml`*

Lis l'en-tête du fichier : trois règles d'alerte, dont deux ne se déclenchent jamais. Lance d'abord le test, et lis le rapport de promtool : quelles alertes manquent, à quel moment ? Puis corrige les règles sans changer leurs seuils. Les scénarios rejoués (`tests/alerts_test.yml`) contiennent un incident, une heure calme et une courte rafale d'erreurs : une règle qui se déclenche tout le temps échoue aussi. Au lab (étape E), tes règles corrigées tournent dans Prometheus.

---

## 🧪 Labs

### P12.13 — Triton avec le modèle ONNX 🧪 ★★ ⏱️ 1 h 10
*P12 §1 · `03_lab.md`, étapes A et B*

Ce qui est évalué (dans ta feuille) : la place libre avant le téléchargement et la taille de l'image ; les lignes `READY` du journal ; les sorties de `health`, `metadata` et `predict` (accuracy) ; dans `config`, ce que Triton a ajouté à ta configuration ; les deux erreurs de B5 et ce qui les cause.

### P12.14 — Une API observable : Prometheus, Grafana, alertes 🧪 🔮 ★★ ⏱️ 1 h 30
*P12 §2 et §3 · `03_lab.md`, étapes D et E*

Ce qui est évalué : la taille et la mémoire des deux images (D) ; les cibles `UP` et les règles `Inactive` (E3) ; une capture du tableau de bord sous trafic normal (E4) ; tes prédictions **écrites avant**, puis le PSI, les heures de passage en attente, de déclenchement et de résolution de chaque alerte, et les lignes d'`alert-log` (E5, E6) ; en trois lignes, ce que ces alertes auraient permis d'éviter.

### P12.15 — Un cluster k3s : déployer, canary, retour arrière 🧪 🔮 ★★★ ⏱️ 2 h 55
*P12 §4 à §6 · `03_lab.md`, étapes F à I*

Ce qui est évalué : `kubectl get nodes -o wide` (F4) ; les pods répartis sur les deux nœuds et le temps d'auto-réparation (G2, G3) ; les trois symptômes de G4, chacun avec la commande qui l'a montré ; tes prédictions de H1, puis les trois sorties de `canary_check.py` (canary sain, défaillant, sain) ; `rollout history` et la durée du retour arrière (H4) ; la livraison ratée et la bonne (I2, I3), avec ce que voyaient les utilisateurs pendant la première.

---

## 📏 Mesures

### P12.16 — Le débit avec et sans regroupement dynamique 📏 🔮 ★★ ⏱️ 40 min
*P12 §1 · `03_lab.md`, étape C*

**Avant** de mesurer, écris tes quatre prédictions de C1. Puis remplis un tableau : pour Triton et pour l'API du lab, avec et sans regroupement, à 1, 4 et 16 clients : requêtes par seconde, p50, p99, images par appel. Conclus en trois lignes : quand activer le regroupement pour TriVision (une image à la fois au rythme du tapis), et pour un service qui reçoit des rafales de 50 images ; et compare avec la machine de génération.

---

## 💼 Entretiens

> Réponds **à voix haute**, en une minute, sans notes ; enregistre-toi si tu peux. Puis compare avec la réponse modèle de `05_solutions.md`.

### P12.17 — « Comment surveillez-vous un modèle en production ? » 💼 ★★ ⏱️ 5 min
*P12 §2 et §3*

Relances probables : « Et si vous n'avez pas d'étiquettes ? » ; « Quel seuil pour une alerte de dérive ? » ; « Que faites-vous quand elle sonne ? »

### P12.18 — « Comment déployez-vous un nouveau modèle sans risque ? » 💼 ★★ ⏱️ 5 min
*P12 §4 et §6*

Relances probables : « Canary ou shadow ? » ; « Qui décide de la promotion, et sur quoi ? » ; « Combien de temps pour revenir en arrière ? »

### P12.19 — « Kubernetes : qu'est-ce qu'un pod, un Deployment, un Service ? » 💼 ★★ ⏱️ 5 min
*P12 §5*

Relances probables : « À quoi servent les sondes ? » ; « Un pod redémarre en boucle : que regardez-vous ? » ; « Pourquoi des `requests` et des `limits` ? »
