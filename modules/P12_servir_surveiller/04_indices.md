# P12 · Indices

> Un niveau à la fois : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**. Les entretiens (💼) n'ont pas d'indices : leur réponse modèle est dans `05_solutions.md`.

### P12.1 — Choisir un mode de service

1. Fiche §1 : les définitions (en ligne, par lots, en flux, serveur d'inférence) et le tableau « Il faut… ».
2. Pour chaque cas, demande-toi : quelqu'un (ou une machine) **attend-il** la réponse ? Les données arrivent-elles par requêtes, par fichiers ou comme une suite d'événements ? Combien de modèles et de formats ?
3. a) Personne n'attend, tout est connu d'avance. c) Les mesures sont déjà dans un journal d'événements. d) Douze modèles, trois formats : qui écrit et maintient douze API ?

### P12.2 — Lire une configuration et des métriques de Triton

1. Fiche §1 : l'explication ligne à ligne du `config.pbtxt`, le regroupement dynamique, et les pièges (le batch dans `dims`, le type).
2. a) `version_policy` décide des versions chargées, quels que soient les dossiers ; Triton ajoute la dimension du batch devant les `dims`. c) Divise les **augmentations** des deux compteurs, pas leurs valeurs.
3. a) `[3, 1, 224, 224]`. c) 6 000 images en 600 exécutions. d) Quand aucune autre requête n'arrive, la première attend tout le délai.

### P12.3 — Métriques et PromQL

1. Fiche §2 : les trois types de métriques, le tableau des requêtes PromQL, les pièges (cardinalité, fenêtre trop courte).
2. a) Une valeur qui ne fait que monter, une valeur qui monte et descend, une distribution. d) Les seaux sont **cumulés** : la p95 tombe dans le premier seau qui contient au moins 95 des 100 requêtes.
3. c) `sum by (label) (rate(trivision_predictions_total[5m]))`. d) Entre 0,025 et 0,05 s ; interpolation : $0{,}025 + \frac{95 - 90}{99 - 90} \times (0{,}05 - 0{,}025)$. e) Combien de lectures tombent dans une fenêtre de 30 s quand Prometheus lit toutes les 30 s ? Que demande `rate()` ?

### P12.4 — Un PSI à la main, et trois dérives

1. Fiche §3 : la définition du PSI, le pont vers la divergence KL, le tableau des images assombries, « Deux tests valent mieux qu'un ».
2. a) Quatre termes $(q_i - p_i)\ln(q_i/p_i)$ avec $p_i = 0{,}25$. b) Échange $p$ et $q$ dans un terme : les deux facteurs changent de signe. c) Qu'est-ce qui change : l'image, la proportion des classes, ou la bonne réponse pour une même image ?
3. a) Le premier terme vaut $(0{,}1 - 0{,}25)\ln(0{,}4) \approx 0{,}137$ ; additionne les trois autres et compare à 0,1 et 0,25. d) Une alerte de dérive dit « les entrées ont changé », pas « le modèle se trompe ». e) Pense à une fenêtre de 12 images, puis à une de 200 000.

### P12.5 — Choisir une stratégie de déploiement

1. Fiche §4 : les définitions et le tableau des stratégies (risque, coût, ce qu'on mesure).
2. Pour chaque cas : faut-il exposer de vrais utilisateurs ? L'ancienne et la nouvelle version peuvent-elles tourner **en même temps** ? Faut-il un retour instantané ?
3. a) Comparer sans risque : une copie des requêtes. d) Deux versions incompatibles ne peuvent pas cohabiter. e) Deux environnements complets, un aiguillage.

### P12.6 — Lire un manifeste et l'état des pods

1. Fiche §5 : les définitions (Deployment, Service, sondes, ressources), le manifeste expliqué et le tableau des états.
2. a) `maxSurge` et `maxUnavailable` s'appliquent au nombre de `replicas`. c) `500m` = un demi-cœur ; l'ordonnanceur additionne les **demandes**. d) La colonne « où chercher » du tableau de la fiche.
3. a) 3 + 1 et 3 − 0. b) Un Service choisit les pods de **son** espace de noms qui portent **toutes** les étiquettes de son sélecteur. e) Que fait Kubernetes d'un conteneur dont la liveness échoue plusieurs fois de suite ?

### P12.7 — Un détecteur de dérive : PSI et KS

1. Fiche §3 (PSI, 🧩 du test KS) ; la docstring de chaque fonction, et ses exemples. `np.quantile`, `np.unique`, `np.searchsorted`, `np.bincount`, `scipy.stats.kstwo`.
2. `psi` : les bords **intérieurs** sont les quantiles de la référence à 1/k, …, (k−1)/k, sans doublons ; l'indice de l'intervalle d'une valeur est le nombre de bords inférieurs ou égaux à elle (`searchsorted(edges, x, side="right")`) ; compte avec `bincount(…, minlength=nombre de bords + 1)`, divise, borne par `eps`. `ks_statistic` : trie les deux échantillons, évalue les deux fonctions de répartition en **toutes** les valeurs observées, prends le maximum de l'écart absolu.
3. Les lignes clés :

   ```python
   edges = np.unique(np.quantile(ref, np.arange(1, bins) / bins))
   p = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=edges.size + 1) / ref.size
   d, n_eff = ks_statistic(a, b), round(n * m / (n + m))  # puis stats.kstwo.sf(d, n_eff)
   ```

   `drift_report` : `"drift": bool(psi >= psi_threshold and p_value < alpha)`, et `current[name]` lève `KeyError` tout seul.

### P12.8 — Instrumenter une API pour Prometheus

1. Fiche §2 (types de métriques, cardinalité) ; P06 §3 (FastAPI, `TestClient`) ; la documentation de `prometheus_client` : `Counter`, `Histogram`, `Gauge`, `registry=`, `labels(...)`, `generate_latest`.
2. Crée les cinq métriques avec `registry=registry` et les noms **sans** `_total` (la bibliothèque l'ajoute aux compteurs) ; un intergiciel `@app.middleware("http")` qui laisse passer `/metrics`, chronomètre `await call_next(request)` dans un `try`/`finally` (pour compter aussi les exceptions, avec `"500"`), puis lit `request.scope.get("route")` **après** l'appel ; une route `@app.get("/metrics")` qui rend une `Response`.
3. Le cœur de l'intergiciel :

   ```python
   started, status = time.perf_counter(), "500"
   try:
       response = await call_next(request)
       status = str(response.status_code)
       return response
   finally:
       route = getattr(request.scope.get("route"), "path", None) or "unmatched"
   ```

### P12.9 — Une file de regroupement dynamique

1. Fiche §1 (le regroupement dynamique) ; P06 §5 (la boucle d'événements, `async def` et `await`) ; la docstring de la classe. La documentation d'asyncio : `asyncio.Queue`, `asyncio.wait_for`, `asyncio.to_thread`, `loop.create_future`.

   > 🧩 **Le minimum à savoir — asyncio** — Une **coroutine** (`async def`) est une fonction qui peut se mettre en pause sur un `await` ; la **boucle d'événements** fait alors avancer une autre coroutine. Une **tâche** (`asyncio.create_task(coro)`) fait tourner une coroutine en fond. Un **futur** (`loop.create_future()`) est une boîte vide qu'on attend (`await future`) jusqu'à ce que quelqu'un y mette un résultat (`future.set_result(x)`) ou une erreur (`future.set_exception(e)`). `asyncio.Queue` est une file : `await queue.get()` attend un élément ; `asyncio.wait_for(…, délai)` lève `TimeoutError` si le délai passe. `await asyncio.to_thread(f, x)` exécute la fonction **bloquante** `f` dans un thread, sans bloquer la boucle. `asyncio.run(coro)` lance une boucle, exécute la coroutine et la ferme.

2. `submit` : crée la file et la tâche au premier appel, met `(item, futur)` dans la file, attend le futur. La tâche : une boucle infinie qui (a) attend le premier élément, (b) note l'échéance `time.perf_counter() + max_delay_s`, (c) remplit le lot (d'abord `get_nowait()` tant que la file n'est pas vide, puis `wait_for(get(), restant)`), (d) appelle `to_thread(predict_batch, éléments)` dans un `try`, (e) distribue résultats ou erreur, (f) met à jour les compteurs.
3. La collecte d'un lot :

   ```python
   batch = [await self._queue.get()]
   deadline = time.perf_counter() + self.max_delay_s
   while len(batch) < self.max_batch_size:
       if not self._queue.empty():
           batch.append(self._queue.get_nowait())
           continue
       remaining = deadline - time.perf_counter()
       if remaining <= 0:
           break
       try:
           batch.append(await asyncio.wait_for(self._queue.get(), remaining))
       except TimeoutError:
           break
   ```

   `close` : `self._worker.cancel()`, puis `await` la tâche dans un `try` qui attrape `asyncio.CancelledError`.

### P12.10 — Vérifier des manifestes Kubernetes

1. Fiche §5 (le manifeste expliqué, les pièges) ; la docstring : l'ordre et le sens de chaque code.
2. Lis les champs avec `.get(..., {})` à chaque niveau (`(spec.get("template") or {}).get(...)`) : un manifeste incomplet ne doit jamais lever `KeyError`. Écris une petite fonction par vérification, et ajoute un code s'**au moins un** conteneur échoue. Les ports d'un conteneur : l'ensemble des `containerPort` **et** des `name`.
3. L'étiquette d'une image est après le dernier `:` du dernier morceau après `/` :

   ```python
   last = image.rsplit("/", 1)[-1]
   tag = last.rsplit(":", 1)[1] if ":" in last else ""
   ```

   Un sélecteur correspond si `all(labels.get(k) == v for k, v in selector.items())` et s'il n'est pas vide ; le `targetPort` d'un Service vaut `port` quand il manque.

### P12.11 — Un manifeste qui ne démarre pas

1. Fiche §5 : les pièges et le tableau des états ; l'en-tête du fichier (l'API écoute sur 8080, elle occupe environ 200 Mio).
2. Trois défauts, un par étape du démarrage : ce que vérifie le serveur d'API à `apply`, ce que vérifient les sondes, ce qu'impose le noyau. Ton kata P12.10 en trouve deux.
3. Compare `selector.matchLabels` et `template.metadata.labels` caractère par caractère ; compare le port des sondes à `containerPort` ; compare la limite de mémoire à la mesure de l'étape D du lab.

### P12.12 — Des alertes qui ne se déclenchent jamais

1. Fiche §2 : PromQL (`rate`, les expressions régulières `=~`) et les pièges (une étiquette mal écrite, une fenêtre trop courte). Le rapport de promtool dit quelles alertes manquent.
2. Pour chaque alerte manquante, demande-toi : la requête rend-elle quelque chose ? Quelles valeurs prend vraiment l'étiquette `status` (regarde `tests/alerts_test.yml`, ou la page `/metrics`) ? Combien de lectures (toutes les 15 s) contient la fenêtre de `rate` ?
3. `status="5xx"` ne correspond à aucune valeur réelle ; une fenêtre de `[15s]` ne contient qu'une lecture. Les autres règles du fichier te montrent la forme correcte.

### P12.13 — Triton avec le modèle ONNX

1. `03_lab.md`, étapes A et B ; fiche §1.
2. Si le conteneur s'arrête au démarrage : `docker logs triton` (sans `-f`), et cherche `failed to load` ou `UNAVAILABLE` ; un dossier de version vide ou un `model.onnx` mal nommé en sont les causes fréquentes.
3. Les deux erreurs de B5 : le champ `datatype` de la requête contre `data_type` de la configuration ; la forme de la requête contre `[-1] + dims`.

### P12.14 — Une API observable : Prometheus, Grafana, alertes

1. `03_lab.md`, étapes D et E ; fiche §2 et §3.
2. Une cible `DOWN` : le nom du service et le port dans `prometheus.yml` (`api:8080`, le port **dans** le réseau de Compose) ; une alerte qui ne bouge pas : la requête de la règle, collée dans l'onglet *Query* de Prometheus, rend-elle quelque chose ?
3. Les délais : l'API recalcule le PSI toutes les 50 images (2,5 s à 20 images/s) sur les 200 dernières, Prometheus le lit toutes les 15 s et évalue les règles toutes les 15 s, puis `for: 2m`. Pour les erreurs, la part d'erreurs dépasse 0,05 en 20 à 35 s (deux lectures qui contiennent des pannes suffisent) ; elle n'atteint ses 0,2 qu'au bout d'une minute environ, car la série `status="500"` naît avec la première panne et `rate()` ne compte pas sa première valeur ; puis `for: 2m`. Après la réparation, la règle redevient fausse en moins d'une minute, et la ligne `RESOLVED` attend le prochain envoi d'Alertmanager (`group_interval: 1m` dans `alertmanager.yml`).

### P12.15 — Un cluster k3s : déployer, canary, retour arrière

1. `03_lab.md`, étapes F à I ; fiche §4 à §6 ; la documentation de k3s (prérequis réseau).
2. Un agent qui ne rejoint pas le serveur : `sudo journalctl -u k3s-agent -n 50` sur `worker-2` (le jeton, l'adresse, le port 6443 du pare-feu de `worker-1`) ; un pod `ImagePullBackOff` : l'image a-t-elle été importée sur **ce** nœud (`sudo k3s crictl images`) ?
3. La part du canary : une connexion par requête, et des pods tous prêts (`kubectl -n trivision get endpointslices -l kubernetes.io/service-name=trivision-api`) ; la durée du retour arrière : `time (kubectl -n trivision rollout undo deployment/trivision-api && kubectl -n trivision rollout status deployment/trivision-api)`, car `undo` seul rend la main aussitôt.

### P12.16 — Le débit avec et sans regroupement dynamique

1. `03_lab.md`, étape C ; fiche §1 (le tableau de mesures et ses trois leçons).
2. Mesure chaque paire (avec et sans) **à la suite**, machine au repos ; ne mesure pas l'API pendant que Triton tourne.
3. Le regroupement aide quand plusieurs requêtes attendent **en même temps** ; la dernière colonne de `load_test.py` te dit combien.
