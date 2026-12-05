# P12 · Solutions

> Les valeurs mesurées viennent de la machine de génération : 2 vCPU d'un Xeon de génération Sapphire Rapids, Python 3.13, ONNX Runtime 1.32.0, Triton 2.75.0 (lancé hors de son image, faute de place disque), Prometheus 3.13.5, Grafana 13.2.7 ; toutes les sorties sont dans `solutions/lab/references_generation.txt`. Les étapes F à I du lab (k3s) n'y ont pas été exécutées : leurs corrigés disent ce qui est attendu, sans mesure.

### P12.1 — Choisir un mode de service

a) **Par lots** : personne n'attend, tout est connu d'avance ; un script nocturne qui lit les images par paquets et appelle le modèle sur de gros batches (P06 §6). Ni API ni serveur.
b) **En ligne** : le bras attend la réponse. Une API maison suffit pour un modèle (celle du lab) ; Triton aussi, s'il sert déjà d'autres modèles.
c) **En flux** : les mesures sont déjà des événements dans Kafka ; un consommateur les lit au fil de l'eau, note chaque fenêtre de mesures et publie une alerte. Une API ajouterait un aller-retour inutile.
d) **Un serveur d'inférence**, en ligne : douze API maison, c'est douze chargements, douze façons de compter les métriques, douze bugs ; Triton sert les trois formats avec le même protocole et les mêmes métriques.
e) **En ligne**, avec la plus simple des API (ou un notebook partagé) : pour une démonstration, l'industrialisation coûte plus qu'elle ne rapporte.

**Erreur fréquente** : choisir le mode d'après la techno à la mode plutôt que d'après **qui attend la réponse**.

### P12.2 — Lire une configuration et des métriques de Triton

a) Les versions **4 et 7** (`specific`), pas la 3, bien que son dossier existe. Une requête de 3 images envoie un tenseur `[3, 1, 224, 224]` : Triton ajoute la dimension du batch devant les `dims`.
b) **Deux** batches en même temps (`count: 2`) : deux copies du modèle, chacune avec ses threads. Une instance de plus coûte une copie du modèle en mémoire et partage les mêmes cœurs : sur CPU, au-delà du nombre de cœurs, elle ne rapporte plus rien.
c) $(18\,000 - 12\,000) / (2\,600 - 2\,000) = 6\,000 / 600 = 10$ images par exécution : le regroupement fonctionne (sans lui, ce serait 1, ou la taille des requêtes).
d) Seule dans la file, chaque requête attend tout le délai : **5 ms de plus** par requête, pour rien. Remède : un délai plus court, ou accepter ce coût la nuit.
e) Un statut **400** : `inference input 'image' data-type is 'FP32', but model 'defects' expects 'UINT8'` (la forme du message est celle mesurée au lab, étape B5).

### P12.3 — Métriques et PromQL

a) Nombre de prédictions : **compteur**. Mémoire du processus : **jauge**. Durée de chaque requête : **histogramme**. Requêtes en cours : **jauge** (elle monte et descend). Confiance de chaque prédiction : **histogramme** (une distribution, comme `trivision_prediction_confidence`).
b) Non : une série par photo, des millions de séries, Prometheus sature (l'explosion de **cardinalité**). L'identifiant va dans le **journal** JSON de la prédiction (le `request_id` de l'API du lab), où l'on peut le chercher ; la métrique garde des étiquettes à quelques valeurs (`label`, la classe).
c) `sum by (label) (rate(trivision_predictions_total[5m]))`.
d) Sur 100 requêtes par seconde, la 95ᵉ tombe dans le seau `le="0.05"` (cumul 99), au-dessus de `le="0.025"` (90) : la p95 est **entre 25 et 50 ms**. Interpolation linéaire : $0{,}025 + \frac{95 - 90}{99 - 90} \times 0{,}025 \approx 0{,}0389$ s, soit **38,9 ms**, la valeur que rend `histogram_quantile` (une estimation : les vraies durées ne sont pas forcément réparties uniformément dans le seau).
e) Avec une lecture toutes les 30 s, une fenêtre `[30s]` ne contient qu'**une** lecture (la fenêtre exclut son bord gauche) ; `rate()` en demande au moins deux et ne rend rien ; la règle n'a jamais de valeur. Remède : une fenêtre de 4 lectures au moins, `[2m]`.

### P12.4 — Un PSI à la main, et trois dérives

a) Avec $p_i = 0{,}25$ :
- $(0{,}1 - 0{,}25)\ln(0{,}1/0{,}25) = -0{,}15 \times (-0{,}916) = 0{,}137$ ;
- $(0{,}2 - 0{,}25)\ln(0{,}8) = -0{,}05 \times (-0{,}223) = 0{,}011$ ;
- $(0{,}3 - 0{,}25)\ln(1{,}2) = 0{,}05 \times 0{,}182 = 0{,}009$ ;
- $(0{,}4 - 0{,}25)\ln(1{,}6) = 0{,}15 \times 0{,}470 = 0{,}071$.

PSI $\approx 0{,}228$ : entre 0,1 et 0,25, une dérive **modérée**, à surveiller ; tout près du seuil d'alerte.

b) Échanger $p_i$ et $q_i$ change le signe des deux facteurs : $(p_i - q_i)\ln(p_i/q_i) = (-(q_i - p_i)) \times (-\ln(q_i/p_i)) = (q_i - p_i)\ln(q_i/p_i)$. Chaque terme est inchangé, donc la somme aussi (c'est aussi $\mathrm{KL}(q \parallel p) + \mathrm{KL}(p \parallel q)$, symétrique par construction). Attention : en pratique, les **intervalles** viennent de la référence ; échanger les rôles changerait les intervalles.
c) (1) **Dérive des données** (les entrées changent), visible **sans** étiquettes (PSI du contraste). (2) **Dérive des classes** : visible en partie sans étiquettes, par la répartition des classes **prédites** (plus de `glass`), puisque le modèle reste bon sur chaque classe. (3) **Dérive du concept** : les images ressemblent à celles du verre, mais la bonne réponse est plastique ; aucune statistique des entrées ne le montre, il faut des **étiquettes** (un échantillon revu par les opérateurs).
d) **Pas de réentraînement automatique** : l'accuracy n'a perdu que 0,8 point (dans le bruit d'un échantillon de 378 images, P11 §6). L'alerte est un **ticket** : chercher la cause (une lampe ? un réglage de la caméra ?), la réparer si c'est matériel ; sinon, faire étiqueter un échantillon récent pour mesurer la vraie accuracy, et décider avec la règle écrite d'avance. On peut aussi conclure que la luminosité seule est trop sensible pour ce modèle et relever son seuil, en le notant.
e) Parce que chacun se trompe d'un côté : sur une petite fenêtre, le PSI est très bruité (sur 12 valeurs de la même loi, il dépasse 0,25 dans 996 tirages sur 1 000) ; sur une très grande fenêtre, la p-valeur KS devient minuscule pour des écarts sans importance (0,05 écart type sur 200 000 valeurs). Exiger les deux : un changement **grand** et **pas dû au hasard**.

### P12.5 — Choisir une stratégie de déploiement

a) **Shadow** : le modèle int8 reçoit une copie des requêtes, ses réponses sont comparées à celles du float32 sans être renvoyées. Mesures : l'accord et les bascules (P11 §6), la latence.
b) **Mise à jour progressive** : le risque est faible, les pods sont remplacés un à un ; mesures : que les nouveaux pods deviennent prêts, et le taux d'erreurs après.
c) **Canary** : 5 à 25 % du trafic, une règle écrite d'avance ; mesures : taux d'erreurs, latence, répartition des classes prédites et confiance par version, puis la vraie accuracy sur un échantillon étiqueté.
d) **Recréer** : deux versions incompatibles ne peuvent pas cohabiter, et la coupure nocturne est acceptée ; mesures : le test de fumée après redémarrage, et un retour arrière préparé (sauvegarde de la base).
e) **Blue/green** : les deux environnements tournent, l'aiguillage bascule dans un sens ou dans l'autre en une seconde ; mesures : le test de fumée sur le vert **avant** la bascule.

**Variante** : les stratégies se combinent ; le shadow, puis le canary, puis la mise à jour progressive du reste.

### P12.6 — Lire un manifeste et l'état des pods

a) Au plus $3 + 1 = 4$ pods (`maxSurge: 1`) ; au moins $3 - 0 = 3$ pods prêts (`maxUnavailable: 0`).
b) Le canary porte `app: trivision-api` (et `track: canary`) : il a **toutes** les étiquettes du sélecteur du Service, qui ne demande que `app`. Un pod d'un autre projet n'a pas cette étiquette, et un Service ne choisit que des pods de **son** espace de noms (`trivision`).
c) `requests` : ce que l'ordonnanceur réserve pour placer le pod (un demi-cœur, 384 Mio) ; `limits.memory` : au-delà de 768 Mio, le noyau tue le conteneur (`OOMKilled`). D'après les demandes de CPU : $4 / 0{,}5 = 8$ pods au plus, un peu moins en pratique, car les pods du système de k3s (DNS, mesures) ont leurs propres demandes.
d) (1) `Pending` : pas assez de ressources libres pour la demande ; `kubectl describe pod` montre un événement `FailedScheduling` (`Insufficient cpu`). (2) `ImagePullBackOff` : l'image n'est pas sur le nœud et ne se télécharge pas (étiquette mal écrite, image non importée) ; `describe pod`, puis `sudo k3s crictl images` sur le nœud. (3) `Running` et `0/1` : la readiness probe échoue ; `describe pod`, événement `Unhealthy` avec la raison. (4) `CrashLoopBackOff` : le conteneur meurt au démarrage ; `kubectl logs --previous` (le journal du conteneur mort) et `describe pod` (`Last State: Terminated, Reason: OOMKilled` ?).
e) La readiness dit « je peux recevoir du trafic » (le modèle est chargé), la liveness « je vis encore » (sinon, redémarre-moi). Si la liveness visait `/health/ready` et que le chargement prenait 2 minutes, elle échouerait pendant le chargement : après quelques échecs (3 par défaut, toutes les 10 s), Kubernetes tuerait le conteneur, qui recommencerait à charger… et n'y arriverait jamais : `CrashLoopBackOff`. Remède : la liveness sur `/health/live`, et pour les démarrages lents, une **startup probe** (une troisième sonde, qui suspend les autres le temps du démarrage).

### P12.7 — Un détecteur de dérive : PSI et KS

**Démarche** : les intervalles sont calculés **une fois**, sur la référence (ses quantiles intérieurs, dédoublonnés par `np.unique` pour les données discrètes), et ouverts aux deux bouts pour accueillir toutes les valeurs de la fenêtre ; `searchsorted(…, side="right")` donne, pour chaque valeur, le nombre de bords inférieurs ou égaux, donc son intervalle, sans boucle ; `bincount(…, minlength=…)` compte, y compris les intervalles vides, que `eps` empêche d'envoyer le logarithme à l'infini. Pour KS, l'écart maximal entre deux fonctions en escalier est atteint en l'une des valeurs observées : évaluer les deux fonctions en toutes les valeurs suffit, en $O((n + m)\log(n + m))$ avec le tri. La p-valeur suit la formule de SciPy en mode asymptotique (`kstwo.sf(D, round(nm/(n+m)))`), d'où l'égalité exacte avec `ks_2samp(method="asymp")`.

```python
edges = np.unique(np.quantile(ref, np.arange(1, bins) / bins))
p = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=edges.size + 1) / ref.size
q = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=edges.size + 1) / cur.size
p, q = np.maximum(p, eps), np.maximum(q, eps)
return float(np.sum((q - p) * np.log(q / p)))
```

**Erreurs fréquentes** : des intervalles calculés sur la fenêtre (ils suivent la dérive) ; `np.histogram` avec les bornes de la référence (les valeurs hors de la plage sont **perdues**) ; `side="left"` (une valeur égale à un bord change d'intervalle) ; oublier `minlength` (un intervalle vide à la fin disparaît, et $p$ et $q$ n'ont plus la même longueur).

**Variante** : pour des variables **catégorielles** (la classe prédite), chaque catégorie est un intervalle ; et pour suivre des dizaines de variables, Evidently ou NannyML (fiche §3, 🏭).

### P12.8 — Instrumenter une API pour Prometheus

**Démarche** : un registre passé en paramètre, et non le registre global, permet plusieurs applications dans un processus (les tests) ; l'intergiciel lit la route **après** `call_next`, parce que c'est le routage, en aval, qui la range dans `request.scope` ; le `try`/`finally` compte aussi les requêtes dont l'endpoint lève une exception, avec le statut `"500"` posé d'avance. La référence complète est dans `solutions/katas/metrics.py` ; son cœur :

```python
@app.middleware("http")
async def measure(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)
    started, status = time.perf_counter(), "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        template = getattr(request.scope.get("route"), "path", None) or "unmatched"
        labels = {"method": request.method, "route": template}
        metrics.requests.labels(**labels, status=status).inc()
        metrics.latency.labels(**labels).observe(time.perf_counter() - started)
```

**Erreurs fréquentes** : `request.url.path` comme étiquette (une série par identifiant) ; chercher dans `/metrics` le nom donné au compteur (il est exposé avec le suffixe `_total`, et accompagné d'une série `_created`, sa date de création) ; le registre global (`ValueError: Duplicated timeseries in CollectorRegistry` à la deuxième application) ; des millisecondes au lieu de secondes (Prometheus compte en secondes).

**Variante** : la bibliothèque `prometheus-fastapi-instrumentator` fait la même chose ; écrire la sienne une fois apprend ce qu'elle compte, et ce qu'elle ne doit pas compter.

### P12.9 — Une file de regroupement dynamique

**Démarche** : chaque appelant attend son propre **futur** ; la tâche de fond est la seule à lire la file, donc à former des lots, l'un après l'autre. L'échéance se mesure depuis le **premier** élément pris (sinon, un flot continu de requêtes repousserait l'envoi indéfiniment), et ce qui attend déjà dans la file est pris sans attendre. Le modèle tourne dans un thread (`asyncio.to_thread`) : pendant qu'il calcule, la boucle reçoit les requêtes suivantes, qui formeront le lot d'après. Une erreur, ou un nombre de résultats faux, est donnée à **chaque** futur du lot, puis la boucle continue : un lot raté ne doit pas tuer le service. Les compteurs (`batches`, `items`) restent deux entiers : une liste de toutes les tailles grandirait sans fin dans un service qui tourne des semaines. La référence complète est dans `solutions/katas/batching.py`.

**Erreurs fréquentes** : appeler `predict_batch` directement dans la coroutine (le test « le modèle ne bloque pas la boucle » échoue : 0,3 s au lieu de 0,01) ; mesurer le délai depuis l'arrivée du **dernier** élément ; oublier `get_nowait()` (avec `max_delay_s=0`, chaque requête part seule) ; laisser une exception sortir de la boucle de la tâche (la tâche meurt, les appelants suivants attendent pour toujours) ; créer la file dans `__init__`, hors d'une boucle d'événements en marche.

**Variante** : Triton fait de même en C++, avec plusieurs instances qui prennent chacune des lots dans la même file, des tailles préférées et des priorités ; Ray Serve en offre une version Python (`@serve.batch`).

### P12.10 — Vérifier des manifestes Kubernetes

**Démarche** : des fonctions courtes, une par code, appliquées à chaque conteneur ; des `.get(…) or {}` à chaque niveau pour qu'un manifeste incomplet donne des codes, jamais une exception ; les ports d'un conteneur comme un ensemble de nombres **et** de noms, puisqu'une sonde ou un Service peut viser l'un ou l'autre. L'étiquette d'une image se lit dans le dernier morceau après `/` (sinon le `:5000` d'un registre passerait pour une étiquette). La référence est dans `solutions/katas/manifest.py`.

**Erreurs fréquentes** : comparer `matchLabels` et `labels` par égalité stricte (les étiquettes du template peuvent en contenir **plus**) ; accepter un sélecteur vide ; oublier que `targetPort` vaut `port` quand il manque ; chercher la sonde seulement en `httpGet` (une `tcpSocket` a aussi un port).

**Variante** : des outils font ces contrôles et bien d'autres (kubeconform valide le schéma, kube-linter ou Polaris les bonnes pratiques) ; le serveur d'API, lui, ne refuse que ce qui est invalide, pas ce qui est imprudent.

### P12.11 — Un manifeste qui ne démarre pas

Ton kata P12.10 trouve **deux** défauts sur trois (`selector-mismatch`, `probe-port`) ; le troisième ne se voit qu'à l'exécution. Les corrections :

```yaml
  selector:
    matchLabels: {app: trivision-bug}          # était trivision-bugged : refus à kubectl apply
…
          resources:
            requests: {cpu: 250m, memory: 256Mi}
            limits: {memory: 512Mi}             # était 64Mi : OOMKilled au chargement du modèle
          readinessProbe:
            httpGet: {path: /health/ready, port: 8080}   # était 8000 : jamais prêt
```

Les symptômes, dans l'ordre où le cluster les montre (lab, étape G4) : `kubectl apply` refuse le Deployment (`` `selector` does not match template `labels` ``) ; une fois le sélecteur corrigé, les pods meurent au démarrage (`OOMKilled`, code de sortie 137, puis `CrashLoopBackOff`), avant même que le serveur écoute, car l'API occupe environ 200 Mio avec le modèle float32 (209 Mio mesurés, étape D ; vérifié à la génération : avec `docker run --memory 64m`, le conteneur de l'API est tué, `OOMKilled=true`, code 137, en quelques secondes, alors que le journal n'a montré que l'avertissement de télémétrie de D2) ; une fois la mémoire corrigée, ils tournent mais restent `0/1` (`Readiness probe failed: … connection refused`), car la sonde vise le port 8000. Une limite de 512 Mio garde une marge ; la demande de 256 Mio, sous la limite, réserve l'essentiel.

**Variante** : `port: http` dans les sondes (le nom du port) aurait évité le deuxième défaut : il suit le conteneur si le port change.

### P12.12 — Des alertes qui ne se déclenchent jamais

Deux règles, deux défauts silencieux (aucune erreur : les requêtes ne rendent simplement rien) :

```yaml
          sum(rate(trivision_http_requests_total{route="/predict", status=~"5.."}[1m]))   # était status="5xx"
…
            sum by (le) (rate(trivision_http_request_duration_seconds_bucket{route="/predict"}[1m]))   # était [15s]
```

`status="5xx"` cherche la valeur littérale `5xx`, qui n'existe pas (les valeurs sont `500`, `503`…) : l'**expression régulière** `=~"5.."` les prend toutes. `[15s]`, avec une lecture toutes les 15 s, ne contient qu'une lecture : `rate()` ne rend rien ; `[1m]` en contient quatre. Au lab (étape E6), la première requête rend 0,206 avec `=~"5.."` et un résultat vide avec `="5xx"`.

**Erreurs fréquentes** : « réparer » en abaissant un seuil ou en supprimant `for` (le scénario « heure calme » ou « courte rafale » échoue alors) ; corriger une seule des deux règles.

**Variante** : `promtool check rules` ne trouve **pas** ces défauts (les règles sont valides) ; seuls des tests avec des séries (`promtool test rules`), ou l'alerte vue en vrai, les révèlent.

### P12.13 — Triton avec le modèle ONNX

Référence (machine de génération, Triton 2.75.0) : `trivision` version 2 et `trivision_nobatch` version 1 `READY` ; les trois contrôles de santé à 200 ; `378 validation images in requests of 8: logits (378, 6) float32; accuracy 0.894`, l'accuracy de l'int8 en P11 ; les métriques `nv_inference_count` 378 et `nv_inference_exec_count` 48. Dans la configuration complétée, Triton a ajouté au regroupement `preferred_batch_size: [32]` (choisi par le backend ONNX Runtime), `preserve_ordering: false`, et donné un nom à l'instance (`trivision_0`). Les deux erreurs (statut 400) : le **type** (`data-type is 'FP32', but model 'trivision' expects 'UINT8'`), puis la **forme** (`Expected [-1,3,96,128], got [2,3,48,64]`, avec le rappel que `max_batch_size` non nul ajoute une dimension de batch).

### P12.14 — Une API observable : Prometheus, Grafana, alertes

Référence : images de 617 Mo (v1, float32) et 552 Mo (v2, int8) sur le disque (`DISK USAGE`) ; mémoire sous charge 209 et 122 Mio. Les deux cibles `UP`, les trois règles `Inactive`. Sous trafic normal, un PSI le plus souvent sous 0,1, avec des pointes vers 0,15.

Images assombries à 0,75 : (a) PSI de 6,09 (luminosité) et 0,93 (contraste) sur les 378 images, de 5,9 à 6,6 et de 0,76 à 1,42 sur les fenêtres de 200 images ; une interpolation entre les lignes 0,85 et 0,7 du tableau de la fiche donnait l'ordre de grandeur ; (b) accuracy 0,868 (contre 0,894) ; (c) **deux** lignes `FIRING`, une par variable (`feature=brightness` et `feature=contrast`), car la règle garde une série par variable (`max by (feature)`) et les deux dépassent 0,25. Alerte en attente moins de 30 s après le début, déclenchée 2 min 27 s après, sortie de la page *Alerts* 31 s après le retour d'images normales, `RESOLVED` dans `alert-log` 37 s après.

Pannes injectées à 20 % : (a) la part d'erreurs monte en une minute (0,13 à 30 s, 0,19 à 1 min), puis reste entre 0,19 et 0,22 ; (b) la ligne `RESOLVED` arrive 1 min 32 s après la réparation : la règle redevient fausse en moins d'une minute, puis Alertmanager attend son prochain envoi (`group_interval: 1m`). Alerte en attente 32 s après le début des pannes, déclenchée 2 min 28 s après.

Ce que ces alertes auraient évité : une lampe défaillante découverte par un client des semaines plus tard (près de 3 points d'accuracy perdus à 0,75, 8 à 0,6, et la confiance qui baisse) ; une version défaillante en service une nuit entière.

### P12.15 — Un cluster k3s : déployer, canary, retour arrière

Pas de référence mesurée : ces étapes n'ont pas pu être exécutées à la génération. Ce qu'on attend de ta feuille :
- deux nœuds `Ready`, en `v1.37.3+k3s1` ; trois pods `1/1` répartis sur les deux nœuds ; un pod supprimé remplacé en quelques secondes (le temps de démarrer Python et de charger le modèle : moins d'une dizaine de secondes) ;
- les trois symptômes de G4, dans l'ordre : refus à `apply` ; `OOMKilled` et `CrashLoopBackOff` (`Last State: … OOMKilled`, `Exit Code: 137`) ; `Running` mais `0/1`, avec `Readiness probe failed` sans fin ;
- un canary qui reçoit **environ 25 %** des requêtes (1 pod sur 4 ; sur 400 requêtes, entre 80 et 120 est normal), décision `PROMOTE` ; défaillant, environ 20 % d'erreurs sur ses réponses et `ROLL BACK` ; sain de nouveau, `PROMOTE` ;
- un retour arrière en quelques dizaines de secondes (trois pods remplacés un à un, chacun attendu jusqu'à ce qu'il soit prêt) ;
- la livraison de `v3` : un pod en `CrashLoopBackOff`, l'erreur `INVALID_PROTOBUF` dans son journal, les trois anciens pods toujours `1/1`, aucune erreur vue par `canary_check.py`, puis le retour arrière automatique et le code de sortie 1 ; la livraison de `v4` jusqu'à `deployed trivision-api:v4`.

Pendant la livraison ratée, les utilisateurs ne voient **rien** : `maxUnavailable: 0` garde les trois anciens pods, et le Service n'envoie rien au nouveau, jamais prêt. C'est tout l'intérêt des sondes et de la mise à jour progressive.

### P12.16 — Le débit avec et sans regroupement dynamique

Référence (machine de génération, 2 vCPU partagés entre clients et serveur) :

| serveur | 1 client | 4 clients | 16 clients | images par appel (16 clients) |
|---|---|---|---|---|
| Triton sans regroupement | 363 req/s, p99 4,1 ms | 528, 9,3 ms | 466, 39,6 ms | 1,00 |
| Triton avec (2 ms) | 190, 6,3 ms | 506, 12,9 ms | 532, 43,7 ms | 5,79 |
| API sans regroupement | 237, 9,2 ms | 333, 24,1 ms | 326, 88,3 ms | — |
| API avec ton kata (2 ms, 8) | 167, 8,5 ms | 296, 26,0 ms | 441, 63,4 ms | 7,32 |

Prédictions : (a) **plus lent** avec un client (chaque requête attend le délai : 2,7 → 5,2 ms de p50 pour Triton) ; (b) **plus rapide** avec 16 (+14 % pour Triton, +35 % pour l'API) ; (c) 5,8 à 7,3 images par appel ; (d) sur 12 vCPU, les clients pèsent moins sur le serveur et le modèle a plus de cœurs à occuper : l'écart à 16 clients devrait être **plus net**, et le seuil où le regroupement devient rentable plus bas. Conclusion pour TriVision : une image à la fois, au rythme du tapis, un seul client : **pas** de regroupement (il ajouterait 2 ms à chaque objet). Pour des rafales de 50 images : regroupement, avec un délai court, ou mieux, des requêtes qui portent déjà le lot (P06 §6).

### P12.17 — « Comment surveillez-vous un modèle en production ? »

**Réponse modèle (60 s)** : « Sur trois niveaux. Le **service** d'abord, avec la méthode RED : débit, taux d'erreurs, latence en percentiles, en métriques Prometheus, avec un tableau de bord et des alertes sur l'objectif de niveau de service. Le **modèle** ensuite, sans étiquettes : la distribution des classes prédites, la confiance, et la dérive des entrées, par exemple un PSI par variable importante contre les données d'entraînement, avec un test statistique pour ne pas réagir au bruit. Enfin la **performance** réelle, avec étiquettes : un échantillon étiqueté chaque semaine, ou les retours des utilisateurs, pour mesurer l'accuracy, puisque seule elle voit la dérive du concept. Chaque alerte a une sévérité et une procédure écrite ; et je teste mes alertes, avec promtool et en injectant des pannes. »

**Relances** : sans étiquettes, on surveille entrées, sorties et confiance, et on obtient des étiquettes en différé (revue humaine d'un échantillon) ; un seuil de PSI de 0,25 par convention, ajusté par variable après observation, et toujours avec une taille de fenêtre minimale ; quand elle sonne : chercher la cause (capteur, pipeline de données, vrai changement), puis réparer, ou étiqueter et réentraîner, puis déployer en canary.

**Erreurs qui coûtent cher** : ne parler que de latence et d'erreurs HTTP (un modèle faux répond 200) ; promettre un réentraînement automatique à chaque alerte.

### P12.18 — « Comment déployez-vous un nouveau modèle sans risque ? »

**Réponse modèle (60 s)** : « D'abord hors ligne : le nouveau modèle doit battre l'ancien sur un jeu figé, avec une règle écrite d'avance, et passer les contrôles de parité de l'export. Ensuite, si possible, en **shadow** : il reçoit une copie du trafic, je compare ses prédictions à celles du modèle en service, sans risque. Puis en **canary** : 5 à 25 % du trafic, avec une règle de promotion fixée avant de regarder : erreurs, latence, distribution des prédictions, et dès que possible l'accuracy sur un échantillon étiqueté. Si tout passe, mise à jour progressive du reste ; sinon, retrait du canary. Le retour arrière est préparé et **essayé** : image étiquetée par version, révisions Kubernetes gardées, et une chaîne de livraison qui revient en arrière seule si les pods ne deviennent pas prêts. »

**Relances** : shadow pour comparer sans risque, canary pour mesurer de vrais effets (le shadow ne voit pas les réactions des utilisateurs) ; la promotion se décide sur une règle écrite, pas sur une impression ; le retour arrière doit prendre des secondes ou quelques minutes, et se mesure en l'essayant.

**Erreurs qui coûtent cher** : « on teste en production » sans part de trafic ni règle ; ignorer la compatibilité du format d'entrée entre versions.

### P12.19 — « Kubernetes : qu'est-ce qu'un pod, un Deployment, un Service ? »

**Réponse modèle (60 s)** : « Un **pod** est la plus petite unité que Kubernetes lance : un ou quelques conteneurs qui partagent une adresse ; il est jetable. Un **Deployment** décrit l'état voulu, par exemple trois pods de telle image, et le maintient : il recrée un pod qui meurt, et remplace les pods un à un quand on change l'image, avec un historique pour revenir en arrière. Un **Service** donne une adresse stable devant les pods qui portent certaines étiquettes, et répartit les connexions entre ceux qui sont **prêts**. Ce qui relie tout, ce sont les **étiquettes** et les **sondes** : la readiness décide qui reçoit du trafic, la liveness qui doit être redémarré. Et les ressources : les `requests` pour placer les pods, les `limits` pour les contenir. »

**Relances** : les sondes évitent d'envoyer du trafic à un pod qui charge encore son modèle, et redémarrent un pod bloqué ; un pod qui redémarre en boucle : `kubectl describe pod` (événements, `OOMKilled` ?) et `kubectl logs --previous` ; `requests` pour que l'ordonnanceur ne surcharge pas un nœud, `limits` pour qu'un pod ne prive pas les autres.

**Erreurs qui coûtent cher** : confondre pod et conteneur, ou Service et load balancer externe ; oublier le rôle des étiquettes.
