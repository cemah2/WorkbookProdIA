# P06 · Servir un modèle — indices

> Règle : bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3. Les entretiens (💼) n'ont pas d'indice : la réponse modèle est dans `05_solutions.md`.

### P06.1 — Quel format, quel danger ?
1. P06 §1 : la démonstration de `__reduce__`, le paragraphe sur skops et le tableau des trois formats ; workbookIA ch. 15, §15.15.
2. Demande-toi pour chaque fichier : d'où vient-il (moi, mon équipe, inconnu) ? Avec quelles versions a-t-il été écrit ? Qui va le charger ?
3. Pour e) : « de confiance » est une décision sur un **type**, que tu prends en sachant ce qu'il fait ; recopier la liste fournie par le fichier lui-même revient à laisser le fichier décider. Pour f) : regarde ce que `model_loader.py` lit dans `MLmodel` (deux clés).

### P06.2 — Le bon code de statut
1. P06 §2 : le tableau des codes de statut et la sortie de `curl -i` ; lab, étape B4.
2. Premier chiffre : 2 = réussi, 4 = faute du client, 5 = faute du serveur. Puis, parmi les 4xx : le chemin existe-t-il ? la méthode est-elle permise ? le contenu est-il lisible ? valide ?
3. Pour e) : le JSON illisible est un cas où FastAPI s'écarte du « 400 » attendu ; essaie-le avec `TestClient`, un corps `content=b"{images: ["` et l'en-tête `headers={"Content-Type": "application/json"}` (sans cet en-tête, FastAPI ne lit pas le corps comme du JSON). Pour f) : avec un chargement dans la lifespan, le serveur accepte-t-il seulement les connexions avant la fin du chargement ?

### P06.3 — Ce que laisse passer un schéma
1. P06 §3 : « Le mode souple de pydantic » et « Les champs en trop ».
2. Trois comportements par défaut : les conversions (texte vers nombre, booléen vers nombre, `"yes"` vers booléen), les champs inconnus ignorés, les valeurs par défaut prises quand un champ manque.
3. Pour h) : `model_config = ConfigDict(extra="forbid")`, et des types annotés `Annotated[float, Field(ge=-40, le=85, strict=True)]` et `Annotated[bool, Field(strict=True)]`, en gardant la valeur par défaut `= False` de `calibrated` (sinon le cas a) devient 422). Vérifie chaque cas avec `Reading.model_validate({...})` dans Python.

### P06.4 — Démarrage, santé et version
1. P06 §3 (« Charger le modèle au démarrage », « Les vérifications de santé ») et §4 (le tableau des deux stratégies, « Versionner le modèle servi ») ; lab, étape F4.
2. Pour a) : pense au coût par requête, et à ce qui se passe quand un test ou un outil importe le module. Pour b) : qui découvre le problème, et quand ?
3. Pour f) : entre la lecture de l'alias et le téléchargement, quelqu'un peut déplacer l'alias ; que contiendrait alors `version.json` ?

### P06.5 — Percentiles, loi de Little et workers
1. P06 §5 : « Pourquoi des percentiles », « La loi de Little », l'encadré 🧩 sur le GIL et la boucle d'événements ; workbookIA ch. 2, §2.3.
2. Percentile : position $\frac{q}{100}(n-1)$ dans la liste triée, puis interpolation entre les deux voisines. Little : $L = \lambda W$, avec $W$ en secondes.
3. Pour d) : un worker fait au plus 1 000 ms ÷ 10 ms = 100 prédictions par seconde ; combien de workers peuvent calculer **en même temps** sur 4 cœurs ?

### P06.6 — En ligne ou par lots ?
1. P06 §6 : la définition, le tableau des mesures et le tableau « Choisir ».
2. Pour chaque cas, pose deux questions : quelqu'un (ou une machine) attend-il la réponse ? Combien de prédictions faut-il, et pour quand ?
3. Pour e) : le regroupement dynamique ; ce qu'il coûte se compte en millisecondes, par requête.

### P06.7 — L'endpoint `/predict` et son schéma
1. P06 §3 : l'exemple minimal, « Le mode souple de pydantic », « Les champs en trop », « Une liste de nombres contraints » ; la docstring de ta copie.
2. Construis le type par étages : un pixel (`Annotated[float, Field(...)]`), une image (une liste de pixels, avec sa longueur), un lot (une liste d'images, avec sa longueur) ; puis la classe, avec sa configuration. Dans l'endpoint : un tableau NumPy, un seul `predict`, des `int`.
3. `Image = Annotated[list[Pixel], Field(min_length=N_PIXELS, max_length=N_PIXELS)]` ; `model_config = ConfigDict(extra="forbid")` ; `labels = request.app.state.model.predict(np.asarray(body.images, dtype=np.float64))`.

### P06.8 — Des tests qui attrapent les bugs d'une API
1. P06 §4 (« Tester une API ») ; la docstring de ta copie, ligne par ligne : chaque phrase du contrat est une vérification à écrire ; le kata P02.9 suivait la même idée.
2. Quatre familles de vérifications : `/health` (code et corps exacts) ; un lot valide de plusieurs images **différentes** (les prédictions, dans l'ordre) ; les bornes comprises (pixel à 16, lot de 100) ; chaque corps invalide (un par règle du contrat) avec 422.
3. `image(t)` donne une image dont la somme vaut `t` : `image(17)` doit être prédite 7. Une boucle sur un dictionnaire `{"63 pixels": {"images": [image(3)[:-1]]}, …}`, avec `assert client.post("/predict", json=payload).status_code == 422, name`.

### P06.9 — Percentiles de latence et débit
1. P06 §5 (le 🔗 Pont) et la docstring de ta copie ; workbookIA ch. 2, §2.3, l'exemple 2, 4, 4, 4, 5, 5, 7, 9.
2. Trie une **copie** (`sorted`), calcule la position, prends la partie entière et la partie décimale, interpole. Pour `summarize`, vérifie les entrées d'abord, convertis en millisecondes, puis appelle ta `percentile`.
3. `position = q / 100 * (len(ordered) - 1)` ; `low = math.floor(position)` ; `high = min(low + 1, len(ordered) - 1)`. Teste le vide avec `len(values) == 0` : `not values` lève une erreur sur un tableau NumPy de plusieurs éléments, et ne donne qu'un avertissement sur un tableau vide. `math.isfinite(x)` rejette NaN et l'infini.

### P06.10 — Charger le modèle au démarrage
1. P06 §3 : l'exemple de la lifespan (la liste de mots) ; la docstring de ta copie.
2. Dans `create_app` : définis la lifespan **à l'intérieur** (elle a ainsi accès à `loader`), crée l'application avec `FastAPI(lifespan=lifespan)`, ajoute la route `/health`, renvoie l'application. Rien ne doit appeler `loader()` avant le `yield` de la lifespan.
3. La lifespan est une fonction `async def` décorée par `@asynccontextmanager`, qui reçoit `app` : ce qui précède son `yield` s'exécute au démarrage (c'est là que tu appelles le chargeur et ranges ses deux résultats dans `app.state`). La route `/health` reçoit `request: Request` et lit l'état par `request.app.state`.

### P06.11 — L'API qui accepte n'importe quoi
1. P06 §2 (pièges : 500 pour une faute du client) et §3 (mode souple, champs en trop, valeurs par défaut, `assert`).
2. Relis le contrat de la docstring règle par règle, et pour chacune demande-toi : le schéma actuel l'exprime-t-il ? Chaque règle doit devenir une contrainte du schéma, et l'`assert` doit disparaître.
3. `Literal["A", "B", "C"]` (de `typing`) n'accepte que ces trois chaînes ; `Field(gt=0, le=2000, strict=True)` ; un champ sans valeur par défaut est obligatoire ; `ConfigDict(extra="forbid")`.

### P06.12 — L'API qui recharge son modèle à chaque requête
1. P06 §3 (« Charger le modèle au démarrage ») et l'encadré 🧩 de la §5 ; ton kata P06.10 fait la même chose proprement.
2. Deux défauts : où est appelé `load_model`, et comment l'endpoint est déclaré. Le modèle doit être lu avant la première requête et rangé quelque part où l'endpoint le retrouve.
3. Le chargement va dans une lifespan (comme au kata P06.10), qui range le modèle dans `app.state` ; l'endpoint, écrit en `def`, reçoit en plus `request: Request` pour l'y retrouver. Garde la fonction fournie `load_model` et appelle-la : les tests la surveillent.

### P06.13 — L'API conteneurisée sur la VM `services`
1. Le lab, étapes A, B, D et F, dans l'ordre ; P03, étape G, pour le registre et le tunnel `services-registry` ; P05, étape B6, pour le tunnel `services-mlflow`.
2. Si `export_model.py` échoue : le tunnel `services-mlflow` est-il ouvert (`curl -s http://127.0.0.1:5001/health`) et `MLFLOW_TRACKING_URI` défini ? Si `docker push` échoue (`connection refused`) : le tunnel `services-registry` est-il ouvert ? Si `serve.py` ne démarre pas : tes katas P06.7 et P06.10 passent-ils leurs tests ?
3. Sur `services`, `docker compose logs api` montre le démarrage des workers ou l'erreur ; `cat .env` vérifie l'étiquette ; `curl -s localhost:5000/v2/trivision-api/tags/list` (sur `services`) liste les étiquettes présentes dans le registre.

### P06.14 — Latence, débit et nombre de workers
1. Le lab, étapes C et E ; P06 §5 (le GIL, les workers, la loi de Little) et §6 (le tableau des débits).
2. Pour la prédiction : un worker est un processus ; combien de processus peuvent calculer en même temps sur 2 cœurs ? Et à l'intérieur d'un seul processus, que se passe-t-il quand 16 requêtes arrivent ensemble ?
3. Pour vérifier une ligne de mesure : 16 ÷ débit doit donner à peu près la latence moyenne (loi de Little). Pour comparer les débits, convertis tout en images par seconde (une requête de 100 images compte pour 100).
