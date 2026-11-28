# P06 · Servir un modèle — solutions

> À lire **après** avoir cherché (règle : 15 min, indice 1 ; 5 min, indice 2, puis indice 3). Les mesures citées viennent de la machine de génération du module (2 vCPU, 8 Gio de mémoire) : tes latences et tes débits seront différents, tes prédictions, versions et tailles identiques.

### P06.1 — Quel format, quel danger ?

a) **Non.** Charger un `pickle` exécute les instructions qu'il contient (P06 §1, `__reduce__`) : un fichier d'origine inconnue peut lancer n'importe quelle commande sur ta machine, au chargement, avant toute prédiction. On le supprime ; s'il le faut, on demande le code d'entraînement et les données, et on réentraîne.
b) `joblib.dump` convient : le fichier vient de toi, et les versions sont les mêmes. Note quand même les versions à côté (workbookIA ch. 15, §15.15), ou passe par MLflow (P05).
c) **skops** (ou un modèle MLflow, qui l'utilise) : pas de code exécutable, types vérifiés au chargement ; et les versions de scikit-learn, NumPy et SciPy avec, pour que l'autre équipe serve avec les mêmes.
d) **Ne pas l'ignorer** : un modèle chargé avec une autre version peut prédire autrement, sans erreur visible. Soit on sert avec la version d'entraînement (1.5.2), soit on réentraîne avec la 1.6.1 et on vérifie les métriques ; le chargeur du lab refuse de démarrer dans ce cas.
e) **Faux.** Le fichier ne contient pas de code, mais un type que tu déclares de confiance peut avoir un comportement dangereux, ou des failles (skops documente que les nœuds d'un arbre stockent des indices que scikit-learn suit sans vérifier). Déclarer de confiance la liste que fournit le fichier, c'est laisser le fichier choisir ce que tu acceptes. On n'accepte que des types connus, pour un modèle d'origine connue.
f) `MLmodel` donne la **version de scikit-learn** de l'entraînement (le chargeur refuse un écart) et la liste des **types de confiance** enregistrée par MLflow au moment de la sauvegarde, par la personne qui a entraîné le modèle ; il donne aussi le nom du fichier du modèle (`pickled_model: model.skops`).

**Erreur fréquente** : croire que `joblib` est plus sûr que `pickle`. Il utilise `pickle` : même danger.

### P06.2 — Le bon code de statut

a) **200** OK, avec les prédictions.
b) **422** : le JSON est lisible, son contenu viole le schéma (64 pixels).
c) **405** Method Not Allowed, avec l'en-tête `allow: POST` (lab, étape B4).
d) **404** Not Found : ce chemin n'existe pas.
e) FastAPI renvoie **422** avec `{"type":"json_invalid", …, "msg":"JSON decode error"}` (sortie réelle, avec l'en-tête `Content-Type: application/json` ; sans lui, FastAPI ne lit pas le corps comme du JSON et répond aussi 422, pour une autre raison) ; la sémantique HTTP suggérerait plutôt **400** Bad Request (requête mal formée). Ce n'est pas grave tant que la documentation le dit : c'est un 4xx, la faute du client.
f) En général **503** Service Unavailable (« pas prêt, réessaie »). Avec le chargement dans la lifespan du lab, le serveur n'accepte même pas les connexions avant la fin du chargement : le client reçoit une erreur de connexion, pas un code HTTP. C'est pourquoi un orchestrateur attend que `/health` réponde avant d'envoyer du trafic.
g) **500** Internal Server Error : la faute du serveur.
h) **429** Too Many Requests (souvent avec un en-tête `Retry-After`).
i) Parce que la requête porte des **données** (un lot d'images de 64 nombres) : elles vont dans un corps, que `GET` n'a pas en pratique (les serveurs, les caches et les journaux ne le traitent pas de façon fiable), et une adresse a une longueur limitée. `POST` est l'usage pour « traite ces données ».

### P06.3 — Ce que laisse passer un schéma

Sorties réelles avec pydantic 2.13 :

a) 200 : `temperature_c=21.5`, `sensor='T1'`, `calibrated=False` (valeur par défaut).
b) 200 : `temperature_c=21.5` : le texte `"21.5"` est **converti** (mode souple).
c) 422 : `Input should be less than or equal to 85`.
d) 200 : `calibrated=True` : `"yes"` est converti en booléen.
e) 200 : `calibrated=True`, et `unit` est **ignoré** : l'endpoint ne saura jamais que la température était en Fahrenheit.
f) 200 : `calibrated=False` : `calibratd` (faute de frappe) est ignoré, et le champ prend sa valeur par défaut.
g) 200 : `temperature_c=1.0` : `true` est converti en 1.0.

h)

```python
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature_c: Annotated[float, Field(ge=-40, le=85, strict=True)]
    sensor: str
    calibrated: Annotated[bool, Field(strict=True)] = False
```

Avec cette classe (vérifié) : a) 200, b) `float_type`, c) `less_than_equal`, d) `bool_type`, e) et f) `extra_forbidden`, g) `float_type`. Le mode strict accepte encore un entier pour un `float` (`20` reste valide).

**Variante** : `model_config = ConfigDict(extra="forbid", strict=True)` rend **tous** les champs stricts d'un coup.

### P06.4 — Démarrage, santé et version

a) **Dans l'endpoint** : le fichier est relu à chaque requête (environ 0,2 s de plus pour la forêt du lab, kata P06.12). **À l'import** : chaque `import` du module (un test, un outil, un script) charge le modèle, lentement, et une erreur de chargement devient une erreur d'import, difficile à lire ; on ne peut pas non plus créer une application avec un autre modèle (pour les tests).
b) L'exception de la lifespan **arrête le démarrage** : le serveur s'arrête avec l'erreur dans son journal, et le conteneur redémarre ou reste en échec, ce que l'orchestrateur et l'équipe voient tout de suite. Un service qui démarre sans modèle et répond 500 paraît vivant (le processus tourne, `/health` répond peut-être), reçoit du trafic, et chaque client découvre la panne.
c) *Liveness* (vivacité) : le processus répond-il ? Un échec répété mène au **redémarrage** du conteneur. *Readiness* (disponibilité) : est-il prêt à servir (modèle chargé, dépendances joignables) ? Un échec retire le conteneur du **trafic**, sans le redémarrer.
d) À savoir **quel modèle** répond, d'une seule requête : après un déploiement, pour vérifier qu'il a bien eu lieu ; pendant un incident, pour relier des prédictions suspectes à une version ; et pour les journaux du client.
e) **Image** : remettre l'étiquette précédente (`API_TAG=digits-v2` dans `.env`, puis `docker compose up -d --wait`) ; l'image existe déjà dans le registre, c'est fait en quelques secondes (6,4 s à la génération) ; puis remettre l'alias `champion` sur la version 2 pour que le registre dise la vérité. **Registre** : remettre l'alias `champion` sur la version 2, puis redémarrer le service (qui recharge l'alias au démarrage).
f) Parce qu'un alias **bouge** : si quelqu'un le déplace entre la lecture (« champion = version 3 ») et le téléchargement, on téléchargerait la version 4 en écrivant « version 3 » dans `version.json`. Un numéro de version, lui, désigne toujours le même modèle.

### P06.5 — Percentiles, loi de Little et workers

a) Moyenne : 234 ÷ 10 = **23,4 ms**. Liste triée, positions 0 à 9 : p50 à la position 4,5, entre 10 et 11 : **10,5 ms** ; p90 à la position 8,1, entre 30 et 120 : 30 + 0,1 × 90 = **39 ms**. Le p50 décrit le client typique ; la moyenne ne décrit personne (elle est tirée par la seule requête à 120 ms) ; le p90 (et au-delà le p99) dit ce que vit le client malchanceux.
b) $L = \lambda W = 200 \times 0{,}040 =$ **8 requêtes** en cours, en moyenne.
c) $\lambda = L / W = 20 / 0{,}125 =$ **160 req/s**.
d) 1 worker : 1 000 ÷ 10 = **100 req/s** (le GIL empêche ses threads de calculer en parallèle). 4 workers : **400 req/s** (un par cœur). 8 workers : toujours **400 req/s** au mieux, puisque 4 cœurs seulement calculent à la fois.
e) Aucun gain de débit, une latence plus irrégulière (les processus se disputent les cœurs, le système passe de l'un à l'autre), et **deux fois plus de mémoire** : 8 × 150 = 1,2 Gio au lieu de 600 Mio. Tu le mesures au lab (P06.14, étapes E2 et E3).
f) La fonction s'exécute **dans** la boucle d'événements et ne lui rend jamais la main pendant 11 ms : aucune autre requête du worker n'avance, pas même `/health`. Mesuré pour la fiche (§5) avec 16 utilisateurs : `/health` mettait 0,93 à 1,17 s à répondre, contre 0,05 à 0,14 s avec un endpoint `def`.

### P06.6 — En ligne ou par lots ?

a) **En ligne** : un objet attend la réponse avant le point d'éjection. Il faut tenir le budget au p99, pas seulement en moyenne.
b) **Par lots** : personne n'attend ; un script de nuit note les 200 000 images d'un coup, bien moins cher par image.
c) **Par lots** : un gros volume, aucune urgence ; on note avec les deux modèles et on compare.
d) **En ligne** : l'utilisateur attend la réponse (ou sur le téléphone même, sans serveur, un sujet des modules P11 et P20).
e) Le **regroupement dynamique** : le serveur attend quelques millisecondes pour regrouper les requêtes qui arrivent en un seul appel au modèle (100 images en 20,8 ms au lieu de 100 fois 11,8 ms, au lab). Il coûte un peu de latence à chaque requête (l'attente du regroupement) et un peu de complexité dans le serveur.
f) Parce que le lot ne se forme qu'avec des images **déjà là** : sur le tapis, chaque objet doit être trié dans les millisecondes qui suivent sa photo, il ne peut pas attendre la nuit, ni même que 450 autres objets soient passés.

### P06.7 — L'endpoint `/predict` et son schéma

```python
Pixel = Annotated[float, Field(ge=0, le=16, strict=True)]
Image = Annotated[list[Pixel], Field(min_length=N_PIXELS, max_length=N_PIXELS)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: Annotated[list[Image], Field(min_length=1, max_length=MAX_BATCH)]


class PredictResponse(BaseModel):
    predictions: list[int]
    model_version: str


@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    state = request.app.state
    X = np.asarray(body.images, dtype=np.float64)  # shape (n_images, 64)
    labels = state.model.predict(X)  # ONE call for the whole batch
    return PredictResponse(
        predictions=[int(label) for label in labels], model_version=state.model_version
    )
```

- Les contraintes s'empilent : `Pixel` contraint un nombre, `Image` une liste de nombres, le champ `images` une liste d'images. Toutes apparaissent dans `/openapi.json` (`minimum`, `maximum`, `minItems`, `maxItems`, `additionalProperties: false`).
- `strict=True` refuse `"3"` et `true` ; `extra="forbid"` refuse un champ inconnu ; l'absence de valeur par défaut rend `images` obligatoire.
- `int(label)` convertit les entiers de NumPy en entiers Python ; pydantic accepterait ici les entiers de NumPy, mais l'habitude évite les surprises ailleurs (un `json.dumps` à la main échoue sur un `np.int64`).
- Un seul `predict` pour tout le lot : 100 images coûtent à peine plus qu'une (P06 §6).

**Erreurs fréquentes** : oublier `strict=True` (les cas `pixel-texte` et `pixel-booleen` échouent) ; mettre `min_length=64` sur le lot au lieu de l'image ; une boucle `for image in body.images: model.predict([image])` (le test du lot voit quatre appels au lieu d'un) ; écrire `async def` (le test de la fonction `def` échoue).

**Variante** : une classe `Image(BaseModel)` par image (`{"pixels": [...]}`) rendrait le format plus explicite, au prix d'un corps plus lourd.

### P06.8 — Des tests qui attrapent les bugs d'une API

```python
def check_api(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200, f"/health: expected 200, got {health.status_code}"
    assert health.json() == {"status": "ok", "model_version": VERSION}, health.json()

    response = client.post("/predict", json={"images": [image(t) for t in (0, 3, 17, 40)]})
    assert response.status_code == 200, f"valid batch: expected 200, got {response.status_code}"
    body = response.json()
    assert body["predictions"] == [0, 3, 7, 0], body
    assert body["model_version"] == VERSION, body

    edge = [16.0] + [0.0] * 63
    assert client.post("/predict", json={"images": [edge]}).json()["predictions"] == [6]
    big = client.post("/predict", json={"images": [image(1)] * 100})
    assert big.status_code == 200 and big.json()["predictions"] == [1] * 100

    valid = image(3)
    invalid_bodies = {
        "63 pixels": {"images": [valid[:-1]]},
        "65 pixels": {"images": [[*valid, 0.0]]},
        "pixel 17": {"images": [[17.0] + valid[1:]]},
        "pixel -1": {"images": [[-1.0] + valid[1:]]},
        "pixel as a string": {"images": [["3"] + valid[1:]]},
        "pixel as a boolean": {"images": [[True] + valid[1:]]},
        "empty batch": {"images": []},
        "101 images": {"images": [valid] * 101},
        "unknown field": {"images": [valid], "threshold": 0.5},
        "missing field": {},
    }
    for name, payload in invalid_bodies.items():
        status = client.post("/predict", json=payload).status_code
        assert status == 422, f"{name}: expected 422, got {status}"
```

Quel morceau attrape quel bug :

| Bug | Pris par |
|---|---|
| nombre de pixels non vérifié | « 63 pixels » (500 au lieu de 422) |
| pixels hors de [0, 16] acceptés | « pixel 17 » |
| borne 16 refusée | le pixel à 16 (`edge`) |
| seule la première image prédite | le lot de **quatre images différentes** |
| lot vide accepté | « empty batch » |
| pas de limite de lot | « 101 images » |
| champ inconnu ignoré | « unknown field » |
| conversions (`"3"`, `true`) | « pixel as a string », « pixel as a boolean » |
| `/health` sans version | l'égalité exacte du corps de `/health` |

- Un lot d'images **toutes pareilles** ne voit pas le bug « première image seulement » : les cas de test doivent pouvoir distinguer le bon comportement du mauvais.
- Tester les **deux côtés** d'une borne (16 accepté, 17 refusé) attrape les erreurs « `<` au lieu de `<=` ».
- Vérifier le code exact (422), et non « pas 200 » : un 500 est aussi un bug.

**Erreurs fréquentes** : n'écrire que le cas valide (aucun bug pris) ; vérifier le message d'erreur exact de pydantic (l'API correcte des tests valide à la main, avec ses propres messages : ton test serait trop strict) ; `assert response.json()["predictions"]` (vrai pour n'importe quelle liste non vide).

### P06.9 — Percentiles de latence et débit

```python
def percentile(values, q):
    if len(values) == 0:  # len(), not `not values`: a NumPy array has no truth value
        raise ValueError("percentile of an empty sequence")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be between 0 and 100, got {q}")
    ordered = sorted(float(v) for v in values)  # a sorted COPY
    position = q / 100 * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(latencies_s, duration_s):
    if len(latencies_s) == 0:
        raise ValueError("no latency to summarize")
    if any(not math.isfinite(x) or x < 0 for x in latencies_s):
        raise ValueError("latencies must be finite numbers >= 0 (in seconds)")
    if not duration_s > 0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    ms = [1000.0 * float(x) for x in latencies_s]
    return {
        "count": float(len(ms)),
        "mean_ms": sum(ms) / len(ms),
        "p50_ms": percentile(ms, 50),
        "p95_ms": percentile(ms, 95),
        "p99_ms": percentile(ms, 99),
        "max_ms": max(ms),
        "throughput_rps": len(ms) / duration_s,
    }
```

- `min(low + 1, n - 1)` gère q = 100 (la position tombe sur le dernier élément, sans voisin à droite) et la liste d'un seul élément.
- `math.isfinite` rejette en une fois NaN et ±∞ ; `not duration_s > 0` rejette aussi une durée NaN (une comparaison avec NaN est toujours fausse).

**Erreurs fréquentes** : trier la liste reçue en place (`values.sort()` : le test de l'entrée intacte échoue) ; `if not values:` (lève `ValueError: The truth value of an array with more than one element is ambiguous` sur un tableau NumPy) ; arrondir la position (`round(position)`) au lieu d'interpoler.

**Variante** : `statistics.quantiles(data, n=100, method="inclusive")` de la bibliothèque standard donne les mêmes percentiles 1 à 99 que `np.percentile` en mode linéaire.

### P06.10 — Charger le modèle au démarrage

```python
def create_app(loader):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model, version = loader()  # once per process, before the first request
        app.state.model = model
        app.state.model_version = version
        yield

    app = FastAPI(title="TriVision digits", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        return {"status": "ok", "model_version": request.app.state.model_version}

    return app
```

- La lifespan est définie **dans** `create_app` : elle voit `loader` (une fermeture, comme `make_objective` en P05), et chaque application a la sienne.
- Rien ne capture l'exception de `loader()` : elle remonte, et le démarrage échoue (*fail fast*).
- `app.state` appartient à l'application : deux applications ne se mélangent pas.

**Erreurs fréquentes** : appeler `loader()` directement dans `create_app` (le test « 0 chargement avant le démarrage » échoue) ; un `try/except` autour de `loader()` qui laisse démarrer un service sans modèle ; une variable globale `MODEL` (le test des deux applications échoue) ; `@app.on_event("startup")`, déprécié.

### P06.11 — L'API qui accepte n'importe quoi

| Défaut du code fourni | Conséquence | Correction |
|---|---|---|
| `weight_g: float` | 0 g, −5 g et `"250"` acceptés | `Annotated[float, Field(gt=0, strict=True)]` |
| `length_mm: float` | 0 et 2001 mm acceptés | `Annotated[float, Field(gt=0, le=2000, strict=True)]` |
| `line: str` et `assert` | `"D"` : `AssertionError`, donc 500 (et plus rien avec `python -O`) | `Literal["A", "B", "C"]` |
| `fragile: bool = False` | `"yes"` et `1` convertis ; absent ou mal écrit : `False` en silence | `Annotated[bool, Field(strict=True)]`, sans valeur par défaut |
| pas de `model_config` | `"fragil": true` ignoré | `model_config = ConfigDict(extra="forbid")` |

La classe corrigée est dans `solutions/katas/lenient_api.py`. Le cas le plus grave en production est le dernier : un colis fragile, mal décrit par un client, est traité comme solide, et personne ne le voit.

**Erreurs fréquentes** : remplacer l'`assert` par `raise HTTPException(status_code=400)` (le contrat veut 422 pour toute entrée invalide, et la règle n'est pas documentée dans le schéma) ; garder `fragile: bool = False` avec `strict=True` (le cas « fragile absent » passe encore).

### P06.12 — L'API qui recharge son modèle à chaque requête

Deux défauts : `load_model(model_path)` dans l'endpoint (lecture du fichier à chaque requête), et `async def` (le calcul bloque la boucle d'événements, et la lecture du fichier aussi). Correction : une lifespan qui charge le modèle dans `app.state`, et un endpoint `def` qui l'y lit (`solutions/katas/slow_api.py`).

- Avec la forêt du lab, la lecture coûte environ 0,2 s : la correction divise la latence par près de vingt (11,8 ms au lieu d'environ 210 ms par requête).
- Charger dans `create_app` (et non dans la lifespan) passe aussi les tests de ce kata : le modèle est lu une fois, avant la première requête. La lifespan reste préférable (kata P06.10 : rien de lent à la création de l'application).

**Erreurs fréquentes** : un cache `functools.lru_cache` sur `load_model`, rempli à la **première** requête (le test « avant la première requête » échoue, et le premier client attend 0,2 s) ; corriger le chargement en oubliant `async def`.

### P06.13 — L'API conteneurisée sur la VM `services`

**Ce qui est attendu** : `trivision-digits@champion = version N` ; `/health` qui répond `{"status":"ok","model_version":"trivision-digits/N"}`, deux prédictions `[2,0]` pour les deux premières images de test, et une erreur 422 `too_short` ; une image de 511 Mo (colonne `DISK USAGE`) ; sur `services`, `trivision-api-api-1 … (healthy)   127.0.0.1:8000->8000/tcp` ; un résumé de latence par le tunnel ; puis `trivision-digits/N-1` après le retour arrière, et `trivision-digits/N` après le retour en avant.

**Pourquoi l'étiquette porte la version du modèle** : une image contient **un** modèle ; l'étiquette dit lequel sans avoir à démarrer le conteneur, rend chaque déploiement reproductible (la même étiquette donne toujours le même modèle) et rend le retour arrière immédiat (l'image précédente est déjà dans le registre). Avec `latest`, on ne saurait ni ce qui tourne, ni vers quoi revenir.

**Erreurs fréquentes** : le tunnel `services-registry` fermé (`docker push` : `connection refused` sur `localhost:5000`) ; oublier de changer l'étiquette dans **les deux** commandes (`docker tag` et `docker push`) ; reconstruire l'image sans avoir réexporté le modèle (l'étiquette dit `v1`, l'image contient la version 2 : `/health` le révèle) ; laisser l'alias `champion` sur l'ancienne version après le retour en avant.

### P06.14 — Latence, débit et nombre de workers

**Réponse 🔮** : de 1 à 2 workers, **c) plus de 2** ; de 2 à 4 workers, **a) environ 1**. Mesures de génération (image limitée à 2 cœurs, 16 utilisateurs, 30 s ; locust partageait ces deux cœurs) :

| Workers | Débit | p50 | p95 | p99 | Mémoire |
|---|---|---|---|---|---|
| 1 | 39,7 req/s | 390 ms | 550 ms | 620 ms | 153 Mio |
| 2 | 151,7 req/s | 97 ms | 190 ms | 240 ms | 337 Mio |
| 4 | 148,3 req/s | 100 ms | 200 ms | 270 ms | 639 Mio |

**Explication** : un worker seul fait alterner 16 threads sur un seul GIL ; il tient moins que les mêmes requêtes l'une après l'autre (81,6 req/s avec un seul utilisateur, cours §5). Deux workers, deux processus, deux GIL : chacun calcule sur son cœur, et le débit est multiplié par 3,8. Au-delà du nombre de cœurs, plus rien à gagner : le même débit, une queue plus longue, et 150 Mio de mémoire par worker. Sur ta VM `dev`, les valeurs changent (des cœurs plus rapides, locust sur d'autres cœurs), pas la forme.

**Les débits en images par seconde** : 79 (C1, une image par requête), 4 921 (C2, 100 images par requête), 152 (E2, 2 workers), 22 475 (E4, par lots). **Conclusion attendue** : un worker par cœur, réglé par la mesure ; des lots dès que la latence le permet (dans une requête ou dans un script), puisque le coût d'un passage dans le modèle est presque le même pour une image que pour cent.

### P06.15 — « Comment mettriez-vous ce modèle en production ? »

**Réponse modèle (60 s)** : « D'abord, je sors le modèle du notebook : un script d'entraînement reproductible, le modèle enregistré dans un registre comme MLflow avec ses métriques, ses versions de bibliothèques et l'empreinte des données, dans un format sûr comme skops plutôt qu'un pickle. Ensuite, une API, avec FastAPI par exemple : un schéma strict qui refuse les entrées invalides avec un 422, le modèle chargé une fois au démarrage, une route de santé qui donne la version servie, des tests avec TestClient, y compris pour les entrées invalides. Je la conteneurise avec des dépendances figées aux versions de l'entraînement, je mesure la latence au p99 et le débit par un test de charge pour régler le nombre de workers, et je la déploie avec une étiquette d'image par version du modèle, pour pouvoir revenir en arrière en quelques secondes. Enfin, je la surveille : erreurs, latence, et la distribution des entrées et des prédictions. »

**Relances probables** : « et si le modèle doit être mis à jour chaque semaine ? » (un pipeline : entraînement, évaluation automatique contre le modèle en service, inscription au registre, construction de l'image et déploiement par la CI, avec validation humaine avant la promotion) ; « comment savez-vous que le modèle en production marche encore ? » (surveiller la dérive des données et des prédictions, et les étiquettes quand elles arrivent : module P14).

**Erreur qui coûte cher** : « j'envoie le fichier pickle à l'équipe de développement, et ils l'intègrent ».

### P06.16 — « Votre API est lente au p99 »

**Réponse modèle (60 s)** : « Un p50 bas et un p99 haut, c'est presque toujours de l'attente, pas du calcul : quelques requêtes font la queue. Je commence par mesurer où passe le temps : la latence côté serveur pour la seule prédiction, comparée à la latence vue par le client, par un test de charge qui reproduit le trafic réel. Puis je cherche les causes classiques : un worker seul ou trop peu de workers pour le nombre de requêtes simultanées, et la loi de Little dit combien il en faut ; un calcul dans un endpoint async qui bloque la boucle ; un modèle qui utilise tous les cœurs à chaque prédiction et entre en concurrence avec les autres workers ; un chargement ou un accès disque dans le chemin de la requête ; des lots énormes envoyés par certains clients ; le ramasse-miettes ou une machine voisine bruyante. Je corrige une chose à la fois et je remesure le p99 à charge égale. »

**Relances probables** : « et si c'est le modèle lui-même qui est lent ? » (un modèle plus petit, l'optimisation de l'inférence avec ONNX Runtime, module P11, ou du regroupement dynamique pour profiter des lots) ; « comment le voyez-vous en production ? » (des histogrammes de latence exportés par le service et suivis dans Grafana, module P14).

**Erreur qui coûte cher** : regarder la latence moyenne, ou « ajouter des serveurs » sans avoir mesuré.

### P06.17 — « Une API pour noter cinq millions de clients chaque nuit ? »

**Réponse modèle (60 s)** : « C'est un cas d'inférence par lots, pas en ligne. Appeler l'API client par client, c'est cinq millions de requêtes HTTP, chacune avec sa validation, son passage dans le modèle et son aller-retour réseau : des heures de calcul, et une charge qui gêne les vrais clients de l'API. Sur notre modèle de démonstration, une image par requête donnait 79 prédictions par seconde, le même modèle en lot plus de 22 000. Je propose un job de nuit qui lit les données en morceaux, par exemple des fichiers Parquet, charge le même modèle avec le même chargeur que l'API pour garantir les mêmes réponses, note chaque morceau d'un appel, et écrit les résultats avec la version du modèle. L'API reste pour les cas où quelqu'un attend la réponse. »

**Relances probables** : « et si les données ne tiennent pas en mémoire ? » (des morceaux, ou un moteur de calcul distribué) ; « comment être sûr que le job et l'API donnent la même réponse ? » (un seul code de chargement et de prétraitement, la version du modèle notée des deux côtés, et un test qui compare les deux sur un échantillon).

**Erreur qui coûte cher** : « on ajoutera des workers à l'API pour tenir la charge de la nuit ».
