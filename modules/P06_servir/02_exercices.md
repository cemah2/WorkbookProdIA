# P06 · Servir un modèle — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P06_servir/06_mes_reponses.md` (créée par `python tools/start_module.py P06`, étape A du lab), et tes katas dans `mon_travail/P06_servir/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`.
> **Ordre conseillé** : l'étape A du lab d'abord (elle installe httpx2, skops et locust) ; les questions P06.1 à P06.6 au fil de la lecture de la fiche ; les katas P06.7 à P06.12 ; la suite du lab (P06.13 et P06.14 ; l'étape B demande les katas P06.7 et P06.10, l'étape C le kata P06.9) ; les entretiens (P06.15 à P06.17) à la fin.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P06.1 | Quel format, quel danger ? | 🧠 | ★ | 8 min |
| P06.2 | Le bon code de statut | 🧠 | ★ | 8 min |
| P06.3 | Ce que laisse passer un schéma | 🧠 | ★★ | 12 min |
| P06.4 | Démarrage, santé et version | 🧠 | ★★ | 10 min |
| P06.5 | Percentiles, loi de Little et workers | 🧠 | ★★ | 12 min |
| P06.6 | En ligne ou par lots ? | 🧠 | ★ | 8 min |
| P06.7 | L'endpoint `/predict` et son schéma | 🔨 | ★★ | 30 min |
| P06.8 | Des tests qui attrapent les bugs d'une API | 🔨 | ★★ | 35 min |
| P06.9 | Percentiles de latence et débit | 🔨 | ★ | 20 min |
| P06.10 | Charger le modèle au démarrage | 🔨 | ★★ | 20 min |
| P06.11 | L'API qui accepte n'importe quoi | 🐛 | ★★ | 20 min |
| P06.12 | L'API qui recharge son modèle à chaque requête | 🐛 | ★ | 15 min |
| P06.13 | L'API conteneurisée sur la VM `services` | 🧪 | ★★ | 2 h |
| P06.14 | Latence, débit et nombre de workers | 🔮 📏 | ★★ | 55 min |
| P06.15 | « Comment mettriez-vous ce modèle en production ? » | 💼 | ★★ | 5 min |
| P06.16 | « Votre API est lente au p99 » | 💼 | ★★ | 5 min |
| P06.17 | « Une API pour noter cinq millions de clients chaque nuit ? » | 💼 | ★★ | 5 min |

---

## 🧠 Compréhension

### P06.1 — Quel format, quel danger ? 🧠 ★ ⏱️ 8 min
*P06 §1*

Pour chaque situation, dis ce que tu fais, et pourquoi, en une ou deux phrases.

a) Un collègue t'envoie par courriel `best_model.pkl`, « trouvé sur un forum, 99 % d'accuracy ». Tu le charges pour voir ?
b) Tu sauvegardes ton propre pipeline pour le recharger demain, sur la même VM, avec les mêmes versions.
c) Tu dois transmettre un modèle scikit-learn à une autre équipe, qui le servira.
d) Au démarrage du service, un `InconsistentVersionWarning` signale un modèle sauvegardé avec scikit-learn 1.5.2 ; le service a la 1.6.1. Il répond quand même. Que fais-tu ?
e) Vrai ou faux : « un fichier skops ne contient pas de code exécutable, donc `sio.load(f, trusted=sio.get_untrusted_types(file=f))` est sans risque pour n'importe quel fichier ».
f) Pourquoi le chargeur du lab lit-il le fichier `MLmodel` avant de charger `model.skops` ? Donne deux raisons. (Ouvre `modules/P06_servir/lab/depart/model_loader.py`, ou ta copie `mon_travail/P06_servir/lab/model_loader.py` après l'étape A du lab.)

### P06.2 — Le bon code de statut 🧠 ★ ⏱️ 8 min
*P06 §2*

Pour l'API du lab, quel code de statut le client devrait-il recevoir ? Justifie en quelques mots.

a) `POST /predict` avec un lot valide de deux images.
b) `POST /predict` avec une image de 63 pixels.
c) `GET /predict`.
d) `POST /predcit` (faute de frappe dans le chemin).
e) `POST /predict` avec un corps qui n'est pas du JSON valide : `{images: [`. Quel code renvoie FastAPI, et quel code la norme HTTP suggérerait-elle ?
f) Le serveur démarre et le modèle n'est pas encore chargé.
g) Le code du serveur lève une `ZeroDivisionError`.
h) Un client envoie 5 000 requêtes par seconde alors qu'il a droit à 100.
i) Pourquoi `/predict` est-il en `POST` et non en `GET`, alors qu'une prédiction ne modifie rien ?

### P06.3 — Ce que laisse passer un schéma 🧠 ★★ ⏱️ 12 min
*P06 §3*

Un service reçoit des mesures de capteurs, avec ce schéma pydantic :

```python
class Reading(BaseModel):
    temperature_c: float = Field(ge=-40, le=85)
    sensor: str
    calibrated: bool = False
```

Pour chaque corps JSON, dis si FastAPI répond 200 ou 422 ; si c'est 200, donne la valeur de chaque champ que reçoit l'endpoint.

a) `{"temperature_c": 21.5, "sensor": "T1"}`
b) `{"temperature_c": "21.5", "sensor": "T1"}`
c) `{"temperature_c": 90, "sensor": "T1"}`
d) `{"temperature_c": 20, "sensor": "T1", "calibrated": "yes"}`
e) `{"temperature_c": 20, "sensor": "T1", "calibrated": true, "unit": "F"}`
f) `{"temperature_c": 20, "sensor": "T1", "calibratd": true}`
g) `{"temperature_c": true, "sensor": "T1"}`
h) Réécris la classe pour que b), d), e), f) et g) soient refusés, sans changer le sort de a) et de c).

### P06.4 — Démarrage, santé et version 🧠 ★★ ⏱️ 10 min
*P06 §3 et §4*

a) Trois endroits pour charger le modèle : dans l'endpoint, au niveau du module (à l'import du fichier), dans la *lifespan*. Donne un défaut de chacun des deux premiers.
b) Le chargeur lève `FileNotFoundError` (le fichier du modèle manque). Que se passe-t-il avec un chargement dans la lifespan ? Pourquoi est-ce préférable à un service qui démarre et répond 500 à chaque requête ?
c) Définis *liveness* et *readiness*. Laquelle un orchestrateur utilise-t-il pour décider de redémarrer un conteneur, laquelle pour décider de lui envoyer du trafic ?
d) À quoi sert la version du modèle dans la réponse de `/health` ?
e) La version 3 du modèle donne de mauvais résultats en production. Décris le retour à la version 2 avec la chaîne du lab (image qui embarque le modèle), puis avec l'autre stratégie du cours (modèle chargé depuis le registre au démarrage).
f) Pourquoi `export_model.py` télécharge-t-il le modèle par son **numéro de version**, après avoir lu l'alias, plutôt que directement par l'alias ? (Le script est dans `modules/P06_servir/lab/depart/`.)

### P06.5 — Percentiles, loi de Little et workers 🧠 ★★ ⏱️ 12 min
*P06 §5*

a) Dix latences, en millisecondes : 8, 9, 9, 10, 10, 11, 12, 15, 30, 120. Calcule la moyenne, le p50 et le p90 (méthode linéaire, P06 §5). Lequel décrit le mieux l'expérience d'un client typique, lequel celle du client malchanceux ?
b) Un service tient 200 req/s avec une latence moyenne de 40 ms. Combien de requêtes sont en cours, en moyenne ?
c) 20 utilisateurs sans pause, une latence moyenne de 125 ms : quel débit ?
d) Une API sur 4 cœurs ; chaque prédiction coûte 10 ms de calcul, en Python (le GIL ne se libère pas). Quel débit maximal avec 1 worker ? 4 workers ? 8 workers ?
e) Que coûte `--workers 8` sur une machine de 4 cœurs, pour un modèle de 150 Mio en mémoire par worker ?
f) Un endpoint `async def` appelle `model.predict` (11 ms). Que se passe-t-il pour les autres requêtes du même worker pendant ce temps, `/health` compris ?

### P06.6 — En ligne ou par lots ? 🧠 ★ ⏱️ 8 min
*P06 §6*

En ligne, par lots, ou les deux ? Justifie.

a) Trier un objet sur le tapis : la réponse doit arriver en moins de 80 ms.
b) Un rapport quotidien sur les 200 000 images de la veille.
c) Noter deux ans d'historique avec un nouveau modèle, pour le comparer à l'ancien.
d) Une application mobile qui reconnaît un chiffre que l'utilisateur vient de photographier.
e) Une API reçoit 2 000 requêtes d'une image par seconde, et le serveur sature. Quelle idée de la §6 augmente le débit sans changer de modèle ni de machine ? Que coûte-t-elle ?
f) Au lab, l'inférence par lots traite près de 300 fois plus d'images par seconde que l'API à une image par requête. Pourquoi TriVision ne peut-il pas l'utiliser pour trier les objets ?

---

## 🔨 Katas et 🐛 débogage

> Pour chaque kata : lis la docstring de ta copie (`mon_travail/P06_servir/katas/…`), complète le code, puis lance le fichier de tests indiqué. Bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3.

### P06.7 — L'endpoint `/predict` et son schéma 🔨 ★★ ⏱️ 30 min
*P06 §3 · `katas/predict_api.py` · tests : `python -m pytest modules/P06_servir/tests/test_predict_api.py -q`*

Écris les schémas `PredictRequest` et `PredictResponse`, puis le corps de l'endpoint `POST /predict`, qui prédit le chiffre de chaque image d'un lot avec le modèle chargé au démarrage (`request.app.state.model`). Toutes les règles (lot de 1 à 100 images, 64 pixels par image, chaque pixel un nombre JSON de 0 à 16, aucun champ en trop) sont dans le schéma : FastAPI répond 422 sans appeler l'endpoint, et les documente dans `/openapi.json`. Le modèle est appelé **une fois** pour tout le lot.

### P06.8 — Des tests qui attrapent les bugs d'une API 🔨 ★★ ⏱️ 35 min
*P06 §4 · `katas/api_checks.py` · tests : `python -m pytest modules/P06_servir/tests/test_api_checks.py -q`*

Cette fois, tu n'écris pas l'API : tu écris **ses tests**. `check_api(client)` interroge une API (celle de P06.7 et P06.10, servie par un faux modèle qui prédit la somme des pixels, arrondie, modulo 10) avec un `TestClient`, et vérifie par des `assert` qu'elle respecte son contrat. Les tests appellent ta fonction sur une API correcte (elle ne doit rien lever) et sur **neuf** versions boguées (elle doit lever sur chacune). Un ❌ décrit le bug que tes vérifications laissent passer.

### P06.9 — Percentiles de latence et débit 🔨 ★ ⏱️ 20 min
*P06 §5 · `katas/latency.py` · tests : `python -m pytest modules/P06_servir/tests/test_latency.py -q`*

Écris `percentile(values, q)` (interpolation linéaire, sans NumPy : les tests comparent à `np.percentile`) et `summarize(latencies_s, duration_s)`, qui résume un test de charge : nombre de requêtes, moyenne, p50, p95, p99 et maximum en millisecondes, et débit. Le script `bench_latency.py` du lab s'en sert.

### P06.10 — Charger le modèle au démarrage 🔨 ★★ ⏱️ 20 min
*P06 §3 · `katas/startup.py` · tests : `python -m pytest modules/P06_servir/tests/test_startup.py -q`*

Écris `create_app(loader)`, qui renvoie une application FastAPI dont la *lifespan* appelle `loader()` une seule fois au démarrage, range le modèle et sa version dans `app.state`, et refuse de démarrer si le chargement échoue ; `GET /health` répond `{"status": "ok", "model_version": …}`. Le lab assemble cette application et le routeur de P06.7.

### P06.11 — L'API qui accepte n'importe quoi 🐛 ★★ ⏱️ 20 min
*P06 §2 et §3 · `katas/lenient_api.py` · tests : `python -m pytest modules/P06_servir/tests/test_lenient_api.py -q`*

Le service d'inspection des colis répond 200 à un colis de 0 g ou de 5 m de long, accepte `"fragile": "yes"`, plante (500) sur une ligne de production inconnue et ignore en silence un champ mal orthographié. Corrige-le pour que chaque entrée invalide reçoive 422, sans jamais atteindre le modèle.

### P06.12 — L'API qui recharge son modèle à chaque requête 🐛 ★ ⏱️ 15 min
*P06 §3 et §5 · `katas/slow_api.py` · tests : `python -m pytest modules/P06_servir/tests/test_slow_api.py -q`*

Le service répond juste, mais lentement : il relit le fichier du modèle à chaque requête, dans un endpoint `async def`. Corrige-le : le modèle est lu une fois, avant la première requête, et le calcul ne bloque plus la boucle d'événements.

---

## 🧪 Labs, 🔮 prédictions et 📏 mesures

### P06.13 — L'API conteneurisée sur la VM `services` 🧪 ★★ ⏱️ 2 h
*P06 §1 à §4 · lab, étapes A, B, D et F*

Exporte du registre de MLflow le modèle `trivision-digits@champion`, sers-le sur `dev` avec ton API (katas P06.7 et P06.10), construis une image Docker qui l'embarque, envoie-la dans le registre privé de `services` et déploie-la avec Compose ; puis reviens à la version précédente du modèle, et repars vers la version actuelle.

**Livrable** : la sortie de `export_model.py` ; les réponses de l'étape B4 (`/health`, une prédiction, une erreur 422) ; la taille de ton image ; la sortie de `docker compose ps` sur `services` ; le résumé de `bench_latency.py` par le tunnel `services-api` ; les deux réponses de `/health` de l'étape F4 ; et en deux phrases, pourquoi l'étiquette de l'image porte le numéro de version du modèle.

### P06.14 — Latence, débit et nombre de workers 🔮 📏 ★★ ⏱️ 55 min
*P06 §5 et §6 · lab, étapes C et E*

Mesure la latence d'une requête d'une image et d'un lot de 100 ; prédis, puis mesure, le débit de l'API selon son nombre de workers sous une charge de 16 utilisateurs ; mesure la mémoire par worker et le débit d'une inférence par lots.

**Livrable** : ta prédiction 🔮 (étape E1) ; les deux résumés de l'étape C ; le tableau de l'étape E2 (débit, p50, p95, p99 pour 1, 2 et 4 workers) ; la mémoire de l'étape E3 ; le tableau des quatre débits en images par seconde (C1, C2, E2 avec 2 workers, E4) ; et en trois phrases, ce que tu en conclus pour régler le nombre de workers et pour choisir entre en ligne et par lots.

---

## 💼 Entretiens

> Réponds **à voix haute**, en 60 secondes, comme face à un recruteur ; puis compare avec la réponse modèle de `05_solutions.md`.

### P06.15 — « Comment mettriez-vous ce modèle en production ? » 💼 ★★ ⏱️ 5 min
*P06 §1 à §4*

« Vous avez un modèle scikit-learn qui marche dans un notebook. Une application doit pouvoir lui demander des prédictions, de façon fiable, à partir de la semaine prochaine. Comment vous y prenez-vous ? »

### P06.16 — « Votre API est lente au p99 » 💼 ★★ ⏱️ 5 min
*P06 §5*

« Le p50 de votre API de prédiction est de 12 ms, mais son p99 est de 900 ms, et des clients se plaignent. Comment cherchez-vous la cause, et que changez-vous ? »

### P06.17 — « Une API pour noter cinq millions de clients chaque nuit ? » 💼 ★★ ⏱️ 5 min
*P06 §6*

« Notre équipe veut noter chaque nuit nos cinq millions de clients avec le modèle de churn. Le plan : un script qui appelle notre API de prédiction, client par client. Qu'en pensez-vous ? »
