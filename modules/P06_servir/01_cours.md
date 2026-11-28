# P06 · Servir un modèle — fiche de cours

| | |
|---|---|
| **Durée** | 8 h 20 : lecture 1 h 45, questions 1 h, katas 2 h 20, lab 3 h, entretiens 15 min |
| **Métiers** | ML Engineer |
| **Quand** | après le checkpoint CP3 de workbookIA (chapitre 15, scikit-learn) ; après le module P05 |
| **Prérequis** | workbookIA 0A (§100.6.4 : JSON et `pickle`), ch. 2 (§2.3 : percentiles), ch. 15 (§15.9.5 : pipelines ; §15.15 : sauvegarder un modèle et ses versions) ; P01 (processus, cœurs, tunnel SSH : *Secure Shell*), P02 (pytest, uv), P03 (Dockerfile, Compose, registre privé sur la VM `services`), P04 (Parquet), P05 (registre de modèles MLflow, alias `champion`) |
| **Matériel** | 🖥️ la VM (machine virtuelle) `dev` pour développer, tester et mesurer ; la VM `services` pour l'API conteneurisée (étape F du lab) ; pas de GPU (processeur graphique) |

## Ce que tu sauras faire

1. **Distinguer** entraînement et inférence, **choisir** le format d'un modèle sauvegardé, et **expliquer** pourquoi on ne charge jamais un `pickle` inconnu (§1).
2. **Lire et écrire** des requêtes HTTP : méthodes, codes de statut, en-têtes, corps JSON (§2).
3. **Écrire** une API de prédiction avec FastAPI : schémas pydantic qui refusent les entrées invalides, documentation automatique, vérification de santé, modèle chargé une fois au démarrage (§3).
4. **Tester** une API avec `TestClient`, la **conteneuriser** avec son modèle, et **déployer** une version précise du modèle, puis revenir en arrière (§4).
5. **Mesurer** latence (p50, p95, p99) et débit, **dimensionner** le nombre de workers, et **éviter** les pièges qui ralentissent une API (§5).
6. **Choisir** entre inférence en ligne et inférence par lots, chiffres à l'appui (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. L'**entraînement** produit un **artefact** (le modèle sauvegardé) ; l'**inférence** l'utilise pour prédire, des millions de fois, ailleurs (§1).
2. Charger un `pickle` (ou un fichier `joblib`) **exécute du code** : jamais d'une source inconnue ; skops vérifie les types avant de charger (§1).
3. Une **API** reçoit des **requêtes HTTP** (méthode, chemin, en-têtes, corps JSON) et rend un **code de statut** : 2xx réussi, 4xx faute du client, 5xx faute du serveur (§2).
4. **FastAPI** valide chaque requête avec un **schéma pydantic** : une entrée invalide reçoit 422 sans jamais atteindre le modèle (§3).
5. Le modèle se charge **une fois, au démarrage** (la *lifespan*), jamais à chaque requête ; `/health` dit si le service vit et quelle version il sert (§3).
6. `TestClient` teste l'API sans serveur ; l'image Docker embarque **une** version du modèle, écrite dans son étiquette ; revenir en arrière = redéployer l'étiquette précédente (§4).
7. On mesure la **latence** par ses **percentiles** (p50, p95, p99), pas par sa moyenne ; le **débit** en requêtes par seconde ; la **loi de Little** les relie (§5).
8. Un modèle sur CPU calcule en parallèle grâce aux **workers** (des processus), environ un par cœur : les threads d'un même processus se partagent un seul **GIL** (§5).
9. Un endpoint qui calcule s'écrit en `def` (exécuté dans un thread), pas en `async def` (qui bloquerait tout le worker) (§5).
10. L'inférence **par lots** coûte des centaines de fois moins cher par prédiction que l'inférence **en ligne** une prédiction à la fois ; on choisit selon le délai dont l'utilisateur a besoin (§6).

---

## §1 · Entraîner, puis servir : l'artefact du modèle

**Pourquoi.** En P05, tu as entraîné une forêt aléatoire et l'as inscrite au registre de MLflow. Mais un modèle dans un registre ne sert à personne : la PME TriVision veut qu'un programme, sur la chaîne de tri, envoie l'image d'un chiffre et reçoive la réponse en quelques millisecondes, jour et nuit. Il faut sortir le modèle du monde de l'entraînement, le transporter et le recharger ailleurs, sans danger et sans qu'il change de comportement.

> 💡 **Intuition** — L'entraînement, c'est le chef qui met au point une recette pendant des semaines ; l'inférence, c'est la cuisine qui l'exécute à chaque commande, des milliers de fois par jour. La recette écrite (l'artefact) doit voyager de l'un à l'autre sans erreur de recopie. L'analogie s'arrête là : une recette se lit, alors qu'un fichier de modèle se **charge**, et certains formats exécutent du code en se chargeant.

> 📖 **Définition** — L'**entraînement** (*training*) ajuste les paramètres d'un modèle sur des données ; l'**inférence** (*inference*) utilise le modèle entraîné pour prédire sur de nouvelles entrées. L'**artefact du modèle** est le ou les fichiers qui contiennent le modèle entraîné. **Sérialiser** un objet, c'est l'écrire en octets dans un fichier ; le **désérialiser**, c'est reconstruire l'objet à partir de ces octets.

> 🔗 **Pont** — workbookIA 0A, §100.6.4 : JSON est un format texte universel, `pickle` un format binaire propre à Python, à ne charger que s'il vient d'une source de confiance. Ch. 15, §15.15 : on sauvegarde le **pipeline entier** avec `joblib`, en notant les versions de scikit-learn, NumPy et SciPy, parce qu'un fichier n'est relisible de façon fiable qu'avec les mêmes versions.

**Le danger de `pickle`, en vrai.** Un fichier `pickle` ne contient pas seulement des données : il contient des **instructions** pour reconstruire les objets. Une de ces instructions dit « appelle telle fonction avec tels arguments ». Un objet peut choisir cette fonction grâce à sa méthode `__reduce__`. Démonstration inoffensive (sortie réelle) :

```python
import pickle


class Surprise:
    def __reduce__(self):  # tells pickle how to rebuild the object... with any function
        return (print, ("This line runs while the file is LOADED",))


payload = pickle.dumps(Surprise())
print(len(payload), "bytes")
obj = pickle.loads(payload)  # loading = running print(...)
print("loaded:", obj)
```

```text
79 bytes
This line runs while the file is LOADED
loaded: None
```

Le simple fait de **charger** les 79 octets a exécuté `print`. Un attaquant met à la place une fonction qui lance une commande sur ta machine. `joblib` utilise `pickle` en dessous : même danger. D'où la règle : on ne charge un `pickle` ou un `joblib` que s'il vient de toi ou de ton équipe, par un chemin sûr.

**skops : vérifier avant de charger.** skops (une bibliothèque maintenue par des développeurs de scikit-learn, que cite sa documentation) écrit les modèles scikit-learn dans un format qui ne contient aucune instruction exécutable, et **refuse** au chargement tout type qu'il ne connaît pas, sauf ceux que tu déclares de confiance (`trusted`). C'est le format par défaut de MLflow 3.18 pour scikit-learn (P05 §5). Sur la forêt de P05 (250 arbres, le modèle `trivision-digits`, rangée dans la variable `model` ; sorties réelles, extrait) :

```python
import joblib
import skops.io as sio

joblib.dump(model, "forest.joblib")
sio.dump(model, "forest.skops")
print(sio.get_untrusted_types(file="forest.skops"))  # what would need your trust?
sio.load("forest.skops")  # refused
model = sio.load("forest.skops", trusted=["sklearn.tree._tree.Tree"])
```

```text
['sklearn.tree._tree.Tree']
UntrustedTypesFoundException: Untrusted types found in the file: ['sklearn.tree._tree.Tree'].
```

`get_untrusted_types` liste ce qu'il faudrait accepter, **sans** charger. Le fichier skops pèse 17,3 Mo contre 13,3 Mo pour `joblib`, et se charge en 0,19 s contre 0,05 s : la sûreté coûte un peu, une seule fois, au démarrage.

**Trois formats, trois usages.**

| Format | Ce qu'il contient | Quand |
|---|---|---|
| `pickle`, `joblib` | l'objet Python, et des instructions pour le reconstruire | tes propres modèles, dans le même environnement (versions identiques) ; jamais un fichier venu d'ailleurs |
| skops (`.skops`) | l'objet scikit-learn, sans code exécutable ; types vérifiés au chargement | partager un modèle scikit-learn, le servir |
| dossier de modèle MLflow | l'artefact (skops ici) **et** sa fiche `MLmodel` : versions, types de confiance, forme des entrées | sortir un modèle du registre (lab, étape B) |

Le format ONNX (*Open Neural Network Exchange*), qui décrit seulement le calcul de la prédiction et se sert sans Python, viendra au module P11.

**Comment vérifier.** Un modèle rechargé doit prédire **exactement** comme avant : le lab recharge la forêt de P05 depuis le registre, la note sur les 450 images de test et retrouve l'accuracy de P05, 0,9733 (étape E4). Le chargeur du lab vérifie aussi que la version de scikit-learn est celle de l'entraînement, écrite dans `MLmodel`.

> ⚠️ **Pièges** —
> - **Charger avec une autre version de scikit-learn** : le modèle se charge parfois, avec un avertissement que l'on ignore trop vite (sortie réelle, avec un modèle déclaré sauvegardé par la version 1.5.2) : `InconsistentVersionWarning: Trying to unpickle estimator DecisionTreeClassifier from version 1.5.2 when using version 1.6.1. This might lead to breaking code or invalid results. Use at your own risk.` Remède : les **mêmes** versions à l'entraînement et au service (le fichier `requirements-api.txt` du lab), et un chargeur qui refuse un écart.
> - **Servir le modèle sans son prétraitement** : si l'entraînement normalisait les entrées, le service doit le faire à l'identique. Remède : sauvegarder le pipeline entier (ch. 15, §15.9.5).
> - **Faire confiance en bloc** (`trusted=` avec tout ce que liste un fichier reçu) : c'est réintroduire le danger. On n'accepte que des types connus, pour un modèle dont on connaît l'origine.

> 🏭 **En entreprise** — Le modèle servi sort toujours d'un registre (MLflow, ou celui d'une plateforme de cloud), jamais d'un dossier partagé ou d'une pièce jointe. Les plateformes de partage de modèles analysent les fichiers `pickle` qu'on y dépose, justement parce qu'ils peuvent contenir du code. En entretien, « je ne charge pas un pickle d'origine inconnue, et voici pourquoi » est une réponse attendue.

Exercices : P06.1, P06.15.

---

## §2 · HTTP et les API REST

**Pourquoi.** Le programme de la chaîne de tri n'est pas écrit en Python, il tourne sur une autre machine, et d'autres clients viendront (un tableau de bord, une application). Il leur faut une façon standard de demander une prédiction et de recevoir la réponse : c'est le rôle d'une **API** web, qui parle HTTP.

> 💡 **Intuition** — Un guichet d'administration. Tu remplis un formulaire d'un type précis (la méthode et le chemin : « demande de prédiction »), tu y joins des pièces (le corps), le guichetier te rend une réponse avec un tampon (le code de statut : « accepté », « dossier incomplet », « fermé pour panne »). L'analogie s'arrête là : le guichet HTTP répond en millisecondes et oublie tout entre deux visites.

> 📖 **Définition** — Une **API** (*Application Programming Interface*) est l'ensemble des opérations qu'un programme offre à d'autres programmes. **HTTP** (*HyperText Transfer Protocol*) est le protocole du web : un client envoie une **requête** (une **méthode** comme `GET` ou `POST`, un **chemin** comme `/predict`, des **en-têtes**, c'est-à-dire des lignes `Nom: valeur`, et parfois un **corps**), le serveur rend une **réponse** (un **code de statut**, des en-têtes, un corps). Une **API REST** (*REpresentational State Transfer*) organise ses opérations en **ressources** désignées par des chemins, sur lesquelles on applique les méthodes standard. **JSON** (*JavaScript Object Notation*) est le format texte des corps : objets `{"clé": valeur}`, listes `[…]`, nombres, chaînes, `true`, `false`, `null`.

**Les méthodes.**

| Méthode | Sens | Corps | Idempotente ? |
|---|---|---|---|
| `GET` | lire une ressource | non | oui |
| `POST` | envoyer des données à traiter, créer | oui | non |
| `PUT` | remplacer une ressource | oui | oui |
| `DELETE` | supprimer | non | oui |

Une opération est **idempotente** si la faire deux fois a le même effet que la faire une fois : un client peut la renvoyer sans risque après une coupure réseau. Une prédiction ne modifie rien, mais ses entrées (64 nombres, ou un lot d'images) ne tiennent pas bien dans une adresse : on l'envoie en `POST`, avec un corps JSON.

**Les codes de statut.** Le premier chiffre dit à qui la faute :

| Code | Nom | Quand |
|---|---|---|
| 200 | OK | réussi, la réponse est dans le corps |
| 201 | Created | une ressource a été créée |
| 400 | Bad Request | requête mal formée (JSON illisible) |
| 401, 403 | Unauthorized, Forbidden | pas authentifié, pas autorisé |
| 404 | Not Found | ce chemin n'existe pas |
| 405 | Method Not Allowed | ce chemin existe, pas avec cette méthode |
| 422 | Unprocessable Content | JSON lisible, mais contenu invalide (64 pixels attendus, 3 reçus) |
| 429 | Too Many Requests | le client envoie trop de requêtes |
| 500 | Internal Server Error | le serveur a planté |
| 503 | Service Unavailable | le serveur ne peut pas répondre pour l'instant (démarrage, surcharge) |

**Exemple : l'API du lab, vue par `curl`** (sorties réelles, lab étape B4). `-i` affiche la ligne de statut et les en-têtes :

```bash
curl -i -s http://127.0.0.1:8000/health
curl -i -s http://127.0.0.1:8000/predict
```

```text
HTTP/1.1 200 OK
date: Sat, 28 Nov 2026 15:32:22 GMT
server: uvicorn
content-length: 52
content-type: application/json

{"status":"ok","model_version":"trivision-digits/2"}
HTTP/1.1 405 Method Not Allowed
date: Sat, 28 Nov 2026 15:32:22 GMT
server: uvicorn
allow: POST
content-length: 31
content-type: application/json

{"detail":"Method Not Allowed"}
```

La première ligne donne la version du protocole, le code et son nom ; `content-type: application/json` annonce un corps JSON ; `allow: POST` dit au client ce qui était permis. Un chemin inconnu (`/nothing`) reçoit `HTTP/1.1 404 Not Found` et `{"detail":"Not Found"}`.

**Comment vérifier.** `curl -i` montre le code ; `curl -s -o /dev/null -w "%{http_code}"` n'affiche que lui (P03) ; le journal du serveur note chaque requête avec son code (`"POST /predict HTTP/1.1" 200 OK`).

> ⚠️ **Pièges** —
> - **Répondre 200 avec une erreur dans le corps** (`{"error": "bad input"}`) : les clients, les tableaux de bord et les répartiteurs de charge (les programmes qui distribuent les requêtes entre plusieurs copies d'un service) ne lisent que le code, et comptent un succès. Remède : le bon code (4xx ou 5xx).
> - **Un 500 pour une faute du client** : une image de 63 pixels qui fait planter le modèle donne un 500, que l'équipe de garde prend pour une panne du service. Remède : valider avant de prédire (§3), pour répondre 422.
> - **Un NaN dans la réponse** : JSON n'a pas de valeur NaN. Avec FastAPI et pydantic 2, un endpoint qui renvoie `{"score": float("nan")}` donne, selon le cas (sorties réelles) : `{"score":null}` s'il déclare un type de retour (`-> dict[str, float]`) ou un `response_model`, sans aucune erreur, et le client reçoit `null` sans savoir pourquoi ; une erreur 500 sinon, avec dans le journal `ValueError: Out of range float values are not JSON compliant: nan`. Remède : ne jamais renvoyer un nombre non vérifié.

> 🏭 **En entreprise** — Les API publiques mettent souvent leur version dans le chemin (`/v1/predict`), pour pouvoir changer le format sans casser les anciens clients ; elles sont documentées par une description OpenAPI (§3) et protégées par une authentification (une clé dans un en-tête). En entretien, savoir dire ce qui distingue 400, 422 et 500 est un classique.

Exercices : P06.2.

---

## §3 · FastAPI et pydantic : valider, documenter, démarrer

**Pourquoi.** Écrire une API à la main (lire les octets, découper le JSON, vérifier chaque champ, choisir le code de statut) est long et plein de trous : c'est là que les entrées invalides passent. FastAPI fait ce travail à partir d'une **description** des données attendues, et en tire en plus la documentation de l'API.

> 💡 **Intuition** — Un contrôle à l'entrée d'un bâtiment. Le règlement (le schéma) dit ce qu'on laisse entrer : un badge valide, rien dans les poches. Le contrôleur (pydantic) refuse à la porte, avec la raison, tout ce qui ne colle pas ; à l'intérieur, plus personne n'a à vérifier. L'analogie s'arrête là : le contrôleur ne laisse rien passer « à peu près », à condition que le règlement soit précis, et c'est à toi de l'écrire.

> 📖 **Définition** — **FastAPI** est un framework Python pour écrire des API web : chaque **endpoint** (une fonction Python) est associé à une **route** (une méthode et un chemin) par un décorateur comme `@app.post("/predict")`. **pydantic** est une bibliothèque de validation : une classe qui hérite de `BaseModel` décrit des champs typés, et `Field` (par exemple `Field(gt=0)`) y ajoute des **contraintes** (`gt=0` : strictement positif ; `ge`, `le` : bornes comprises ; `min_length`, `max_length` : taille d'une liste). FastAPI s'exécute dans un **serveur ASGI** (*Asynchronous Server Gateway Interface*, l'interface entre un serveur web Python et une application), ici **uvicorn**, qui gère les connexions et appelle tes fonctions.

**Exemple minimal** (sorties réelles) : un fichier `mini.py`. Pour essayer les exemples de cette fiche : dans un dossier d'essai (`mkdir -p ~/essais && cd ~/essais`), avec l'environnement du workbook activé (`source ~/WorkbookProdIA/.venv/bin/activate`).

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field


class Parcel(BaseModel):
    weight_g: float = Field(gt=0, description="weight in grams")


app = FastAPI(title="mini")


@app.post("/convert")
def convert(parcel: Parcel) -> dict[str, float]:
    return {"weight_kg": parcel.weight_g / 1000}
```

On le lance avec `uvicorn mini:app --port 8001` (`mini:app` : l'objet `app` du fichier `mini.py`), puis :

```bash
curl -s -X POST localhost:8001/convert -H "Content-Type: application/json" -d '{"weight_g": 250}'
curl -s -X POST localhost:8001/convert -H "Content-Type: application/json" -d '{"weight_g": -3}'
curl -s -X POST localhost:8001/convert -H "Content-Type: application/json" -d '{"weight": 250}'
```

```text
{"weight_kg":0.25}
{"detail":[{"type":"greater_than","loc":["body","weight_g"],"msg":"Input should be greater than 0","input":-3,"ctx":{"gt":0.0}}]}
{"detail":[{"type":"missing","loc":["body","weight_g"],"msg":"Field required","input":{"weight":250}}]}
```

- dans `curl`, `-X POST` choisit la méthode, `-H "Content-Type: application/json"` ajoute l'en-tête qui annonce un corps JSON, et `-d '…'` donne le corps ;
- le paramètre `parcel: Parcel` dit à FastAPI de lire le corps JSON et de le valider avec `Parcel` ; l'endpoint n'est appelé **que** si la validation réussit ;
- sinon, FastAPI répond **422** avec une liste d'erreurs : leur type, leur emplacement (`loc` : dans le corps, au champ `weight_g`), un message et la valeur reçue ;
- le type de retour (`-> dict[str, float]`) ou `response_model=` décrit la réponse : FastAPI la convertit en JSON et la documente.

**Le mode souple de pydantic.** Par défaut, pydantic **convertit** ce qui peut l'être (mode *lax*) : pour un champ `float`, le texte `"3"` devient `3.0` et le booléen `true` devient `1.0` ; pour un champ `bool`, `"yes"` et `1` deviennent `True` (sorties réelles avec pydantic 2.13). Pratique pour lire un formulaire, dangereux pour une API de prédiction : un client bogué qui envoie des textes ou des booléens passe sans bruit. `Field(strict=True)` refuse toute conversion, sauf celle d'un entier en nombre à virgule (`0` reste accepté pour un `float`) : `"3"` reçoit alors `Input should be a valid number`.

**Les champs en trop.** Par défaut, pydantic **ignore** un champ inconnu. Un client qui écrit `"fragil": true` au lieu de `"fragile": true` voit son information jetée, et le champ prend sa valeur par défaut. `model_config = ConfigDict(extra="forbid")` dans la classe (avec `from pydantic import ConfigDict`) transforme ce silence en erreur 422 : `Extra inputs are not permitted`.

**Une valeur parmi quelques-unes.** Pour un champ qui ne peut prendre que quelques valeurs (une ligne de production `A`, `B` ou `C`), le type `Literal` (du module `typing`) les énumère ; toute autre valeur est refusée (sorties réelles) :

```python
from typing import Literal


class Parcel(BaseModel):
    line: Literal["A", "B", "C"]


print(Parcel(line="B"))
Parcel(line="D")  # ValidationError
```

```text
line='B'
literal_error | Input should be 'A', 'B' or 'C'
```

(La seconde ligne montre le type et le message de l'erreur, tels que FastAPI les renverrait dans une réponse 422.)

**Une liste de nombres contraints.** Le schéma du kata P06.7 combine ces outils avec `Annotated[type, Field(contraintes)]`, qui attache des contraintes à un type, y compris à l'intérieur d'une liste :

```python
from typing import Annotated

Pixel = Annotated[float, Field(ge=0, le=16, strict=True)]  # one number from 0 to 16
Pair = Annotated[list[Pixel], Field(min_length=2, max_length=2)]  # exactly two of them
```

**Des routes dans un autre fichier : le routeur.** Quand une API grossit, on range ses routes dans plusieurs fichiers. Un `APIRouter` (de FastAPI) regroupe des routes, déclarées comme sur une application (`router = APIRouter()`, puis `@router.post("/predict")`) ; `app.include_router(router)` les ajoute ensuite à l'application. Le kata P06.7 écrit ainsi la route `/predict` sur un routeur, que le lab ajoute à l'application du kata P06.10.

**La documentation automatique.** FastAPI décrit toute l'API au format **OpenAPI** (une norme de description d'API en JSON) à l'adresse `/openapi.json`, et en tire deux pages web : `/docs`, la page **Swagger UI** (une page web interactive, générée à partir de la description OpenAPI, qui liste les routes et leurs schémas et permet d'envoyer des requêtes d'essai avec le bouton *Try it out*), et `/redoc` (la même description, en lecture seule). Les contraintes de tes schémas y apparaissent : `minimum`, `maximum`, `minItems`, `maxItems`, `additionalProperties: false`. Un client lit ce contrat au lieu de deviner (lab, étape B5).

**Charger le modèle au démarrage : la *lifespan*.** Le modèle du lab met environ 0,2 s à se charger (0,15 à 0,25 s mesurés), quand une prédiction en prend 11 ms. Le charger à chaque requête multiplierait la latence par vingt ; le charger à l'import du fichier ralentit tout ce qui importe le module (les tests, les outils). FastAPI offre un crochet pour « au démarrage, puis à l'arrêt » : la **lifespan** (durée de vie) de l'application, une fonction qui prépare, cède la main pendant que le serveur répond, puis range. Exemple avec une liste de mots, dans un fichier `life.py`, lancé par `uvicorn life:app --port 8002`, interrogé par `curl -s localhost:8002/known/deux`, puis arrêté par Ctrl+C (sorties réelles du serveur) :

```python
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("startup: loading the word list...")
    time.sleep(1.0)  # stands for a slow load (a model file)
    app.state.words = {"un", "deux", "trois"}
    yield  # the server answers requests while we are here
    print("shutdown: nothing to release")


app = FastAPI(lifespan=lifespan)


@app.get("/known/{word}")
def known(word: str, request: Request) -> dict[str, bool]:
    return {"known": word in request.app.state.words}
```

```text
INFO:     Started server process [6872]
INFO:     Waiting for application startup.
startup: loading the word list...
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8002 (Press CTRL+C to quit)
INFO:     127.0.0.1:40888 - "GET /known/deux HTTP/1.1" 200 OK
INFO:     Shutting down
INFO:     Waiting for application shutdown.
shutdown: nothing to release
INFO:     Application shutdown complete.
```

- `@asynccontextmanager` transforme une fonction qui contient un `yield` en **gestionnaire de contexte** (un objet qui fait quelque chose à l'entrée d'un bloc `with` et autre chose à sa sortie, comme `open` qui ferme le fichier) ; `async def` en fait une fonction **asynchrone** (§5), parce que FastAPI l'attend ainsi ;
- ce qui précède `yield` s'exécute une fois, avant la première requête ; ce qui suit, à l'arrêt (Ctrl+C) ;
- `app.state` est un espace de rangement attaché à l'application ; un endpoint y accède par `request.app.state` (le paramètre `request: Request` lui donne la requête en cours) ;
- `{word}` dans le chemin est un **paramètre de chemin** : `/known/deux` appelle `known(word="deux")`.

**Les vérifications de santé.** Un **orchestrateur** (le programme qui lance et surveille les conteneurs) interroge régulièrement le service. Kubernetes (module P12) distingue la **vivacité** (*liveness* : le processus répond-il ? sinon, il redémarre le conteneur) et la **disponibilité** (*readiness* : est-il prêt à servir, modèle chargé ? sinon, il ne lui envoie pas de trafic). Docker Compose en fait moins : il exécute la vérification de santé (`healthcheck`) et marque le conteneur `healthy` ou `unhealthy` (visible dans `docker compose ps`) ; `up --wait` attend qu'il soit sain, et un autre service peut attendre sa santé avant de démarrer (`depends_on` avec `condition: service_healthy`) ; mais il ne redémarre **pas** un conteneur `unhealthy` (`restart:` n'agit que si le processus s'arrête) et ne répartit pas le trafic. Avec un chargement dans la lifespan, le serveur n'accepte aucune requête avant la fin du chargement : un `/health` qui répond implique un modèle chargé. Y écrire la **version** du modèle servi permet de savoir, d'une requête, ce qui tourne (lab : `{"status":"ok","model_version":"trivision-digits/2"}`). Et si le chargement échoue ? L'exception de la lifespan arrête le démarrage : le service **refuse de démarrer** (*fail fast*, « échouer tôt ») plutôt que de répondre des erreurs, et l'orchestrateur le voit tout de suite (le conteneur s'arrête).

**Comment vérifier.** Une requête valide reçoit 200, chaque requête invalide 422 avec la raison ; `/openapi.json` montre les contraintes ; le journal montre `Application startup complete` une fois par processus, et plus jamais de chargement ensuite.

> ⚠️ **Pièges** —
> - **Valider avec `assert`** dans l'endpoint : une `AssertionError` devient un 500, et `python -O` (mode optimisé) **supprime** les `assert` : `python -O -c "assert 1 == 2, 'never shown'; print('the assert was removed')"` affiche `the assert was removed`. Remède : les contraintes du schéma.
> - **Le mode souple** : `"3"` et `true` acceptés comme nombres, `"yes"` comme booléen. Remède : `strict=True`.
> - **Un champ par défaut pour une information obligatoire** (`fragile: bool = False`) : un client qui l'oublie, ou l'écrit mal, obtient une réponse fausse sans erreur. Remède : pas de valeur par défaut, et `extra="forbid"`.
> - **Charger le modèle dans l'endpoint** : environ 0,2 s de plus par requête pour la forêt du lab (kata P06.12). Remède : la lifespan.
> - **`@app.on_event("startup")`** : l'ancienne façon, dépréciée, et ignorée dès qu'une lifespan est fournie. Remède : la lifespan.

> 🏭 **En entreprise** — FastAPI est devenu le choix par défaut pour servir un modèle en Python ; les mêmes idées existent ailleurs (BentoML, les serveurs de modèles de Ray ou de NVIDIA). Le recruteur attend : des schémas stricts, des codes de statut justes, une route de santé, la version du modèle visible, et aucun chargement dans le chemin d'une requête.

Exercices : P06.3, P06.4, P06.7, P06.10, P06.11, P06.12.

---

## §4 · Tester, conteneuriser, versionner

**Pourquoi.** Une API qui marche sur `curl` aujourd'hui peut casser demain, au détour d'une modification. Il faut des tests automatiques, une façon de la livrer telle quelle sur une autre machine, et la certitude de savoir **quel modèle** répond, avec un moyen de revenir au précédent en cas de problème.

> 💡 **Intuition** — Un camion frigorifique scellé. On y charge la recette, les ustensiles et les ingrédients exacts (l'image Docker avec son modèle), on colle une étiquette avec le numéro du lot (le tag), on vérifie le contenu avant le départ (les tests), et en cas de souci on renvoie le camion du lot précédent. L'analogie s'arrête là : une image se copie autant qu'on veut, sans rien coûter.

> 📖 **Définition** — `TestClient` (de FastAPI, construit sur Starlette, la bibliothèque web sur laquelle repose FastAPI) appelle une application **sans** serveur ni réseau : on écrit `client.post("/predict", json=...)` et l'on reçoit une réponse avec `.status_code` et `.json()`. Une **étiquette** (*tag*) d'image Docker désigne une version précise d'une image (P03) ; ici, elle porte la version du modèle.

**Tester une API** (sorties réelles) : un fichier `test_mini.py` à côté de `mini.py`.

```python
from fastapi.testclient import TestClient

from mini import app

client = TestClient(app)


def test_convert():
    response = client.post("/convert", json={"weight_g": 250})
    assert response.status_code == 200
    assert response.json() == {"weight_kg": 0.25}


def test_refuses_a_negative_weight():
    response = client.post("/convert", json={"weight_g": -3})
    assert response.status_code == 422
```

`python -m pytest test_mini.py -q` affiche `2 passed in 0.27s`. Trois détails :
- `with TestClient(app) as client:` **démarre** l'application (sa lifespan s'exécute à l'entrée du `with`, l'arrêt à la sortie) ; sans `with`, la lifespan ne s'exécute pas ;
- par défaut, une exception levée par un endpoint **remonte** dans le test (pratique pour déboguer) ; `TestClient(app, raise_server_exceptions=False)` la transforme en réponse 500, comme un vrai serveur ;
- de bons tests vérifient aussi ce qui doit **échouer** : chaque règle du contrat mérite son cas invalide (kata P06.8, où neuf API boguées doivent être prises en défaut par tes tests).

**Conteneuriser.** Le `Dockerfile` du lab reprend les règles de P03 (une image de base légère, les dépendances avant le code, un utilisateur sans privilège) et y ajoute le modèle, copié **dans** l'image. L'image ne contient que ce qu'il faut pour servir (FastAPI, uvicorn, scikit-learn, skops), toutes les versions figées, dépendances des dépendances comprises (`requirements-api.txt`, produit par `uv pip compile` à partir de la liste courte `requirements-api.in`) ; uv n'y sert que le temps de l'installation (`RUN --mount=from=…`) et n'y reste pas. Elle occupe 511 Mo sur le disque, contre 1,16 Go pour celle de MLflow en P05. Deux stratégies existent pour donner son modèle à un service :

| | Le modèle **dans l'image** (le lab) | Le modèle **chargé au démarrage** depuis le registre |
|---|---|---|
| Ce qui est déployé | une image `trivision-api:digits-v2`, un modèle | une image de code ; le modèle vient de `models:/trivision-digits@champion` |
| Changer de modèle | construire et déployer une nouvelle image | déplacer l'alias, puis redémarrer le service |
| Revenir en arrière | redéployer l'étiquette précédente | remettre l'alias, puis redémarrer |
| Au démarrage, il faut | rien d'autre que l'image | que le registre et le stockage soient joignables |
| Reproductible ? | oui : l'image est figée | dépend de l'état du registre au moment du démarrage |

La première est plus simple et plus sûre pour un service critique ; la seconde évite de reconstruire une image à chaque modèle. Dans les deux cas, la **version** du modèle doit se lire dans le service (`/health`).

**Versionner le modèle servi.** La chaîne du lab : l'alias `champion` du registre désigne une version (P05) ; `export_model.py` télécharge **cette version, par son numéro** ; l'image prend le numéro dans son étiquette (`digits-v2`) ; `/health` le répète. Revenir à la version 1 a pris, sur la machine de génération, une construction d'image (quelques secondes : toutes les couches sauf celle du modèle étaient en cache), un `docker push` (seule la couche du modèle voyage), puis `docker compose up -d --wait` avec la nouvelle étiquette ; repartir vers la version 2, déjà présente, a pris 6,4 s.

**Comment vérifier.** `python -m pytest` passe ; `docker images` montre l'étiquette ; sur la machine cible, `curl …/health` affiche la version attendue.

> ⚠️ **Pièges** —
> - **`StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.`** : `TestClient` fonctionne encore avec l'ancien paquet `httpx`, avec cet avertissement (une fois, à l'import de `TestClient`). Remède : installer `httpx2` (fait par le `requirements.txt` du workbook).
> - **L'étiquette `latest`** : elle désigne « la dernière image construite », qui change sans prévenir ; impossible de savoir quel modèle tourne, ni de revenir en arrière. Remède : une étiquette par version, jamais réutilisée.
> - **Un contexte de construction énorme** : sans fichier d'exclusion, `docker build` envoie tout le dossier (données, environnements virtuels, parfois des secrets). Remède : le `Dockerfile.dockerignore` du lab, qui exclut tout sauf le nécessaire (`transferring context: 17.36MB`, le modèle).
> - **Des versions qui flottent dans l'image** (`scikit-learn` sans numéro, ou les dépendances des dépendances, comme starlette ou anyio) : l'image construite dans six mois servira le modèle avec d'autres versions. Remède : un fichier de dépendances complet et figé (`uv pip compile`).

> 🏭 **En entreprise** — La construction de l'image, ses tests et son envoi au registre sont faits par la CI (P02) à chaque version validée ; le déploiement change une étiquette dans un fichier versionné (Compose ici, Kubernetes au module P12), et un retour arrière est un changement d'étiquette. On garde les images des versions récentes pour pouvoir revenir en quelques secondes.

Exercices : P06.4, P06.8, P06.13.

---

## §5 · Latence, débit et workers

**Pourquoi.** TriVision a un **budget de latence** : l'objet avance sur le tapis, la réponse doit arriver avant le point d'éjection. Et aux heures de pointe, plusieurs caméras envoient leurs images en même temps. Il faut savoir mesurer « combien de temps » et « combien à la fois », et régler le service pour tenir les deux.

> 💡 **Intuition** — Les caisses d'un supermarché. La **latence**, c'est le temps qu'un client passe en caisse (attente comprise) ; le **débit**, le nombre de clients servis par heure ; les **workers**, les caisses ouvertes. Ouvrir plus de caisses que de caissiers ne sert à rien. L'analogie s'arrête là : au supermarché, un caissier ne ralentit pas les autres, alors que deux threads Python d'un même processus, si.

> 📖 **Définition** — La **latence** d'une requête est le temps entre son envoi et la réception de la réponse. Le **débit** (*throughput*) est le nombre de requêtes traitées par seconde (*requests per second*, req/s). Le **percentile** p95 de la latence est la valeur sous laquelle se trouvent 95 % des latences (p50 : la médiane ; p99 : sous laquelle 99 %) ; les latences les plus longues forment la **queue** (*tail latency*). Un **test de charge** envoie des requêtes simultanées, comme le feraient de nombreux clients, pour mesurer le débit et la latence sous charge. Un **worker** est un processus serveur : uvicorn en lance plusieurs avec `--workers N` (ou la variable `WEB_CONCURRENCY`), qui reçoivent les connexions à tour de rôle.

> 🔗 **Pont** — workbookIA ch. 2, §2.3, encadré « Rappel maths — percentiles et quantiles » : on trie les $n$ valeurs, on les place aux positions $0$ à $n - 1$, et le percentile $q$ est à la position $\frac{q}{100}(n-1)$, interpolé entre ses deux voisines (la méthode par défaut de `np.percentile`, que le kata P06.9 te fait écrire).

**Pourquoi des percentiles.** Dix latences en millisecondes, dont deux lentes (sortie réelle de NumPy) :

```python
lat = [10, 11, 11, 12, 12, 12, 13, 14, 40, 250]
print(np.mean(lat), np.percentile(lat, [50, 90, 99]).round(1))
```

```text
38.5 [ 12.   61.  231.1]
```

(`np.percentile` accepte une liste de percentiles et renvoie un tableau ; `.round(1)` arrondit au dixième, sans quoi le p90 s'afficherait `60.99999999999993`, un effet de l'arrondi des nombres à virgule.) La moyenne, 38,5 ms, ne décrit **aucune** requête réelle : huit répondent en moins de 15 ms, une en 250. Le p50 dit l'expérience courante, le p99 ce que vit un client sur cent, et un service se juge sur sa queue : un client qui envoie cent requêtes en verra une lente. Au lab, 300 requêtes d'une image l'une après l'autre donnent `p50 11.8 ms  p95 16.5 ms  p99 26.7 ms` (étape C1).

**La loi de Little.** Dans un système stable, le nombre moyen de requêtes en cours $L$ est égal au débit $\lambda$ multiplié par la latence moyenne $W$ : $L = \lambda W$. Avec 20 clients qui renvoient une requête dès qu'ils ont la réponse, il y a toujours 20 requêtes en cours ; si le service tient 200 req/s, la latence moyenne vaut donc $20 / 200 = 0{,}1$ s. Le lab s'en sert pour vérifier ses mesures (étape E2). Elle sert à dimensionner : pour 200 req/s avec une latence de 50 ms, il faut tenir $200 \times 0{,}05 = 10$ requêtes en parallèle.

**Le test de charge avec locust.** locust (outil libre, en Python) simule des **utilisateurs** qui exécutent en boucle les tâches d'un fichier `locustfile.py` (lab : un `POST /predict` d'une image, sans pause) et rapporte le nombre de requêtes, les échecs, le débit et les percentiles. On le lance sans interface avec `--headless`, en fixant le nombre d'utilisateurs (`-u`) et la durée (`-t`).

> 🧩 **Le minimum à savoir — threads, GIL et boucle d'événements** — Un **thread** (fil d'exécution) est une suite d'instructions qui s'exécute à l'intérieur d'un processus ; un processus peut en avoir plusieurs, qui partagent sa mémoire (ce sont des threads **logiciels**, à ne pas confondre avec les deux threads **matériels** que chaque cœur du Xeon exécute, P01). Dans CPython (l'interpréteur Python standard), un verrou global, le **GIL** (*Global Interpreter Lock*), ne laisse qu'**un** thread à la fois exécuter du code Python dans un processus. Plusieurs threads d'un même processus se relaient donc, au lieu de calculer en parallèle (le calcul fait en C, comme une multiplication de matrices NumPy, peut libérer le verrou, mais une forêt de scikit-learn passe beaucoup de temps en Python, d'arbre en arbre). Pour calculer sur plusieurs cœurs, il faut plusieurs **processus** : c'est ce que sont les workers. Par ailleurs, uvicorn sert les requêtes avec une **boucle d'événements** (*event loop*) : un seul fil d'exécution qui passe d'une requête à l'autre chaque fois que l'une **attend** (le réseau, un disque). Une fonction `async def` s'exécute **dans** cette boucle, et ne lui rend la main que sur un `await` (« ici, j'attends : sers les autres ») : si elle calcule 11 ms sans jamais attendre, plus rien d'autre n'avance pendant ce temps. Une fonction `def`, FastAPI l'exécute dans un **groupe de threads** (*thread pool*), à côté de la boucle, qui reste libre de recevoir les requêtes suivantes.

**Ce que dit la mesure** (machine de génération, 2 vCPU, la forêt de 250 arbres, une image par requête). D'abord, un seul worker sous une charge de 16 utilisateurs :

| Un worker, 16 utilisateurs | Débit | `/health` pendant la charge |
|---|---|---|
| endpoint `def` (groupe de threads) | 38 req/s | 0,05 à 0,14 s |
| endpoint `async def` (calcul dans la boucle) | 107 req/s | 0,93 à 1,17 s |

Avec un seul utilisateur, le même worker en `def` tient 81,6 req/s (11 ms par requête) ; à 16 utilisateurs, 16 threads se disputent le GIL et le débit tombe de moitié. L'`async def` va plus vite, parce qu'il traite les requêtes une par une sans changer de thread, mais il **bloque** tout le worker : une vérification de santé attend plus d'une seconde, assez pour qu'un orchestrateur pressé le croie mort. La bonne réponse n'est ni l'un ni l'autre seuls : des endpoints `def`, et **plusieurs workers**, c'est-à-dire plusieurs processus, chacun avec son propre GIL, qui calculent en même temps sur des cœurs différents. Combien ? Tant qu'il reste des cœurs libres, un worker de plus apporte du calcul ; au-delà, les processus se disputent les mêmes cœurs, et chacun coûte de la mémoire, puisqu'il a **sa** copie du modèle (environ 150 Mio par worker pour la forêt du lab, étape E3). La règle de départ : un worker par cœur disponible, puis on mesure. Le lab te fait prédire, puis mesurer, ce que donnent 1, 2 et 4 workers sur 2 cœurs (étape E, exercice P06.14) : fais ta prédiction avant de lire les résultats.

**Comment vérifier.** Un test de charge à charge réaliste ; le débit, les percentiles et le taux d'échec dans le bilan de locust ; la loi de Little pour contrôler la cohérence (utilisateurs ÷ débit ≈ latence moyenne) ; `docker stats` pour la mémoire.

> ⚠️ **Pièges** —
> - **Un modèle sauvegardé avec `n_jobs=-1`** (tous les cœurs à chaque `predict`, comme la forêt finale de P05) : dans un serveur, chaque prédiction lance des threads sur tous les cœurs, en concurrence avec les autres workers. Mesure directe sur une image : 44,5 ms avec `n_jobs=-1`, 11,2 ms avec `n_jobs=1`. Remède : `model.set_params(n_jobs=1)` au chargement (ce que fait le chargeur du lab).
> - **Plusieurs workers avec uvicorn 0.53.0** : en mode multi-workers, cette version crée sa **socket d'écoute** (l'objet du système par lequel un serveur attend les connexions) sans préciser le protocole TCP (*Transmission Control Protocol*, qui transporte HTTP), et Python n'active alors pas l'option `TCP_NODELAY` sur les connexions. Deux mécanismes de TCP se combinent : l'algorithme de Nagle, qui retient un petit **paquet** (un morceau de données envoyé sur le réseau) tant que le précédent n'a pas reçu son **accusé de réception** (le message par lequel le destinataire confirme qu'il l'a reçu), et l'accusé de réception retardé du client (jusqu'à 40 ms sous Linux). Résultat : sur une **connexion gardée ouverte** (*keep-alive* : le client réutilise la même connexion pour ses requêtes suivantes, comme le font `httpx2` et locust), chaque requête prend **40 ms de plus**. Mesuré sur une connexion gardée ouverte : `GET /health` en 44 ms (médiane) avec deux workers contre 1,8 ms avec un seul, et `p50 56.1 ms` contre `11.7 ms` pour `/predict`. uvicorn 0.55.0 corrige la création de la socket (`p50 11.8 ms` avec deux workers). Remède : l'image du lab fige uvicorn 0.55.0 ; sur la VM `dev`, où uvicorn reste à la version de workbookIA, on garde un seul worker.
> - **Mesurer avec un seul client, l'un après l'autre**, et en tirer le débit sous charge : 81,6 req/s à un utilisateur, 38 à seize, pour le même worker. Remède : un test de charge.
> - **Juger sur la moyenne** : elle cache la queue. Remède : p95 et p99.

> 🕰️ **Mise à jour (2026) — Python sans GIL** — Python 3.13 a introduit une version expérimentale de l'interpréteur sans GIL (PEP 703 ; une PEP, *Python Enhancement Proposal*, est le document qui propose et décrit une évolution de Python) ; avec Python 3.14 (octobre 2025), cette version *free-threaded* est officiellement prise en charge (PEP 779), mais reste optionnelle : c'est un interpréteur à part (`python3.14t`), et toutes les bibliothèques compilées ne la gèrent pas encore. Le workbook reste sur l'interpréteur standard (Python 3.13, BIBLE §5) : les workers restent la façon d'utiliser plusieurs cœurs. *Source :* [PEP 779](https://peps.python.org/pep-0779/).

> 🏭 **En entreprise** — Un service a un **objectif de niveau de service** (*SLO*, *Service Level Objective*), par exemple « p99 sous 50 ms, 99,9 % de requêtes réussies sur 30 jours », surveillé en continu (module P14). On dimensionne par un test de charge avant la mise en production, on fixe le nombre de workers par la mesure, et l'on ajoute des copies du service (des *répliques*) quand un serveur ne suffit plus (module P12).

Exercices : P06.5, P06.9, P06.12, P06.14, P06.16.

---

## §6 · En ligne ou par lots

**Pourquoi.** Toutes les prédictions n'ont pas besoin d'une réponse immédiate. Le tri d'un objet qui passe devant la caméra, oui. Le classement des 200 000 images de la journée pour un rapport du lendemain, non. Les deux se font avec le même modèle, mais pas de la même façon, et l'écart de coût est énorme.

> 💡 **Intuition** — La cuisine à la commande et le traiteur. Le restaurant prépare chaque plat quand le client le demande (rapide pour lui, mais le chef est souvent interrompu) ; le traiteur prépare 500 plats d'un coup la veille (bien moins cher par plat, mais personne n'est servi dans la minute). L'analogie s'arrête là : en informatique, on peut aussi regrouper les commandes de quelques millisecondes, pour faire un peu de traiteur au restaurant.

> 📖 **Définition** — L'**inférence en ligne** (*online inference*) répond à chaque requête dès qu'elle arrive, avec une latence faible (une API). L'**inférence par lots** (*batch inference*) note un grand ensemble de données d'un coup, à un moment choisi (un script lancé chaque nuit), et range les résultats. Le **regroupement dynamique** (*dynamic batching*) est un compromis : le serveur attend quelques millisecondes pour regrouper les requêtes qui arrivent en un seul appel au modèle.

**Ce que dit la mesure** (lab, machine de génération, la même forêt) :

| Façon de prédire | Images par seconde | Latence |
|---|---|---|
| en ligne, 1 image par requête, l'une après l'autre (étape C1) | 79 | p50 11,8 ms |
| en ligne, 100 images par requête (étape C2) | 4 921 | p50 20,8 ms par requête |
| par lots, 450 images en un appel, sans API (étape E4) | 22 475 | 20,0 ms pour le tout |

Passer de 1 à 100 images par requête multiplie le débit par plus de 60 : le passage dans les 250 arbres coûte presque autant pour une image que pour cent. Sans HTTP ni validation, le lot va encore 4,6 fois plus vite. C'est pourquoi l'endpoint du kata P06.7 accepte un **lot** d'images et appelle le modèle **une** fois pour tout le lot.

**Choisir.**

| Il faut… | Choix |
|---|---|
| une réponse pendant que l'utilisateur ou la machine attend | en ligne |
| des résultats pour demain, ou pour un tableau de bord | par lots |
| beaucoup de petites requêtes simultanées, un débit à tenir | en ligne, avec regroupement dynamique |
| noter tout un historique avec un nouveau modèle | par lots |

**Comment vérifier.** Un script par lots écrit ses résultats avec la **version** du modèle qui les a produits (le script du lab ajoute une colonne `model_version` à chaque prédiction), et l'on vérifie qu'il prédit comme l'API : le script du lab utilise le même chargeur et retrouve l'accuracy de P05.

> ⚠️ **Pièges** —
> - **Appeler le modèle image par image dans une boucle**, dans un endpoint ou un script par lots : on perd le bénéfice du lot. Remède : un seul appel sur tout le tableau.
> - **Un script par lots qui ne charge pas le modèle comme l'API** (autre prétraitement, autre version) : les deux voies donnent des réponses différentes pour la même entrée. Remède : un seul chargeur, partagé, et la version notée avec les résultats.
> - **Un lot trop gros pour la mémoire** : un million d'images d'un coup. Remède : découper en morceaux (P04, la lecture par morceaux).

> 🏭 **En entreprise** — Beaucoup de systèmes combinent les deux : un calcul par lots nocturne pré-calcule ce qui peut l'être (des recommandations pour chaque client), et une API en ligne traite le reste. Les serveurs de modèles pour GPU (module P11) font du regroupement dynamique par défaut, parce qu'un GPU n'est efficace que sur de gros lots.

Exercices : P06.6, P06.14, P06.17.

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause | Remède |
|---|---|---|
| du code s'exécute au chargement d'un modèle | `pickle` ou `joblib` d'origine inconnue | skops (types vérifiés), source de confiance seulement (§1) |
| `InconsistentVersionWarning: Trying to unpickle estimator …` | modèle sauvegardé avec une autre version de scikit-learn | mêmes versions à l'entraînement et au service (§1) |
| un 500 pour une image de 63 pixels | pas de validation : le modèle plante | contraintes du schéma, réponse 422 (§2, §3) |
| `"3"` ou `true` acceptés comme pixels | mode souple de pydantic | `Field(strict=True)` (§3) |
| un champ mal écrit est ignoré sans erreur | pydantic ignore les champs inconnus | `ConfigDict(extra="forbid")` (§3) |
| la validation disparaît avec `python -O` | validation par `assert` | contraintes du schéma (§3) |
| une valeur hors liste (ligne `D`) donne un 500 | `str` et `assert` au lieu d'une énumération | `Literal["A", "B", "C"]` (§3) |
| chaque requête prend 0,2 s de plus | modèle chargé dans l'endpoint | lifespan : une fois au démarrage (§3) |
| un `StarletteDeprecationWarning` dans les tests | `TestClient` avec l'ancien `httpx` | installer `httpx2` (§4) |
| impossible de savoir quel modèle tourne | étiquette `latest`, version absente de `/health` | une étiquette par version, la version dans `/health` (§4) |
| le débit baisse quand les clients sont nombreux | un seul worker, threads qui se disputent le GIL | un worker par cœur (§5) |
| `/health` met une seconde à répondre sous charge | calcul dans un endpoint `async def` | `def` (groupe de threads) (§5) |
| 40 ms de plus par requête avec plusieurs workers | uvicorn 0.53.0 sans `TCP_NODELAY` | uvicorn 0.55.0 dans l'image (§5) |
| un `predict` lent dans le serveur | modèle sauvegardé avec `n_jobs=-1` | `set_params(n_jobs=1)` au chargement (§5) |
| un débit faible pour un gros volume | une image par appel | des lots : un appel pour tout le tableau (§6) |

## Auto-évaluation

Coche honnêtement ; reviens sur la section indiquée pour chaque « pas encore ».

- [ ] Je sais expliquer pourquoi charger un `pickle` inconnu est dangereux, et ce que fait skops de différent (§1).
- [ ] Je sais lire une requête et une réponse HTTP, et choisir entre 200, 404, 405, 422, 500 et 503 (§2).
- [ ] Je sais écrire un schéma pydantic strict, qui refuse textes, booléens et champs inconnus (§3).
- [ ] Je sais charger un modèle une fois, au démarrage, avec la lifespan, et exposer sa version dans `/health` (§3).
- [ ] Je sais tester une API avec `TestClient`, y compris ce qui doit échouer (§4).
- [ ] Je sais construire une image qui embarque un modèle, la déployer et revenir à la version précédente (§4).
- [ ] Je sais mesurer p50, p95, p99 et le débit, et choisir un nombre de workers par la mesure (§5).
- [ ] Je sais dire quand préférer l'inférence par lots à l'inférence en ligne, avec un ordre de grandeur (§6).

## Pour aller plus loin

- [Tutoriel de FastAPI](https://fastapi.tiangolo.com/tutorial/) : corps de requête, validation, tests ; et la page [« Lifespan Events »](https://fastapi.tiangolo.com/advanced/events/).
- [Documentation de pydantic, « Strict Mode »](https://pydantic.dev/docs/validation/latest/concepts/strict_mode/) : le mode souple, le mode strict, champ par champ.
- [scikit-learn, « Model persistence »](https://scikit-learn.org/1.6/model_persistence.html) : `pickle`, `joblib`, skops et ONNX, leurs risques et leurs limites.
- [Documentation de skops, « Secure persistence »](https://skops.readthedocs.io/en/latest/persistence.html) : `dump`, `load`, `get_untrusted_types`.
- [Documentation de locust, « Running without the web UI »](https://docs.locust.io/en/stable/running-without-web-ui.html) : le mode sans interface ; le reste de la documentation explique le `locustfile`.
- [MDN, « HTTP response status codes »](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status) : tous les codes de statut, expliqués (version française sur le même site).
