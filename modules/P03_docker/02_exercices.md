# P03 · Docker et conteneurs — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P03_docker/06_mes_reponses.md` (créée par `python tools/start_module.py P03`, étape A0 du lab), et tes fichiers de katas dans `mon_travail/P03_docker/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`.
> **Ordre conseillé** : les questions P03.1 à P03.6 au fil de la lecture de la fiche ; les étapes A et B du lab (installer Docker) ; les katas P03.7 à P03.10, qui ont besoin de Docker ; la suite du lab (P03.11 à P03.14) ; les entretiens (P03.15 à P03.17) à la fin.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P03.1 | Image, conteneur, registre | 🧠 | ★ | 8 min |
| P03.2 | Quelles couches sont reconstruites ? | 🧠 | ★★ | 10 min |
| P03.3 | `CMD`, `ENTRYPOINT` et signaux | 🧠 | ★★ | 10 min |
| P03.4 | Volume, bind mount ou rien ? | 🧠 | ★ | 8 min |
| P03.5 | Ports, réseaux et noms | 🧠 | ★★ | 10 min |
| P03.6 | Une image sûre | 🧠 | ★★ | 10 min |
| P03.7 | Le Dockerfile de `wordstore` | 🔨 | ★★ | 30 min |
| P03.8 | Le `.dockerignore` d'un projet de ML | 🔨 | ★★ | 20 min |
| P03.9 | `wordstore` et PostgreSQL avec Compose | 🔨 | ★★ | 30 min |
| P03.10 | Le Dockerfile qui reconstruit tout | 🐛 | ★★ | 15 min |
| P03.11 | Installer Docker et conteneuriser `textstats` | 🧪 | ★★ | 1 h 20 |
| P03.12 | Taille et temps de build : naïf, cache, multi-étapes | 📏 🔮 | ★★ | 30 min |
| P03.13 | Le conteneur qui ne voit pas sa base | 🐛 | ★★ | 25 min |
| P03.14 | Un registre privé sur la VM `services` | 🧪 | ★★ | 1 h |
| P03.15 | « Écrivez le Dockerfile d'une API Python » | 💼 | ★★ | 10 min |
| P03.16 | « Où mettez-vous les secrets d'un conteneur ? » | 💼 | ★★ | 5 min |
| P03.17 | « Votre conteneur redémarre en boucle » | 💼 | ★★ | 10 min |

---

## 🧠 Compréhension

### P03.1 — Image, conteneur, registre 🧠 ★ ⏱️ 8 min
*P03 §1 et §2*

Vrai ou faux ? Justifie en une phrase.

a) Une image est un conteneur arrêté.
b) Deux conteneurs lancés à partir de la même image partagent les couches de cette image sur le disque.
c) Dans un conteneur `python:3.13-slim`, `uname -r` affiche le noyau de Debian 13.
d) Un fichier écrit par un conteneur, hors de tout volume, disparaît avec `docker rm`.
e) `python:3.13-slim` et `docker.io/library/python:3.13-slim` désignent la même image.
f) Une étiquette (`python:3.13-slim`) désigne toujours exactement les mêmes octets.

### P03.2 — Quelles couches sont reconstruites ? 🧠 ★★ ⏱️ 10 min
*P03 §3*

Voici un Dockerfile, déjà construit une fois (toutes ses couches sont en cache) :

```dockerfile
FROM python:3.13-slim                                  # 1
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv   # 2
WORKDIR /app                                           # 3
COPY pyproject.toml uv.lock ./                         # 4
RUN uv sync --locked --no-dev                          # 5
COPY app.py ./                                         # 6
ENV PATH="/app/.venv/bin:$PATH"                        # 7
CMD ["python", "app.py"]                               # 8
```

Pour chaque changement, à partir de quelle ligne le build suivant refait-il le travail ? Les dépendances sont-elles réinstallées ?

a) Tu modifies une ligne de `app.py`.
b) Tu ajoutes une dépendance (`pyproject.toml` et `uv.lock` changent).
c) Tu corriges une faute dans `README.md`, qui est dans le dossier mais n'est copié par aucune instruction.
d) Tu passes uv de `0.13.10` à `0.13.11` à la ligne 2.
e) Tu ajoutes `ARG VERSION=0.1.0` entre les lignes 3 et 4, et tu reconstruis (sans `--build-arg`). Puis tu reconstruis encore, avec `--build-arg VERSION=0.2.0`.
f) Le dossier contient un `.venv` de 110 Mo, et il n'y a pas de `.dockerignore`. Ce `.venv` se retrouve-t-il dans l'image ? Pose-t-il un problème ?

### P03.3 — `CMD`, `ENTRYPOINT` et signaux 🧠 ★★ ⏱️ 10 min
*P03 §3*

a) L'image `textstats:0.1.0` se termine par `ENTRYPOINT ["textstats"]`. Quelle commande s'exécute avec `docker run textstats:0.1.0 livre.txt --top 3` ? Et avec `docker run textstats:0.1.0` tout court ?
b) L'image `wordstore:0.1.0` se termine par `CMD ["python", "app.py"]`. Que lance `docker run --rm wordstore:0.1.0 python -c "print(1)"` ?
c) Un collègue écrit `CMD python app.py`. Quel est le processus numéro 1 du conteneur ? Quelle conséquence pour `docker stop` ?
d) Mesures réelles : `docker stop` prend 10,1 s (code de sortie 137) pour un conteneur `python -c "import time; time.sleep(600)"`, mais 0,2 s (code 0) pour `wordstore`. Pourquoi cette différence, alors que les deux sont en forme exec ?
e) Que signifie le code de sortie 137 ? Comment remplacer l'`ENTRYPOINT` d'une image au lancement ?

### P03.4 — Volume, bind mount ou rien ? 🧠 ★ ⏱️ 8 min
*P03 §5 et §6*

a) Pour chaque besoin, choisis : volume nommé, bind mount, bind mount en lecture seule, ou rien (la couche inscriptible).
   1. Les fichiers de la base PostgreSQL de `wordstore`.
   2. Pendant le développement, voir dans le conteneur, sans reconstruire l'image, le code que tu modifies sur la VM.
   3. Un jeu de données de 50 Go, sur `/data/datasets` de la VM, qu'un entraînement doit lire.
   4. Les fichiers temporaires d'un calcul, inutiles après.
b) Que deviennent les données d'un volume nommé après `docker compose down` ? Et après `docker compose down -v` ?
c) Un ancien tutoriel monte le volume de `postgres:18` sur `/var/lib/postgresql/data`. Que se passe-t-il, et que faut-il écrire ?

### P03.5 — Ports, réseaux et noms 🧠 ★★ ⏱️ 10 min
*P03 §5 et §6*

Ta VM `dev` a le pare-feu de P01 (`ufw` : seul SSH est autorisé).

a) Qui peut joindre le service dans chacun des cas : `-p 8000:8000`, puis `-p 127.0.0.1:8000:8000` ?
b) Un service écoute sur `127.0.0.1:8000` **dans** son conteneur, lancé avec `-p 127.0.0.1:8000:8000`. Depuis la VM, `curl localhost:8000` échoue. Pourquoi ? Que faut-il changer, et où ?
c) Dans un `compose.yaml`, l'application a `DB_HOST: localhost`. Pourquoi obtient-elle `Connection refused` ? Quelle valeur faut-il ?
d) `depends_on: [db]` garantit-il que la base accepte les connexions quand l'application démarre ? Sinon, qu'ajouter ?
e) Le service `db` a-t-il besoin d'une section `ports:` pour que l'application le joigne ? Qu'arriverait-il si on en ajoutait une sans adresse ?

### P03.6 — Une image sûre 🧠 ★★ ⏱️ 10 min
*P03 §4 et §8*

a) Donne deux raisons de ne pas faire tourner un conteneur en `root`.
b) Un Dockerfile contient `ARG HF_TOKEN` et `RUN download-model --token $HF_TOKEN`, construit avec `--build-arg HF_TOKEN=…`. Le jeton est-il en sécurité si l'image est publiée ? Comment faire autrement ?
c) Trivy trouve 233 vulnérabilités dans ton image multi-étapes, dont 59 HIGH, mais seulement 11 ont un correctif. Que fais-tu, concrètement ?
d) Pourquoi écrire `ghcr.io/astral-sh/uv:0.13.10` plutôt que `ghcr.io/astral-sh/uv:latest` ? Donne deux raisons, dont une de sécurité.
e) Un conteneur s'arrête avec le code 137, sans aucune erreur dans ses journaux. Quelle est la cause la plus probable ? Quelle commande le confirme ?

---

## 🔨 Katas (après l'étape B du lab)

Les katas sont dans `mon_travail/P03_docker/katas/`. Ce ne sont pas des fonctions Python, mais des fichiers de configuration : le contrat est écrit en commentaire en tête de chaque fichier. Pour les tester :

```bash
python -m pytest modules/P03_docker -q
```

Pour ne lancer que les tests d'un kata, donne le fichier de tests : `python -m pytest modules/P03_docker/tests/test_wordstore.py -q` (de même `test_dockerignore.py`, `test_compose.py`, `test_cache.py`). Les premiers tests lisent ton fichier ; les derniers appellent Docker (ils construisent l'image, ou demandent à BuildKit et à Compose comment ils lisent ton fichier) : ils sont sautés si Docker est absent ou arrêté. Ces katas ne sont pas des fonctions Python : un kata pas encore commencé apparaît donc en ❌, pas en ⏳ comme en P00 ; c'est normal.

### P03.7 — Le Dockerfile de `wordstore` 🔨 ★★ ⏱️ 30 min
*P03 §3 et §4 · `katas/wordstore.Dockerfile`*

Écris le Dockerfile du service `wordstore` (présenté au cours §1 ; le kit du lab : `pyproject.toml`, `uv.lock`, `app.py`) selon le cahier des charges en tête du fichier : base `python:3.13-slim`, uv à une version fixe, dépendances verrouillées installées avant la copie du code, utilisateur non root, port documenté, commande par défaut (`CMD`) en forme exec.

Les tests construisent ton image (une trentaine de secondes la première fois) puis vérifient, en la lançant, l'utilisateur, l'environnement Python et la commande par défaut. Pour l'essayer à la main : `cd mon_travail/P03_docker/lab/wordstore`, puis `docker build -f ../../katas/wordstore.Dockerfile -t wordstore:0.1.0 .`

### P03.8 — Le `.dockerignore` d'un projet de ML 🔨 ★★ ⏱️ 20 min
*P03 §3 · `katas/.dockerignore`*

Complète le `.dockerignore` d'un projet de vision (code, tests, notebooks, données, poids de modèles, secrets) pour n'envoyer au build que ce que liste le contrat. Le fichier commence par un point : `ls -a` le montre.

Les tests créent un faux projet dans un dossier temporaire. Le premier applique les règles de Docker, recopiées en Python ; le second demande à BuildKit lui-même de copier le contexte reçu dans un dossier (`docker build --output type=local`), et compare.

### P03.9 — `wordstore` et PostgreSQL avec Compose 🔨 ★★ ⏱️ 30 min
*P03 §5 et §6 · `katas/compose.yaml`*

Écris le `compose.yaml` de `wordstore` et de sa base : image `postgres:18`, mot de passe par un secret, volume nommé au bon endroit, `healthcheck`, démarrage de l'application après la santé de la base, port publié sur `127.0.0.1` seulement, limite de mémoire.

Le dernier test lance `docker compose config`, qui valide le fichier et le réécrit avec toutes les formes courtes développées : c'est la lecture de référence. Tu lanceras ce fichier pour de vrai à l'étape E du lab.

### P03.10 — Le Dockerfile qui reconstruit tout 🐛 ★★ ⏱️ 15 min
*P03 §3 · `katas/cache.Dockerfile`*

Ce Dockerfile fonctionne, mais chaque modification du code, et chaque nouvelle version, réinstalle les dépendances. Corrige-le sans rien lui retirer. Le dernier test le construit deux fois (avec un `app.py` modifié et une autre `VERSION`) et lit le journal de BuildKit : l'étape `uv sync` doit y être `CACHED`.

---

## 🧪 Lab (`03_lab.md`)

### P03.11 — Installer Docker et conteneuriser `textstats` 🧪 ★★ ⏱️ 1 h 20
*P03 §1 à §3 et §5 · lab, étapes A à C*

Installe Docker Engine depuis le dépôt officiel, prends-le en main, puis écris un premier Dockerfile pour ton projet `textstats` de P02, avec son `.dockerignore`.

**Livrable** : dans ta feuille de réponses, la sortie de `docker version` (bloc `Server`), ta prédiction 🔮 de l'étape C1 avec la taille de contexte mesurée avant et après le `.dockerignore`, et la sortie de `textstats` lancé dans un conteneur.

### P03.12 — Taille et temps de build : naïf, cache, multi-étapes 📏 🔮 ★★ ⏱️ 30 min
*P03 §3 et §4 · lab, étape D*

Compare trois Dockerfiles du même programme : la version naïve, une version *slim* aux couches ordonnées, et une version multi-étapes non root.

**Livrable** : tes prédictions 🔮 (étape D3), le tableau rempli (tailles, durées à froid et après modification, étape d'installation refaite ou `CACHED`), et en trois phrases ce qui explique chaque écart. Le `Dockerfile` multi-étapes et le `.dockerignore` commités dans ton dépôt `textstats`.

### P03.13 — Le conteneur qui ne voit pas sa base 🐛 ★★ ⏱️ 25 min
*P03 §5 et §6 · lab, étape E1*

Le fichier `compose-bug.yaml` démarre `wordstore` et PostgreSQL, mais l'application s'arrête aussitôt. Trouve pourquoi, en t'appuyant sur les journaux et sur la résolution des noms, puis corrige-le.

**Livrable** : ton hypothèse 🔮, les deux causes trouvées (avec la ligne de journal qui les révèle) et les corrections apportées au fichier.

### P03.14 — Un registre privé sur la VM `services` 🧪 ★★ ⏱️ 1 h
*P03 §7 · lab, étape G*

Crée la VM `services`, installe-y Docker et un registre `registry:3` qui n'écoute que sur sa boucle locale ; envoie ton image `textstats` depuis `dev` à travers un tunnel SSH, puis lance-la sur `services`.

**Livrable** : la sortie de `curl -s localhost:5000/v2/textstats/tags/list` sur `dev` (à travers le tunnel), celle de `textstats` lancé sur `services` à partir de l'image tirée du registre, et la preuve que le registre n'est pas joignable depuis ton ordinateur.

---

## 💼 Entretien

Réponds **à voix haute**, en 60 secondes, puis compare avec la réponse modèle.

### P03.15 — « Écrivez le Dockerfile d'une API Python » 💼 ★★ ⏱️ 10 min
*P03 §3 et §4*

« Vous devez conteneuriser une API de prédiction écrite en Python, avec ses dépendances. Décrivez le Dockerfile que vous écrivez, et justifiez vos choix. »

### P03.16 — « Où mettez-vous les secrets d'un conteneur ? » 💼 ★★ ⏱️ 5 min
*P03 §4 à §6*

« Votre application conteneurisée a besoin d'un mot de passe de base de données et d'un jeton d'accès à un dépôt de modèles. Comment les lui fournissez-vous ? »

### P03.17 — « Votre conteneur redémarre en boucle » 💼 ★★ ⏱️ 10 min
*P03 §3, §6 et §8*

« En production, un conteneur redémarre sans cesse, toutes les quelques secondes. Comment trouvez-vous la cause ? »
