# P03 · Docker et conteneurs — indices

> Mode d'emploi : bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3. La solution (`05_solutions.md`) seulement après.

### P03.1 — Image, conteneur, registre
1. P03 §1 : les définitions d'image, de conteneur et de couche, l'exemple `uname -r`, et l'encadré sur les étiquettes et les digests.
2. Une image est en lecture seule ; chaque conteneur ajoute sa propre couche inscriptible. Le noyau ne fait pas partie d'une image.
3. Pour e) : que veut dire le préfixe `library/`, et quel registre Docker utilise-t-il quand on n'en écrit aucun ? Pour f) : qu'est-ce qui est mobile, l'étiquette ou le digest ?

### P03.2 — Quelles couches sont reconstruites ?
1. P03 §3, le tableau « Ce qui invalide le cache d'une instruction ».
2. Pour chaque changement, trouve la **première** instruction touchée : elle et toutes les suivantes sont refaites. Un `COPY` ne regarde que le contenu des fichiers qu'il copie.
3. Pour e) : chaque `RUN` qui suit un `ARG` le voit comme une variable d'environnement. Pour f) : distingue ce qui est **envoyé** au moteur de construction (le contexte) de ce qui est **copié** dans l'image.

### P03.3 — `CMD`, `ENTRYPOINT` et signaux
1. P03 §3, « `CMD`, `ENTRYPOINT` et les signaux », et son tableau de mesures.
2. Avec un `ENTRYPOINT`, les mots écrits après le nom de l'image deviennent ses arguments ; sans `ENTRYPOINT`, ils remplacent le `CMD`. En forme shell, `/bin/sh -c` est lancé d'abord.
3. Pour d) : regarde ce que fait `app.py` avec `signal.signal(signal.SIGTERM, …)`, et ce que le noyau fait d'un signal non géré par le processus numéro 1. Pour e) : 137 = 128 + 9.

### P03.4 — Volume, bind mount ou rien ?
1. P03 §5, « Où vivent les données », et son tableau ; P03 §6 pour `down` et `down -v` et le piège de PostgreSQL 18.
2. Un volume est géré par Docker et survit au conteneur ; un bind mount montre un dossier de l'hôte ; la couche inscriptible disparaît avec le conteneur.
3. Pour 3 : faut-il que l'entraînement puisse modifier le jeu de données ? Pour c) : depuis la version 18, dans quel dossier l'image range-t-elle ses données ?

### P03.5 — Ports, réseaux et noms
1. P03 §5 : « Les ports », les deux pièges sur `ufw` et sur `127.0.0.1`, « Les réseaux » ; P03 §6 pour `depends_on`.
2. `localhost` désigne toujours la machine (ou le conteneur) où l'on se trouve. Docker écrit ses propres règles de filtrage réseau.
3. Pour d) : quelle différence entre un conteneur **démarré** et un service **prêt** ? Pour e) : les services d'un même `compose.yaml` partagent un réseau.

### P03.6 — Une image sûre
1. P03 §4 : « Un utilisateur sans privilèges », « Les secrets ne vont pas dans l'image », « Analyser les vulnérabilités » et l'encadré 🏭 ; P03 §8 pour le code 137.
2. Que peut faire, sur l'hôte, celui qui prend le contrôle d'un processus `root` d'un conteneur ? Que montre `docker history` d'une instruction `RUN` qui utilise un `ARG` ?
3. Pour c) : l'option `--ignore-unfixed` de Trivy et `docker build --pull`. Pour e) : `docker inspect … --format '{{.State.OOMKilled}}'`.

### P03.7 — Le Dockerfile de `wordstore`
1. P03 §3 (instructions, cache) et §4 (le Dockerfile de `textstats`, l'utilisateur sans privilèges). Lis aussi le haut de `app.py` : ses variables d'environnement et sa commande.
2. L'ordre : base, uv, dossier de travail, fichiers des dépendances, installation, code, `PATH`, utilisateur, port, commande. `wordstore` n'est pas un paquet installable (pas de `[build-system]`) : un seul `uv sync` suffit, sans `--no-install-project`.
3. Les lignes clés :
   ```dockerfile
   COPY pyproject.toml uv.lock ./
   RUN uv sync --locked --no-dev
   COPY app.py ./
   ENV PATH="/app/.venv/bin:$PATH"
   ```
   Pour l'utilisateur : `RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app`, puis `USER app`.

### P03.8 — Le `.dockerignore` d'un projet de ML
1. P03 §3, le tableau des motifs et le piège « `__pycache__` ne suffit pas ». Les règles sont aussi résumées en tête du fichier.
2. Un motif sans `**/` ne vise que la racine du contexte. Pour garder un fichier qu'une ligne précédente exclut, une ligne `!` **après** elle.
3. Le message d'un ❌ liste les fichiers envoyés à tort et ceux exclus à tort : traite-les un par un. Les poids de modèles se trouvent à plusieurs profondeurs (`models/…`, `src/…/weights/…`, la racine).

### P03.9 — `wordstore` et PostgreSQL avec Compose
1. P03 §6 : la description des sections d'un `compose.yaml` et les deux pièges (santé de la base, chemin de PostgreSQL 18) ; P03 §5 pour les ports et les secrets.
2. Construis le fichier en trois blocs de premier niveau : `services` (avec `db` puis `app`), `volumes`, `secrets`. Une condition sur la santé d'un service exige la forme longue de `depends_on`.
3. Squelettes :
   ```yaml
   depends_on:
     db:
       condition: service_healthy
   deploy:
     resources:
       limits:
         memory: 256M
   ```
   et, dans `db`, `healthcheck:` avec `test: ["CMD-SHELL", "pg_isready -U wordstore -d wordstore"]`.

### P03.10 — Le Dockerfile qui reconstruit tout
1. P03 §3, « Le cache : pourquoi l'ordre des instructions compte », et le piège « un `ARG` trop tôt ».
2. Deux corrections : ce qui est copié avant `uv sync`, et l'endroit où `VERSION` est déclaré et utilisé.
3. Avant `uv sync`, ne copie que `pyproject.toml` et `uv.lock` ; copie `app.py` après. Déplace `ARG VERSION` et `ENV APP_VERSION=${VERSION}` après l'installation, mais garde-les.

### P03.11 — Installer Docker et conteneuriser `textstats`
1. Suis le lab, étapes A à C, une commande à la fois ; compare chaque sortie au « Résultat attendu ».
2. `permission denied … docker.sock` après l'étape A3 : ta session ne connaît pas encore le groupe `docker` ; déconnecte-toi et reconnecte-toi.
3. Si `textstats` répond `the following arguments are required: file`, tu n'as pas passé de fichier ; s'il répond qu'il ne le trouve pas, vérifie le chemin **dans le conteneur** (le bind mount le place dans `/data`).

### P03.12 — Taille et temps de build : naïf, cache, multi-étapes
1. Lab, étape D, et le tableau du cours §4.
2. Mesure les trois versions dans les mêmes conditions : `docker builder prune -af` avant chaque build à froid, la même modification de `core.py` avant chaque second build.
3. Pour savoir si l'installation a été refaite, cherche dans le journal du second build la ligne de l'étape `uv sync` (ou `pip install uv`) et regarde si elle est suivie de `CACHED`.

### P03.13 — Le conteneur qui ne voit pas sa base
1. P03 §5 (« Les réseaux », le piège `localhost`) et §6 (le piège « démarrée ne veut pas dire prête »).
2. Lis l'adresse dans le message d'erreur : est-ce celle de la base ? `getent hosts` dans un conteneur du service `app` te dit ce que désignent `localhost` et `db`.
3. Après avoir corrigé l'adresse, regarde quand l'application a échoué par rapport aux messages d'initialisation de la base (`docker compose -f compose-bug.yaml logs db`). Il manque un `healthcheck` sur `db` et une condition sur `depends_on`.

### P03.14 — Un registre privé sur la VM `services`
1. Lab, étape G ; P01, étapes D (cloner et configurer une VM) et J (tunnel SSH) ; P03 §7.
2. Le tunnel doit être ouvert **sur `dev`**, là où tourne le `docker push`. Si `curl localhost:5000/v2/_catalog` ne répond pas sur `dev`, le tunnel n'est pas ouvert (`pgrep -af services-registry`).
3. `Permission denied (publickey)` en ouvrant le tunnel : la clé publique de `dev` n'est pas dans les clés autorisées de `services` (étape G1). Copie la ligne affichée par `cat ~/.ssh/id_ed25519.pub` sur `dev`, connecte-toi à `services` depuis ton ordinateur, et ajoute-la à la fin de `~/.ssh/authorized_keys` : `nano ~/.ssh/authorized_keys`, une clé par ligne.
