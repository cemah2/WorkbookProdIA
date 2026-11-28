# P03 · Docker et conteneurs — solutions

> Lis un corrigé **après** avoir vraiment essayé. Les fichiers de référence des katas sont dans `solutions/katas/`, ceux du lab dans `solutions/lab/`.

### P03.1 — Image, conteneur, registre

a) **Faux** : une image est un modèle en lecture seule (des couches et une configuration) ; un conteneur, même arrêté, est une instance de cette image avec sa propre couche inscriptible (`docker ps -a` montre les conteneurs arrêtés, `docker images` les images).
b) **Vrai** : les couches de l'image sont en lecture seule et partagées ; chaque conteneur n'ajoute que sa couche inscriptible. Dix conteneurs `python:3.13-slim` ne prennent pas dix fois 178 Mo.
c) **Faux** : un conteneur n'a pas de noyau à lui ; `uname -r` affiche celui de l'hôte (sortie réelle du cours §1 : `6.18.44-fc-v880` dans le conteneur comme sur la machine).
d) **Vrai** : la couche inscriptible est supprimée avec le conteneur. Ce qui doit survivre va dans un volume (§5).
e) **Vrai** : sans registre, Docker utilise Docker Hub (`docker.io`) ; `library/` est l'espace des images officielles, qu'on peut omettre.
f) **Faux** : une étiquette est mobile, l'éditeur la déplace à chaque nouvelle version (`python:3.13-slim` suit les correctifs). Seul le digest (`sha256:…`) désigne toujours les mêmes octets.

**Erreur fréquente** : croire qu'un conteneur est une « petite VM ». Sans noyau propre, il démarre en une fraction de seconde, mais ne peut pas lancer Windows ni un autre noyau Linux.

### P03.2 — Quelles couches sont reconstruites ?

a) À partir de la **ligne 6** (`COPY app.py`) : 1 à 5 restent en cache, les dépendances **ne sont pas** réinstallées. C'est tout l'intérêt de cet ordre.
b) À partir de la **ligne 4** : le contenu copié change, donc la ligne 5 réinstalle les dépendances, puis 6 à 8 sont refaites.
c) **Rien** : aucune instruction ne copie `README.md`, aucune empreinte ne change, tout est `CACHED`.
d) À partir de la **ligne 2**, donc tout sauf la base, dépendances comprises : une instruction modifiée invalide toutes les suivantes.
e) Les deux fois, à partir de la **ligne 5** : chaque `RUN` qui suit un `ARG` le voit comme une variable d'environnement, si bien que l'ajout de l'`ARG`, puis chaque nouvelle valeur, invalident son cache (vérifié à la génération du module : l'étape repasse en `DONE`). La ligne 4, un `COPY`, n'est pas concernée. Les dépendances sont réinstallées pour rien : il faut déclarer l'`ARG` après l'installation (kata P03.10).
f) **Non**, il n'est pas copié dans l'image : seules les lignes 4 et 6 copient, et elles ne nomment que trois fichiers. Mais il est **envoyé** au moteur de construction avec tout le contexte, à chaque build (110 Mo, environ 2 s de transfert mesurées en lab, étape C1), et un futur `COPY . .` l'emporterait. Un `.dockerignore` règle les deux.

### P03.3 — `CMD`, `ENTRYPOINT` et signaux

a) `textstats livre.txt --top 3` : les mots après le nom de l'image deviennent les arguments de l'`ENTRYPOINT`. Sans argument, `textstats` seul s'exécute, et argparse se plaint (sortie réelle) : `textstats: error: the following arguments are required: file`, code 2.
b) `python -c "print(1)"`, qui affiche `1` : sans `ENTRYPOINT`, les mots après le nom de l'image **remplacent** le `CMD`. Pratique pour déboguer une image (`… python -c "import psycopg"`, `… bash`).
c) `/bin/sh` : la forme shell lance `/bin/sh -c "python app.py"`. `docker stop` envoie `SIGTERM` à `sh`, qui ne le transmet pas à Python ; au bout de 10 s, Docker tue tout avec `SIGKILL` : l'arrêt est lent et brutal.
d) Le processus numéro 1 d'un conteneur est protégé par le noyau : un signal qu'il ne **gère** pas explicitement est ignoré, même `SIGTERM`. Le programme `time.sleep(600)` n'a pas de gestionnaire, il attend donc `SIGKILL` (10 s, code 137). `app.py` installe un gestionnaire (`signal.signal(signal.SIGTERM, stop)`) qui arrête le serveur proprement : 0,2 s, code 0.
e) 137 = 128 + 9 : le processus a été tué par le signal 9, `SIGKILL` (par `docker stop` après le délai, ou par le noyau quand la mémoire est dépassée, §8). On remplace l'`ENTRYPOINT` avec `docker run --entrypoint …` (lab, étape D5 : `--entrypoint id`).

### P03.4 — Volume, bind mount ou rien ?

a) 1 → **volume nommé** (géré par Docker, survit aux mises à jour du conteneur) ; 2 → **bind mount** du dossier du code ; 3 → **bind mount en lecture seule** (`-v /data/datasets:/data:ro`) : l'entraînement n'a pas à le modifier, et une erreur de code ne peut pas l'abîmer ; 4 → **rien** (couche inscriptible), ou un tmpfs si c'est volumineux et que la mémoire le permet.
b) Après `docker compose down`, le volume **reste** : un `up` retrouve les données (lab, étape E3). Après `down -v`, il est **supprimé** avec ses données : la base repart de zéro (`[]` dans le lab).
c) Le conteneur refuse de démarrer : vérifié à la génération du module, il s'arrête (code 1) avec `Error: in 18+, these Docker images are configured to store database data in a format which is compatible with "pg_ctlcluster"` et signale un volume inutilisé sur `/var/lib/postgresql/data`. Depuis PostgreSQL 18, on monte le volume sur `/var/lib/postgresql` (les données vont dans `/var/lib/postgresql/18/docker`).

### P03.5 — Ports, réseaux et noms

a) Avec `-p 8000:8000`, **tout ton réseau local** : le port est ouvert sur toutes les adresses de la VM, et Docker contourne `ufw`. Avec `-p 127.0.0.1:8000:8000`, **seulement la VM elle-même** (et toi par un tunnel SSH).
b) Dans le conteneur, `127.0.0.1` est le conteneur lui-même : les connexions transmises par le port publié arrivent sur son interface réseau, pas sur sa boucle locale, et le service les refuse. Il faut que le service écoute sur `0.0.0.0` (option ou variable du service, comme `HOST` pour `wordstore`), en gardant `127.0.0.1` dans le `-p`, côté hôte.
c) `localhost` désigne le conteneur de l'application, où aucune base n'écoute. Il faut le **nom du service**, `db`, que le DNS de Docker résout en l'adresse du conteneur de la base (lab, étape E1 : `172.18.0.2 db`).
d) **Non** : la forme courte attend seulement que le conteneur de la base soit **démarré**. Il faut un `healthcheck` sur `db` (`pg_isready`) et, dans `app`, `depends_on: db: condition: service_healthy`.
e) **Non** : les services d'un même `compose.yaml` partagent un réseau, `app` joint `db:5432` directement. Un `ports: ["5432:5432"]` sans adresse exposerait la base à tout le réseau local, malgré `ufw`.

### P03.6 — Une image sûre

a) (1) Si une faille de l'application est exploitée, l'attaquant obtient `root` dans le conteneur, et une faille du noyau ou une erreur de configuration (socket Docker montée, dossier de l'hôte monté) lui donne alors l'hôte ; avec un utilisateur sans droits, il est bien plus limité. (2) Les fichiers que le conteneur crée dans un bind mount appartiennent à `root` sur l'hôte, ce qui gêne ensuite ton utilisateur. Plus largement : le principe du moindre privilège.
b) **Non** : `docker history` montre `RUN |1 HF_TOKEN=… /bin/sh -c …` avec la valeur en clair (sortie réelle du cours §4) ; quiconque obtient l'image lit le jeton. Pendant le build, un secret BuildKit (`RUN --mount=type=secret,id=hf_token …` et `docker build --secret id=hf_token,src=…`), dont rien ne reste dans l'image ; ou, mieux encore, télécharger le modèle **au démarrage** du conteneur, avec un jeton fourni à l'exécution.
c) Ne pas paniquer devant le total : (1) filtrer les failles graves **corrigeables** (`trivy image --severity HIGH,CRITICAL --ignore-unfixed`) : il en reste 6 dans le lab ; (2) reconstruire sur une base à jour (`docker build --pull`) pour récupérer les correctifs de Debian ; (3) retirer ce qui ne sert pas (dans le lab, 5 des 6 failles viennent de bibliothèques embarquées dans `pip`, inutile à l'exécution) ; (4) pour les failles sans correctif, vérifier si le composant est réellement utilisé, et surveiller. Et automatiser le scan dans l'intégration continue.
d) (1) **Reproductibilité** : `latest` change sans prévenir ; une version fixe donne la même image aujourd'hui et dans six mois. (2) **Sécurité de la chaîne d'approvisionnement** : une étiquette mobile peut être déplacée vers du code malveillant, comme pour l'action GitHub de Trivy en mars 2026. Une étiquette de version comme `0.13.10` n'est en principe jamais déplacée, mais rien ne l'interdit techniquement : pour une garantie, on ajoute le digest (`…:0.13.10@sha256:…`). Une mise à jour devient une décision explicite, relue.
e) Un **dépassement de la limite de mémoire** : le noyau tue le processus (`SIGKILL`) sans lui laisser écrire quoi que ce soit. `docker inspect NOM --format '{{.State.OOMKilled}}'` répond `true`.

### P03.7 — Le Dockerfile de `wordstore`

La référence (`solutions/katas/wordstore.Dockerfile`, commentaires abrégés) :

```dockerfile
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY app.py ./
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER app
EXPOSE 8000
CMD ["python", "app.py"]
```

- `--locked` refuse de construire si `uv.lock` ne correspond plus à `pyproject.toml` (P02 §2) ; `--no-dev` laisse pytest dehors (le test vérifie qu'il est absent).
- `useradd` : `--uid 10001` fixe le numéro, `--no-create-home` évite un dossier personnel inutile, `--shell /usr/sbin/nologin` interdit toute connexion interactive.
- Sans la ligne `ENV PATH`, `python` serait celui de l'image, sans psycopg : `ModuleNotFoundError: No module named 'psycopg'`.
- L'image mesure 274 Mo (`DISK USAGE`) et 71,2 Mo (`CONTENT SIZE`) : uv (environ 40 Mo) y est encore. Une variante multi-étapes, comme celle de `textstats` (cours §4), le retirerait.

**Erreurs fréquentes** : `COPY . .` avant `uv sync` (le test d'ordre échoue) ; `CMD python app.py` (forme shell) ; `ENTRYPOINT ["python", "app.py"]` au lieu d'un `CMD` (`docker run IMAGE python -c …` lancerait alors `python app.py python -c …`, et `docker compose run app getent …` de l'étape E1 ne marcherait plus) ; `USER` placé avant `RUN uv sync`, qui échoue alors faute de droits sur `/app` ; oublier `ENV PATH`.

### P03.8 — Le `.dockerignore` d'un projet de ML

La référence (`solutions/katas/.dockerignore`) :

```text
.git
.venv
**/__pycache__
**/*.pyc
**/.pytest_cache
**/.ipynb_checkpoints
.env
!.env.example
data
**/*.pt
**/*.onnx
**/*.safetensors
```

- `**/` est indispensable pour ce qui peut se trouver à n'importe quelle profondeur : sans lui, `__pycache__` ou `*.pyc` ne visent que la racine (les deux tests le montrent sur `src/trivision/__pycache__/…`).
- `!.env.example` vient **après** `.env` : c'est la dernière ligne qui correspond qui l'emporte. Ici, `.env` ne correspond pas à `.env.example` de toute façon ; la ligne `!` devient indispensable avec un motif plus large comme `.env*`, qui exclurait aussi l'exemple.
- `data` vise le dossier à la racine (et tout son contenu) : un dossier `src/data/` de code ne serait pas touché.

**Erreurs fréquentes** : écrire `.env*` sans `!.env.example` (l'exemple est exclu à tort) ; `*.pt` sans `**/` (les poids rangés dans `src/trivision/weights/` partent dans le contexte) ; exclure `README.md`, dont uv a souvent besoin pour installer le projet.

### P03.9 — `wordstore` et PostgreSQL avec Compose

La référence (`solutions/katas/compose.yaml`) suit le modèle du cours §6 :

```yaml
services:
  db:
    image: postgres:18                     # a major version, never latest
    environment:
      POSTGRES_USER: wordstore
      POSTGRES_DB: wordstore
      POSTGRES_PASSWORD_FILE: /run/secrets/db_password   # read from the secret, not written here
    secrets:
      - db_password
    volumes:
      - db-data:/var/lib/postgresql        # PostgreSQL 18+: mount the parent folder
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U wordstore -d wordstore"]
      interval: 2s
      timeout: 3s
      retries: 15
    restart: unless-stopped
    # No `ports:` here: the database is reachable from the other services only.

  app:
    build: ./wordstore                     # the Dockerfile of P03.7, copied to wordstore/Dockerfile
    environment:
      DB_HOST: db                          # the name of the service, resolved by Docker's DNS
      DB_NAME: wordstore
      DB_USER: wordstore
      DB_PASSWORD_FILE: /run/secrets/db_password
    secrets:
      - db_password
    ports:
      - "127.0.0.1:8000:8000"              # published on the host's loopback only
    depends_on:
      db:
        condition: service_healthy         # wait until pg_isready succeeds
    deploy:
      resources:
        limits:
          cpus: "1.0"
          memory: 256M
    restart: unless-stopped

volumes:
  db-data:

secrets:
  db_password:
    file: ./db_password.txt
```

Les points que vérifient les tests, et leur raison :

| Exigence | Pourquoi |
|---|---|
| `image: postgres:18` | une version majeure explicite : `latest` passerait seul à la 19 |
| `POSTGRES_PASSWORD_FILE` et le secret `db_password` | le mot de passe n'est ni dans le fichier versionné, ni dans `docker inspect` |
| `db-data:/var/lib/postgresql` | le chemin des données depuis PostgreSQL 18 |
| `healthcheck` avec `pg_isready`, et `condition: service_healthy` | l'application attend une base **prête**, pas seulement démarrée |
| pas de `ports` sur `db` | la base n'est joignable que par les services du réseau de Compose |
| `"127.0.0.1:8000:8000"` sur `app` | le service n'est pas exposé au réseau, malgré `ufw` (cours §5) |
| `deploy.resources.limits.memory: 256M` | une fuite de mémoire de l'application ne peut pas étouffer la VM |

`docker compose config` (le dernier test) réécrit la limite en octets (`268435456`) et les ports en forme longue (`host_ip`, `published`, `target`) : c'est ainsi que Compose les comprend.

**Erreurs fréquentes** : `depends_on: [db]` (forme courte, sans condition) ; le volume sur `/var/lib/postgresql/data` ; `POSTGRES_PASSWORD: …` en clair ; `cpus: 1.0` sans guillemets (accepté, mais `"1.0"` évite les surprises du YAML).

### P03.10 — Le Dockerfile qui reconstruit tout

La référence (`solutions/katas/cache.Dockerfile`) :

```dockerfile
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY app.py ./
ENV PATH="/app/.venv/bin:$PATH"
ARG VERSION=0.1.0
ENV APP_VERSION=${VERSION}
CMD ["python", "app.py"]
```

Deux bugs dans la version de départ :
1. `COPY . .` avant `RUN uv sync` : toute modification d'un fichier du contexte invalide l'installation. On ne copie avant elle que les deux fichiers qui décrivent les dépendances.
2. `ARG VERSION` (et `ENV APP_VERSION`) en tête : une nouvelle version invalide toutes les instructions suivantes, l'installation comprise. Déplacés après l'installation, ils ne refont que les dernières couches, légères.

Le test construit deux fois l'image (`VERSION=0.1.0`, puis `app.py` modifié et une nouvelle `VERSION`, toutes deux uniques à chaque lancement du test, pour qu'un ancien build en cache ne puisse pas fausser le résultat) et lit le journal du second build : la ligne de l'étape `RUN uv sync --locked --no-dev` doit être suivie d'une ligne `CACHED` portant le même numéro d'étape (`#8 CACHED`, par exemple). Il vérifie aussi que `APP_VERSION` porte bien la nouvelle valeur dans l'image : supprimer l'`ARG` ne serait pas une correction.

### P03.11 — Installer Docker et conteneuriser `textstats`

**Ce qui est attendu** : Docker Engine 29.x sur `dev`, `docker version` sans `sudo`, et `textstats` qui répond dans un conteneur. Les fichiers de référence de l'étape C sont dans `solutions/lab/textstats/` (`Dockerfile.naive`, `.dockerignore`).

**Réponse 🔮 (C1)** : **plus de 100 Mo** (107,96 Mo mesurés à la génération, 128,86 ko avec le `.dockerignore`, une fois le cache vidé : sans `docker builder prune -af`, BuildKit n'envoie que les différences, quelques centaines d'octets). Le contexte contient tout le dossier, `.venv` (110 Mo) et `.git` compris, même si le Dockerfile n'en copie qu'une partie ; avec `COPY . .`, tout serait même copié dans l'image.

**Erreurs fréquentes** :
- oublier de se reconnecter après `usermod -aG docker` (`permission denied … docker.sock`) ;
- passer `texte.txt` au lieu de `/data/texte.txt` à l'image naïve, dont le dossier de travail est `/app` (l'image multi-étapes, elle, travaille dans `/data`) ;
- un `.dockerignore` enregistré sous un autre nom (`dockerignore`, sans le point) : `ls -a` le vérifie.

### P03.12 — Taille et temps de build : naïf, cache, multi-étapes

**Réponses 🔮 (D3)** : (a) multi-étapes < *slim* < naïve ; le rapport entre la naïve et la multi-étapes est d'**environ 10** (1,87 Go contre 176 Mo sur le disque ; 491 Mo contre 43,1 Mo en contenu compressé). (b) Seule la version **naïve** réinstalle les dépendances : `COPY . .` place le code avant l'installation.

**Les mesures de référence** sont dans le lab (étape D4) et le cours §4 (machine de génération, 2 vCPU). Tes durées seront différentes (ta VM a 12 vCPU, mais ton réseau n'est pas le même) ; les rapports et le comportement du cache, eux, doivent se retrouver.

**Ce qui explique les écarts** :
- **Taille** : `python:3.13` embarque une Debian complète, compilateurs compris (1,61 Go), quand `python:3.13-slim` n'en garde que l'essentiel (176 Mo) ; la version naïve ajoute en plus les outils de développement (pytest, ruff, mypy : 25 paquets) et uv ; le multi-étapes retire uv et ne copie que l'environnement, de 164 ko.
- **Rebuild** : la version naïve copie tout avant d'installer, une ligne de code suffit à tout refaire (environ 10 s) ; les deux autres n'installent qu'à partir des fichiers de dépendances, l'étape reste `CACHED` (0,6 s).
- **Build à froid** : la version naïve télécharge uv par `pip` puis 25 paquets ; les deux autres copient uv depuis son image et n'installent aucun paquet (`textstats` n'a pas de dépendance à l'exécution). La multi-étapes est un peu plus rapide encore, car elle exporte une image plus petite.

**Variante** : avec une vraie dépendance lourde (NumPy, PyTorch), l'écart de rebuild serait de plusieurs minutes, et le multi-étapes permettrait aussi d'installer des outils de compilation dans l'étape `builder` sans les livrer.

### P03.13 — Le conteneur qui ne voit pas sa base

**Hypothèse 🔮 attendue** : n'importe laquelle, pourvu qu'elle soit écrite avant de lire les journaux. La démarche compte plus que la réponse.

**Les deux causes** :
1. **`DB_HOST: localhost`**. Le journal le dit : `connection to server at "127.0.0.1", port 5432 failed: Connection refused`. Dans le conteneur de l'application, `localhost` est l'application elle-même (`getent hosts localhost db` répond `127.0.0.1 localhost` et `172.18.0.2 db`). Correction : `DB_HOST: db`.
2. **Pas d'attente de la santé de la base**. Une fois l'adresse corrigée, une base neuve fait encore échouer l'application : `connection to server at "172.18.0.2", port 5432 failed: Connection refused`, pendant que PostgreSQL s'initialise. Correction : un `healthcheck` (`pg_isready`) sur `db` et `depends_on: db: condition: service_healthy` sur `app`.

Le fichier corrigé est exactement la référence du kata P03.9 (sans la limite de mémoire ni les `restart`, qui ne sont pas des corrections de ce bug).

**Variante** : `restart: on-failure` ferait redémarrer l'application jusqu'à ce que la base réponde. Ça marche, mais ça masque le problème et remplit les journaux d'erreurs : la condition de santé est la solution propre.

### P03.14 — Un registre privé sur la VM `services`

**Ce qui est attendu** : sur `dev`, à travers le tunnel, `{"name":"textstats","tags":["0.1.0"]}` ; sur `services`, `docker pull localhost:5000/textstats:0.1.0` puis `trois 3`, `deux 2`, `un 1` ; depuis ton ordinateur, `http://192.168.1.51:5000/v2/_catalog` ne répond pas. Le `compose.yaml` du registre est dans `solutions/lab/registry/`.

**Pourquoi `localhost:5000` sur les deux VM** : sur `services`, c'est le registre lui-même ; sur `dev`, c'est l'entrée du tunnel SSH. Docker accepte de parler en HTTP simple à un registre sur `localhost`, ce qui évite à la fois un certificat et l'option `insecure-registries`.

**Erreurs fréquentes** :
- ouvrir le tunnel depuis ton ordinateur au lieu de `dev` : c'est le démon Docker de `dev` qui pousse, il cherche `localhost:5000` sur `dev` ;
- `bind [127.0.0.1]:5000: Address already in use` : un tunnel est déjà ouvert (`pgrep -af services-registry`), ou un registre local tourne sur `dev` ;
- oublier la clé publique de `dev` sur `services` (`Permission denied (publickey)`, indice 3).

### P03.15 — « Écrivez le Dockerfile d'une API Python »

**Réponse modèle (60 s)** : « Je pars d'une image officielle *slim* à une version précise, par exemple `python:3.13-slim`, et je fais un build multi-étapes. Dans l'étape de construction, je copie d'abord uniquement les fichiers qui décrivent les dépendances, `pyproject.toml` et le fichier de verrouillage, et je les installe, avec uv par exemple, sans les dépendances de développement : comme ça, modifier le code ne réinstalle rien et le cache de build sert. Je copie le code ensuite. L'image finale ne récupère que l'environnement virtuel, sans outils de compilation. Elle tourne avec un utilisateur sans privilèges, documente son port avec `EXPOSE`, et lance l'API en forme exec pour que l'arrêt propre fonctionne ; le serveur écoute sur `0.0.0.0`. Aucun secret dans l'image : la configuration arrive par l'environnement ou par des fichiers montés. Un `.dockerignore` exclut `.git`, l'environnement local, les données et les secrets. Enfin, l'image est construite et analysée par Trivy dans l'intégration continue, et poussée dans un registre avec un numéro de version. »

**Relances probables** : « pourquoi pas Alpine ? » (bibliothèque C différente, beaucoup de paquets Python sans version précompilée, builds longs) ; « comment garder l'image à jour ? » (reconstruire régulièrement avec `--pull`, scan, mises à jour des dépendances relues) ; « et un healthcheck ? » (un endpoint `/health`, utilisé par Compose ou Kubernetes).

### P03.16 — « Où mettez-vous les secrets d'un conteneur ? »

**Réponse modèle (60 s)** : « Jamais dans l'image : tout ce qu'écrit un Dockerfile, `ENV` comme `ARG`, se lit dans l'historique de l'image. Les secrets sont fournis à l'exécution. De préférence par des fichiers montés, les secrets de Compose ou de Kubernetes, que l'application lit, souvent par une variable `…_FILE` comme `POSTGRES_PASSWORD_FILE` ; à défaut par des variables d'environnement, mais elles se voient avec `docker inspect` et s'héritent par tous les processus. Leur valeur vient d'un gestionnaire de secrets en production, et d'un fichier `.env` non versionné en développement. Si un secret est nécessaire pendant le build, par exemple pour un dépôt privé, j'utilise un secret BuildKit, monté le temps d'une seule instruction. Et pour le jeton du dépôt de modèles, je télécharge le modèle au démarrage plutôt que de le figer dans l'image. »

**Relance probable** : « un secret a été commité ou publié dans une image, que faites-vous ? » (le révoquer et le remplacer immédiatement ; le supprimer ensuite de l'historique ne suffit pas, P02 §7).

### P03.17 — « Votre conteneur redémarre en boucle »

**Réponse modèle (60 s)** : « Je commence par le code de sortie et les journaux : `docker ps -a` ou `docker inspect` pour le code, `docker logs` pour la dernière exécution. Un code 137 sans erreur dans les journaux, c'est presque toujours un dépassement de mémoire : `OOMKilled` à `true` dans `docker inspect` le confirme, et je regarde la limite et la consommation avec `docker stats`. Un code 1 avec une trace, c'est une erreur de l'application : souvent une dépendance pas prête, une base injoignable, un mauvais nom d'hôte comme `localhost`, ou une variable de configuration manquante. Je vérifie l'environnement réellement reçu, les volumes montés et les droits sur les fichiers, par exemple un secret illisible pour l'utilisateur du conteneur. Pour enquêter de l'intérieur, je lance l'image avec une autre commande, un shell ou un test, au lieu du service. Une fois la cause trouvée, je corrige la vraie cause, une condition de santé, une limite adaptée, plutôt que de compter sur la politique de redémarrage. »

**Erreur qui coûte cher** : augmenter la mémoire ou ajouter des redémarrages sans avoir lu les journaux ni le code de sortie.
