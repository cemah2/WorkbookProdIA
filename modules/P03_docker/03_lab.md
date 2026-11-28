# P03 · Lab — conteneuriser, composer, distribuer (exercices P03.11 à P03.14)

| | |
|---|---|
| **Machines** | 🖥️ la VM `dev` (étapes A à F), le serveur Proxmox et une nouvelle VM `services` (étape G) |
| **Durée** | 4 h environ, en quatre séances possibles : A-B, C-D, E-F, G |
| **Ce qui change** | sur `dev` : Docker Engine installé, ton utilisateur dans le groupe `docker`, des images et des volumes (quelques Go) ; dans ton dépôt `textstats` : un `Dockerfile` et un `.dockerignore` ; sur Proxmox : une VM `services` (numéro 102) avec un registre d'images |
| **Prérequis** | P01 (VM `dev`, `~/.ssh/config`, tunnel SSH de l'étape J), P02 (le projet `~/projets/textstats`, avec son `uv.lock`) ; pour l'étape E, les katas P03.7 et P03.9 |
| **Snapshot conseillé** | oui, de la VM `dev` avant l'étape A (installation de logiciels système) |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération du module (2 vCPU, Docker Engine 29.9.3, Compose 5.7.1). Elles diffèrent des tiennes par les identifiants, les dates et les durées. Les tailles d'images ont été mesurées sur les images de base officielles : tu dois retrouver les mêmes, à quelques kilo-octets près. Le reste doit être identique.

> ⚠️ **Une commande à la fois** — Colle les commandes une par une et lis le résultat de chacune. Si une commande affiche une erreur, arrête-toi et corrige avant de continuer.

---

## Étape A · Installer Docker Engine sur la VM `dev` (P03.11, 30 min)

**A0. Snapshot et module.** Dans Proxmox : **VM 101 → Snapshots → Take Snapshot**, nom `avant-docker`. Puis, dans la VM :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
python tools/start_module.py P03
```

**Résultat attendu** : la liste des fichiers copiés dans `mon_travail/P03_docker/` (katas, feuille de réponses, dossier `lab/`).

**A1. Le dépôt officiel de Docker.** Ces commandes suivent la documentation officielle (« Install Docker Engine on Ubuntu ») : elles retirent d'éventuels paquets non officiels, ajoutent la clé qui signe les paquets de Docker, puis déclarent le dépôt.

```bash
sudo apt remove $(dpkg --get-selections docker.io docker-compose docker-compose-v2 docker-doc podman-docker containerd runc 2>/dev/null | cut -f1)
sudo apt update
sudo apt install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
```

- La première ligne retire les paquets qui entreraient en conflit (sur une VM neuve, il n'y en a aucun : `apt` peut répondre qu'il n'a rien à faire, ou se plaindre qu'on ne lui donne aucun paquet ; c'est sans importance).
- `install -m 0755 -d /etc/apt/keyrings` crée le dossier des clés avec les droits `rwxr-xr-x` (P01 §7).
- `curl -fsSL URL -o fichier` télécharge la clé de signature (`-f` : échoue proprement sur une erreur HTTP ; `-sS` : silencieux sauf erreur ; `-L` : suit les redirections) ; `apt` vérifiera avec elle que chaque paquet vient bien de Docker.

Puis le fichier qui déclare le dépôt (`tee` écrit ce qu'il reçoit dans un fichier ; `<<EOF … EOF` lui envoie les lignes entre les deux marqueurs ; `$(…)` est remplacé par le résultat de la commande, ici `resolute`, le nom de code d'Ubuntu 26.04, et `amd64`) :

```bash
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
```

**A2. Installer.**

```bash
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

Cinq paquets : le démon (`docker-ce`), le client (`docker-ce-cli`), containerd, BuildKit en ligne de commande (`buildx`) et Compose (cours §2).

**Vérifier** :

```bash
sudo systemctl status docker --no-pager
sudo docker run hello-world
```

**Résultat attendu** : `active (running)`, puis (sortie réelle) :

```text
Unable to find image 'hello-world:latest' locally
latest: Pulling from library/hello-world
…
Status: Downloaded newer image for hello-world:latest

Hello from Docker!
This message shows that your installation appears to be working correctly.
```

Docker n'avait pas l'image : il l'a tirée de Docker Hub, puis a lancé le conteneur, qui a affiché son message et s'est arrêté.

**A3. Utiliser Docker sans `sudo`.** Lis d'abord le piège du cours §2 (« le groupe `docker` vaut `root` ») : sur ta VM personnelle, c'est acceptable.

```bash
sudo usermod -aG docker $USER
```

(`usermod -aG docker` ajoute ton utilisateur au groupe `docker`, sans le retirer de ses autres groupes ; `$USER` est ton nom d'utilisateur.) Le changement ne vaut que pour les **nouvelles** sessions : déconnecte-toi (`exit`), reconnecte-toi (`ssh dev`), puis :

```bash
docker version
docker info | grep -E "Server Version|Storage Driver|driver-type"
```

**Résultat attendu** : un bloc `Client` et un bloc `Server` (version 29.x), puis `Storage Driver: overlayfs` et `driver-type: io.containerd.snapshotter.v1` (le containerd image store, cours §2). Si tu obtiens `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`, ta session ne connaît pas encore le groupe : reconnecte-toi.

---

## Étape B · Premiers pas (P03.11, 20 min)

**B1. Un conteneur jetable.**

```bash
docker run --rm python:3.13-slim python -c "import sys, platform; print(sys.version.split()[0], platform.platform())"
uname -r
```

**Résultat attendu** : Python 3.13.x et la glibc de Debian (`glibc2.41`), mais le **même** noyau que celui affiché par `uname -r` sur la VM (cours §1). Puis lance un interpréteur dans un conteneur, de façon interactive :

```bash
docker run --rm -it python:3.13-slim python
```

Tape `import os; print(os.listdir("/"))` : tu vois les dossiers d'un système Debian (`bin`, `etc`, `usr`…) et un fichier `.dockerenv` que Docker ajoute, mais pas ton dossier `/home/ml` : le conteneur a son propre système de fichiers. Puis `exit()` : le conteneur s'arrête et, grâce à `--rm`, disparaît.

**B2. Un service en arrière-plan.**

```bash
docker run -d --name web -p 127.0.0.1:8080:8000 python:3.13-slim python -m http.server 8000
docker ps
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080/
docker logs web
docker exec web whoami
docker port web
```

**Résultat attendu** : les sorties du cours §2 (`200`, une ligne `GET / HTTP/1.1` dans les journaux, `root`) et `8000/tcp -> 127.0.0.1:8080`. Vérifie aussi, côté VM, qui écoute sur ce port (`ss -tlnp` liste les ports TCP en écoute ; `-p` montre le programme) :

```bash
sudo ss -tlnp | grep 8080
```

Tu dois lire `127.0.0.1:8080` : le port n'est ouvert que sur la VM elle-même (cours §5).

**B3. Arrêter et nettoyer.**

```bash
docker stop web
docker ps -a
docker rm web
docker images
```

**Résultat attendu** : `docker stop` prend une dizaine de secondes, puis `docker ps -a` montre `web` en `Exited (137)`. Ce n'est pas une panne : `http.server` ne gère pas le signal d'arrêt, Docker attend 10 s puis le tue (cours §3, « `CMD`, `ENTRYPOINT` et les signaux »). Après `docker rm`, il n'apparaît plus. `docker images` liste `python:3.13-slim` et `hello-world`, avec leurs deux tailles (`DISK USAGE`, `CONTENT SIZE`, cours §4).

**B4. Les couches d'une image.**

```bash
docker history python:3.13-slim --format "table {{.CreatedBy}}\t{{.Size}}"
```

(`--format` choisit les colonnes à afficher : ici la commande qui a créé la couche et sa taille ; `\t` est une tabulation.) Sortie réelle :

```text
CREATED BY                                      SIZE
CMD ["python3"]                                 0B
RUN /bin/sh -c set -eux;  for src in idle3 p…   16.4kB
RUN /bin/sh -c set -eux;   savedAptMark="$(a…   40.5MB
ENV PYTHON_SHA256=abb0102e6d4ae027509bcb8232…   0B
ENV PYTHON_VERSION=3.13.18                      0B
ENV GPG_KEY=7169605F62C751356D054A26A821E680…   0B
RUN /bin/sh -c set -eux;  apt-get update;  a…   4.93MB
ENV LANG=C.UTF-8                                0B
ENV PATH=/usr/local/bin:/usr/local/sbin:/usr…   0B
# debian.sh --arch 'amd64' out/ 'trixie' '@1…   87.7MB
```

À lire de bas en haut : la base Debian 13 (`trixie`, 87,7 Mo), quelques paquets, puis Python compilé (40,5 Mo). Les lignes `ENV` et `CMD` ne pèsent rien : elles ne changent que la configuration. Sans `--format`, une première colonne `IMAGE` affiche `<missing>` pour presque toutes les lignes : ces couches ont été construites ailleurs (chez Docker), ta machine n'en connaît pas d'identifiant d'image séparé ; ce n'est pas une erreur.

**Avant de continuer : fais les katas P03.7 à P03.10** (ils ont besoin de Docker). Le lab reprend avec ton projet `textstats`.

---

## Étape C · Conteneuriser `textstats` (P03.11, 30 min)

**C1. Un premier Dockerfile, naïf.** Dans ton projet de P02 :

```bash
cd ~/projets/textstats
git status            # doit être propre : commite d'abord ce qui traîne
nano Dockerfile.naive
```

Écris-y (cours §3) :

```dockerfile
FROM python:3.13
WORKDIR /app
COPY . .
RUN pip install uv && uv sync
ENTRYPOINT ["uv", "run", "textstats"]
```

🔮 Avant de construire : combien de mégaoctets `docker build` va-t-il envoyer au moteur de construction, à peu près : moins de 1 Mo, environ 10 Mo, ou plus de 100 Mo ? Note ta réponse.

```bash
docker build --progress=plain -f Dockerfile.naive -t textstats:naive . 2>&1 | grep -E "transferring context|DONE|ERROR"
```

(`-f` désigne le Dockerfile, `-t` nomme l'image, `.` est le contexte ; `--progress=plain` affiche le journal complet, que `grep` filtre ; `2>&1` envoie aussi la sortie d'erreur, où BuildKit écrit son journal, dans le tube.)

**Résultat attendu** (sortie réelle, extrait) : deux lignes `transferring context`, `#3 … 2B done` (la lecture du `.dockerignore`, absent ici) puis `#4 transferring context: 107.96MB 2.3s done`. Ton dossier pèse plus que ton code : regarde avec `du -sh .venv .git` (`du -sh` : taille d'un dossier, lisible). C'est l'environnement virtuel de P02, avec ses outils de développement, qui est parti dans le contexte, et qui aurait été copié dans l'image avec `COPY . .`.

**C2. Le `.dockerignore`.** Crée `.dockerignore` à la racine du projet (règles : cours §3 et kata P03.8) :

```text
.git
.venv
**/__pycache__
.pytest_cache
.mypy_cache
.ruff_cache
.coverage
```

Vide d'abord le cache de construction, puis reconstruis avec la même commande :

```bash
docker builder prune -af
docker build --progress=plain -f Dockerfile.naive -t textstats:naive . 2>&1 | grep -E "transferring context|DONE|ERROR"
```

(`docker builder prune -af` vide le cache de construction ; ⚠️ il ne touche ni à tes images ni à tes conteneurs.) Pourquoi le vider : BuildKit garde le contexte déjà reçu et, au build suivant, n'envoie que les **différences** ; sans cette commande, tu lirais quelques centaines d'octets, qui ne mesurent pas le contexte.

**Résultat attendu** : `#4 transferring context: 128.86kB done` (sortie réelle). Le build prend une quinzaine de secondes (16 s sur la machine de génération) : il télécharge uv, puis 25 paquets.

**C3. Lancer l'image.** `textstats` lit un fichier : il faut que le conteneur le voie. Un **bind mount** (cours §5) monte le dossier courant de la VM dans le conteneur :

```bash
printf 'le chat et le chien et le rat\nLe rat dort.\n' > texte.txt
docker run --rm -v "$PWD:/data:ro" textstats:naive /data/texte.txt --top 3
```

**Résultat attendu** (sortie réelle) : quatre lignes `Building textstats …`, `Built textstats …`, `Uninstalled 1 package …`, `Installed 1 package …`, puis `le 4`, `et 2`, `rat 2`. Lance la commande une seconde fois : les quatre lignes reviennent. `uv run` vérifie à chaque démarrage que l'environnement est à jour, et ici réinstalle le projet : du travail inutile à chaque lancement, qui demande en plus d'écrire dans l'image. Une image lance directement le programme de son environnement (étape D).

Ajoute `texte.txt` au `.gitignore` (`echo "texte.txt" >> .gitignore`) : c'est un fichier d'essai.

---

## Étape D · 📏 🔮 Taille et temps de build : naïf, cache, multi-étapes (P03.12, 30 min)

Tu vas comparer trois Dockerfiles du même programme.

**D1. La version *slim* aux couches ordonnées.** Crée `Dockerfile.slim` :

```dockerfile
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
ENTRYPOINT ["/app/.venv/bin/textstats"]
```

(`README.md` est copié parce que `pyproject.toml` le déclare : uv en a besoin pour installer le projet.)

**D2. La version multi-étapes.** Crée `Dockerfile`, le nom par défaut : c'est la version que tu garderas. Recopie le Dockerfile multi-étapes du cours §4 (étapes `builder` puis image finale, utilisateur `app`, `ENTRYPOINT ["textstats"]`).

**D3. 🔮 Prédis**, dans ta feuille de réponses, avant de mesurer :
- (a) l'ordre des trois images par taille, et le rapport entre la plus grosse et la plus petite : environ 2, environ 10, ou environ 100 ?
- (b) après une modification d'une ligne de `src/textstats/core.py`, laquelle (lesquelles) des trois versions réinstalle(nt) les dépendances ?

**D4. Mesurer.** Pour chaque version, lance les quatre commandes suivantes, en remplaçant `FICHIER` et `NOM` (`Dockerfile.naive` et `naive`, `Dockerfile.slim` et `slim`, `Dockerfile` et `multi`) :

```bash
docker builder prune -af
time docker build -q -f FICHIER -t textstats:NOM .
echo "# a change" >> src/textstats/core.py
time docker build --progress=plain -f FICHIER -t textstats:NOM . 2>&1 | grep -E "uv sync|pip install|CACHED"
git checkout -- src/textstats/core.py
```

Dans le journal du second build, regarde la ligne de l'étape d'**installation des dépendances** : `RUN pip install uv && uv sync` pour la version naïve, `RUN uv sync … --no-install-project` pour les deux autres, et vérifie si une ligne `CACHED` porte le même numéro (`#8 CACHED`, par exemple). Le second `uv sync`, qui installe le projet lui-même, est toujours refait : c'est normal, et rapide.

- `docker builder prune -af` vide le cache de construction (`-a` : tout ; `-f` : sans confirmation) : le premier build est « à froid » (les images de base, elles, restent téléchargées). ⚠️ Cette commande n'efface que le cache, ni tes images ni tes conteneurs.
- `time` affiche la durée de la commande qui suit (ligne `real`).
- `echo … >>` ajoute un commentaire au code ; `git checkout -- fichier` annule la modification (P02).

Puis les tailles :

```bash
docker images textstats
```

Remplis le tableau de ta feuille de réponses : taille (`DISK USAGE` et `CONTENT SIZE`), durée à froid, durée après modification, dépendances réinstallées ou non. Mesures de référence (machine de génération, 2 vCPU, sorties réelles) :

```text
IMAGE             ID             DISK USAGE   CONTENT SIZE   EXTRA
textstats:multi   6e2dc7d4ec15        176MB         43.1MB
textstats:naive   9e67608c7c82       1.87GB          491MB
textstats:slim    118764957d39        240MB         62.5MB
```

| Version | Build à froid | Après modification du code | Étape d'installation au second build |
|---|---|---|---|
| naïve | 16 s (15,7 à 16,5) | 10 s (9,4 à 10,8) | refaite (`RUN pip install uv && uv sync`) |
| *slim* | 4,0 s (4,0 à 4,1) | 0,6 s | `CACHED` |
| multi-étapes | 2,2 s (2,0 à 2,4) | 0,6 s (0,5 à 0,6) | `CACHED` |

(Médiane de trois mesures, avec l'écart observé entre parenthèses. La version multi-étapes se construit plus vite que la *slim* parce que l'export de l'image, qui compresse ses couches, porte sur moins de données.)

**D5. Vérifier l'image finale.**

```bash
docker run --rm -v "$PWD:/data:ro" textstats:multi texte.txt --top 3
docker run --rm --entrypoint id textstats:multi
docker history textstats:multi --format "table {{.CreatedBy}}\t{{.Size}}" | head -7
```

**Résultat attendu** : les trois lignes `le 4`, `et 2`, `rat 2`, sans aucune ligne de uv ; `uid=10001(app) gid=10001(app) groups=10001(app)` ; puis les couches de l'image finale (sortie réelle) :

```text
CREATED BY                                      SIZE
ENTRYPOINT ["textstats"]                        0B
WORKDIR /data                                   8.19kB
USER app                                        0B
ENV PATH=/app/.venv/bin:/usr/local/bin:/usr/…   0B
COPY /app/.venv /app/.venv # buildkit           164kB
RUN /bin/sh -c useradd --uid 10001 --no-crea…   49.2kB
```

L'environnement de `textstats` ne pèse que 164 Ko ; ni uv, ni le code source, ni les outils de développement ne sont dans l'image livrée.

**D6. Garder la bonne version.**

```bash
docker tag textstats:multi textstats:0.1.0
rm Dockerfile.naive Dockerfile.slim
git add Dockerfile .dockerignore .gitignore
git commit -m "Add a multi-stage Docker image"
git push
```

`docker tag` donne un second nom à la même image (aucune copie). La CI de P02 reste verte : elle ne construit pas l'image.

---

## Étape E · Une application et sa base avec Compose (P03.13, 50 min)

Le kit `wordstore` est un petit service web (cours §5) qui compte des mots et garde les totaux dans PostgreSQL.

**E0. Préparer le dossier.** Les fichiers du kit sont dans `mon_travail/P03_docker/lab/` :

```bash
cd ~/WorkbookProdIA/mon_travail/P03_docker/lab
ls
cp ../katas/wordstore.Dockerfile wordstore/Dockerfile
printf '%s\n' "$(openssl rand -base64 24)" > db_password.txt
chmod 644 db_password.txt
ls -ld ~
```

- `cp` met ton Dockerfile du kata P03.7 à l'endroit où Compose le cherchera.
- `openssl rand -base64 24` produit 24 octets aléatoires, écrits en caractères lisibles : un mot de passe solide, que tu n'as jamais besoin de taper.
- `chmod 644` rend le fichier lisible par l'utilisateur sans privilèges du conteneur (cours §4, « un fichier monté illisible ») ; `ls -ld ~` doit montrer `drwxr-x---` : les autres utilisateurs de la VM n'entrent pas dans ton dossier personnel.
- Ajoute `db_password.txt` à ta liste de fichiers à ne jamais commiter : `mon_travail/` n'est pas poussé ici, mais dans un vrai projet, ce fichier irait dans `.gitignore`.

**E1. 🐛 Le conteneur qui ne voit pas sa base.** Lance le fichier fourni :

```bash
docker compose -f compose-bug.yaml up -d --build
docker compose -f compose-bug.yaml ps -a
```

(`-f` désigne le fichier, puisqu'il ne s'appelle pas `compose.yaml`.)

**Résultat attendu** : `db` est `Up`, mais `app` est `Exited (1)`. 🔮 Avant de lire les journaux, écris ton hypothèse : pourquoi l'application s'est-elle arrêtée ?

```bash
docker compose -f compose-bug.yaml logs app
```

Sortie réelle :

```text
app-1  | 2026-11-27 23:28:08,042 ERROR wordstore: cannot reach the database: connection failed: connection to server at "127.0.0.1", port 5432 failed: Connection refused
app-1  | 	Is the server running on that host and accepting TCP/IP connections?
```

Enquête :
1. Lis la section `app` de `compose-bug.yaml` : quelle valeur a `DB_HOST` ?
2. Lance un conteneur ponctuel du service `app`, avec une autre commande que la sienne, pour lui demander ce que désignent `localhost` et `db` : `docker compose -f compose-bug.yaml run --rm app getent hosts localhost db` (`run` crée ce conteneur, exécute la commande indiquée, puis, avec `--rm`, le supprime).
3. Corrige `DB_HOST` (avec `nano compose-bug.yaml`), puis repars de zéro et relance : `docker compose -f compose-bug.yaml down -v` puis `docker compose -f compose-bug.yaml up -d --build`. (⚠️ `down -v` efface le volume de la base : ici, il est vide.)
4. Regarde de nouveau `ps -a` et les journaux de `app` quelques secondes après.

**Résultat attendu** : au premier lancement d'une base neuve, l'application échoue encore, cette fois sur `connection to server at "172.18.0.2", port 5432 failed: Connection refused` (sortie réelle) : le nom `db` est bien résolu, mais PostgreSQL n'a pas fini de s'initialiser (`docker compose -f compose-bug.yaml logs db` montre l'initialisation). Il manque l'attente de la santé de la base (cours §6). Note les deux bugs et leur correction dans ta feuille de réponses, puis arrête tout :

```bash
docker compose -f compose-bug.yaml down -v
```

**E2. Ton `compose.yaml`.** Copie ton kata P03.9, qui corrige ces deux bugs, et lance-le :

```bash
cp ../katas/compose.yaml compose.yaml
docker compose up -d --build --wait
docker compose ps
```

(`--wait` rend la main seulement quand les services tournent, et sont en bonne santé pour ceux qui ont un `healthcheck`.)

**Résultat attendu** : Compose crée le volume `lab_db-data` et le réseau `lab_default`, attend `db-1 Healthy`, puis démarre `app-1` ; `ps` montre `db` `Up … (healthy)` et `app` `Up`. Si Compose reste une demi-minute sur `Waiting`, ton `healthcheck` n'a pas d'`interval` (cours §6).

Essaie le service (`curl -X POST --data-binary "…"` envoie un texte dans une requête POST) :

```bash
curl -s localhost:8000/health; echo
curl -s -X POST --data-binary "le chat et le chien et le rat" localhost:8000/texts; echo
curl -s -X POST --data-binary "Le rat dort." localhost:8000/texts; echo
curl -s "localhost:8000/top?n=3"; echo
```

(`; echo` ajoute un retour à la ligne après la réponse.) Sortie réelle :

```text
{"status": "ok"}
{"words": 8}
{"words": 3}
[{"word": "le", "count": 4}, {"word": "et", "count": 2}, {"word": "rat", "count": 2}]
```

Et dans la base elle-même, avec `psql`, le client en ligne de commande de PostgreSQL (`-U` : l'utilisateur ; `-c` : une requête SQL à exécuter, ici « les 3 mots les plus fréquents, par nombre décroissant, puis par ordre alphabétique ») :

```bash
docker compose exec db psql -U wordstore -c "SELECT word, count FROM words ORDER BY count DESC, word LIMIT 3;"
```

Sortie réelle :

```text
 word | count
------+-------
 le   |     4
 et   |     2
 rat  |     2
(3 rows)
```

> ⚠️ **Si `app` s'arrête (`Exited (1)`), ou redémarre en boucle, avec `PermissionError: [Errno 13] Permission denied: '/run/secrets/db_password'`** — Le fichier du mot de passe n'est lisible que par toi (`ls -l db_password.txt` montre `-rw-------`). Refais `chmod 644 db_password.txt`, puis `docker compose up -d`.

**E3. Les données survivent-elles ?** 🔮 Prédis, pour chacune des deux commandes, si le `GET /top` qui suit retrouvera les mots :

```bash
docker compose down
docker compose up -d --wait
curl -s "localhost:8000/top?n=3"; echo
```

puis :

```bash
docker compose down -v
docker compose up -d --wait
curl -s "localhost:8000/top?n=3"; echo
```

**Résultat attendu** : après `down` puis `up`, les mots sont toujours là (le volume `lab_db-data` a survécu : `docker volume ls` le montre) ; après `down -v`, la liste est vide `[]` (le volume a été supprimé, la base est repartie de zéro).

**E4. Ressources et arrêt propre.**

```bash
docker stats --no-stream
time docker compose stop app
docker compose logs app | tail -2
docker compose start app
```

**Résultat attendu** : `docker stats` montre la limite de l'application (`… / 256MiB`) et la mémoire de la machine pour la base, qui n'a pas de limite ; l'arrêt prend environ 0,2 s (`real 0m0.223s` sur la machine de génération), avec la ligne `received signal 15, shutting down` : `app.py` gère `SIGTERM` (cours §3). Compare avec un programme qui ne le gère pas :

```bash
docker run -d --name sleepy python:3.13-slim python -c "import time; time.sleep(600)"
time docker stop sleepy
docker inspect sleepy --format 'exit={{.State.ExitCode}}'
docker rm sleepy
```

**Résultat attendu** : environ 10 s, et `exit=137` (cours §3).

**E5. Une limite de mémoire.** Lance les deux commandes du cours §8 (`--memory 64m`, puis `--memory 256m`) et vérifie `OOMKilled=true` pour la première. Supprime ensuite le conteneur `hog` (`docker rm hog`).

---

## Étape F · Analyser une image (15 min)

Trivy (cours §4) est distribué, entre autres, comme une image. Tu le lances dans un conteneur, à une version fixe, depuis le registre de GitHub (ce qui évite aussi les limites de Docker Hub) :

```bash
docker run --rm \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v trivy-cache:/root/.cache \
  ghcr.io/aquasecurity/trivy:0.76.2 \
  image --quiet --severity HIGH,CRITICAL --ignore-unfixed textstats:0.1.0
```

- `-v /var/run/docker.sock:/var/run/docker.sock` donne à Trivy l'accès au démon Docker, pour lire tes images locales. ⚠️ C'est donner à ce conteneur les droits de `root` sur la VM (cours §2) : ne le fais qu'avec une image de confiance, à une version vérifiée.
- `-v trivy-cache:/root/.cache` garde la base de vulnérabilités (quelques centaines de Mo) entre deux lancements.
- `--severity HIGH,CRITICAL --ignore-unfixed` : seulement les failles graves qui ont un correctif.

**Résultat attendu** : au premier lancement, le téléchargement de la base (une minute ou deux), puis un tableau résumé. Sortie réelle (sur l'image nommée `textstats:multi` ; les nombres dépendent du jour de l'analyse) :

```text
Report Summary

┌───────────────────────────────────────────────────────────────────────────┬────────────┬─────────────────┬─────────┐
│                                  Target                                   │    Type    │ Vulnerabilities │ Secrets │
├───────────────────────────────────────────────────────────────────────────┼────────────┼─────────────────┼─────────┤
│ textstats:multi (debian 13.8)                                             │   debian   │        1        │    -    │
├───────────────────────────────────────────────────────────────────────────┼────────────┼─────────────────┼─────────┤
│ Python                                                                    │ python-pkg │        5        │    -    │
├───────────────────────────────────────────────────────────────────────────┼────────────┼─────────────────┼─────────┤
│ app/.venv/lib/python3.13/site-packages/textstats-0.1.0.dist-info/METADATA │ python-pkg │        0        │    -    │
├───────────────────────────────────────────────────────────────────────────┼────────────┼─────────────────┼─────────┤
│ usr/local/lib/python3.13/site-packages/pip-26.2.2.dist-info/METADATA      │ python-pkg │        0        │    -    │
└───────────────────────────────────────────────────────────────────────────┴────────────┴─────────────────┴─────────┘
```

suivi du détail de chaque faille (paquet, CVE, version installée, version corrigée). Relance la commande sur `textstats:naive`. Puis, pour retrouver les totaux du tableau du cours §4, retire **à la fois** `--severity HIGH,CRITICAL` et `--ignore-unfixed`, et additionne les lignes `Total:` des deux parties du détail (Debian et Python). Note dans ta feuille de réponses ce que tu ferais de ce rapport.

---

## Étape G · 🧪 Un registre privé sur la VM `services` (P03.14, 1 h)

**G1. Créer la VM `services`.** Elle hébergera les services partagés du workbook (le registre ici, puis MLflow et PostgreSQL au module P05). Dans le Shell du serveur Proxmox, refais l'étape D1 de P01 avec d'autres valeurs (le numéro 102, s'il est libre : `qm list`) :

```bash
qm clone 9000 102 --name services --full 1
qm set 102 --cores 4 --memory 16384
qm resize 102 scsi0 60G
```

(4 vCPU, 16 Gio de mémoire, un disque de 60 Gio : assez pour les services partagés des modules suivants, en laissant de la place aux autres VM.)

Puis refais l'étape D2 de P01 (**VM 102 → Cloud-Init**) avec l'adresse `192.168.1.51/24` (adapte-la à ton réseau, et vérifie qu'elle est libre avec `ping`, comme en P01 ; remplace-la ensuite partout dans cette étape) et, dans **SSH public key**, **deux** clés, une par ligne : celle de ton ordinateur (P01, étape B) et celle de la VM `dev` (P02, étape A : `cat ~/.ssh/id_ed25519.pub` dans la VM `dev`). La seconde permettra à `dev` d'ouvrir le tunnel vers le registre. **Regenerate Image**, puis `qm start 102` et attends la fin du premier démarrage (`qm terminal 102`, Ctrl+O pour sortir).

**G2. Accès et durcissement.** Sur ton ordinateur, ajoute à `~/.ssh/config` un bloc `Host services` (comme `Host dev` en P01, étape E2, avec `HostName 192.168.1.51`). Puis connecte-toi (`ssh services`) et refais les étapes H2 (pare-feu), H3 (fail2ban) et H4 (mises à jour automatiques) de P01.

**G3. Docker sur `services`.** Refais l'étape A (A1 à A3) sur la VM `services`. Vérifie avec `docker run --rm hello-world`.

**G4. Le registre.** Copie le kit sur `services`, **depuis la VM `dev`** (`scp -r` copie un dossier par SSH ; il utilise ta configuration SSH… que `dev` n'a pas encore pour `services` : ajoute d'abord, dans `~/.ssh/config` **de la VM `dev`**, le même bloc `Host services`) :

```bash
scp -r ~/WorkbookProdIA/mon_travail/P03_docker/lab/registry services:~/
ssh services
```

Puis, sur `services` :

```bash
cd ~/registry
docker compose up -d
docker compose ps
curl -s localhost:5000/v2/_catalog; echo
```

**Résultat attendu** : `registry` `Up`, publié sur `127.0.0.1:5000->5000/tcp`, et un catalogue vide : `{"repositories":[]}`. `exit` pour revenir sur `dev`.

**G5. Le tunnel depuis `dev`.** Dans `~/.ssh/config` de la VM `dev`, ajoute un second bloc, réservé au tunnel (comme `dev-jupyter` en P01, étape J) :

```text
Host services-registry
    HostName 192.168.1.51
    User ml
    IdentityFile ~/.ssh/id_ed25519
    LocalForward 127.0.0.1:5000 127.0.0.1:5000
    ExitOnForwardFailure yes
```

- `LocalForward 127.0.0.1:5000 127.0.0.1:5000` : le port 5000 de `dev` mène au port 5000 de `services` (de son point de vue, `127.0.0.1` est lui-même).
- `ExitOnForwardFailure yes` : SSH s'arrête au lieu de continuer sans tunnel si le port 5000 de `dev` est déjà pris.

Ouvre le tunnel en arrière-plan (`-f` : passe en arrière-plan après la connexion ; `-N` : n'exécute aucune commande, seulement le tunnel) :

```bash
ssh -fN services-registry
curl -s localhost:5000/v2/_catalog; echo
```

**Résultat attendu** : `{"repositories":[]}`, **depuis `dev`** : c'est le registre de `services` qui répond, à travers le tunnel.

**G6. Envoyer et récupérer `textstats`.** Sur `dev` :

```bash
docker tag textstats:0.1.0 localhost:5000/textstats:0.1.0
docker push localhost:5000/textstats:0.1.0
curl -s localhost:5000/v2/textstats/tags/list; echo
```

**Résultat attendu** : une ligne `Pushed` par couche, puis `0.1.0: digest: sha256:… size: …`, et `{"name":"textstats","tags":["0.1.0"]}` (sortie réelle, cours §7). Puis, **sur `services`**, qui n'a jamais construit cette image :

```bash
ssh services
docker pull localhost:5000/textstats:0.1.0
printf 'un deux deux trois trois trois\n' > essai.txt
docker run --rm -v "$PWD:/data:ro" localhost:5000/textstats:0.1.0 essai.txt
```

**Résultat attendu** : `Status: Downloaded newer image for localhost:5000/textstats:0.1.0`, puis `trois 3`, `deux 2`, `un 1`. L'image a voyagé de `dev` à `services` par ton registre, sans passer par Internet.

**G7. Fermer le tunnel.** Sur `dev`, le tunnel tourne en arrière-plan : `pgrep -af services-registry` affiche son numéro de processus et sa commande (P01 §7), `pkill -f "ssh -fN services-registry"` l'arrête. Rouvre-le avec `ssh -fN services-registry` quand tu en as besoin.

**Vérifier** : depuis ton ordinateur, le registre ne doit **pas** répondre (il n'écoute que sur la boucle locale de `services`) :

```bash
curl -s --max-time 5 http://192.168.1.51:5000/v2/_catalog; echo "code=$?"
```

**Résultat attendu** : aucune réponse, puis `code=28` (`curl` a abandonné au bout de 5 s, `--max-time 5` : le pare-feu de `services` ignore la demande) ou `code=7` (connexion refusée). Sous Windows, dans PowerShell, `curl.exe` remplace `curl`.

---

## Récapitulatif et nettoyage

À la fin du lab :
- Docker Engine tourne sur `dev` et sur `services` ;
- ton projet `textstats` a une image multi-étapes de 176 Mo, non-root, publiée dans ton registre privé ;
- `wordstore` et PostgreSQL tournent avec Compose, avec un ordre de démarrage fondé sur la santé de la base.

**Nettoyage** (sur `dev`) :

```bash
cd ~/WorkbookProdIA/mon_travail/P03_docker/lab
docker compose down          # garde le volume de la base ; ajoute -v pour l'effacer
docker image rm textstats:naive textstats:slim
docker system df
docker system prune
```

`docker system df` montre la place prise par Docker ; `docker system prune` supprime les conteneurs arrêtés, les réseaux inutilisés, les images sans nom et le cache de construction (il demande confirmation ; ⚠️ il ne touche pas aux volumes, sauf avec `--volumes`). **Garde** la VM `services` et son registre : les modules P05 et P12 s'en servent. Supprime le snapshot `avant-docker` quand tout fonctionne.
