# P03 · Docker et conteneurs — fiche de cours

| | |
|---|---|
| **Durée** | 9 h : lecture 2 h, questions 1 h, katas 1 h 35, lab 4 h, entretiens 25 min |
| **Métiers** | tous |
| **Quand** | pendant la partie I de workbookIA (après le chapitre 1) ; après les modules P00, P01 et P02 |
| **Prérequis** | P01 (VM `dev`, SSH, terminal, pare-feu `ufw`, snapshots), P02 (uv, `pyproject.toml` et `uv.lock`, le projet `textstats`, YAML et TOML) ; workbookIA 0A (Python) ; aucun ML |
| **Matériel** | 🖥️ la VM `dev`, puis une nouvelle VM `services` (étape G du lab) ; pas de GPU |

## Ce que tu sauras faire

1. **Expliquer** ce que sont une image, un conteneur, une couche et un registre, et ce qui les distingue d'une machine virtuelle (§1).
2. **Installer** Docker Engine et **piloter** des conteneurs : lancer, lister, lire les journaux, entrer dedans, arrêter, supprimer (§2).
3. **Écrire** un Dockerfile qui tire parti du cache, avec un `.dockerignore` qui n'envoie que l'utile (§3).
4. **Réduire** la taille et la surface d'attaque d'une image : base *slim*, build multi-étapes, utilisateur non root, secrets hors de l'image, analyse de vulnérabilités (§4).
5. **Brancher** un conteneur sur des données et sur le réseau : volumes, bind mounts, ports, réseaux, variables d'environnement (§5).
6. **Décrire** une application à plusieurs services avec Docker Compose, avec un ordre de démarrage fondé sur la santé des services (§6).
7. **Héberger** tes images dans un registre privé sur ton homelab (§7).
8. **Limiter** la mémoire et le CPU d'un conteneur, et **expliquer** comment un conteneur accède à un GPU (§8).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Une **image** est un modèle en lecture seule (des **couches** de fichiers et une configuration) ; un **conteneur** est un processus isolé lancé à partir d'une image, avec sa propre couche inscriptible (§1).
2. Un conteneur partage le **noyau** de la machine hôte : il démarre en une fraction de seconde, mais ne peut pas faire tourner un autre système d'exploitation (§1).
3. Le **Dockerfile** décrit la construction d'une image, instruction par instruction ; chaque instruction qui modifie des fichiers crée une couche, que le **cache** réutilise tant que rien n'a changé (§3).
4. On copie d'abord ce qui décrit les **dépendances**, on les installe, puis on copie le **code** : modifier le code ne réinstalle rien (§3).
5. Le **`.dockerignore`** retire du **contexte de build** ce qui n'a rien à faire dans l'image (`.git`, `.venv`, données, secrets) (§3).
6. Une image de production est **petite** (base *slim*, build **multi-étapes**), tourne en **non-root**, ne contient **aucun secret**, et est **analysée** (Trivy) et **épinglée** à des versions précises (§4).
7. Ce qui doit survivre au conteneur va dans un **volume** ; un **bind mount** partage un dossier de l'hôte ; un port publié sur `127.0.0.1` reste invisible du réseau (§5).
8. Dans un réseau Docker, les conteneurs se trouvent **par leur nom** ; `localhost` désigne le conteneur lui-même (§5, §6).
9. **Docker Compose** décrit plusieurs services dans un fichier YAML ; `depends_on` avec `condition: service_healthy` attend qu'un service soit **en bonne santé** (§6).
10. Un **registre** stocke et distribue les images (`docker push`, `docker pull`) ; les **limites** de ressources protègent la machine, et un conteneur n'accède à un GPU que par le NVIDIA Container Toolkit (§7, §8).

---

## §1 · Image, conteneur, couche, registre

**Pourquoi.** Ton projet `textstats` marche sur ta VM, avec Python 3.13, uv et ses dépendances. Sur le serveur d'un client, il trouvera peut-être Python 3.11, une autre version d'une bibliothèque, ou pas de uv du tout : « ça marche sur ma machine » ne suffit pas. Un **conteneur** emporte le programme **avec tout son environnement** (interpréteur, bibliothèques, fichiers de configuration) et tourne à l'identique partout où Docker est installé.

> 🔗 **Pont** — P01 §2 : une **VM** émule une machine complète, avec son propre noyau ; un **conteneur** est un groupe de processus isolé qui partage le noyau de l'hôte. Ce module pratique les conteneurs Docker, que P01 avait seulement présentés.

> 💡 **Intuition** — L'image est une **recette sous vide** : tous les ingrédients sont dans le sachet, dosés et scellés. Le conteneur est le **plat préparé** à partir de ce sachet : tu peux en préparer dix à la fois, les goûter, les jeter, le sachet reste intact. L'analogie s'arrête là : un conteneur n'est pas une copie de l'image, il **lit** directement ses couches et n'écrit que dans sa propre couche.

> 📖 **Définition** — Une **image** est un modèle en lecture seule : une pile de **couches** (*layers*), chacune contenant des fichiers ajoutés, modifiés ou supprimés, plus une configuration (commande par défaut, variables d'environnement, utilisateur, port documenté). Un **conteneur** (*container*) est un processus isolé lancé à partir d'une image : il voit les couches de l'image comme un seul système de fichiers, et y ajoute une **couche inscriptible** qui lui est propre. Un **registre** (*registry*) est un serveur qui stocke et distribue des images ; le registre public par défaut est **Docker Hub**.

```mermaid
flowchart LR
    R[("Registre<br/>(Docker Hub, ghcr.io,<br/>ton registre privé)")] -- "docker pull" --> I["Image python:3.13-slim<br/>couches en lecture seule"]
    I -- "docker run" --> C1["Conteneur 1<br/>+ couche inscriptible"]
    I -- "docker run" --> C2["Conteneur 2<br/>+ couche inscriptible"]
    D["Dockerfile"] -- "docker build" --> I2["Image textstats:0.1.0"]
    I2 -- "docker push" --> R
```

**Exemple minimal** (sortie réelle, machine de génération du module) : un conteneur à partir de l'image officielle de Python, qui affiche sa version de Python et la plateforme qu'il voit.

```text
$ docker run --rm python:3.13-slim python -c "import sys, platform; print(sys.version.split()[0], platform.platform())"
3.13.18 Linux-6.18.44-fc-v880-x86_64-with-glibc2.41
$ uname -r
6.18.44-fc-v880
```

La première ligne vient **du conteneur** : Python 3.13.18 et la bibliothèque C de Debian 13 (`glibc2.41`), qui sont dans l'image. Mais le noyau (`6.18.44…`) est **celui de l'hôte**, comme le confirme `uname -r` lancé hors du conteneur : l'image apporte des fichiers, pas un noyau.

**Nommer une image.** Le nom complet d'une image a la forme `registre/espace/nom:étiquette`. `python:3.13-slim` est un raccourci pour `docker.io/library/python:3.13-slim` : le registre Docker Hub (`docker.io`), l'espace `library` (les images **officielles**, maintenues avec Docker), le nom `python` et l'**étiquette** (*tag*) `3.13-slim`. `ghcr.io/astral-sh/uv:0.13.10` vient d'un autre registre, celui de GitHub (`ghcr.io`).

> 📖 **Définition** — Une **étiquette** (*tag*) est un nom lisible, **mobile** : l'éditeur peut le déplacer vers une nouvelle version (`python:3.13-slim` suit les correctifs de Python 3.13 et de Debian). Un **digest** (`sha256:7249d558…`) est l'empreinte du contenu exact de l'image : **immuable**, il désigne toujours les mêmes octets. On peut tirer une image par son digest : `python:3.13-slim@sha256:7249d558…`. Une étiquette de version précise (`ghcr.io/astral-sh/uv:0.13.10`) n'est, en principe, jamais déplacée par un éditeur sérieux, mais rien ne l'en empêche techniquement : elle donne la reproductibilité au quotidien, seul le digest la **garantit**.

> ⚠️ **Piège : l'étiquette `latest`** — Sans étiquette, Docker utilise `latest`, qui ne veut pas dire « la plus récente » mais « celle que l'éditeur a nommée ainsi ». Un `FROM postgres` qui marchait hier peut tirer demain une nouvelle version majeure, incompatible avec tes données (c'est arrivé avec PostgreSQL 18, §6). Écris toujours une étiquette explicite.

> 🏭 **En entreprise** — Les images d'une équipe vivent dans un registre privé (GitLab, GitHub, Harbor, Artifactory, ou celui d'un fournisseur de cloud), sont construites par l'intégration continue à chaque fusion, et déployées par leur étiquette de version ou leur digest. Docker est l'outil le plus répandu pour les construire ; Podman, compatible avec les mêmes commandes et les mêmes images, est fréquent chez Red Hat ; Kubernetes (module P12) les exécute à grande échelle.

### Les deux programmes de ce module

Tu vas conteneuriser deux programmes :
- **`textstats`**, ton projet de P02 : une ligne de commande qui lit un fichier texte et affiche ses mots les plus fréquents. Il sert au lab (étapes C, D et G).
- **`wordstore`**, un petit **service web** fourni dans le kit du module (`mon_travail/P03_docker/lab/wordstore/` : `app.py`, `pyproject.toml`, `uv.lock`). Un service web est un programme qui tourne en permanence et répond aux requêtes HTTP qu'on lui envoie (P01 §5 : un port, une adresse). `wordstore` compte les mots des textes qu'on lui envoie (`POST /texts`), garde les totaux dans une base **PostgreSQL** (un logiciel de base de données libre, très répandu) et rend les plus fréquents (`GET /top`) ; `GET /health` dit s'il joint sa base. Il se configure par des variables d'environnement (`DB_HOST`, `DB_PASSWORD_FILE`…, P02 §7), écoute sur le port 8000, et sert aux katas P03.7, P03.9 et P03.10 et à l'étape E du lab.

*Exercices : P03.1, P03.11.*

## §2 · Docker Engine : installer et piloter des conteneurs

### Les pièces du moteur

> 📖 **Définition** — **Docker Engine** est le logiciel qui construit et exécute les conteneurs sur Linux. Il se compose d'un **démon** (*daemon*, un programme qui tourne en permanence en arrière-plan) nommé `dockerd`, et d'un client en ligne de commande, `docker`, qui lui envoie tes ordres par une **socket**, le fichier spécial `/var/run/docker.sock`. `dockerd` délègue l'exécution à **containerd** (qui gère images et conteneurs) et à **runc** (qui crée les processus isolés).

```mermaid
flowchart LR
    U["toi : docker run …"] --> CLI["client docker"]
    CLI -- "API par /var/run/docker.sock" --> D["dockerd (démon)"]
    D --> CT["containerd"]
    CT --> RC["runc"]
    RC --> P["processus isolé<br/>(le conteneur)"]
```

On installe Docker Engine depuis le **dépôt officiel** de Docker (lab, étape A), qui suit les versions récentes, plutôt que depuis le paquet `docker.io` d'Ubuntu, souvent en retard. Docker publie des paquets pour Ubuntu 26.04 LTS. On installe en même temps deux extensions du client : **Buildx**, l'interface de `docker build` vers le moteur de construction BuildKit (§3), et **Compose** (§6).

> 🕰️ **Mise à jour** — Depuis Docker Engine 29.0, une installation neuve range les images avec le **containerd image store** (au lieu des anciens *storage drivers*) : `docker info` affiche `driver-type: io.containerd.snapshotter.v1`, et `docker images` affiche deux tailles, `DISK USAGE` et `CONTENT SIZE` (§4). Les tutoriels plus anciens montrent une seule colonne `SIZE`. Versions au 27 novembre 2026 : Docker Engine 29.10.1, Compose 5.8.1, Buildx 0.39.1 ; les sorties de ce module viennent de la 29.9.3.

> ⚠️ **Piège : le groupe `docker` vaut `root`** — Pour taper `docker` sans `sudo`, on ajoute son utilisateur au groupe `docker`. Mais qui peut parler au démon peut lancer un conteneur qui monte `/` de l'hôte et y écrit en `root` : appartenir à ce groupe, c'est être administrateur de la machine. C'est acceptable sur ta VM `dev`, dont tu es le seul utilisateur ; sur une machine partagée, on réserve ce groupe aux administrateurs, ou l'on utilise le **mode rootless** de Docker (un démon lancé par l'utilisateur, sans droits `root`).

### Les commandes du quotidien

| Commande | Ce qu'elle fait |
|---|---|
| `docker run IMAGE [COMMANDE]` | crée et démarre un conteneur ; tire l'image si elle manque |
| `docker run --rm …` | supprime le conteneur dès qu'il s'arrête |
| `docker run -it …` | mode interactif (`-i`) avec un terminal (`-t`) : pour un shell ou un interpréteur |
| `docker run -d --name web …` | en arrière-plan (*detached*), avec un nom choisi |
| `docker ps` / `docker ps -a` | les conteneurs en marche / tous, arrêtés compris |
| `docker logs [-f] web` | ce que le conteneur a écrit sur stdout et stderr (`-f` : suivre en direct) |
| `docker exec -it web bash` | lance une commande **dans** un conteneur qui tourne |
| `docker stop web` / `docker start web` | arrête (proprement, §3) / redémarre |
| `docker rm web` | supprime un conteneur arrêté, et sa couche inscriptible |
| `docker images` / `docker pull` / `docker rmi` | liste / télécharge / supprime des images |
| `docker system df` / `docker system prune` | place occupée par Docker / nettoyage de ce qui ne sert plus |

Exemple réel : un petit serveur web (le module `http.server` de Python) dans un conteneur, publié sur le port 8080 de l'hôte (les options `-p` sont expliquées au §5).

```text
$ docker run -d --name web -p 127.0.0.1:8080:8000 python:3.13-slim python -m http.server 8000
089ffda5f6e017ff11aaf3f4d4f782fb736f1b7dc8abfe134e5f01ac10fc7bc4
$ docker ps
CONTAINER ID   IMAGE              COMMAND                  CREATED        STATUS        PORTS                      NAMES
089ffda5f6e0   python:3.13-slim   "python -m http.serv…"   1 second ago   Up 1 second   127.0.0.1:8080->8000/tcp   web
$ curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080/
200
$ docker logs web
172.17.0.1 - - [27/Nov/2026 23:37:37] "GET / HTTP/1.1" 200 -
$ docker exec web whoami
root
```

La longue suite hexadécimale est l'identifiant du conteneur (`docker ps` en montre le début). Dans la commande `curl`, `-s` rend `curl` silencieux, `-o /dev/null` jette le contenu de la page (`/dev/null` est un fichier spécial qui avale tout ce qu'on y écrit) et `-w "%{http_code}"` affiche le code de la réponse HTTP (200 : succès). Dans le journal, `172.17.0.1` est l'adresse de la VM vue depuis le réseau Docker : la requête venait de l'hôte, par le port publié. Et `whoami` répond `root` : par défaut, un conteneur tourne en administrateur, ce que le §4 corrige.

> ⚠️ **Piège : les limites de téléchargement de Docker Hub** — Sans compte, Docker Hub accepte 100 téléchargements d'images par tranche de 6 heures et par adresse IP (200 avec un compte gratuit, `docker login`). Au-delà, `docker pull` échoue avec `toomanyrequests: You have reached your pull rate limit`. Chez toi, c'est large ; dans une intégration continue partagée, c'est vite atteint. Remèdes : s'authentifier, garder ses images de base dans un registre à soi (§7), ou utiliser les copies d'autres registres (`ghcr.io`, `mirror.gcr.io`).

*Exercices : P03.1, P03.11.*

## §3 · Le Dockerfile, le contexte et le cache

### Les instructions

> 📖 **Définition** — Un **Dockerfile** est un fichier texte qui décrit la construction d'une image, une **instruction** par ligne, exécutées dans l'ordre. `docker build` le lit et produit l'image ; le moteur de construction de Docker s'appelle **BuildKit**.

| Instruction | Rôle |
|---|---|
| `FROM image:tag` | l'image de départ (la **base**) ; toujours la première |
| `WORKDIR /app` | le dossier de travail des instructions suivantes (créé s'il manque) |
| `COPY src dest` | copie des fichiers du **contexte de build** dans l'image (`ADD` fait de même, et sait aussi télécharger une adresse ou décompresser une archive ; on lui préfère `COPY`, plus prévisible) |
| `COPY --from=image /chemin /dest` | copie des fichiers depuis une autre image ou une autre étape (§4) |
| `RUN commande` | exécute une commande pendant la construction (installer, compiler) |
| `ENV NOM=valeur` | une variable d'environnement, présente pendant le build **et** dans les conteneurs |
| `ARG NOM=défaut` | un paramètre de construction (`docker build --build-arg NOM=…`), absent des conteneurs ; on l'utilise ensuite sous la forme `${NOM}` |
| `USER app` | l'utilisateur des instructions et des conteneurs suivants |
| `EXPOSE 8000` | **documente** le port écouté par le service (ne publie rien, §5) |
| `CMD [...]` | la commande par défaut du conteneur, remplaçable au lancement |
| `ENTRYPOINT [...]` | le programme lancé ; `CMD` devient alors ses arguments par défaut |
| `HEALTHCHECK` | une commande qui dit si le conteneur est en bonne santé (§6) |

Voici le Dockerfile de `textstats` dans sa version la plus simple, celle qu'on écrit d'abord (lab, étape C) :

```dockerfile
FROM python:3.13
WORKDIR /app
COPY . .
RUN pip install uv && uv sync
ENTRYPOINT ["uv", "run", "textstats"]
```

`docker build -t textstats:naive .` construit l'image et lui donne le nom `textstats:naive` (`-t`, pour *tag*) ; le point final désigne le **contexte de build**. Elle marche, mais elle pèse 1,87 Go, réinstalle tout à chaque modification du code et tourne en `root`. Ce paragraphe et le suivant expliquent pourquoi ; le §4 la réduit à 176 Mo.

### Le contexte de build et le `.dockerignore`

> 📖 **Définition** — Le **contexte de build** est le dossier que `docker build` envoie au moteur de construction (le `.` de la commande) : `COPY` ne peut copier que des fichiers de ce contexte. Le fichier **`.dockerignore`**, à la racine du contexte, liste ce qu'il ne faut **pas** envoyer.

Sans `.dockerignore`, `COPY . .` emporte tout : l'historique git, l'environnement virtuel `.venv` de ta VM (110 Mo pour `textstats`, avec ses outils de développement), les caches, et le fichier `.env` de tes secrets. Sortie réelle du build de l'image naïve, d'abord sans puis avec un `.dockerignore` :

```text
#4 transferring context: 107.96MB 2.3s done      ← sans .dockerignore
#4 transferring context: 128.86kB done           ← avec
```

Les règles d'un `.dockerignore` (celles de Docker, qui **diffèrent** de `.gitignore` sur un point important) :

| Motif | Exclut |
|---|---|
| `.venv` | le dossier `.venv` **à la racine** du contexte, et tout ce qu'il contient |
| `*.pyc` | les fichiers `.pyc` **à la racine seulement** (`*` ne traverse pas les `/`) |
| `**/*.pyc` | les fichiers `.pyc` à **n'importe quelle profondeur** |
| `**/__pycache__` | tous les dossiers `__pycache__`, où qu'ils soient |
| `data/` | le dossier `data` à la racine (la barre finale est ignorée) |
| `!.env.example` | ré-inclut un fichier exclu par une ligne **précédente** (la dernière ligne qui correspond l'emporte) |
| `# texte` | un commentaire |

> ⚠️ **Piège : `__pycache__` ne suffit pas** — Dans un `.gitignore`, `__pycache__` exclut ces dossiers partout. Dans un `.dockerignore`, un motif est relatif à la **racine** du contexte : `__pycache__` n'exclut que `./__pycache__`, pas `src/textstats/__pycache__`. Écris `**/__pycache__`. Le kata P03.8 le vérifie en demandant à BuildKit lui-même quels fichiers il reçoit.

### Le cache : pourquoi l'ordre des instructions compte

> 📖 **Définition** — Chaque instruction qui modifie des fichiers (`RUN`, `COPY`) produit une **couche**. Au build suivant, BuildKit **réutilise** une couche (elle apparaît `CACHED` dans le journal) si l'instruction et tout ce qui la précède n'ont pas changé. Dès qu'une instruction change, elle et **toutes les suivantes** sont refaites.

Ce qui invalide le cache d'une instruction :

| Instruction | Est refaite quand… |
|---|---|
| `FROM` | l'image de base change (nouvelle version tirée avec `docker build --pull`) |
| `COPY`, `ADD` | le **contenu** d'un fichier copié change (empreinte des fichiers, pas leur date) |
| `RUN` | le **texte** de la commande change (pas son résultat : `RUN apt-get update` d'il y a six mois reste en cache) |
| après un `ARG` | la **valeur** du paramètre change, ou l'`ARG` vient d'être ajouté : chaque `RUN` qui suit un `ARG` le voit comme une variable d'environnement |
| toutes | une instruction précédente a été refaite |

D'où la règle d'or : **les dépendances d'abord, le code ensuite**. Avec `COPY . .` puis `RUN uv sync`, modifier une ligne de code change le contexte copié, donc refait l'installation. En copiant d'abord `pyproject.toml` et `uv.lock` seuls, l'installation ne dépend que de ces deux fichiers :

```dockerfile
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project   # refait seulement si les dépendances changent
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev                        # installe le projet lui-même : rapide
```

`--locked` installe exactement le verrou (P02 §2) et `--no-dev` laisse de côté les outils de développement. `--no-install-project` installe les dépendances **sans** le projet lui-même : à ce stade, son code n'est pas encore copié. `textstats` est un paquet installable (sa section `[build-system]`, P02 §3) : pour l'installer, uv a besoin de son code et du `README.md` que déclare son `pyproject.toml`, d'où la copie de ces fichiers avant le second `uv sync`. Un programme qui n'est pas un paquet, comme `wordstore`, n'a besoin que d'un seul `uv sync`.

Sortie réelle du second build après une modification de `src/textstats/core.py` : l'étape d'installation des dépendances est `CACHED`, et le build passe d'environ 10 s (version naïve) à 0,6 s (lab, étape D). (BuildKit nomme `stage-0` la première **étape** d'un Dockerfile qui n'en a pas nommé, §4.)

```text
#8 [stage-0 5/8] RUN uv sync --locked --no-dev --no-install-project
#8 CACHED
```

> ⚠️ **Piège : un `ARG` trop tôt** — Un `ARG VERSION` déclaré **avant** `RUN uv sync` refait l'installation à chaque nouvelle version, même s'il n'est pas utilisé par cette commande (vérifié à la génération du module : l'étape repasse en `DONE` au lieu de `CACHED`). Déclare les `ARG` le plus tard possible, juste avant l'instruction qui s'en sert. C'est le kata P03.10.

### `CMD`, `ENTRYPOINT` et les signaux

Une commande peut s'écrire sous deux **formes** :
- la forme **exec**, un tableau JSON : `CMD ["python", "app.py"]` lance directement `python` ;
- la forme **shell** : `CMD python app.py` lance en réalité `/bin/sh -c "python app.py"`.

La différence se voit à l'arrêt. `docker stop` envoie le **signal** `SIGTERM` au processus numéro 1 du conteneur (P01 §7 : un signal est un message du système à un processus), attend 10 secondes, puis le tue avec `SIGKILL`. En forme shell, le processus 1 est `sh`, qui ne transmet pas `SIGTERM` à Python. Et même en forme exec, un processus numéro 1 qui n'a pas prévu de réagir à `SIGTERM` l'ignore (le noyau protège le processus 1 des signaux non gérés). Un programme « prévoit » un signal en installant un **gestionnaire** (*signal handler*) : une fonction qu'il enregistre auprès du système, appelée quand le signal arrive (`signal.signal(signal.SIGTERM, stop)` dans `app.py`). Mesures réelles :

| Conteneur | Durée de `docker stop` | Code de sortie |
|---|---|---|
| `python -c "import time; time.sleep(600)"` (aucun gestionnaire de `SIGTERM`) | 10,1 s | 137 (tué par `SIGKILL`) |
| `sh -c 'python -c "…sleep(600)"'` (forme shell) | 10,1 s | 137 |
| `wordstore` (`app.py` installe un gestionnaire de `SIGTERM`, forme exec) | 0,2 s | 0 |

Un code 137 signifie « tué par le signal 9 » (137 = 128 + 9). Un service qui s'arrête proprement termine ses requêtes en cours et ferme ses connexions ; un service tué peut laisser des données à moitié écrites.

**`CMD` ou `ENTRYPOINT` ?** Avec `ENTRYPOINT ["textstats"]`, l'image **est** la commande : `docker run textstats:0.1.0 livre.txt --top 3` lance `textstats livre.txt --top 3`, les mots après le nom de l'image devenant ses arguments. Avec seulement `CMD ["python", "app.py"]`, les mots après le nom de l'image **remplacent** la commande : `docker run wordstore:0.1.0 python -c "import psycopg"` lance ce test au lieu du service. `docker run --entrypoint …` remplace l'`ENTRYPOINT`.

*Exercices : P03.2, P03.3, P03.7, P03.8, P03.10, P03.11, P03.12, P03.15, P03.17.*

## §4 · Des images petites et sûres

**Pourquoi.** Une image de 1,87 Go met du temps à se télécharger sur chaque serveur, coûte de la place dans le registre, et contient des centaines de programmes dont ton application n'a pas besoin : autant de failles possibles. Une image tournant en `root` donne tous les droits à qui en prend le contrôle. Et un mot de passe écrit dans un Dockerfile est lisible par quiconque obtient l'image.

### Choisir une base

| Base | Taille sur disque (mesurée) | Contenu |
|---|---|---|
| `python:3.13` | 1,61 Go | Debian complète : compilateurs, outils de développement, bibliothèques |
| `python:3.13-slim` | 176 Mo | Debian réduite au minimum, plus Python |
| `python:3.13-alpine` | (non mesurée) | Alpine Linux, plus petite encore, mais avec une autre bibliothèque C (*musl*) : beaucoup de paquets Python (NumPy, PyTorch) n'y ont pas de version précompilée |

*slim* est le bon choix par défaut pour Python. Il existe aussi des images **distroless** (sans shell ni gestionnaire de paquets), plus petites et plus sûres, mais plus difficiles à déboguer.

### Le build multi-étapes

> 📖 **Définition** — Un **build multi-étapes** (*multi-stage build*) enchaîne plusieurs `FROM` dans un même Dockerfile. Chaque `FROM` commence une **étape** (*stage*), qu'on nomme avec `AS`. La dernière étape est l'image livrée ; elle récupère des étapes précédentes, avec `COPY --from=nom`, seulement ce qu'il faut. Les outils de construction restent dans les étapes intermédiaires, qui ne sont pas livrées.

> 💡 **Intuition** — L'atelier et la vitrine : on fabrique le meuble dans l'atelier, avec tous les outils ; on n'expose en vitrine que le meuble fini. L'analogie s'arrête là : les étapes intermédiaires restent dans le cache de ta machine, ce qui accélère les builds suivants.

Le Dockerfile final de `textstats` (lab, étape D) :

```dockerfile
# --- Stage 1: build the virtual environment (uv is needed here only) ---
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# --- Stage 2: the image we ship: Python, the environment, nothing else ---
FROM python:3.13-slim
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"
USER app
WORKDIR /data
ENTRYPOINT ["textstats"]
```

Les lignes à comprendre :
- `COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv` copie le programme `uv` depuis son image officielle, à une version fixe : aucun script d'installation à télécharger.
- `UV_COMPILE_BYTECODE=1` compile les fichiers `.pyc` pendant le build (démarrage plus rapide) ; `UV_LINK_MODE=copy` évite un avertissement de uv dans les couches de Docker.
- `--no-dev` n'installe pas le groupe de développement (pytest, ruff, mypy) ; `--no-install-project` installe les dépendances sans le projet, pour profiter du cache (§3) ; `--no-editable` installe le projet **dans** `.venv` (et non sous forme de lien vers `src/`, P02 §3), puisque la seconde étape ne copie que `.venv`.
- `ENV PATH="/app/.venv/bin:$PATH"` : `python` et `textstats` sont ceux de l'environnement.

Mesures réelles (machine de génération, 2 vCPU, images de base officielles ; durées : médiane de trois mesures) :

| Version | `DISK USAGE` | `CONTENT SIZE` | Build à froid | Rebuild après une modification du code |
|---|---|---|---|---|
| naïve (`python:3.13`, `COPY . .`) | 1,87 Go | 491 Mo | 16 s | 10 s (tout réinstallé) |
| *slim*, couches ordonnées | 240 Mo | 62,5 Mo | 4,0 s | 0,6 s |
| *slim*, multi-étapes, non-root | 176 Mo | 43,1 Mo | 2,2 s | 0,6 s |

`DISK USAGE` est la place prise sur ton disque (couches décompressées comprises) ; `CONTENT SIZE`, la taille du contenu de l'image, ses couches compressées : c'est ce qui transite lors d'un `pull` ou d'un `push`. `textstats` n'ayant aucune dépendance à l'exécution, l'image finale pèse à peine plus que sa base (237 ko de plus) : le multi-étapes a retiré uv (environ 40 Mo de la version *slim*) et les outils de développement.

> ⚠️ **Piège : une base qui semble plus lourde que l'image qui en dérive** — `docker images` affiche 178 Mo pour `python:3.13-slim` (et 1,63 Go pour `python:3.13`), plus que les 176 Mo de l'image finale de `textstats`. Une image officielle est publiée pour plusieurs plateformes (processeurs Intel, ARM…) : la ligne compte aussi leur description. `docker images --tree` détaille : la part `linux/amd64`, celle qui sert sur ta VM, fait 176 Mo (1,61 Go pour `python:3.13`).

### Un utilisateur sans privilèges

`RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app` crée un utilisateur (`--uid 10001` : son numéro ; `--no-create-home` : sans dossier personnel inutile ; `--shell /usr/sbin/nologin` : aucune connexion interactive possible), et `USER app` fait tourner la suite et les conteneurs avec lui. Un numéro (UID) fixe et élevé, comme 10001, rend les droits des fichiers prévisibles et ne correspond à aucun utilisateur de l'hôte.

Pourquoi c'est important : par défaut, `root` dans un conteneur est **le même** utilisateur que `root` sur l'hôte (le numéro 0 ; seul l'isolement du conteneur le retient). Deux conséquences. (1) Si quelqu'un exploite une faille de ton application, il obtient `root` dans le conteneur ; une faille du noyau, ou un dossier de l'hôte monté dans le conteneur, lui donne alors la main sur l'hôte. Avec un utilisateur sans droits, il est bien plus limité. (2) Les fichiers qu'un conteneur `root` écrit dans un dossier monté de l'hôte (§5) appartiennent à `root` sur l'hôte : ton utilisateur ne peut plus les modifier ni les supprimer sans `sudo`.

> ⚠️ **Piège : un fichier monté illisible** — Un fichier de l'hôte monté dans le conteneur (bind mount ou secret Compose, §5 et §6) garde **ses droits d'origine**. S'il n'est lisible que par son propriétaire (`-rw-------`), l'utilisateur 10001 du conteneur ne peut pas le lire : `PermissionError: [Errno 13] Permission denied: '/run/secrets/db_password'` (sortie réelle, lab, étape E). On rend le fichier lisible (`chmod 644`), en le gardant dans un dossier protégé (ton dossier personnel est en `drwxr-x---`).

### Les secrets ne vont pas dans l'image

Tout ce qu'écrit un Dockerfile est conservé dans l'image et dans son **historique**, que `docker history` affiche. Sortie réelle, pour une image construite avec `ARG HF_TOKEN` (passé par `--build-arg`) et `ENV API_KEY=…` :

```text
$ docker history secdemo:bad --no-trunc --format "{{.CreatedBy}}" | head -3
RUN |1 HF_TOKEN=hf_demo_secret_value /bin/sh -c echo "downloading the model with $HF_TOKEN" > /dev/null # buildkit
ENV API_KEY=sk-demo-123456
ARG HF_TOKEN=hf_demo_secret_value
```

Les deux valeurs sont lisibles par quiconque obtient l'image. Les bonnes pratiques :
- **à l'exécution**, le secret arrive par l'environnement ou par un fichier monté (§5, §6) : l'image ne le contient jamais ;
- **pendant le build** (télécharger un modèle privé, par exemple), on utilise un **secret BuildKit** : `RUN --mount=type=secret,id=hf_token …` et `docker build --secret id=hf_token,src=hf_token.txt`. Le fichier est visible pendant cette seule instruction, et l'historique n'en garde rien (vérifié : la ligne d'historique ne contient que la commande).

### Analyser les vulnérabilités

> 📖 **Définition** — Une **CVE** (*Common Vulnerabilities and Exposures*) est une faille de sécurité publiée, avec un identifiant (`CVE-2026-124851`) et une **gravité** (*severity* : LOW, MEDIUM, HIGH, CRITICAL). Un **scanner de vulnérabilités** compare les paquets d'une image (paquets Debian, bibliothèques Python) aux bases de CVE connues. **Trivy** (Aqua Security, libre) est le plus répandu.

Résultats réels sur deux images de `textstats` (Trivy 0.76.2, base de données du 27 novembre 2026) :

| Image | Vulnérabilités trouvées | dont CRITICAL | dont HIGH | Corrigeables (une version corrigée existe) |
|---|---|---|---|---|
| naïve (`python:3.13`) | 2 914 | 3 | 199 | 13 |
| multi-étapes (`python:3.13-slim`) | 233 | 0 | 59 | 11 |

La plupart des failles n'ont **pas encore de correctif** dans Debian : on ne peut rien y faire, sinon réduire ce qu'on embarque. D'où la façon de lire un rapport : `trivy image --severity HIGH,CRITICAL --ignore-unfixed` ne garde que les failles graves **corrigeables**. Sur l'image multi-étapes, il en reste 6 : une dans Debian (`libzstd1`), cinq dans des bibliothèques que `pip` embarque (`msgpack`, `urllib3`, `setuptools`) ; or `pip`, livré avec l'image Python, est inutile à l'exécution de `textstats`. Le remède courant : reconstruire régulièrement sur une base à jour (`docker build --pull`), et ne rien embarquer d'inutile.

> 🏭 **En entreprise** — Le scan tourne dans l'intégration continue et peut bloquer une fusion si une faille CRITICAL corrigeable apparaît. Les équipes **épinglent** aussi leurs images de base et leurs outils à des versions précises, ou à un digest : en mars 2026, des attaquants ont pris le contrôle de la publication de Trivy lui-même, publié une version piégée (0.69.4) et déplacé presque toutes les étiquettes de son action GitHub vers du code qui volait les secrets des intégrations continues (source : Wiz, « Trivy compromised »). Ceux qui avaient épinglé une version vérifiée, ou l'empreinte d'un commit (P02 §9), n'ont pas été touchés.

*Exercices : P03.6, P03.7, P03.12, P03.15, P03.16.*

## §5 · Données et réseau

### Où vivent les données

**Pourquoi.** La couche inscriptible d'un conteneur disparaît avec `docker rm`. Une base de données, des modèles entraînés ou des journaux qui doivent survivre au conteneur vont ailleurs.

> 📖 **Définition** — Un **volume** est un espace de stockage géré par Docker (dans `/var/lib/docker/volumes/`), nommé, qui survit aux conteneurs : `-v db-data:/var/lib/postgresql`. Un **bind mount** monte un dossier ou un fichier **de l'hôte** dans le conteneur : `-v /data/datasets:/data:ro` (`:ro` : en lecture seule). Un **tmpfs** est un dossier en mémoire vive, effacé à l'arrêt.

| Besoin | Choix |
|---|---|
| les données d'une base (PostgreSQL), qui doivent survivre aux mises à jour du conteneur | volume nommé |
| le code que tu modifies sur la VM et que le conteneur doit voir immédiatement (développement) | bind mount |
| un jeu de données de 50 Go déjà sur `/data`, à lire pendant un entraînement | bind mount en lecture seule |
| des fichiers temporaires, sans valeur après le calcul | rien (couche inscriptible) ou tmpfs |

Exemple réel : `textstats` lit un fichier de la VM grâce à un bind mount du dossier courant (`$PWD`, P01 §7) sur `/data`, le dossier de travail de l'image :

```text
$ docker run --rm -v "$PWD:/data:ro" textstats:0.1.0 texte.txt --top 3
le	4
et	2
rat	2
```

### Les ports

> 📖 **Définition** — **Publier** un port (`-p hôte:conteneur`) relie un port de la machine hôte à un port du conteneur : `-p 127.0.0.1:8000:8000` transmet les connexions arrivant sur le port 8000 de l'hôte, **sur l'adresse `127.0.0.1` seulement**, au port 8000 du conteneur. Sans adresse (`-p 8000:8000`), le port est ouvert sur **toutes** les adresses de l'hôte, donc à tout ton réseau.

> ⚠️ **Piège : Docker passe à travers `ufw`** — La documentation de Docker le dit en tête de sa page d'installation : un port publié **contourne** les règles de `ufw`, parce que Docker écrit ses propres règles de filtrage réseau. Ton pare-feu de P01 (qui n'autorise que SSH) ne protège donc **pas** un `-p 8000:8000` : le service est joignable depuis tout ton réseau local. Publie sur `127.0.0.1` et passe par un tunnel SSH (P01, étape J), ou ne publie rien quand seuls d'autres conteneurs doivent y accéder.

> ⚠️ **Piège : écouter sur `127.0.0.1` dans le conteneur** — `127.0.0.1` (`localhost`) désigne la machine **où l'on se trouve**. Dans un conteneur, c'est le conteneur lui-même : un service qui n'écoute que sur `127.0.0.1` refuse les connexions transmises par le port publié. Un service conteneurisé écoute sur `0.0.0.0` (toutes ses interfaces), comme `wordstore` (`listening on 0.0.0.0:8000`) ; c'est la publication du port, côté hôte, qui choisit qui peut le joindre.

### Les réseaux

> 📖 **Définition** — Un **réseau Docker** relie des conteneurs entre eux. Sur un réseau créé par l'utilisateur, ou par Docker Compose, chaque conteneur est joignable **par son nom** : Docker fournit un petit serveur DNS (P01 §5 : le DNS traduit un nom en adresse IP). Le réseau par défaut, `bridge`, n'offre pas cette résolution de noms.

Sortie réelle, dans le conteneur de l'application `wordstore`, lancé par Compose avec un service nommé `db` :

```text
$ docker compose exec app getent hosts db
172.18.0.2      db
$ docker compose exec app getent hosts localhost
127.0.0.1       localhost
```

(`getent hosts` affiche l'adresse qu'un nom désigne.) `db` désigne le conteneur de la base ; `localhost` désigne le conteneur de l'application elle-même, où aucune base n'écoute : c'est le bug du lab, étape E1.

### Variables d'environnement et secrets à l'exécution

Un conteneur reçoit sa configuration par l'environnement (P02 §7) : `docker run -e DB_HOST=db …`, ou `--env-file .env` pour un fichier de variables. Pour un mot de passe, mieux vaut un **fichier monté** qu'une variable : une variable d'environnement se lit avec `docker inspect` et s'hérite par tous les processus du conteneur, alors qu'un fichier n'est lu que par qui en a besoin. Beaucoup d'images officielles acceptent une variable `…_FILE` qui pointe vers ce fichier, comme `POSTGRES_PASSWORD_FILE` pour PostgreSQL ; `wordstore` lit de même `DB_PASSWORD_FILE`. Docker Compose prépare ces fichiers avec ses **secrets** (§6).

*Exercices : P03.4, P03.5, P03.9, P03.11, P03.13, P03.16.*

## §6 · Docker Compose : une application à plusieurs services

**Pourquoi.** `wordstore` a besoin d'une base PostgreSQL. Avec `docker run`, il faut créer un réseau, un volume, lancer la base avec six options, attendre qu'elle soit prête, puis lancer l'application avec six autres options, dans le bon ordre, à chaque fois. **Docker Compose** écrit tout cela une fois, dans un fichier versionné avec le code.

> 📖 **Définition** — **Docker Compose** est un outil (le sous-programme `docker compose`, installé avec Docker Engine) qui lit un fichier **`compose.yaml`** décrivant des **services** (des conteneurs, avec leur image ou leur Dockerfile, leurs variables, leurs volumes, leurs ports), et les volumes, réseaux et secrets qu'ils partagent. `docker compose up` crée et démarre le tout ; Compose crée aussi un réseau commun, où chaque service est joignable par son nom.

> 🔗 **Pont** — P02 §1 : le format YAML (indentation, `clé: valeur`, listes en `- `) ; P02 §9 : le piège des nombres non entre guillemets, qui vaut aussi ici (`"0.5"` pour un nombre de CPU).

Un premier exemple complet : une base PostgreSQL seule, pour une application de prise de notes, avec son mot de passe, ses données et sa sonde de santé.

```yaml
services:
  notes-db:
    image: postgres:18                     # a major version, never latest
    environment:
      POSTGRES_USER: notes
      POSTGRES_DB: notes
      POSTGRES_PASSWORD_FILE: /run/secrets/notes_password   # read from the secret
    secrets:
      - notes_password
    volumes:
      - notes-data:/var/lib/postgresql     # PostgreSQL 18+: mount the parent folder
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U notes -d notes"]
      interval: 2s
      timeout: 3s
      retries: 15
    restart: unless-stopped

volumes:
  notes-data:

secrets:
  notes_password:
    file: ./notes_password.txt
```

Ligne par ligne :
- `services:` liste les conteneurs ; ici un seul, nommé `notes-db`, à partir de l'image `postgres:18`. `environment:` lui donne ses variables : l'image officielle crée au premier démarrage l'utilisateur et la base demandés, et lit le mot de passe dans le fichier indiqué par `POSTGRES_PASSWORD_FILE`.
- `secrets:` (en bas) déclare un secret lu dans un fichier de l'hôte ; un service qui le liste (`secrets: [notes_password]`) le reçoit dans `/run/secrets/notes_password`. Le mot de passe n'apparaît ni dans ce fichier, ni dans `docker inspect`.
- `volumes:` (en bas) déclare un volume nommé ; le service le monte sur `/var/lib/postgresql`.
- `healthcheck:` : Docker lance la commande `test` toutes les 2 secondes (`interval`), lui laisse 3 secondes pour répondre (`timeout`), et déclare le service `unhealthy` après 15 échecs de suite (`retries`) ; il passe `healthy` dès qu'elle réussit. `pg_isready` est un petit programme de PostgreSQL qui dit si la base accepte les connexions. La forme `["CMD-SHELL", "…"]` fait exécuter la commande par un shell (`/bin/sh -c`) ; `["CMD", "pg_isready", "-U", "notes"]` la lancerait directement, comme la forme exec du §3. Sans `interval`, Docker attendrait 30 secondes avant le premier contrôle.
- `restart: unless-stopped` relance un conteneur qui s'arrête de lui-même (plantage, redémarrage de la VM), sauf si tu l'as arrêté.

Sortie réelle (dans un dossier `notes` qui contient ce fichier et `notes_password.txt`) :

```text
$ docker compose up -d --wait
 Volume notes_notes-data Created
 Network notes_default Created
 Container notes-notes-db-1 Started
 Container notes-notes-db-1 Waiting
 Container notes-notes-db-1 Healthy
$ docker compose ps
NAME               IMAGE         COMMAND                  SERVICE    CREATED         STATUS                   PORTS
notes-notes-db-1   postgres:18   "docker-entrypoint.s…"   notes-db   3 seconds ago   Up 2 seconds (healthy)   5432/tcp
```

(extrait : Compose affiche aussi les étapes `Creating`, `Created` et `Starting`). `5432/tcp` est le port où PostgreSQL écoute **dans** le conteneur : il n'est pas publié sur l'hôte.

**Ajouter une application.** Un second service se décrit au même niveau que `notes-db`, avec quatre éléments nouveaux (fichier validé par `docker compose config`) :

```yaml
  api:
    build: ./api                           # built from the Dockerfile of the folder ./api
    environment:
      NOTES_DB_HOST: notes-db              # the name of the service, resolved by Docker's DNS
    depends_on:
      notes-db:
        condition: service_healthy         # start only once pg_isready succeeds
    ports:
      - "127.0.0.1:8080:8080"              # published on the host's loopback only
    deploy:
      resources:
        limits:
          cpus: "0.5"
          memory: 128M                     # at most 128 MiB of memory (§8)
```

- `build: ./api` construit l'image à partir du `Dockerfile` de ce dossier ; `image:` utiliserait une image existante.
- `depends_on` avec `condition: service_healthy` : l'application ne démarre qu'une fois la base **prête**. La forme courte, `depends_on: [notes-db]`, n'attend que le **démarrage** du conteneur de la base, pas sa disponibilité.
- La base n'a **pas** de `ports:` : seule l'application, sur le réseau de Compose, doit la joindre ; l'application, elle, est publiée sur `127.0.0.1` (§5).
- `deploy.resources.limits` plafonne le CPU et la mémoire du service (§8) ; la clé plus ancienne `mem_limit: 128m` a le même effet.

Le kata P03.9 te fait écrire le `compose.yaml` de `wordstore` et de sa base sur ce modèle.

> ⚠️ **Piège : démarrée ne veut pas dire prête** — Au premier lancement, PostgreSQL initialise sa base pendant quelques secondes. Sans `healthcheck`, l'application démarre trop tôt et échoue. Sortie réelle, avec `depends_on: [db]` seul : `ERROR wordstore: cannot reach the database: connection failed: connection to server at "172.18.0.2", port 5432 failed: Connection refused`, alors que la base finit de s'initialiser.

> ⚠️ **Piège : PostgreSQL 18 a changé de dossier** — Jusqu'à la version 17, on montait le volume sur `/var/lib/postgresql/data`. Depuis PostgreSQL 18, l'image officielle range ses données dans `/var/lib/postgresql/18/docker` et le volume se monte sur **`/var/lib/postgresql`**. Un ancien `compose.yaml` qui monte `…/data` empêche le démarrage : vérifié à la génération du module, le conteneur s'arrête (code 1) avec un message qui commence par `Error: in 18+, these Docker images are configured to store database data in a format which is compatible with "pg_ctlcluster"` et signale `/var/lib/postgresql/data (unused mount/volume)`. Sur d'autres systèmes, on voit `error mounting … to rootfs at "/var/lib/postgresql/data"`. Beaucoup de tutoriels en ligne ont encore l'ancien chemin.

Les commandes de Compose (à lancer dans le dossier du `compose.yaml`) :

| Commande | Ce qu'elle fait |
|---|---|
| `docker compose up -d --build` | construit les images si besoin, crée et démarre tout en arrière-plan (`--wait` : rend la main quand tout tourne, en bonne santé) |
| `docker compose ps` | l'état des services (`healthy`, `Exited (1)`…) |
| `docker compose logs -f app` | les journaux d'un service |
| `docker compose exec db psql -U wordstore` | une commande dans un service qui tourne (ici `psql`, le client en ligne de commande de PostgreSQL) |
| `docker compose stop` / `start` | arrête / redémarre sans rien supprimer |
| `docker compose down` | supprime conteneurs et réseau ; **garde** les volumes |
| `docker compose down -v` | supprime aussi les volumes : ⚠️ **efface les données** de la base |
| `docker compose config` | affiche le fichier tel que Compose le comprend (formes courtes développées), ou l'erreur |

Compose nomme ses objets d'après le **projet**, par défaut le nom du dossier : dans un dossier `lab`, le volume s'appelle `lab_db-data` et le conteneur de la base `lab-db-1`.

> 🏭 **En entreprise** — Compose sert surtout au développement, aux tests d'intégration (une vraie base PostgreSQL dans l'intégration continue) et aux petits déploiements sur une seule machine, comme ta VM `services`. Au-delà d'une machine, on passe à un orchestrateur, Kubernetes (module P12), dont les concepts (services, volumes, secrets, sondes de santé) prolongent ceux de Compose.

*Exercices : P03.4, P03.5, P03.9, P03.13, P03.16, P03.17.*

## §7 · Un registre privé

**Pourquoi.** Pour lancer `textstats` sur une autre machine (la VM `services`, plus tard un cluster), il faut y amener l'image. Docker Hub conviendrait pour une image publique ; pour tes images à toi, un registre privé sur ton homelab les garde chez toi, sans limite de téléchargement.

> 📖 **Définition** — **Distribution** (image officielle `registry:3`) est le registre de référence, libre, sur lequel reposent Docker Hub et beaucoup d'autres. Une image destinée à un registre porte son adresse dans son nom : `localhost:5000/textstats:0.1.0`. `docker tag` donne ce nom à une image existante, `docker push` l'envoie, `docker pull` la récupère.

Sortie réelle (registre lancé sur la même machine) :

```text
$ docker run -d --name registry -p 127.0.0.1:5000:5000 -v registry-data:/var/lib/registry registry:3
17c136f3c778c77d60cb9aba3139073dccb454ac51384b7231f9db2aa273fbfe
$ docker tag textstats:multi localhost:5000/textstats:0.1.0
$ docker push localhost:5000/textstats:0.1.0
…
0.1.0: digest: sha256:f355289ca01fe3ae261ca31ff8fd1b24147f25f0ab3f653a91b5d9126abd8526 size: 856
$ curl -s localhost:5000/v2/_catalog
{"repositories":["textstats"]}
$ curl -s localhost:5000/v2/textstats/tags/list
{"name":"textstats","tags":["0.1.0"]}
```

(`/v2/_catalog` et `/v2/<nom>/tags/list` font partie de l'API HTTP du registre.) Seules les couches absentes du registre sont envoyées : une nouvelle version qui ne change que le code n'envoie qu'une petite couche.

**Joindre un registre d'une autre machine.** Docker n'accepte de parler en HTTP simple qu'à un registre sur `localhost` ; pour toute autre adresse, il exige du HTTPS (avec un certificat) ou une exception déclarée dans `/etc/docker/daemon.json` (`insecure-registries`), qui fait circuler les images en clair sur le réseau. Le lab utilise une solution simple et sûre : le registre n'écoute que sur `127.0.0.1` de la VM `services`, et la VM `dev` le joint par un **tunnel SSH** (P01, étape J) qui fait apparaître ce port sur son propre `localhost`. Rien n'est exposé au réseau, et le trafic est chiffré par SSH.

```mermaid
flowchart LR
    subgraph DEV["VM dev"]
        D1["docker push localhost:5000/…"] --> T1["127.0.0.1:5000<br/>(entrée du tunnel)"]
    end
    subgraph SRV["VM services"]
        T2["127.0.0.1:5000"] --> REG["conteneur registry:3<br/>volume registry-data"]
    end
    T1 -- "tunnel SSH (port 22, chiffré)" --> T2
```

> 🏭 **En entreprise** — Un registre d'équipe a une authentification, du HTTPS, des règles de rétention (supprimer les vieilles images), et souvent un scan automatique des images envoyées : Harbor (libre) fait tout cela. Le module P12 (Kubernetes) y reviendra, quand plusieurs machines devront tirer tes images.

*Exercices : P03.14.*

## §8 · Limites de ressources et GPU

### Limiter la mémoire et le CPU

**Pourquoi.** Par défaut, un conteneur peut consommer toute la mémoire et tout le CPU de la machine. Un entraînement qui déborde, ou une fuite de mémoire, peut alors bloquer tous les autres services de la VM.

> 📖 **Définition** — Docker s'appuie sur les **cgroups** du noyau Linux (*control groups*, qui mesurent et limitent les ressources d'un groupe de processus). `docker run --memory 256m` plafonne la mémoire : au-delà, le noyau tue le processus (*OOM kill*, pour *Out Of Memory*). `--cpus 1.5` limite à l'équivalent d'un cœur et demi. Compose écrit les mêmes limites sous `deploy.resources.limits`.

Exemple réel : un programme qui réserve 200 Mo, avec une limite de 64 Mo puis de 256 Mo.

```text
$ docker run --name hog --memory 64m python:3.13-slim python -c "x = bytearray(200 * 1024 * 1024); print('allocated')"
$ echo "code=$?"
code=137
$ docker inspect hog --format 'OOMKilled={{.State.OOMKilled}} ExitCode={{.State.ExitCode}}'
OOMKilled=true ExitCode=137
$ docker run --rm --memory 256m python:3.13-slim python -c "x = bytearray(200 * 1024 * 1024); print('allocated')"
allocated
```

Le processus est tué sans message (`code=137`, comme au §3) ; seul `OOMKilled=true` dit pourquoi. `docker stats` montre la consommation en direct, avec la limite (sortie réelle, la pile Compose du §6) :

```text
NAME           CPU %     MEM USAGE / LIMIT     MEM %
p03lab-app-1   0.01%     26.89MiB / 256MiB     10.50%
p03lab-db-1    4.02%     36.82MiB / 7.836GiB   0.46%
```

> ⚠️ **Piège : un conteneur qui disparaît sans un mot** — Un code de sortie 137 sans erreur dans les journaux, c'est presque toujours un dépassement de mémoire. Vérifie avec `docker inspect … --format '{{.State.OOMKilled}}'` avant de chercher un bug dans le code.

### 🚀 Les conteneurs et le GPU (concept seulement)

Ta VM n'a pas de GPU : cette partie se lit, sans manipulation. Un conteneur ne voit pas le GPU de l'hôte par défaut. Sur une machine équipée d'un GPU NVIDIA, on installe sur l'hôte le **pilote** NVIDIA et le **NVIDIA Container Toolkit** (version 1.20.2 au 27 novembre 2026), qui donne aux conteneurs l'accès au GPU :

```bash
docker run --rm --gpus all nvidia/cuda:13.5.0-base-ubuntu24.04 nvidia-smi
```

L'option `--gpus all` réserve tous les GPU au conteneur ; `nvidia-smi` y affiche alors la carte. L'image contient les bibliothèques CUDA (la plateforme de calcul de NVIDIA), mais pas le pilote, qui reste celui de l'hôte : la version de CUDA de l'image ne doit pas dépasser ce que le pilote supporte. Les notebooks de Kaggle, que le workbook utilise pour les parties 🚀 (README, section « Ton homelab »), tournent eux-mêmes dans des conteneurs de ce genre, préparés pour toi.

*Exercices : P03.6, P03.17.*

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause | Remède |
|---|---|---|
| `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock` | ton utilisateur n'est pas dans le groupe `docker`, ou ta session ne le sait pas encore | `sudo usermod -aG docker $USER`, puis reconnecte-toi |
| `transferring context` de plusieurs centaines de Mo | pas de `.dockerignore` | exclure `.git`, `.venv`, données, poids, `.env` |
| chaque modification du code réinstalle tout | `COPY . .` avant l'installation, ou `ARG` déclaré trop tôt | dépendances d'abord, code ensuite ; `ARG` au plus tard |
| `docker stop` prend 10 s, code 137 | forme shell, ou programme qui ignore `SIGTERM` | forme exec et gestionnaire de `SIGTERM` |
| le service répond dans le conteneur, pas depuis l'hôte | il écoute sur `127.0.0.1` du conteneur | écouter sur `0.0.0.0` |
| `Connection refused` vers `localhost` dans Compose | `localhost` est le conteneur lui-même | le nom du service (`db`) |
| l'application démarre avant la base et s'arrête | `depends_on` sans condition | `healthcheck` et `condition: service_healthy` |
| `PermissionError` sur `/run/secrets/…` | le fichier de l'hôte n'est lisible que par son propriétaire | `chmod 644`, dans un dossier protégé |
| PostgreSQL 18 refuse de démarrer (`Error: in 18+, these Docker images are configured…`) | volume monté sur `/var/lib/postgresql/data` | monter sur `/var/lib/postgresql` |
| un service est joignable de tout le réseau malgré `ufw` | port publié sans adresse ; Docker contourne `ufw` | `-p 127.0.0.1:…` et un tunnel SSH |
| code 137 sans erreur dans les journaux | mémoire dépassée (`OOMKilled=true`) | augmenter la limite ou réduire la consommation |
| `toomanyrequests: You have reached your pull rate limit` | limite de Docker Hub | `docker login`, registre privé, autre registre |

## Auto-évaluation

- [ ] Je sais expliquer la différence entre une image et un conteneur, et pourquoi un conteneur partage le noyau de l'hôte.
- [ ] Je sais lancer, inspecter, arrêter et supprimer des conteneurs, et lire leurs journaux.
- [ ] Je sais écrire un Dockerfile dont le cache évite de réinstaller les dépendances, avec un `.dockerignore` correct.
- [ ] Je sais réduire une image avec une base *slim* et un build multi-étapes, et la faire tourner en non-root.
- [ ] Je sais pourquoi un secret ne doit jamais apparaître dans un Dockerfile, et comment en passer un.
- [ ] Je sais choisir entre volume et bind mount, et publier un port sans l'exposer à tout le réseau.
- [ ] Je sais écrire un `compose.yaml` avec un ordre de démarrage fondé sur un `healthcheck`.
- [ ] Je sais envoyer une image dans un registre privé et la récupérer sur une autre machine.

## Pour aller plus loin

- [Documentation de Docker](https://docs.docker.com/) (en anglais) : *Get started*, puis *Dockerfile reference* et *Compose file reference*.
- [Building best practices](https://docs.docker.com/build/building/best-practices/) (en anglais) : les règles de ce module, par Docker.
- [Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/) (en anglais) : les variantes du Dockerfile de `textstats`.
- [Documentation de Trivy](https://trivy.dev/) (en anglais).
- [Image officielle de PostgreSQL](https://hub.docker.com/_/postgres) (en anglais) : les variables `POSTGRES_*` et le chemin des données selon la version.
