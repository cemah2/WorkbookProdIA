# Glossaire

> Chaque terme y entre au module qui le définit (BIBLE §6). Format : terme retenu (*autre langue*) — définition courte — module.

| Terme | Autre langue | Définition | Module |
|---|---|---|---|
| adresse IP | *IP address* | numéro qui identifie une machine sur un réseau, par exemple `192.168.1.50` (IP : *Internet Protocol*) | P01 |
| agent SSH | *SSH agent* | programme qui garde une clé privée déverrouillée pendant la session, pour ne pas retaper sa phrase de passe | P01 |
| assert | — | instruction Python qui vérifie une condition et lève une `AssertionError` si elle est fausse ; c'est l'outil de base d'un test | P00 |
| AVX-512 | — | jeu d'instructions vectorielles d'Intel qui traite 16 nombres de 32 bits en une instruction ; présent sur le Xeon E-2378G | P01 |
| bilan des tests | *test summary* | résumé affiché à la fin de `pytest` : ✅ réussis, ❌ à corriger, ⏳ pas encore faits, 📂 sans copie | P00 |
| bind mount | — | montage d'un dossier ou d'un fichier de l'hôte dans un conteneur (`-v /chemin:/dans/le/conteneur`) | P03 |
| borne | *constraint* | dans `pyproject.toml`, les versions d'une dépendance que le projet accepte (`pandas>=2.2`) | P02 |
| branche | *branch* | ligne de travail parallèle dans git ; chaque changement vit sur sa branche avant d'être fusionné dans `main` | P02 |
| build multi-étapes | *multi-stage build* | Dockerfile à plusieurs `FROM` ; l'image livrée ne récupère des étapes précédentes que le résultat, pas les outils | P03 |
| BuildKit | — | le moteur de construction des images de Docker (journal `#1 … DONE`, `CACHED`) | P03 |
| cache de build | *build cache* | couches déjà construites que Docker réutilise tant que l'instruction et tout ce qui la précède n'ont pas changé | P03 |
| cache de CI | *CI cache* | fichiers conservés d'un passage de la CI à l'autre (les paquets téléchargés), pour aller plus vite | P02 |
| certificat | *certificate* | carte d'identité numérique d'un serveur, qui permet au navigateur de vérifier une connexion `https` | P01 |
| cgroups | *control groups* | mécanisme du noyau Linux qui mesure et limite les ressources (mémoire, CPU) d'un groupe de processus | P03 |
| clé privée, clé publique | *private key, public key* | paire de clés SSH : la privée reste sur ton ordinateur, la publique va sur le serveur (`authorized_keys`) | P01 |
| clone | *clone* | nouvelle VM créée à partir d'un modèle ; complet (copie indépendante) ou lié (partage le disque du modèle) | P01 |
| cloud-init | — | programme qui configure une image cloud au premier démarrage (utilisateur, clé SSH, réseau) | P01 |
| code de sortie | *exit code* | nombre renvoyé par un programme qui se termine : 0 pour un succès, autre chose pour un échec (`echo $?`) | P01 |
| commit de fusion | *merge commit* | commit à deux parents créé par `git merge` pour réunir deux branches | P02 |
| conflit | *merge conflict* | situation où deux branches ont modifié les mêmes lignes : git s'arrête et demande de choisir | P02 |
| conteneur | *container* | groupe de programmes isolé qui partage le noyau de la machine hôte (LXC, Docker) ; pour Docker, lancé à partir d'une image (P03 §1) | P01 |
| contexte de build | *build context* | dossier envoyé au moteur de construction par `docker build` ; `COPY` ne copie que depuis lui | P03 |
| contrat | *contract* | ce qu'une fonction promet : entrées acceptées, sortie, comportement dans les cas particuliers ; ici, écrit dans la docstring | P00 |
| couche | *layer* | ensemble de fichiers ajoutés ou modifiés par une instruction d'un Dockerfile ; une image est une pile de couches | P03 |
| couverture | *coverage* | part des lignes du code exécutées par les tests ; montre le code jamais testé, ne prouve pas qu'il est juste | P02 |
| CVE | *Common Vulnerabilities and Exposures* | faille de sécurité publiée, avec un identifiant (`CVE-2026-…`) et une gravité (LOW à CRITICAL) | P03 |
| démon | *daemon* | programme qui tourne en permanence en arrière-plan, comme `dockerd` | P03 |
| DHCP | — | attribution automatique d'une adresse IP par la box (*Dynamic Host Configuration Protocol*) | P01 |
| digest | — | empreinte (`sha256:…`) du contenu exact d'une image ; contrairement à une étiquette, il ne change jamais | P03 |
| DNS | — | service qui traduit un nom (`github.com`) en adresse IP (*Domain Name System*) | P01 |
| Docker Compose | — | outil qui décrit et lance plusieurs conteneurs (services, volumes, réseaux, secrets) à partir d'un fichier `compose.yaml` | P03 |
| Docker Engine | — | logiciel qui construit et exécute les conteneurs sur Linux : le démon `dockerd`, le client `docker`, containerd et runc | P03 |
| Docker Hub | — | registre public par défaut de Docker (`docker.io`), où vivent les images officielles | P03 |
| Dockerfile | — | fichier texte qui décrit, instruction par instruction, la construction d'une image | P03 |
| `.dockerignore` | — | fichier qui liste ce que `docker build` ne doit pas envoyer dans le contexte de build | P03 |
| docstring | — | chaîne de documentation placée au début d'une fonction ; dans le workbook, elle donne le contrat du kata | P00 |
| droits | *permissions* | lecture `r`, écriture `w`, exécution `x`, pour le propriétaire, le groupe et les autres (`chmod`, `chown`) | P01 |
| environnement virtuel | *virtual environment* | dossier (`.venv/`) qui contient une version de Python et les bibliothèques d'un projet, isolées du reste de la machine ; uv le gère (P02 §2) | P01 |
| étiquette (d'image) | *tag* | nom lisible et mobile d'une version d'image (`python:3.13-slim`) ; l'éditeur peut la déplacer | P03 |
| fail2ban | — | service qui bannit temporairement une adresse après plusieurs échecs de connexion | P01 |
| fichier de verrouillage | *lock file* | fichier (`uv.lock`) qui fixe les versions exactes de toutes les dépendances, indirectes comprises | P02 |
| fixture | — | fonction pytest qui prépare ce dont un test a besoin (`tmp_path`, `capsys`, `monkeypatch`) ; le test la reçoit en paramètre | P02 |
| formateur | *formatter* | outil qui réécrit la mise en page du code selon un style fixe (`ruff format`) | P02 |
| forme exec | *exec form* | commande écrite comme un tableau JSON (`CMD ["python", "app.py"]`), lancée sans shell intermédiaire | P03 |
| GitHub Actions | — | système d'intégration continue de GitHub : des workflows YAML dans `.github/workflows/` | P02 |
| handler | — | dans `logging`, l'objet qui décide où vont les messages (stderr, un fichier) | P02 |
| healthcheck | — | commande qui dit si un conteneur est en bonne santé ; Compose peut attendre qu'un service soit `healthy` | P03 |
| hook git | *git hook* | script lancé automatiquement par git à un moment donné, par exemple avant un commit | P02 |
| hyperviseur | *hypervisor* | logiciel qui partage le matériel d'un ordinateur entre plusieurs machines virtuelles (Proxmox VE, KVM) | P01 |
| image (Docker) | *image* | modèle en lecture seule d'un conteneur : une pile de couches et une configuration | P03 |
| image cloud | *cloud image* | disque virtuel où le système est déjà installé, configuré au premier démarrage par cloud-init | P01 |
| intégration continue | *continuous integration, CI* | installation, contrôles et tests relancés automatiquement à chaque modification poussée | P02 |
| joker | *wildcard* | caractère qui remplace d'autres caractères dans un nom : `*.csv` désigne tous les fichiers en `.csv` | P01 |
| journal (systemd) | *journal* | messages des services, lus avec `journalctl` | P01 |
| kata | — | fonction à écrire d'après son contrat, vérifiée par des tests automatiques (le mot vient des arts martiaux) | P00 |
| layout `src/` | *src layout* | rangement du paquet dans `src/` : il n'est importable qu'une fois le projet installé, comme chez un utilisateur | P02 |
| linter | — | outil qui lit le code sans l'exécuter et signale les erreurs probables (`ruff check`) | P02 |
| localhost | — | nom de l'adresse `127.0.0.1`, qui désigne la machine elle-même | P01 |
| logger | — | objet de `logging` qui produit les messages d'un module, avec un niveau (`DEBUG` à `CRITICAL`) | P02 |
| LXC | *Linux Containers* | conteneur qui imite un système Linux complet, proposé par Proxmox | P01 |
| machine virtuelle (VM) | *virtual machine* | ordinateur simulé par un hyperviseur, avec son propre noyau et son propre système | P01 |
| matrice | *matrix* | dans GitHub Actions, le même job lancé avec plusieurs valeurs (plusieurs versions de Python) | P02 |
| merge | — | fusion de deux branches par un commit de fusion ; l'histoire réelle est conservée | P02 |
| modèle (de VM) | *template* | VM figée qui sert de point de départ ; on la clone, on ne la démarre plus | P01 |
| `mon_travail/` | — | le seul dossier où l'apprenant écrit ; Claude n'y écrit jamais | P00 |
| monter (un disque) | *to mount* | rattacher un disque à un dossier (`/data`) ; `/etc/fstab` liste les montages du démarrage | P01 |
| mutant | *mutant* | copie du code avec un petit bug volontaire ; un bon jeu de tests doit échouer sur chaque mutant (*mutation testing*) | P02 |
| NAT | *Network Address Translation* | traduction par la box des adresses privées en son adresse publique ; bloque les connexions entrantes non demandées | P01 |
| niveau x86-64 | *x86-64 microarchitecture level* | palier commun à Intel et AMD : v2 (SSE4.2), v3 (AVX2), v4 (AVX-512) | P01 |
| normalisation min-max | *min-max scaling* | transformation linéaire qui ramène des valeurs entre 0 et 1 : $(v - \min) / (\max - \min)$ | P00 |
| noyau | *kernel* | cœur du système d'exploitation, qui gère le matériel | P01 |
| NVIDIA Container Toolkit | — | logiciel installé sur l'hôte qui donne aux conteneurs l'accès au GPU (`docker run --gpus all`) | P03 |
| OOM kill | *out of memory kill* | arrêt d'un processus par le noyau quand il dépasse sa limite de mémoire (code de sortie 137) | P03 |
| oracle | *oracle* | implémentation de confiance (NumPy, scikit-learn, PyTorch…) à laquelle un test compare le résultat d'un code | P00 |
| paquet installable | *installable package* | projet qui déclare dans `pyproject.toml` comment l'installer ; une fois installé, il s'importe de partout | P02 |
| pare-feu | *firewall* | filtre des connexions entrantes ; `ufw` sur Ubuntu | P01 |
| passerelle | *gateway* | machine qui relie le réseau local à Internet (la box) | P01 |
| PATH | — | variable d'environnement qui liste les dossiers où le shell cherche les programmes | P01 |
| pipe | — | symbole `|` qui envoie la sortie d'une commande à l'entrée de la suivante | P01 |
| pont réseau | *bridge* | commutateur virtuel (`vmbr0`) qui relie les VM au réseau physique | P01 |
| port | *port* | numéro (1 à 65535) qui désigne un service sur une machine : 22 pour SSH, 8006 pour Proxmox | P01 |
| pre-commit | — | outil qui lance des contrôles (ruff, espaces, YAML) avant chaque commit, et refuse le commit s'ils échouent | P02 |
| processus | *process* | programme en cours d'exécution, identifié par son PID | P01 |
| publier un port | *publish a port* | relier un port de l'hôte à un port d'un conteneur (`-p 127.0.0.1:8000:8000`) | P03 |
| pull request | *PR, merge request* | page GitHub qui propose de fusionner une branche : modifications, CI, commentaires et approbation | P02 |
| `pyproject.toml` | — | fichier standard de configuration d'un projet Python : nom, dépendances, commande fournie, réglages des outils | P02 |
| rebase | — | rejouer les commits d'une branche par-dessus une autre ; historique linéaire, mais nouveaux commits | P02 |
| redirection de port locale | *local port forwarding* | tunnel SSH : un port de ton ordinateur est relié à un port de la machine distante (`LocalForward`) | P01 |
| registre (d'images) | *registry* | serveur qui stocke et distribue des images (Docker Hub, ghcr.io, `registry:3` sur ton homelab) | P03 |
| règle 3-2-1 | *3-2-1 rule* | 3 copies des données, sur 2 supports différents, dont 1 hors du lieu | P01 |
| réseau Docker | *Docker network* | réseau virtuel qui relie des conteneurs ; sur un réseau créé par l'utilisateur ou par Compose, ils se trouvent par leur nom | P03 |
| revue de code | *code review* | relecture d'une modification par un collègue avant sa fusion | P02 |
| runner | — | machine qui exécute les jobs de la CI (prêtée par GitHub, ou auto-hébergée) | P02 |
| sauvegarde | *backup* | copie complète d'une VM ou de données, sur un autre support (`vzdump` dans Proxmox) | P01 |
| scanner de vulnérabilités | *vulnerability scanner* | outil qui compare les paquets d'une image aux bases de CVE (Trivy) | P03 |
| secret (Compose) | — | fichier de l'hôte fourni à un service dans `/run/secrets/<nom>`, sans apparaître dans `compose.yaml` ni dans `docker inspect` | P03 |
| service | *service, daemon* | programme qui tourne en arrière-plan, géré par systemd (`systemctl`) | P01 |
| shell | — | programme qui lit et exécute les commandes tapées dans le terminal (`bash` sur Ubuntu) | P01 |
| signal | *signal* | message envoyé à un processus : SIGTERM (arrêt propre, `kill`), SIGKILL (arrêt immédiat, `kill -9`) | P01 |
| slim (image) | — | variante réduite d'une image officielle (`python:3.13-slim` : 178 Mo contre 1,61 Go) | P03 |
| snapshot | *snapshot* | état d'une VM à un instant, enregistré sur le même stockage, pour revenir en arrière | P01 |
| socket | — | point de communication entre programmes ; le client `docker` parle au démon par le fichier `/var/run/docker.sock` | P03 |
| squash | — | fusion qui combine tous les commits d'une pull request en un seul commit sur `main` | P02 |
| SSH | *Secure Shell* | protocole et outil pour ouvrir un terminal chiffré sur une machine distante | P01 |
| stdout, stderr | *standard output, standard error* | les deux sorties texte d'un programme : les résultats, et les messages (erreurs, avertissements) | P02 |
| stockage (Proxmox) | *storage* | emplacement déclaré dans Proxmox pour les disques, images ou sauvegardes (Directory, LVM-Thin, ZFS) | P01 |
| stub | *stub* | fichier de départ d'un kata : signatures et docstrings, corps remplacé par `raise NotImplementedError` | P00 |
| sudo | — | préfixe qui exécute une commande avec les droits d'administrateur | P01 |
| surface d'attaque | *attack surface* | ensemble des points d'entrée possibles pour un attaquant ; sécuriser, c'est la réduire | P01 |
| `sys.path` | — | liste des dossiers où Python cherche les modules à importer ; son premier élément dépend de la façon de lancer Python | P02 |
| test | *test* | fonction `test_…` qui appelle un code et vérifie son résultat ; `pytest` les trouve et les lance | P00 |
| thread | *thread* | fil d'instructions exécuté par un cœur ; chaque cœur du Xeon E-2378G en exécute deux (16 threads pour 8 cœurs) | P01 |
| tmux | — | gestionnaire de sessions de terminal qui survivent à la déconnexion | P01 |
| type de CPU | *CPU type* | réglage d'une VM qui fixe les instructions qu'elle voit (`host` : toutes) | P01 |
| uv | — | outil d'Astral qui installe Python, crée l'environnement et gère les dépendances d'un projet | P02 |
| variable d'environnement | *environment variable* | valeur nommée que les programmes lancés depuis un terminal peuvent lire (`$HOME`, `$PATH`) | P01 |
| vCPU | *virtual CPU* | cœur virtuel donné à une VM | P01 |
| vérificateur de types | *type checker* | outil qui contrôle les annotations de type avant l'exécution (mypy) | P02 |
| volume | — | stockage géré par Docker, nommé, qui survit aux conteneurs (`-v db-data:/var/lib/postgresql`) | P03 |
| VPN | *Virtual Private Network* | réseau privé chiffré entre des appareils distants (WireGuard, Tailscale) | P01 |
| workflow | — | fichier YAML de GitHub Actions qui décrit une automatisation : événements, jobs, étapes | P02 |
