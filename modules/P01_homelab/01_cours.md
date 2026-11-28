# P01 · Ton homelab : Proxmox, Linux et accès distant — fiche de cours

| | |
|---|---|
| **Durée** | 10 h : lecture 2 h, lab 5 h, exercices et katas 3 h |
| **Métiers** | tous (ML engineer, research engineer, robotique) |
| **Quand** | pendant le chapitre 0A de workbookIA, dès que tu as lu §100.1.3 (le terminal). **Les katas P01.12 à P01.15 se font plus tard**, après 0A et juste après P00 : ils demandent du Python et l'outil de tests présenté en P00 |
| **Prérequis** | workbookIA 0A §100.1.3 (dossier courant, chemins, `pwd`, `ls`, `cd`) ; ton serveur Proxmox installé et accessible sur ton réseau |
| **Matériel** | 🖥️ ton serveur Proxmox, ton ordinateur personnel (Windows, macOS ou Linux) |

## Ce que tu sauras faire

1. **Expliquer** la différence entre une machine virtuelle, un conteneur LXC et un conteneur Docker, et choisir l'un des trois.
2. **Créer** une VM Ubuntu sur Proxmox à partir d'une image cloud, avec cloud-init, un modèle et un clone.
3. **Choisir** le type de CPU d'une VM et **mesurer** son effet sur un calcul NumPy.
4. **Te connecter** à un serveur par clé SSH, lui donner un nom court, ouvrir un tunnel, y travailler depuis VS Code et JupyterLab.
5. **Utiliser** les commandes Linux de base d'un ingénieur : fichiers et droits, paquets, processus, ressources, journaux, services, `tmux`.
6. **Sécuriser** un serveur (clé SSH, pare-feu, fail2ban, mises à jour, VPN) et **protéger** ses données (snapshot, sauvegarde, règle 3-2-1).
7. **Écrire et corriger** un petit script bash robuste (guillemets, codes de sortie, `set -euo pipefail`).

## L'essentiel en 10 lignes

1. Un **hyperviseur** comme Proxmox découpe un serveur en **machines virtuelles** (VM) indépendantes, chacune avec son propre système.
2. Une **image cloud** est un disque Ubuntu déjà installé ; **cloud-init** le configure au premier démarrage (utilisateur, clé SSH, adresse IP).
3. On fabrique un **modèle** une fois, puis on le **clone** pour chaque nouvelle VM.
4. Le **type de CPU** d'une VM décide des instructions qu'elle voit : avec `host`, elle voit l'AVX-512 du Xeon, et les calculs numériques vont nettement plus vite qu'avec le type par défaut (tu mesureras l'écart).
5. Une machine sur le réseau a une **adresse IP** ; un service y écoute sur un **port** ; `127.0.0.1` (*localhost*) désigne la machine elle-même.
6. **SSH** ouvre un terminal sécurisé sur une machine distante ; on s'authentifie avec une **paire de clés** : la clé privée reste chez toi, la clé publique va sur le serveur.
7. `~/.ssh/config` donne un nom court aux serveurs (`ssh dev`) ; un **tunnel SSH** amène un service distant sur ton ordinateur sans l'exposer au réseau.
8. Sous Linux : `sudo` pour les droits d'administrateur, `apt` pour les logiciels, `systemctl` pour les services, `journalctl` pour les journaux, `tmux` pour les sessions qui survivent à la déconnexion.
9. Sécuriser, c'est réduire la **surface d'attaque** : clé SSH seulement, pare-feu, mises à jour automatiques, et **aucun port ouvert vers Internet** (un VPN à la place).
10. Un **snapshot** permet de revenir en arrière en un clic, mais vit sur le même disque ; seule une **sauvegarde** sur un autre disque protège d'une panne.

---

## §1 · Pourquoi un homelab

**Pourquoi.** Un ingénieur ML travaille rarement sur son ordinateur portable : il entraîne ses modèles sur des serveurs distants, sous Linux, souvent sans écran ni interface graphique. Il s'y connecte en SSH, y lance des conteneurs, y déploie des services. Ces gestes ne s'apprennent pas dans un notebook Colab.

Ton serveur Proxmox va te servir de **homelab** (laboratoire à la maison) : un vrai petit centre de calcul, où tu peux tout essayer, tout casser et tout reconstruire. Le Xeon E-2378G a 8 **cœurs** physiques, et chacun exécute deux **threads** (deux fils d'instructions en parallèle) : le système voit donc 16 processeurs logiques. Avec ses 128 Go de mémoire, il suffit largement pour entraîner des modèles sur CPU, faire tourner plusieurs machines à la fois et simuler une infrastructure d'entreprise.

> 💡 **Intuition** — Pense à un immeuble. Le serveur est le bâtiment ; Proxmox, le gestionnaire qui découpe les étages en appartements ; chaque VM, un appartement avec sa porte, ses clés et ses meubles. L'analogie s'arrête là : ici, tu peux photographier un appartement (un snapshot) et le remettre exactement dans cet état plus tard.

**Ce que tu construis dans ce module** (et ce que les modules suivants y ajouteront) :

```mermaid
flowchart TB
    subgraph PVE["Serveur Proxmox (Xeon E-2378G, 128 Go)"]
        DEV["VM dev — P01<br/>développement, entraînement sur CPU, notebooks"]
        SRV["VM services — P03, P04, P05, P12<br/>registre, Garage (S3), MLflow, PostgreSQL, Grafana"]
        W["VM worker-1 et worker-2 — P10, P12<br/>entraînement distribué, Kubernetes"]
    end
    PC["Ton ordinateur<br/>VS Code, navigateur"] -- SSH --> DEV
    PVE --- D1[("NVMe 2 To : disques des VM")]
    PVE --- D2[("SSD 2 To : données")]
    PVE --- D3[("HDD 2 To : sauvegardes")]
```

> 🏭 **En entreprise** — Le même schéma existe partout : un hyperviseur (VMware, Proxmox, ou le cloud d'AWS, de Google ou d'Azure, qui sont d'immenses hyperviseurs), des VM pour les services, des machines de calcul, des sauvegardes séparées. Un recruteur qui voit dans ton portfolio le schéma de ton homelab sait que tu as manipulé un vrai système.

*Exercices : P01.7.*

## §2 · La virtualisation : hyperviseur, machine virtuelle, conteneur

**Pourquoi.** Un serveur physique a un seul système d'exploitation. Si tu y installes tout (tes expériences, une base de données, un serveur web), une erreur dans l'un peut casser les autres, et tu ne peux pas revenir en arrière. La virtualisation isole chaque usage dans sa propre « machine ».

> 📖 **Définition** — Un **hyperviseur** est un logiciel qui partage le matériel d'un ordinateur (processeur, mémoire, disques, réseau) entre plusieurs **machines virtuelles** (VM, *virtual machines*). Chaque VM croit être un ordinateur complet : elle a son propre **noyau** (*kernel*, le cœur du système d'exploitation, qui gère le matériel) et son propre système. Proxmox VE est un hyperviseur basé sur Linux, sur **KVM** (*Kernel-based Virtual Machine*, la virtualisation intégrée au noyau Linux) et sur **QEMU** (le logiciel qui simule le matériel de chaque VM : disques, carte réseau…).

Il existe une forme plus légère d'isolation : le **conteneur**.

> 📖 **Définition** — Un **conteneur** isole un groupe de programmes **sans** lui donner de noyau à lui : tous les conteneurs d'une machine partagent le noyau de l'hôte. Le noyau leur fait croire qu'ils sont seuls (leurs propres fichiers, processus et réseau). C'est plus léger et plus rapide à démarrer qu'une VM, mais un peu moins isolé.

```mermaid
flowchart TB
    subgraph A["Machines virtuelles"]
        direction TB
        a1["Appli A"] --> k1["Noyau Linux de la VM 1"]
        a2["Appli B"] --> k2["Noyau Linux de la VM 2"]
        k1 --> h1["Hyperviseur (Proxmox, KVM)"]
        k2 --> h1
        h1 --> m1["Matériel"]
    end
    subgraph B["Conteneurs"]
        direction TB
        c1["Appli A"] --> k3["Noyau de l'hôte (partagé)"]
        c2["Appli B"] --> k3
        k3 --> m2["Matériel"]
    end
```

Proxmox propose deux types de « machines » : des VM et des **conteneurs LXC** (*Linux Containers*, des conteneurs qui imitent un système Linux complet, avec ses services). Et tu rencontreras au module P03 les **conteneurs Docker**, qui emballent **une application** et ses dépendances.

| | VM (Proxmox) | Conteneur LXC (Proxmox) | Conteneur Docker (module P03) |
|---|---|---|---|
| Noyau | le sien | celui de l'hôte | celui de l'hôte |
| Ce qu'il contient | un système complet | un système Linux complet, sans noyau | une application et ses dépendances |
| Démarrage | dizaines de secondes | quelques secondes | moins d'une seconde |
| Isolation | forte | moyenne | moyenne |
| Usage typique | une machine de travail, un système différent (Windows), Docker à l'intérieur | un petit service Linux léger | livrer et déployer une application |

**Pourquoi une VM pour `dev`** : tu y installeras Docker (module P03), et Docker fonctionne simplement dans une VM, alors qu'il demande des réglages délicats dans un conteneur LXC. La VM peut aussi recevoir un jour une carte graphique entière (le *passthrough*).

> ⚠️ **Piège : confondre les trois** — « Conteneur » ne veut pas toujours dire Docker. Dans Proxmox, « Create CT » crée un conteneur LXC, pas un conteneur Docker. Dans ce module, tu ne crées que des VM.

> 🏭 **En entreprise** — Le schéma le plus courant : des VM (souvent dans le cloud), et dans ces VM des conteneurs Docker orchestrés par Kubernetes (module P12). Savoir à quel niveau on se trouve est indispensable pour déboguer.

*Exercices : P01.1, P01.16.*

## §3 · Proxmox VE : interface, stockages, réseau

**L'interface web.** Proxmox s'administre depuis un navigateur, à l'adresse `https://<adresse du serveur>:8006` (adresse et port : §5). Le panneau de gauche montre l'arbre : **Datacenter** (l'ensemble), ton **nœud** (*node*, le serveur physique), puis ses VM, ses conteneurs et ses stockages. Le bouton **Shell** d'un nœud ouvre un terminal connecté en `root` (l'administrateur de Linux, qui a tous les droits) **sur le serveur lui-même** : c'est là que tu lanceras les commandes `qm` (gestion des VM) et `pvesm` (gestion des stockages).

> 🕰️ **Mise à jour** — La branche actuelle de Proxmox est la 9 (sortie en août 2025, sur Debian 13) ; la version 9.2 date de mai 2026. Ce module utilise des fonctions présentes depuis la version 8 : une version 8 convient aussi.

**Les stockages.** Proxmox range les disques des VM, les images et les sauvegardes dans des **stockages** (*storages*). Un stockage a un **type** (comment il est organisé) et un **contenu autorisé** (ce qu'on peut y mettre).

| Type | Comment ça marche | Contenu typique |
|---|---|---|
| **Directory** | un simple dossier sur un disque déjà formaté | images ISO et cloud, sauvegardes |
| **LVM-Thin** | un « réservoir » de disque découpé en volumes qui ne consomment que l'espace réellement écrit (*thin provisioning*, allocation à la demande) ; permet les snapshots | disques de VM |
| **ZFS** | un système de fichiers avancé (sommes de contrôle, compression, miroirs) ; permet les snapshots | disques de VM, conteneurs |

Une installation standard crée `local` (Directory, pour les images et les sauvegardes) et `local-lvm` (LVM-Thin, pour les disques des VM) sur le disque d'installation, ici le NVMe. Le lab t'aide à placer les données sur le SSD et les sauvegardes sur le HDD.

> 💡 **Intuition : l'allocation à la demande** — Un disque de 100 Gio sur LVM-Thin ressemble à un carnet de 100 pages dont on n'imprime que les pages écrites. Tant que la VM n'a écrit que 5 Gio, le stockage n'en consomme que 5. Attention : si toutes les VM remplissent leurs disques en même temps, le réservoir peut déborder ; Proxmox affiche son remplissage dans **Summary**.

**Le réseau.** Proxmox crée un **pont** (*bridge*) nommé `vmbr0` : un commutateur réseau virtuel (un commutateur, ou *switch*, est le boîtier qui relie plusieurs appareils d'un même réseau ; ta box en contient un), relié à la carte réseau physique. Une VM branchée sur `vmbr0` est sur ton réseau domestique comme n'importe quel ordinateur : ta box la voit, et elle reçoit une adresse du même réseau.

**Snapshots et sauvegardes.** Proxmox sait photographier une VM à un instant (snapshot) et la copier entièrement ailleurs (sauvegarde, outil `vzdump`). La différence est essentielle ; elle est expliquée en §9.

*Exercices : P01.6, P01.7, P01.11.*

## §4 · Créer une VM à partir d'une image cloud

### Image ISO ou image cloud

**Pourquoi.** Installer Ubuntu à partir d'une image ISO (le DVD d'installation) demande de répondre à une vingtaine d'écrans. Pour créer des serveurs souvent et toujours de la même façon, on part d'une **image cloud**.

> 📖 **Définition** — Une **image cloud** est un disque virtuel sur lequel Ubuntu est **déjà installé**, sans utilisateur ni réglage personnel. Au premier démarrage, le programme **cloud-init** lit une petite configuration fournie par l'hyperviseur (nom d'utilisateur, clé SSH, adresse IP, paquets à installer) et l'applique. C'est exactement ainsi que démarrent les serveurs chez AWS, Google Cloud ou Azure.

Dans Proxmox, cette configuration se règle dans l'onglet **Cloud-Init** de la VM ; Proxmox l'écrit sur un petit lecteur virtuel que cloud-init lit au démarrage.

> 🕰️ **Mise à jour** — Ubuntu 26.04 LTS (« Resolute Raccoon ») est sortie en avril 2026. **LTS** (*Long Term Support*) signifie cinq ans de mises à jour de sécurité : c'est la version à choisir pour un serveur. Ses images cloud se trouvent sur `cloud-images.ubuntu.com/releases/resolute/`.

### Modèle et clone

> 📖 **Définition** — Un **modèle** (*template*) est une VM figée, qu'on ne démarre plus et qui sert de point de départ. **Cloner** un modèle crée une nouvelle VM à partir de lui. Un **clone complet** (*full clone*) copie tout le disque ; un **clone lié** (*linked clone*) partage le disque du modèle et n'enregistre que les différences (plus rapide, mais dépendant du modèle).

Tu crées le modèle une fois (étape C du lab) ; la VM `dev`, puis plus tard `services`, `worker-1` et `worker-2`, en seront des clones.

### Les ressources d'une VM

- **vCPU** (*virtual CPU*) : un cœur virtuel. Proxmox répartit les vCPU de toutes les VM sur les 16 threads du Xeon. On peut donner au total plus de vCPU qu'il n'y a de threads (*overcommit*, surallocation) : ça marche tant que les VM ne calculent pas toutes en même temps.
- **Mémoire** : réservée à la VM quand elle tourne. Ne donne pas au total plus que la mémoire physique, moins quelques Go pour Proxmox.
- **Les unités** : 1 Go (gigaoctet) = 10⁹ octets ; 1 Gio (gibioctet) = 1024³ octets, soit environ 7 % de plus. Proxmox et Linux comptent en Gio, même quand ils écrivent `G` ou `Gi` (`df -h`, `free -h`) ; les fabricants de disques comptent en Go. C'est pourquoi un disque vendu « 2 To » apparaît comme environ 1,8 Tio.
- **Disques** : on peut en ajouter plusieurs ; la VM `dev` en a deux, le système (NVMe) et les données (SSD).

### Le type de CPU : ce que la VM a le droit de voir

**Pourquoi.** Un processeur sait exécuter des **jeux d'instructions** : des familles d'opérations de base. Les plus récents ajoutent des instructions **vectorielles**, qui traitent plusieurs nombres d'un coup : SSE (4 nombres à virgule de 32 bits à la fois), AVX2 (8), **AVX-512** (16). Le Xeon E-2378G possède l'AVX-512 ; c'est un atout précieux pour le calcul numérique sur CPU.

> 💡 **Intuition** — Additionner deux listes de 16 nombres : sans instruction vectorielle, 16 additions l'une après l'autre ; avec l'AVX-512, une seule instruction fait les 16. Les bibliothèques de calcul (NumPy, PyTorch, ONNX Runtime) détectent au démarrage les instructions disponibles et choisissent leur code le plus rapide.

Une VM ne voit que les instructions que l'hyperviseur lui **expose**. Proxmox propose des **types de CPU** : soit des modèles génériques, définis par des **niveaux** communs à Intel et AMD, soit `host`, qui expose tout.

| Niveau | Ajoute (principalement) | Exemples de processeurs |
|---|---|---|
| x86-64-v1 | le socle 64 bits (SSE2) | tous |
| x86-64-v2 | SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT | depuis 2009 environ |
| x86-64-v3 | AVX, AVX2, FMA | depuis 2013 environ (Intel Haswell) |
| x86-64-v4 | AVX-512 (plusieurs extensions) | Xeon depuis 2017, dont le E-2378G |

> 📖 **Définition** — Le **type de CPU** d'une VM fixe les instructions qu'elle voit. **Par défaut, l'interface web de Proxmox choisit `x86-64-v2-AES`** (le niveau 2, plus les instructions AES de chiffrement) : la VM ne voit **ni l'AVX2 ni l'AVX-512**. (En ligne de commande, `qm create` sans option `--cpu` choisit `kvm64`, encore plus limité.) Le type **`host`** expose toutes les instructions du vrai processeur.

Pourquoi ce défaut ? Pour la **migration à chaud** : dans un groupe de serveurs aux processeurs différents, une VM au type générique peut passer d'un serveur à l'autre sans s'arrêter. Avec un seul serveur, ce besoin n'existe pas : choisis `host`.

**Ce que ça change.** NumPy confie ses calculs de matrices à une bibliothèque, OpenBLAS, qui contient plusieurs variantes de son code (des *kernels*), une par famille de processeurs, et choisit au démarrage la plus rapide parmi celles que le CPU visible permet. Une VM au type par défaut le prive de ses meilleures variantes. L'écart est important : tu le mesureras toi-même à l'étape G du lab, en GFLOP/s (milliards d'opérations à virgule par seconde), avec une prédiction à faire avant ; la mesure de référence est dans la solution de P01.9.

> ⚠️ **Piège : un calcul étonnamment lent dans une VM** — Symptôme : `lscpu | grep avx512` n'affiche rien, ou `python 00_setup/check_env.py` signale l'AVX-512 absent. Cause : type de CPU par défaut. Remède : arrête la VM, `qm set <n°> --cpu host`, redémarre.

> 🏭 **En entreprise** — Les instances de calcul du cloud exposent le type « host » de leur processeur ; un ingénieur vérifie quand même les jeux d'instructions (`lscpu`) avant de comparer des performances entre deux machines. Le kata P01.12 te fait écrire ce contrôle.

*Exercices : P01.7, P01.9, P01.12.*

## §5 · Le réseau minimal

**Pourquoi.** Pour te connecter à ta VM, configurer son adresse, ouvrir un tunnel ou comprendre un message « Connection refused », il faut cinq notions de réseau.

**L'adresse IP.** Chaque machine d'un réseau a une **adresse IP** (*Internet Protocol*), par exemple `192.168.1.50` : quatre nombres de 0 à 255. Le suffixe **`/24`** (le **préfixe**) dit quelle partie désigne le réseau : avec `/24`, les trois premiers nombres (`192.168.1`) sont communs à toutes les machines de ton réseau domestique, et le dernier identifie la machine. Les adresses en `192.168.x.x` et `10.x.x.x` sont **privées** : elles n'existent que chez toi.

**La passerelle et le NAT.** Ta box est la **passerelle** (*gateway*) : la machine qui relie ton réseau privé à Internet. Elle traduit les adresses privées en son unique adresse publique (le **NAT**, *Network Address Translation*). Conséquence importante : depuis Internet, personne ne peut joindre ta VM, sauf si tu crées dans ta box une **redirection de port**. Ne le fais jamais pour ton homelab (§9).

**DHCP ou adresse statique.** Une machine reçoit son adresse soit automatiquement de la box (**DHCP**, *Dynamic Host Configuration Protocol* ; l'adresse peut changer), soit fixée à la main (**statique**). Un serveur prend une adresse statique : tu veux toujours le retrouver au même endroit. Choisis-la hors de la plage que la box distribue, pour éviter qu'elle la donne aussi à un autre appareil.

**Le DNS.** Le **DNS** (*Domain Name System*) traduit un nom (`github.com`) en adresse IP. Ta VM utilise celui de ta box ou celui que Proxmox lui indique.

**Le port.** Une adresse IP désigne une machine ; un **port** (un numéro de 1 à 65535) désigne un **service** sur cette machine. SSH écoute sur le port 22, l'interface de Proxmox sur 8006, JupyterLab sur 8888. On écrit `192.168.1.20:8006`.

> 💡 **Intuition** — L'adresse IP est l'adresse d'un immeuble, le port le numéro d'un appartement. Un service qui « écoute sur le port 8888 » est un habitant qui attend qu'on sonne à l'appartement 8888.

**`localhost`.** L'adresse spéciale **`127.0.0.1`**, ou le nom **`localhost`**, désigne **la machine elle-même**. Un service qui écoute sur `127.0.0.1` n'est joignable que depuis cette machine : c'est le réglage le plus sûr, que tu utiliseras pour JupyterLab, avec un tunnel SSH pour y accéder (§6).

**Le pare-feu.** Un **pare-feu** (*firewall*) filtre les connexions entrantes : il bloque tout ce qui n'est pas explicitement autorisé. Sur Ubuntu, `ufw` (*Uncomplicated Firewall*) le configure simplement.

| Message d'erreur | Ce qu'il veut dire |
|---|---|
| `Connection refused` | la machine répond, mais aucun service n'écoute sur ce port (service arrêté, mauvais port) |
| `Connection timed out` | rien ne répond pendant un long moment : le plus souvent, un pare-feu qui ignore la demande (c'est ce que fait `ufw` par défaut), ou une adresse hors de ton réseau |
| `No route to host` | sur ton réseau local, aucune machine ne répond à cette adresse : VM éteinte, adresse erronée ou déjà libre |
| `Could not resolve hostname` | le nom n'a pas pu être traduit en adresse (faute de frappe, DNS, entrée absente de `~/.ssh/config`) |

*Exercices : P01.3, P01.17.*

## §6 · SSH : se connecter à un serveur, avec des clés

**Pourquoi.** Tu vas passer des centaines d'heures dans des terminaux distants. **SSH** (*Secure Shell*) ouvre un terminal sur une machine distante à travers une connexion **chiffrée** : personne sur le réseau ne peut lire ni modifier ce qui passe.

SSH fonctionne en **client et serveur** : le **serveur SSH** (`sshd`, un service qui écoute sur le port 22) tourne sur la VM ; le **client** (`ssh`) tourne sur ton ordinateur. Windows 10 et 11, macOS et Linux ont tous un client intégré.

### Mot de passe ou clé

Un mot de passe peut être deviné, volé ou réutilisé ailleurs. Les serveurs s'authentifient donc par **paire de clés**.

> 📖 **Définition** — Une **paire de clés** est formée d'une **clé privée**, que tu gardes secrète sur ton ordinateur, et d'une **clé publique**, qu'on peut donner à n'importe qui. Ce que la clé privée signe, la clé publique permet de le vérifier, mais la clé publique ne permet pas de retrouver la clé privée. Le serveur garde ta clé publique dans `~/.ssh/authorized_keys` ; à la connexion, il te pose un défi que seule ta clé privée sait résoudre.

> 💡 **Intuition** — La clé publique est un cadenas ouvert que tu distribues : n'importe quel serveur peut le poser sur sa porte. La clé privée est la seule clé qui l'ouvre ; elle ne quitte jamais ta poche. L'analogie s'arrête là : en vrai, rien de secret ne circule sur le réseau, même pas la clé privée.

`ssh-keygen -t ed25519` crée la paire (étape B du lab). Les deux fichiers n'ont pas les mêmes droits (sortie réelle, machine de génération) :

```text
-rw------- 1 root root 399 Nov 27 22:50 id_ed25519
-rw-r--r-- 1 root root  89 Nov 27 22:50 id_ed25519.pub
```

La clé privée (`id_ed25519`) n'est lisible que par son propriétaire (`rw-------`, détail en §7) ; SSH refuse de l'utiliser si d'autres utilisateurs peuvent la lire. La clé publique (`.pub`) est une seule ligne, qui commence par `ssh-ed25519 AAAAC3Nza…`.

Une **phrase de passe** chiffre la clé privée sur ton disque ; l'**agent SSH** la garde déverrouillée pendant ta session, pour que tu ne la retapes pas à chaque connexion.

### Reconnaître le serveur : `known_hosts`

La clé prouve **qui tu es** au serveur. Dans l'autre sens, le serveur a aussi une clé, et ton client retient son **empreinte** (*fingerprint*) dans `~/.ssh/known_hosts` à la première connexion. Si l'empreinte change un jour, SSH affiche un grand avertissement `REMOTE HOST IDENTIFICATION HAS CHANGED!` et refuse de se connecter : ce peut être une attaque (quelqu'un se fait passer pour ton serveur), ou simplement une VM recréée à la même adresse.

> ⚠️ **Piège : l'avertissement après une réinstallation** — Si tu as **toi-même** recréé la VM à la même adresse, efface l'ancienne empreinte avec `ssh-keygen -R 192.168.1.50`, puis reconnecte-toi. Sinon, ne passe pas outre : demande-toi pourquoi la clé a changé.

### `~/.ssh/config` : un nom court pour chaque serveur

Le fichier `~/.ssh/config`, sur ton ordinateur, associe un **alias** à tous les réglages d'une connexion :

```text
Host dev
    HostName 192.168.1.50
    User ml
    Port 22
    IdentityFile ~/.ssh/id_ed25519
```

`ssh dev` remplace alors `ssh -i ~/.ssh/id_ed25519 -p 22 ml@192.168.1.50`. VS Code, `scp` et `rsync` lisent le même fichier. Le kata P01.14 te fait générer ces blocs ; son test vérifie le résultat avec `ssh -G`, qui affiche la configuration telle que le vrai client la comprend.

### Le tunnel SSH

**Pourquoi.** JupyterLab, MLflow ou Grafana tournent dans la VM et s'affichent dans un navigateur. Les exposer sur le réseau serait risqué. Un **tunnel** les amène sur ton ordinateur, à travers la connexion SSH chiffrée.

> 📖 **Définition** — Une **redirection de port locale** (*local port forwarding*), `LocalForward 8888 localhost:8888` dans `~/.ssh/config` ou `ssh -L 8888:localhost:8888 dev` en ligne de commande, fait que tout ce que ton navigateur envoie à `127.0.0.1:8888` **sur ton ordinateur** est transporté par SSH jusqu'à la VM, et remis à `localhost:8888` **dans la VM**.

```mermaid
sequenceDiagram
    participant N as Navigateur (ton ordinateur)
    participant C as Client SSH (ton ordinateur)
    participant S as Serveur SSH (VM dev)
    participant J as JupyterLab (VM dev, 127.0.0.1:8888)
    N->>C: http://127.0.0.1:8888
    C->>S: même requête, chiffrée, dans la connexion SSH (port 22)
    S->>J: remise à localhost:8888 dans la VM
    J-->>N: la page revient par le même chemin
```

Le tunnel ne vit que tant que la session SSH est ouverte.

### Copier des fichiers

- `scp fichier.csv dev:/data/` copie un fichier vers la VM (`dev:` désigne la VM d'après ton `~/.ssh/config`) ; `scp dev:/data/res.csv .` le rapatrie.
- `rsync -av dossier/ dev:/data/dossier/` synchronise un dossier : il ne recopie que ce qui a changé (`-a` garde les droits et les dates, `-v` affiche les fichiers copiés). C'est l'outil des gros transferts et des sauvegardes. Il est installé sur macOS et Linux, pas sur Windows : utilise `scp` depuis Windows, ou `rsync` depuis la VM.

> 🏭 **En entreprise** — Les clés SSH sont personnelles : une par personne et par ordinateur, jamais partagées. On les révoque en retirant la ligne de `authorized_keys`. Un recruteur peut te demander : « Comment te connectes-tu à une machine distante, et comment accèdes-tu à un service qui tourne dessus ? ». La réponse attendue : SSH par clé, et un tunnel.

*Exercices : P01.2, P01.8, P01.14, P01.17.*

## §7 · Linux pour l'ingénieur

> 🔗 **Pont** — workbookIA 0A §100.1.3 a présenté le terminal : dossier courant, chemins, `pwd`, `ls`, `cd`. Ici, tu passes à l'administration d'une machine Linux.

### L'arborescence

Sous Linux, tout part de la **racine** `/` (pas de `C:` ni de `D:`). Les dossiers à connaître :

| Dossier | Contenu |
|---|---|
| `/home/ml` (raccourci `~`) | ton dossier personnel |
| `/etc` | la configuration du système (`/etc/fstab`, `/etc/ssh/…`) |
| `/var/log` | les journaux texte |
| `/tmp` | les fichiers temporaires, effacés au redémarrage |
| `/usr/bin` | les programmes |
| `/data` | ton disque de données (créé à l'étape F du lab) |

Un disque n'apparaît pas sous une lettre : il est **monté** dans un dossier. Le fichier `/etc/fstab` liste les disques à monter au démarrage ; `lsblk` affiche les disques et leurs points de montage.

### Le shell en quelques gestes

Le **shell** est le programme qui lit tes commandes dans le terminal (sur Ubuntu, `bash`). Au-delà de `pwd`, `ls` et `cd`, voici les gestes que le lab utilise.

| Commande | Ce qu'elle fait |
|---|---|
| `ls -a` | liste aussi les fichiers **cachés** (ceux dont le nom commence par un point, comme `.ssh`) |
| `cat fichier` | affiche le contenu d'un fichier texte |
| `less fichier` | l'affiche page par page (flèches pour défiler, `q` pour quitter) |
| `nano fichier` | l'ouvre dans un éditeur de texte simple : **Ctrl+O** puis **Entrée** pour enregistrer, **Ctrl+X** pour quitter |
| `echo texte` | écrit le texte |
| `mkdir -p a/b` | crée un dossier, et ses parents si besoin (`-p` : pas d'erreur s'il existe déjà) |
| `cp source destination` | copie un fichier (`cp -r` pour un dossier) |
| `mv source destination` | déplace ou renomme |
| `rm fichier` | ⚠️ supprime, **sans corbeille** ni confirmation ; `rm -r` supprime un dossier entier. Relis toujours la commande avant d'appuyer sur Entrée |
| `commande --help`, `man commande` | l'aide d'une commande (`man` : le manuel complet ; `q` pour quitter) |

Et quelques symboles :
- **`a | b`** (le *pipe*) envoie la sortie de `a` à l'entrée de `b`. Exemple : `lscpu | grep avx512` ne garde, de la description du processeur, que les lignes qui contiennent `avx512` (`grep motif` filtre les lignes qui contiennent le motif ; `-c` les compte, `-i` ignore les majuscules, `-o` n'affiche que la partie qui correspond).
- **`a && b`** lance `b` seulement si `a` a réussi.
- **`*`** est un **joker** : `ls *.csv` liste tous les fichiers dont le nom finit par `.csv`.
- **`commande &`** lance la commande en arrière-plan et rend aussitôt la main.
- **`\`** en fin de ligne : la commande continue à la ligne suivante (aucun espace après).
- **`$NOM`** lit une **variable d'environnement** : une valeur nommée, que les programmes lancés depuis ce terminal peuvent lire. `$HOME` contient ton dossier personnel ; `$PATH`, la liste des dossiers où le shell cherche les programmes. `source fichier` exécute un fichier de commandes **dans le terminal courant** (par exemple pour mettre à jour le PATH ou activer un environnement Python).

### Utilisateurs, `sudo` et droits

Chaque fichier appartient à un **utilisateur** et à un **groupe**. L'utilisateur `root` a tous les droits. On ne travaille jamais en `root` au quotidien : on préfixe par **`sudo`** les seules commandes qui en ont besoin (*superuser do*). En général, `sudo` demande ton mot de passe ; mais sur une VM créée par cloud-init, l'utilisateur principal peut l'utiliser **sans mot de passe** (l'étape facultative H7 du lab le change).

`ls -l` affiche les droits (sortie réelle, machine de génération) :

```text
-rw-r--r-- 1 root root   2792 Nov 19 19:58 /etc/passwd
-rw-r----- 1 root shadow 1365 Nov 19 19:58 /etc/shadow
```

Le premier bloc se lit ainsi : un caractère pour le type (`-` fichier, `d` dossier), puis trois groupes de trois droits, pour le **propriétaire**, le **groupe** et **les autres** : `r` lire, `w` écrire, `x` exécuter (pour un dossier : y entrer). `/etc/passwd` (la liste des comptes) est lisible par tous ; `/etc/shadow` (les mots de passe chiffrés) seulement par `root` et le groupe `shadow`.

On change les droits avec `chmod` (`chmod 600 ~/.ssh/id_ed25519` : lecture et écriture pour le propriétaire seulement ; chaque chiffre additionne r = 4, w = 2, x = 1) et le propriétaire avec `chown` (`sudo chown ml:ml /data`).

### Les logiciels : `apt`

Ubuntu installe ses logiciels depuis des **dépôts** de paquets officiels, avec **`apt`** :

```bash
sudo apt update                 # met à jour la LISTE des paquets disponibles
sudo apt full-upgrade -y        # installe toutes les mises à jour
sudo apt install -y htop tmux   # installe des logiciels
apt list --installed | grep tmux   # vérifie qu'un paquet est installé
```

### Processus et signaux

Un programme en cours d'exécution est un **processus**, identifié par un numéro, le **PID**. `ps` les liste, `htop` les affiche en temps réel (mémoire, CPU par cœur ; `q` pour quitter).

On arrête un processus en lui envoyant un **signal** :
- `Ctrl+C` dans le terminal envoie `SIGINT` (« interromps-toi ») au programme en cours ;
- `kill <PID>` envoie `SIGTERM` (signal 15) : « termine-toi proprement » ; le programme peut enregistrer son travail avant de s'arrêter ;
- `kill -9 <PID>` envoie `SIGKILL` : le noyau tue le processus immédiatement, sans lui laisser le temps de rien enregistrer. À n'utiliser qu'en dernier recours.

Exemple réel (machine de génération) : un processus `sleep 300` (qui attend 300 secondes) lancé en arrière-plan avec `sleep 300 &`, affiché par `ps -o pid,user,stat,etime,cmd -p <PID>` (`-o` choisit les colonnes : numéro, utilisateur, état, durée écoulée, commande), puis arrêté par `kill -15 <PID>` :

```text
  PID USER     STAT     ELAPSED CMD
  676 root     S          00:00 sleep 300
[1]+  Terminated              sleep 300
```

### Les ressources de la machine

```bash
nproc          # nombre de cœurs vus
free -h        # mémoire (-h : unités lisibles, Gi = gibioctets)
df -h          # espace disque par point de montage
du -sh /data/* # taille de chaque élément d'un dossier (-s : un total par élément ; * : tous les éléments)
lscpu          # le processeur : modèle, cœurs, jeux d'instructions (ligne Flags)
```

Sortie réelle de `free -h` et `df -h /` sur la machine de génération (une petite VM de 2 cœurs et 8 Go ; ta VM `dev` affichera environ 47 Gi) :

```text
               total        used        free      shared  buff/cache   available
Mem:           7.8Gi       375Mi       7.5Gi        12Mi       200Mi       7.5Gi
Swap:             0B          0B          0B

Filesystem      Size  Used Avail Use% Mounted on
/dev/vda        252G   13G   30G  31% /
```

Sur cette machine de génération, `Used` et `Avail` n'atteignent pas `Size`, parce que l'hébergeur limite l'espace disponible ; sur ta VM, leur somme sera proche de la taille (ext4 réserve environ 5 % du disque à `root`).

La colonne à regarder dans `free` est **`available`** (la mémoire réellement disponible), pas `free` : Linux utilise la mémoire inoccupée comme cache (`buff/cache`), et la rend dès qu'un programme en a besoin. Le kata P01.13 te fait lire la sortie de `df` dans un programme, pour surveiller les disques automatiquement.

> ⚠️ **Piège : le disque plein** — Un disque plein fait échouer des programmes de façon étrange (`No space left on device`, un entraînement qui s'arrête au moment de sauvegarder). Réflexe : `df -h`, puis `du -sh * | sort -h` dans le dossier suspect.

### Les services : `systemd` et `journalctl`

Un **service** est un programme qui tourne en arrière-plan, démarré automatiquement : le serveur SSH, le pare-feu, plus tard Docker. Ubuntu les gère avec **systemd**, et sa commande `systemctl` :

```bash
systemctl status ssh             # état du service (active (running), inactive, failed)
sudo systemctl restart ssh       # le redémarrer
sudo systemctl enable --now fail2ban   # le démarrer maintenant ET à chaque démarrage
```

Les messages des services vont dans le **journal** de systemd, que lit `journalctl` : `journalctl -u ssh --since "1 hour ago"` affiche les messages du service SSH de la dernière heure ; `-f` les suit en direct.

Un utilisateur peut aussi avoir **ses propres services** (`systemctl --user …`), sans droits d'administrateur : c'est ainsi que tu lanceras JupyterLab (étape J du lab).

### `tmux` : une session qui survit à la déconnexion

**Pourquoi.** Si tu lances un entraînement de trois heures dans un terminal SSH et que ta connexion coupe, le programme s'arrête avec elle. **`tmux`** crée une session de terminal qui continue de tourner sur le serveur, même quand tu te déconnectes.

```bash
tmux new -s entrainement    # crée une session nommée « entrainement »
# … lance ton programme, puis détache-toi : Ctrl+B, puis D
tmux ls                     # liste les sessions
tmux attach -t entrainement # te rattache à la session, le programme a continué
```

### Un script bash robuste

Un **script bash** est un fichier texte qui enchaîne des commandes ; la première ligne, `#!/usr/bin/env bash` (le *shebang*), dit quel programme doit l'exécuter. On le lance avec `bash script.sh arg1 arg2` ; dans le script, `$1` et `$2` sont les arguments, et `$#` leur nombre.

Les constructions de base :

```bash
#!/usr/bin/env bash
SRC=$1                      # une variable : NOM=valeur, SANS espace autour du =
NAME=$(basename "$SRC")     # $(commande) est remplacé par ce que la commande affiche
if [[ ! -d "$SRC" ]]; then  # [[ -d X ]] : X est-il un dossier ? ! : « non »
    echo "erreur : $SRC n'est pas un dossier" >&2
    exit 1
fi
mkdir -p "/tmp/sauvegardes"
tar -czf "/tmp/sauvegardes/$NAME.tar.gz" -C "$(dirname "$SRC")" "$NAME"
```

- `basename /home/ml/projet` affiche `projet` (le dernier élément du chemin) ; `dirname /home/ml/projet` affiche `/home/ml` (tout le reste).
- `tar -czf archive.tar.gz -C dossier_parent nom` crée (`-c`) une archive compressée (`-z`, format gzip) dans le fichier donné (`-f`), après s'être placé dans `dossier_parent` (`-C`) : l'archive contient alors `nom/…` et pas le chemin complet.

Trois règles évitent la plupart des bugs :

1. **Toujours des guillemets autour des variables** : `"$SRC"`, pas `$SRC`. Sans guillemets, bash découpe la valeur aux espaces : un chemin `mes documents/projet` devient deux arguments, `mes` et `documents/projet`.
2. **Arrêter au premier échec** : par défaut, bash continue après une commande qui échoue. `set -euo pipefail` en tête de script l'arrête à la première erreur (`-e`), refuse les variables non définies (`-u`) et fait échouer un enchaînement `a | b` si `a` échoue (`-o pipefail`).
3. **Signaler les erreurs** : un programme qui échoue écrit un message sur la **sortie d'erreur** (*stderr* : `echo "erreur : …" >&2`) et se termine avec un **code de sortie** différent de 0 (`exit 1`). Le code 0 signifie « succès » : un script de sauvegarde qui finit à 0 alors qu'il n'a rien sauvegardé est le pire des bugs, car personne ne s'en aperçoit.

`echo $?` affiche le code de sortie de la dernière commande.

> 🏭 **En entreprise** — Les scripts d'exploitation (sauvegardes, déploiements) tournent souvent sans surveillance, la nuit. Les trois règles ci-dessus sont le minimum exigé dans une revue de code. Le kata P01.15 te fait corriger un script qui les viole toutes.

*Exercices : P01.4, P01.5, P01.7, P01.13, P01.15, P01.17.*

## §8 · Travailler à distance : VS Code et JupyterLab

**VS Code Remote-SSH.** L'extension **Remote - SSH** de Visual Studio Code ouvre un dossier **de la VM** dans l'éditeur de ton ordinateur. À la première connexion, VS Code installe dans la VM un petit serveur (*VS Code Server*) : l'interface tourne sur ton ordinateur, mais les fichiers, le terminal, Python et les extensions de langage tournent dans la VM. Tu profites donc des 12 cœurs et des 48 Go de la VM avec le confort de ton éditeur.

**JupyterLab derrière un tunnel.** Pour les notebooks, JupyterLab tourne **dans la VM** comme un service, à l'écoute de `127.0.0.1:8888` seulement, et tu y accèdes par le tunnel SSH (§6). Deux protections s'ajoutent : rien n'écoute sur le réseau, et JupyterLab exige un **jeton** (*token*), une longue chaîne aléatoire qui joue le rôle de mot de passe.

> ⚠️ **Piège : `--ip=0.0.0.0`** — Beaucoup de tutoriels lancent Jupyter avec `--ip=0.0.0.0` (« écoute sur toutes les adresses ») pour y accéder directement. Un notebook exécute n'importe quel code : quiconque y accède contrôle la machine. Garde `127.0.0.1` et le tunnel.

**Où tourne le code ?** C'est la question à te poser en permanence : dans un terminal VS Code connecté, dans un notebook servi par la VM, le code tourne **dans la VM**. Un fichier enregistré « sur le bureau » de ton ordinateur n'existe pas dans la VM, et inversement ; `scp` et `rsync` font le pont.

*Exercices : P01.8.*

## §9 · Sécurité et sauvegardes

### Réduire la surface d'attaque

> 📖 **Définition** — La **surface d'attaque** est l'ensemble des portes par lesquelles un attaquant pourrait entrer : services qui écoutent, comptes, mots de passe, logiciels pas à jour. Sécuriser, c'est d'abord la **réduire**.

Ton homelab est derrière ta box (NAT, §5) : par défaut, rien n'est joignable depuis Internet. Les règles qui le gardent ainsi :

1. **Aucune redirection de port** vers le homelab dans ta box : ni 22, ni 8006, ni 8888.
2. **SSH par clé uniquement**, connexion par mot de passe désactivée (les images cloud d'Ubuntu le font déjà ; le lab te le fait **vérifier**).
3. **Un pare-feu** dans chaque VM (`ufw`) : tout est refusé, sauf ce que tu autorises explicitement (SSH).
4. **fail2ban** : il lit les journaux et bannit pour un temps une adresse qui accumule les échecs de connexion. Il limite les attaques qui essaient des milliers de mots de passe (*force brute*).
5. **Les mises à jour de sécurité automatiques** (`unattended-upgrades`, actif par défaut sur Ubuntu Server) : la plupart des intrusions exploitent des failles déjà corrigées, sur des machines pas à jour.
6. **La double authentification** (2FA, *two-factor authentication*) sur l'interface de Proxmox : un mot de passe volé ne suffit plus.
7. **Le moindre privilège** : travailler en utilisateur normal, `sudo` seulement quand c'est nécessaire ; chaque service n'écoute que sur l'adresse dont il a besoin.

**Accéder au homelab depuis l'extérieur.** N'ouvre pas de port : installe un **VPN** (*Virtual Private Network*), qui relie tes appareils par un tunnel chiffré, comme s'ils étaient sur le même réseau. **WireGuard** est le protocole moderne de référence ; **Tailscale** est un service qui le configure pour toi (offre personnelle gratuite). Le lab en fait une étape facultative.

> ⚠️ **Piège : se bloquer dehors** — Activer le pare-feu sans avoir autorisé SSH, ou désactiver les mots de passe sans avoir vérifié la clé, coupe ta seule porte d'entrée. Réflexes : prendre un snapshot avant, garder une session ouverte pendant les changements, vérifier depuis une **deuxième** session. En dernier recours, la console de Proxmox (`qm terminal` ou **Console** dans l'interface) te permet d'entrer avec le mot de passe de l'utilisateur, sans passer par le réseau.

### Snapshot ou sauvegarde

| | Snapshot | Sauvegarde (`vzdump`) |
|---|---|---|
| Ce que c'est | l'état de la VM à un instant, enregistré **sur le même stockage** | une copie complète de la VM, écrite dans un fichier, **sur un autre stockage** |
| Durée | instantané | quelques minutes (selon la taille) |
| Revenir en arrière | **Rollback** en un clic | restaurer le fichier (**Restore**) |
| Protège d'une erreur de manipulation | oui | oui |
| Protège d'une panne du disque | **non** (le snapshot meurt avec le disque) | oui, si elle est sur un autre disque |
| Usage | avant une opération risquée, pour quelques heures ou jours | régulièrement, de façon planifiée, avec une **rétention** (garder les 4 dernières, par exemple) |

> 📖 **Définition** — La **règle 3-2-1** : **3** copies des données (l'original et deux sauvegardes), sur **2** supports différents, dont **1** hors du lieu (chez un proche, dans un stockage en ligne chiffré). À la fin du lab, ton homelab a 2 copies (la VM et sa sauvegarde) sur 2 supports (NVMe et HDD), au même endroit : il manque une troisième copie, hors de chez toi, qui protège d'un incendie ou d'un vol.

> 🏭 **En entreprise** — « Une sauvegarde qu'on n'a jamais restaurée n'est pas une sauvegarde. » Les équipes testent la restauration régulièrement. Fais-le une fois : restaure ta sauvegarde de `dev` sous un autre numéro de VM, **débranche sa carte réseau avant de la démarrer** (**Hardware → Network Device → Edit → Disconnect** : sinon, elle prendrait la même adresse IP que `dev`), vérifie qu'elle démarre (par la **Console**), puis supprime-la.

*Exercices : P01.6, P01.10, P01.11, P01.18.*

## §10 · Installer le workbook sur la VM

La VM `dev` devient ton poste de travail pour tout le workbook. L'étape F du lab y installe :

- **`uv`**, l'outil qui installe Python et crée des environnements virtuels. Un **environnement virtuel** est un dossier (`.venv/`) qui contient une version de Python et les bibliothèques d'un projet, isolées du reste de la machine. Le module P02 l'explique en détail ; pour l'instant, retiens les deux commandes : `uv venv --python 3.13 .venv` (créer) et `source .venv/bin/activate` (activer, à refaire dans chaque nouveau terminal).
- **Le dépôt du workbook**, avec `git clone` (workbookIA 0A §100.11.1 détaillera git).
- **Les dépendances** : `uv pip install -r requirements.txt`.
- **La vérification** : `python 00_setup/check_env.py`, qui affiche ✅, ⚠️ ou ❌ pour Python, les paquets, les outils, l'AVX-512, la mémoire et le disque.

Le module P00, que tu feras après le chapitre 0A, te présentera la routine du workbook (`start_module.py`, les tests, `mon_travail/`). Le lab de P01 utilise déjà `start_module.py P01` pour copier son kit dans `mon_travail/P01_homelab/lab/`.

*Exercices : P01.7.*

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| `storage 'local-lvm' does not exist` | ton stockage de disques porte un autre nom | `pvesm status`, puis le bon nom dans la commande |
| Calcul lent, pas d'AVX-512 dans `lscpu` | type de CPU par défaut (`x86-64-v2-AES`) | VM arrêtée, `qm set <n°> --cpu host` |
| `Permission denied (publickey)` | la clé publique n'est pas sur le serveur, ou mauvais utilisateur, ou mauvaise clé | vérifier l'onglet Cloud-Init, `User`, `IdentityFile` ; `ssh -v dev` détaille l'échange |
| `REMOTE HOST IDENTIFICATION HAS CHANGED!` | la VM a été recréée à la même adresse (ou une attaque) | si c'est toi : `ssh-keygen -R <adresse>` |
| `Connection refused` / `timed out` | service arrêté, mauvais port / mauvaise adresse, VM éteinte, pare-feu | §5 : lire le message, vérifier `systemctl status ssh` depuis la console |
| Bloqué dehors après une modification de sécurité | pare-feu sans règle SSH, mots de passe désactivés sans clé valide | console Proxmox, ou rollback du snapshot |
| `No space left on device` | disque plein | `df -h`, `du -sh * \| sort -h` |
| Un entraînement s'arrête quand la connexion coupe | lancé directement dans la session SSH | le lancer dans `tmux` |
| Un script bash échoue avec des chemins contenant des espaces | variables sans guillemets | `"$VAR"` partout |

## Auto-évaluation

- [ ] Je sais dire quand choisir une VM, un conteneur LXC ou un conteneur Docker.
- [ ] Je sais créer une VM à partir d'une image cloud, avec un modèle et cloud-init.
- [ ] Je sais vérifier quelles instructions voit une VM, et pourquoi le type `host` compte pour le calcul.
- [ ] Je sais expliquer une adresse IP, un port, `localhost`, la passerelle et le NAT.
- [ ] Je sais créer une paire de clés, me connecter par `ssh dev` et ouvrir un tunnel.
- [ ] Je sais lire des droits `rwx`, suivre un service avec `systemctl` et `journalctl`, arrêter un processus proprement.
- [ ] Je sais expliquer la différence entre un snapshot et une sauvegarde, et la règle 3-2-1.
- [ ] Je sais écrire un script bash qui gère les espaces et signale ses erreurs.

## Pour aller plus loin

- [Documentation de Proxmox VE](https://pve.proxmox.com/pve-docs/) (en anglais), en particulier les chapitres *Qemu/KVM Virtual Machines* et *Cloud-Init Support*.
- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/) (MIT, en anglais) : leçons *The Shell*, *Shell Tools and Scripting* et *Command-line Environment* (tmux, SSH).
- [Documentation d'Ubuntu Server](https://documentation.ubuntu.com/server/) (en anglais) : sécurité, `ufw`, sauvegardes.
- [Documentation de cloud-init](https://cloudinit.readthedocs.io/) (en anglais) : tout ce qu'on peut configurer au premier démarrage.
