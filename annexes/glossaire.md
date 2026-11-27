# Glossaire

> Chaque terme y entre au module qui le définit (BIBLE §6). Format : terme retenu (*autre langue*) — définition courte — module.

| Terme | Autre langue | Définition | Module |
|---|---|---|---|
| adresse IP | *IP address* | numéro qui identifie une machine sur un réseau, par exemple `192.168.1.50` (IP : *Internet Protocol*) | P01 |
| agent SSH | *SSH agent* | programme qui garde une clé privée déverrouillée pendant la session, pour ne pas retaper sa phrase de passe | P01 |
| assert | — | instruction Python qui vérifie une condition et lève une `AssertionError` si elle est fausse ; c'est l'outil de base d'un test | P00 |
| AVX-512 | — | jeu d'instructions vectorielles d'Intel qui traite 16 nombres de 32 bits en une instruction ; présent sur le Xeon E-2378G | P01 |
| bilan des tests | *test summary* | résumé affiché à la fin de `pytest` : ✅ réussis, ❌ à corriger, ⏳ pas encore faits, 📂 sans copie | P00 |
| certificat | *certificate* | carte d'identité numérique d'un serveur, qui permet au navigateur de vérifier une connexion `https` | P01 |
| clé privée, clé publique | *private key, public key* | paire de clés SSH : la privée reste sur ton ordinateur, la publique va sur le serveur (`authorized_keys`) | P01 |
| clone | *clone* | nouvelle VM créée à partir d'un modèle ; complet (copie indépendante) ou lié (partage le disque du modèle) | P01 |
| cloud-init | — | programme qui configure une image cloud au premier démarrage (utilisateur, clé SSH, réseau) | P01 |
| code de sortie | *exit code* | nombre renvoyé par un programme qui se termine : 0 pour un succès, autre chose pour un échec (`echo $?`) | P01 |
| conteneur | *container* | groupe de programmes isolé qui partage le noyau de la machine hôte (LXC, Docker) | P01 |
| contrat | *contract* | ce qu'une fonction promet : entrées acceptées, sortie, comportement dans les cas particuliers ; ici, écrit dans la docstring | P00 |
| DHCP | — | attribution automatique d'une adresse IP par la box (*Dynamic Host Configuration Protocol*) | P01 |
| DNS | — | service qui traduit un nom (`github.com`) en adresse IP (*Domain Name System*) | P01 |
| docstring | — | chaîne de documentation placée au début d'une fonction ; dans le workbook, elle donne le contrat du kata | P00 |
| droits | *permissions* | lecture `r`, écriture `w`, exécution `x`, pour le propriétaire, le groupe et les autres (`chmod`, `chown`) | P01 |
| environnement virtuel | *virtual environment* | dossier (`.venv/`) qui contient une version de Python et les bibliothèques d'un projet, isolées du reste de la machine | P01 |
| fail2ban | — | service qui bannit temporairement une adresse après plusieurs échecs de connexion | P01 |
| hyperviseur | *hypervisor* | logiciel qui partage le matériel d'un ordinateur entre plusieurs machines virtuelles (Proxmox VE, KVM) | P01 |
| image cloud | *cloud image* | disque virtuel où le système est déjà installé, configuré au premier démarrage par cloud-init | P01 |
| joker | *wildcard* | caractère qui remplace d'autres caractères dans un nom : `*.csv` désigne tous les fichiers en `.csv` | P01 |
| journal (systemd) | *journal* | messages des services, lus avec `journalctl` | P01 |
| kata | — | fonction à écrire d'après son contrat, vérifiée par des tests automatiques (le mot vient des arts martiaux) | P00 |
| localhost | — | nom de l'adresse `127.0.0.1`, qui désigne la machine elle-même | P01 |
| LXC | *Linux Containers* | conteneur qui imite un système Linux complet, proposé par Proxmox | P01 |
| machine virtuelle (VM) | *virtual machine* | ordinateur simulé par un hyperviseur, avec son propre noyau et son propre système | P01 |
| modèle (de VM) | *template* | VM figée qui sert de point de départ ; on la clone, on ne la démarre plus | P01 |
| `mon_travail/` | — | le seul dossier où l'apprenant écrit ; Claude n'y écrit jamais | P00 |
| monter (un disque) | *to mount* | rattacher un disque à un dossier (`/data`) ; `/etc/fstab` liste les montages du démarrage | P01 |
| NAT | *Network Address Translation* | traduction par la box des adresses privées en son adresse publique ; bloque les connexions entrantes non demandées | P01 |
| niveau x86-64 | *x86-64 microarchitecture level* | palier commun à Intel et AMD : v2 (SSE4.2), v3 (AVX2), v4 (AVX-512) | P01 |
| normalisation min-max | *min-max scaling* | transformation linéaire qui ramène des valeurs entre 0 et 1 : $(v - \min) / (\max - \min)$ | P00 |
| noyau | *kernel* | cœur du système d'exploitation, qui gère le matériel | P01 |
| oracle | *oracle* | implémentation de confiance (NumPy, scikit-learn, PyTorch…) à laquelle un test compare le résultat d'un code | P00 |
| pare-feu | *firewall* | filtre des connexions entrantes ; `ufw` sur Ubuntu | P01 |
| passerelle | *gateway* | machine qui relie le réseau local à Internet (la box) | P01 |
| PATH | — | variable d'environnement qui liste les dossiers où le shell cherche les programmes | P01 |
| pipe | — | symbole `|` qui envoie la sortie d'une commande à l'entrée de la suivante | P01 |
| pont réseau | *bridge* | commutateur virtuel (`vmbr0`) qui relie les VM au réseau physique | P01 |
| port | *port* | numéro (1 à 65535) qui désigne un service sur une machine : 22 pour SSH, 8006 pour Proxmox | P01 |
| processus | *process* | programme en cours d'exécution, identifié par son PID | P01 |
| redirection de port locale | *local port forwarding* | tunnel SSH : un port de ton ordinateur est relié à un port de la machine distante (`LocalForward`) | P01 |
| règle 3-2-1 | *3-2-1 rule* | 3 copies des données, sur 2 supports différents, dont 1 hors du lieu | P01 |
| sauvegarde | *backup* | copie complète d'une VM ou de données, sur un autre support (`vzdump` dans Proxmox) | P01 |
| service | *service, daemon* | programme qui tourne en arrière-plan, géré par systemd (`systemctl`) | P01 |
| shell | — | programme qui lit et exécute les commandes tapées dans le terminal (`bash` sur Ubuntu) | P01 |
| signal | *signal* | message envoyé à un processus : SIGTERM (arrêt propre, `kill`), SIGKILL (arrêt immédiat, `kill -9`) | P01 |
| snapshot | *snapshot* | état d'une VM à un instant, enregistré sur le même stockage, pour revenir en arrière | P01 |
| SSH | *Secure Shell* | protocole et outil pour ouvrir un terminal chiffré sur une machine distante | P01 |
| stockage (Proxmox) | *storage* | emplacement déclaré dans Proxmox pour les disques, images ou sauvegardes (Directory, LVM-Thin, ZFS) | P01 |
| stub | *stub* | fichier de départ d'un kata : signatures et docstrings, corps remplacé par `raise NotImplementedError` | P00 |
| sudo | — | préfixe qui exécute une commande avec les droits d'administrateur | P01 |
| surface d'attaque | *attack surface* | ensemble des points d'entrée possibles pour un attaquant ; sécuriser, c'est la réduire | P01 |
| test | *test* | fonction `test_…` qui appelle un code et vérifie son résultat ; `pytest` les trouve et les lance | P00 |
| thread | *thread* | fil d'instructions exécuté par un cœur ; chaque cœur du Xeon E-2378G en exécute deux (16 threads pour 8 cœurs) | P01 |
| tmux | — | gestionnaire de sessions de terminal qui survivent à la déconnexion | P01 |
| type de CPU | *CPU type* | réglage d'une VM qui fixe les instructions qu'elle voit (`host` : toutes) | P01 |
| variable d'environnement | *environment variable* | valeur nommée que les programmes lancés depuis un terminal peuvent lire (`$HOME`, `$PATH`) | P01 |
| vCPU | *virtual CPU* | cœur virtuel donné à une VM | P01 |
| VPN | *Virtual Private Network* | réseau privé chiffré entre des appareils distants (WireGuard, Tailscale) | P01 |
