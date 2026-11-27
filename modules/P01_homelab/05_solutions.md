# P01 · Ton homelab — solutions

> Lis un corrigé **après** avoir vraiment essayé. Le code de référence des katas est dans `solutions/katas/`.

### P01.1 — VM, LXC ou Docker ?

a) **(A) VM** : Windows a son propre noyau, il ne peut pas partager celui de Linux.
b) **(C) Docker** : on livre **une application** et toutes ses dépendances, qui tournera à l'identique partout où Docker est installé (module P03).
c) **(A) VM** : Docker s'installe simplement dans une VM, alors qu'il demande des réglages délicats dans un conteneur LXC ; une VM pourra aussi recevoir un GPU plus tard.
d) **(B) LXC** : un petit service Linux, sans besoin de noyau à lui ; un conteneur LXC consomme bien moins de mémoire qu'une VM.
e) **Faux** : un conteneur Docker utilise le noyau de la machine hôte ; il n'emporte que les fichiers de l'application et de ses bibliothèques.

**Erreur fréquente** : croire qu'un conteneur est une « petite VM ». La différence est le noyau : une VM a le sien, un conteneur partage celui de l'hôte.

### P01.2 — Clé publique, clé privée

a) **Vrai** : la clé publique va sur le serveur (cloud-init l'écrit dans `~/.ssh/authorized_keys`).
b) **Faux** : la clé privée ne quitte jamais l'ordinateur où elle a été créée, et un e-mail n'est pas un canal sûr. On crée une **nouvelle paire** sur le nouvel ordinateur et on ajoute sa clé publique au serveur.
c) **Faux** : la clé publique permet seulement de **vérifier** ; sans la clé privée, impossible de résoudre le défi du serveur.
d) **Vrai** : SSH affiche `UNPROTECTED PRIVATE KEY FILE!` et ignore la clé si ses droits sont trop larges (`chmod 600` corrige).
e) **Faux** : `known_hosts`, sur **ton** ordinateur, contient les empreintes des **serveurs** déjà rencontrés. Les clés publiques des utilisateurs autorisés sont dans `~/.ssh/authorized_keys`, **sur le serveur**.

### P01.3 — Lire une adresse

a) `192.168.1.20` est l'adresse IP du serveur Proxmox ; `8006` est le port sur lequel écoute son interface web.
b) **Non** : avec `/24`, les machines du réseau ont toutes une adresse en `192.168.1.x`. `192.168.2.50` est sur un autre réseau : la VM ne pourrait parler ni à la box ni aux autres machines sans routeur entre les deux.
c) **Non, c'est voulu** : un service qui écoute sur `127.0.0.1` n'accepte que les connexions venues de la VM elle-même (et le pare-feu bloque de toute façon le port 8888). On y accède par le tunnel SSH.
d) **Non** : `192.168.1.50` est une adresse **privée**, qui n'existe que chez toi. Depuis Internet, on ne voit que l'adresse publique de la box, qui ne transmet rien vers la VM sans redirection de port (NAT). C'est une protection : garde-la.
e) (1) → **(C)** ; (2) → **(B)** : sur le réseau local, quand aucune machine ne répond à l'adresse, le système renvoie `No route to host` ; (3) → **(A)** (`dve` au lieu de `dev` : ni `~/.ssh/config` ni le DNS ne connaissent ce nom). Un `Connection timed out` signale plutôt un pare-feu qui ignore la demande sans répondre.

### P01.4 — Lire des droits Linux

a) Seul le propriétaire `ml` (`rw-------`). Une clé privée lisible par d'autres pourrait être copiée par eux : SSH refuse d'ailleurs de l'utiliser.
b) `alice` appartient au groupe `ml`, dont les droits sont `r-x` : elle peut **lire et exécuter** `backup.sh`, mais **pas le modifier** (pas de `w`).
c) C'est un **dossier** (*directory*). Ses droits `rwxr-xr-x` permettent à tous d'y entrer et d'en lister le contenu, mais seul `ml` peut y créer ou supprimer des fichiers.
d) **Non** : le fichier appartient à `root`, et les « autres » (dont `ml`) n'ont que `r--`. Il faut `sudo`.
e) **750** : `rwx` = 4 + 2 + 1 = 7, `r-x` = 4 + 1 = 5, `---` = 0.

### P01.5 — Processus, signaux et tmux

a) **D'abord `kill <PID>`** (SIGTERM) : le programme peut enregistrer un checkpoint, fermer ses fichiers, libérer le GPU. **Ensuite seulement `kill -9`** (SIGKILL) s'il ne s'arrête pas au bout de quelques secondes, car il est tué sans rien pouvoir enregistrer.
b) (1) Il s'arrête avec la session SSH (il reçoit un signal de fin quand le terminal disparaît). (2) Il continue : la session `tmux` vit sur le serveur ; `tmux attach` te la rend.
c) **Ctrl+B, puis D** (*detach*).
d) **`available`** : la mémoire réellement disponible, cache libérable compris.

### P01.6 — Snapshot ou sauvegarde ?

a) **Un snapshot** : instantané, et retour en arrière en un clic si la modification te bloque dehors.
b) **Seule la sauvegarde** sur le HDD : le snapshot est sur le même stockage que la VM (le NVMe) et disparaît avec lui.
c) Un snapshot garde toutes les modifications faites depuis sa création : il grossit avec le temps, consomme l'espace du stockage et ralentit un peu les écritures. C'est un outil de court terme.
d) **3 copies, 2 supports, 1 hors site.** À la fin du lab : 2 copies (la VM et sa sauvegarde), sur 2 supports (NVMe et HDD), **dans le même lieu**. Le « 2 » est satisfait ; il manque le « 3 » (une troisième copie) et le « 1 » (hors du lieu) : une copie régulière des sauvegardes chez un proche, ou dans un stockage en ligne, chiffrée, règle les deux d'un coup.

### P01.7 — Créer la VM `dev`

Il n'y a pas de valeur unique : tes adresses et tes noms de stockage sont propres à ton réseau. Points de contrôle :
- `qm list` (dans le Shell du serveur) affiche `9000 ubuntu-2604-modele` (arrêté, c'est un modèle) et `101 dev` (`running`).
- Dans la VM : `nproc` → `12` ; `df -h /` → environ 97G ; `df -h /data` → environ 196G ; `lscpu | grep -o 'avx512[a-z0-9_]*' | sort -u` liste une dizaine d'extensions, dont `avx512f`, `avx512bw`, `avx512vl` et `avx512_vnni`.
- `python 00_setup/check_env.py` : ✅ partout, sauf ⚠️ pour Docker (module P03). La ligne `AVX-512` indique « présent (avec VNNI) ».

**Erreurs fréquentes** : un nom de stockage différent de `local-lvm` (`storage … does not exist`) ; une adresse IP déjà utilisée (la VM est injoignable ou « clignote ») ; avoir oublié **Regenerate Image** après avoir modifié l'onglet Cloud-Init (la VM garde l'ancienne configuration).

### P01.8 — SSH, VS Code et JupyterLab à distance

Le fichier `~/.ssh/config` attendu, sur ton ordinateur (adapte l'adresse) :

```text
Host dev
    HostName 192.168.1.50
    User ml
    Port 22
    IdentityFile ~/.ssh/id_ed25519

Host dev-jupyter
    HostName 192.168.1.50
    User ml
    IdentityFile ~/.ssh/id_ed25519
    LocalForward 8888 localhost:8888
```

Points de contrôle : `ssh dev` ouvre `ml@dev:~$` sans mot de passe (seulement la phrase de passe de la clé, si l'agent ne la garde pas) ; VS Code affiche `SSH: dev` en bas à gauche ; `http://127.0.0.1:8888/lab?token=…` ouvre JupyterLab tant que la session `ssh dev-jupyter` est ouverte ; `http://192.168.1.50:8888` ne répond pas.

**Erreurs fréquentes** : ouvrir l'adresse du tunnel sans session `ssh dev-jupyter` active (le navigateur affiche « connexion impossible » : le tunnel n'existe que pendant la session) ; mettre le `LocalForward` dans le bloc `dev` (chaque nouvelle session `ssh dev` ou VS Code essaie alors d'ouvrir le même port, d'où `Address already in use`).

### P01.9 — L'effet du type de CPU

**Référence mesurée** à la génération du module (machine de génération, un thread, mêmes matrices 2000 × 2000, variante forcée par `OPENBLAS_CORETYPE`) :

| Variante (`kernel`) | Instructions | GFLOP/s |
|---|---|---|
| `SkylakeX` | AVX-512 | 79,4 |
| `Nehalem` | SSE4.2 (niveau 2) | 18,4 |

Rapport : **environ 4,3**.

**Sur ta VM** (à valider sur ton homelab) : en `host`, NumPy choisit une variante AVX-512 (probablement `SkylakeX`) et utilise les 12 threads ; en `x86-64-v2-AES`, une variante plus ancienne, sans AVX (par exemple `Nehalem` ou `Prescott`), et `check_env.py` signale l'AVX-512 absent. Les GFLOP/s absolus dépendent du nombre de threads et de la fréquence du Xeon, mais le **rapport** devrait rester de l'ordre de 3 à 5.

🔮 Réponses attendues : (a) un `kernel` plus ancien ; (b) divisée par 3 ou plus.

**Pourquoi** : un produit de matrices est fait presque uniquement de multiplications et d'additions ; une instruction AVX-512 en traite 8 nombres de 64 bits à la fois, une instruction SSE seulement 2. S'y ajoutent les instructions FMA (*fused multiply-add*, une multiplication et une addition en une seule instruction), absentes du niveau 2.

### P01.10 — Durcir l'accès

Lignes clés attendues :

```text
passwordauthentication no
permitrootlogin without-password
pubkeyauthentication yes
```

`ufw status verbose` : `Status: active`, `Default: deny (incoming), allow (outgoing)` et une règle `22/tcp (OpenSSH) ALLOW IN Anywhere`. `fail2ban-client status sshd` : une prison (*jail*) `sshd` active, avec des compteurs `Currently failed` et `Currently banned`. `systemctl status unattended-upgrades` : `active (running)`.

**Pourquoi l'ordre compte** : `ufw enable` avant `ufw allow OpenSSH` bloquerait toutes les **nouvelles** connexions SSH. Ta session en cours survivrait (ufw laisse passer les connexions déjà établies), mais dès ta prochaine déconnexion, tu ne pourrais plus revenir que par la console de Proxmox. Le snapshot pris au début et la deuxième session de vérification sont tes filets de sécurité.

### P01.11 — Snapshot, restauration et sauvegarde

Points de contrôle : après le **Rollback**, `htop` fonctionne de nouveau (le fichier supprimé est revenu, comme tout le reste de la VM à l'instant du snapshot) ; la tâche de sauvegarde se termine par `TASK OK` ; le stockage de sauvegarde contient un fichier `vzdump-qemu-101-<date>-<heure>.vma.zst`, d'une taille de quelques Go (seuls les blocs réellement écrits sont copiés, puis compressés).

**À retenir** : un Rollback ramène **toute** la VM à l'instant du snapshot. Ce que tu as créé depuis est perdu ; c'est pourquoi on prend un snapshot juste avant l'opération risquée, pas la veille.

### P01.12 — Lire les jeux d'instructions du CPU

```python
def cpu_flags(cpuinfo: str) -> set[str]:
    for line in cpuinfo.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() == "flags":
            return set(value.split())
    raise ValueError("no 'flags' line in this cpuinfo (not an x86 Linux machine?)")


def x86_64_level(flags: set[str]) -> int:
    level = 1
    for candidate in (2, 3, 4):
        if not LEVEL_FLAGS[candidate] <= flags:
            break
        level = candidate
    return level
```

**Démarche** : `partition(":")` coupe au **premier** deux-points ; `key.strip()` retire les tabulations de remplissage ; `value.split()` sans argument découpe sur tous les espaces. Pour le niveau, on monte tant que **tous** les flags du niveau suivant sont présents (`<=` : « est inclus dans » pour des ensembles).

**Erreurs fréquentes** :
- chercher `"flags" in line` : la ligne `vmx flags : …` (présente sur les processeurs Intel récents) contient aussi « flags » ; le test `test_cpu_flags_ignores_other_keys_containing_flags` le vérifie ;
- renvoyer le plus haut niveau dont les flags sont présents, sans vérifier les niveaux inférieurs : les niveaux sont **cumulatifs** (test `levels-are-cumulative`).

**Variante** : sur ta VM en type `host`, `x86_64_level(cpu_flags(read_local_cpuinfo()))` renvoie 4 ; en `x86-64-v2-AES`, 2. C'est un contrôle utile au début d'un script de benchmark.

### P01.13 — Surveiller les disques avec `df`

```python
def parse_df(output: str) -> list[dict]:
    lines = output.splitlines()
    if not lines or not lines[0].startswith("Filesystem"):
        raise ValueError("not the output of `df -P`")
    entries = []
    for line in lines[1:]:
        if not line.strip():
            continue
        filesystem, size, used, available, capacity, mountpoint = line.split(maxsplit=5)
        entries.append(
            {
                "filesystem": filesystem,
                "size": int(size),
                "used": int(used),
                "available": int(available),
                "use_percent": None if capacity == "-" else int(capacity.rstrip("%")),
                "mountpoint": mountpoint,
            }
        )
    return entries


def full_filesystems(entries: list[dict], threshold: int = 90) -> list[str]:
    if not 0 <= threshold <= 100:
        raise ValueError(f"threshold must be between 0 and 100, got {threshold}")
    return [
        e["mountpoint"]
        for e in entries
        if e["use_percent"] is not None and e["use_percent"] >= threshold
    ]
```

**Démarche** : `split(maxsplit=5)` garde le point de montage entier, même avec des espaces (`/mnt/disque usb`). L'option `-P` de `df` garantit une ligne par système de fichiers (sans `-P`, un nom de périphérique trop long est renvoyé à la ligne) ; `-B1` donne les tailles en octets, plus faciles à comparer que `252G`.

**Erreurs fréquentes** : `line.split()` sans `maxsplit` (le point de montage est coupé en deux) ; `int("-")` sur la capacité d'un pseudo-système de fichiers (`ValueError: invalid literal for int()`).

**Variante** : un script lancé chaque heure par cron, qui appelle `full_filesystems(parse_df(run_df()), 90)` et envoie une alerte si la liste n'est pas vide. Au module P12, Prometheus fera ce travail de façon industrielle.

### P01.14 — Générer un bloc `~/.ssh/config`

```python
def ssh_config_block(
    alias, hostname, user, identity_file="~/.ssh/id_ed25519", port=22, local_forwards=None
) -> str:
    _check_word("alias", alias)
    if "*" in alias or "?" in alias:
        raise ValueError(...)
    _check_word("hostname", hostname)
    _check_word("user", user)
    _check_word("identity_file", identity_file)
    _check_port("port", port)
    lines = [
        f"Host {alias}",
        f"    HostName {hostname}",
        f"    User {user}",
        f"    Port {port}",
        f"    IdentityFile {identity_file}",
    ]
    for local_port, remote_host, remote_port in local_forwards or []:
        _check_port("local port", local_port)
        _check_word("remote host", remote_host)
        _check_port("remote port", remote_port)
        lines.append(f"    LocalForward {local_port} {remote_host}:{remote_port}")
    return "\n".join(lines) + "\n"
```

Avec deux fonctions d'aide (voir `solutions/katas/ssh_config.py`) : `_check_word` (chaîne non vide, sans espace, appliquée aussi à `identity_file`) et `_check_port` (entier de 1 à 65535, et pas un booléen : en Python, `True` est un entier qui vaut 1). Un chemin de clé avec un espace serait accepté par SSH entre guillemets ; le contrat le refuse pour rester simple.

**Pourquoi refuser `*` et `?` dans l'alias** : dans `~/.ssh/config`, `Host` accepte des **motifs** (`Host *.home.arpa` s'applique à toutes les machines de ce domaine). Un alias avec un joker ne désignerait pas un serveur précis.

**Erreur fréquente** : oublier le saut de ligne final, ou mettre une tabulation au lieu de quatre espaces. SSH accepterait les deux, mais le contrat est précis : quand plusieurs blocs sont collés à la suite, le saut de ligne final évite que la dernière ligne d'un bloc et le `Host` du suivant se retrouvent sur la même ligne.

### P01.15 — Le script de sauvegarde bogué

Le script corrigé (`solutions/katas/backup.sh`) :

```bash
#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: bash backup.sh SOURCE_DIR DEST_DIR" >&2
    exit 1
fi

SRC=$1
DEST=$2

if [[ ! -d "$SRC" ]]; then
    echo "error: '$SRC' is not an existing folder" >&2
    exit 1
fi

mkdir -p "$DEST"

NAME=$(basename "$SRC")
tar -czf "$DEST/$NAME.tar.gz" -C "$(dirname "$SRC")" "$NAME"
echo "Backup written to $DEST/$NAME.tar.gz"
```

Les quatre bugs du script d'origine :
1. **Variables sans guillemets** : avec `mes documents/projet IA`, bash découpe aux espaces ; `basename` reçoit trois arguments (d'où `basename: extra operand ‘IA’` sur la machine de génération ; le texte exact peut différer sur Ubuntu 26.04, qui utilise une nouvelle version des outils de base) et `tar` cherche des fichiers qui n'existent pas.
2. **Dossier de destination non créé** : `tar` ne crée pas les dossiers parents de l'archive (`Cannot open: No such file or directory`). `mkdir -p` crée le dossier et ses parents, sans erreur s'il existe déjà.
3. **Pas d'arrêt au premier échec** : sans `set -e`, le script continue après l'échec de `tar`, affiche « Backup written » et se termine avec le code de `echo`, donc 0. Pour un programme qui l'appelle (cron, un autre script), la sauvegarde a « réussi ».
4. **Pas de vérification de la source** : le contrat demande une erreur claire sur stderr et le code 1, sans archive créée. Avec `set -e` seul, `tar` échouerait aussi, mais avec un message moins clair et après avoir commencé à écrire l'archive.

**Variante** : ajoute la date au nom de l'archive (`NAME_$(date +%Y%m%d).tar.gz`) pour garder plusieurs versions, et un nettoyage des archives de plus de 30 jours (`find "$DEST" -name '*.tar.gz' -mtime +30 -delete`). Relis deux fois une commande `-delete` avant de la lancer.

### P01.16 — « VM ou conteneur ? » 💼

> « Une machine virtuelle émule un ordinateur complet : elle a son propre noyau, donc son propre système d'exploitation, et l'hyperviseur partage le matériel entre les VM. L'isolation est forte, mais une VM pèse plusieurs centaines de Mo de mémoire et démarre en dizaines de secondes. Un conteneur isole des processus en partageant le noyau de l'hôte : il démarre en moins d'une seconde, pèse peu, et emporte exactement les dépendances de l'application, ce qui le rend reproductible. Je choisis une VM pour une machine de travail, un autre système ou une isolation forte entre clients ; un conteneur pour livrer et déployer une application. En pratique, on combine les deux : chez moi, Docker tourne dans des VM Proxmox, comme dans le cloud. »

**Relances probables** : « Un conteneur est-il aussi sûr qu'une VM ? » (non : le noyau est partagé, une faille du noyau peut permettre de s'échapper d'un conteneur) ; « Qu'est-ce qu'un hyperviseur de type 1 ? » (il tourne directement sur le matériel, comme Proxmox/KVM ou VMware ESXi ; le type 2 tourne au-dessus d'un système, comme VirtualBox).

**Erreurs qui coûtent cher** : dire qu'un conteneur est « une VM légère » sans parler du noyau ; ne pas savoir que Docker sur Mac ou Windows tourne en fait dans une VM Linux.

### P01.17 — « Le serveur ne répond plus en SSH » 💼

> « Je procède de l'extérieur vers l'intérieur, en lisant précisément le message. D'abord le message de `ssh -v` : un `Could not resolve hostname` est un problème de nom ou de DNS ; un `No route to host`, une machine éteinte ou une mauvaise adresse ; un `Connection timed out`, le plus souvent un pare-feu qui ignore la demande ; un `Connection refused`, une machine qui répond mais sans service SSH ; un `Permission denied (publickey)`, un problème de clé ou d'utilisateur. Ensuite je vérifie que la machine est vivante (`ping`, la console de l'hyperviseur ou du cloud). Si elle l'est, j'entre par la console et je regarde `systemctl status ssh`, `journalctl -u ssh`, le pare-feu (`ufw status`), l'espace disque (`df -h` : un disque plein peut empêcher les connexions) et la mémoire. Une fois réparé, je cherche la cause : une mise à jour, une modification de configuration, un disque rempli par des logs ou des checkpoints. »

**Relances probables** : « Et si vous n'avez pas de console ? » (redémarrage par l'hyperviseur ou le fournisseur cloud, puis restauration d'un snapshot ou d'une sauvegarde si besoin) ; « Comment éviter que ça recommence ? » (surveillance de l'espace disque et des services, alertes : modules P12).

**Erreurs qui coûtent cher** : redémarrer au hasard sans avoir lu le message ; désactiver le pare-feu « pour voir » sur une machine exposée.

### P01.18 — « Comment sécurises-tu un serveur ? » 💼

> « Je réduis la surface d'attaque. Un : accès SSH par clé uniquement, connexion par mot de passe et connexion directe en root désactivées, et je vérifie la configuration effective avec `sshd -T`. Deux : un pare-feu qui refuse tout en entrée, sauf SSH et les ports réellement nécessaires. Trois : les mises à jour de sécurité automatiques, et fail2ban contre les tentatives répétées. Quatre : le moindre privilège : un utilisateur par personne, `sudo` seulement si nécessaire, chaque service n'écoute que sur l'adresse dont il a besoin (`127.0.0.1` pour un notebook, avec un tunnel). Cinq : pas de port d'administration exposé sur Internet, un VPN à la place. Et dès le départ, des sauvegardes testées, sur un autre support, parce que la sécurité, c'est aussi pouvoir se relever. Pour un modèle et des données, j'ajoute : aucun secret dans le code ni dans git, et des données sensibles chiffrées. »

**Relances probables** : « Pourquoi pas seulement changer le port SSH ? » (ça réduit le bruit des robots dans les journaux, mais ce n'est pas une protection : un scan trouve le port en quelques secondes) ; « Qu'est-ce que fail2ban ne protège pas ? » (une clé volée, une faille dans un service).

**Erreurs qui coûtent cher** : oublier les sauvegardes ; proposer d'exposer Jupyter « avec un mot de passe » sur Internet.
