# P01 · Lab — monter ton homelab (exercices P01.7 à P01.11)

| | |
|---|---|
| **Machines** | ton serveur Proxmox (interface web et shell), ton ordinateur personnel, puis la VM `dev` que tu vas créer |
| **Durée** | 5 h environ, en plusieurs séances (chaque étape se termine sur un état stable) |
| **Ce qui change** | sur Proxmox : une image téléchargée, un modèle de VM et la VM `dev`, éventuellement deux stockages (étape A3), une tâche de sauvegarde, la double authentification de `root` ; dans la VM : un disque de données, un pare-feu, fail2ban, un service JupyterLab ; sur ton ordinateur : une clé SSH et un fichier `~/.ssh/config` |
| **Snapshot conseillé** | la VM n'existe pas encore au début ; à partir de l'étape H, un snapshot avant chaque modification de la sécurité |

> 🖥️ **Homelab** — Les valeurs de ce lab supposent un réseau domestique classique : le serveur Proxmox en `192.168.1.20`, la box en `192.168.1.1`, la VM `dev` en `192.168.1.50`, et un utilisateur `ml` dans la VM. **Remplace-les partout par les tiennes** (l'étape A te les fait trouver). Les noms de stockage (`local`, `local-lvm`, `ssd-data`, `hdd-backup`) sont aussi des exemples : tu utiliseras ceux de ton serveur.

> ⚠️ **Avant de commencer** — Ce lab ne touche à aucune VM ni à aucun disque existants, sauf l'étape A3, qui est **facultative** et **efface** un disque : lis-la en entier avant de lancer quoi que ce soit. **Colle les commandes une par une** et lis le résultat de chacune : si une commande affiche une erreur, arrête-toi et corrige avant de lancer la suivante.

> 📝 **Tes notes** — Ta feuille de réponses (`mon_travail/P01_homelab/06_mes_reponses.md`) n'existera qu'à l'étape F4, une fois le workbook installé sur la VM. D'ici là, note ce que le lab demande sur papier ou dans un fichier texte de ton ordinateur, et recopie-le ensuite.

```mermaid
flowchart LR
    PC["Ton ordinateur<br/>VS Code, clé SSH privée"] -- "SSH (port 22)" --> DEV
    PC -- "navigateur, https port 8006" --> PVE
    subgraph PVE["Serveur Proxmox 192.168.1.20"]
        DEV["VM dev 192.168.1.50<br/>Ubuntu 26.04, 12 vCPU, 48 Go"]
        TPL["Modèle 9000<br/>image cloud Ubuntu"]
        TPL -. clone .-> DEV
    end
    PVE --- NVMe[("NVMe : disques des VM")]
    PVE --- SSD[("SSD : /data de la VM dev")]
    PVE --- HDD[("HDD : sauvegardes")]
```

---

## Étape A · État des lieux de ton serveur (lecture seule, 15 min)

**A1. L'interface web.** Depuis ton ordinateur, ouvre `https://192.168.1.20:8006` (l'adresse de ton serveur, port 8006 ; le cours §5 explique adresses et ports). `https` signifie que la connexion est chiffrée ; pour le prouver, le serveur présente un **certificat**, une sorte de carte d'identité numérique. Le navigateur affiche un avertissement, parce que Proxmox a signé son certificat lui-même au lieu de le faire signer par une autorité reconnue : c'est normal chez toi, accepte-le pour cette adresse. Connecte-toi avec l'utilisateur `root` (l'administrateur de Linux, qui a tous les droits) et le mot de passe choisi à l'installation (royaume « Linux PAM »).

**Note** dans ta feuille de réponses (section P01.7) :
1. La **version** de Proxmox : en haut de l'interface, ou dans **Datacenter → ton nœud → Summary** (ligne « PVE Manager Version »). Au moment de l'écriture de ce module, la dernière version est la 9.2 (mai 2026). Une version 8.x fonctionne aussi pour ce lab.
2. Les **stockages** : panneau de gauche, sous ton nœud. Pour chacun, clique dessus et note son nom, son type et ce qu'il peut contenir (onglet **Summary**, ligne « Content »). Par exemple : `local` (Directory, ISO image et VZDump backup), `local-lvm` (LVM-Thin, Disk image et Container).

**A2. Le shell du serveur.** Clique sur ton nœud, puis sur **Shell** : un terminal s'ouvre dans le navigateur, connecté en `root` **sur le serveur lui-même**. Pour y coller une commande : **Ctrl+Maj+V**, ou clic droit puis **Coller**. (Tu peux aussi ouvrir un terminal sur ton ordinateur et taper `ssh root@192.168.1.20` : SSH est expliqué au cours §6.) Lance, une commande à la fois :

```bash
pvesm status
lsblk -o NAME,SIZE,TYPE,MOUNTPOINTS,MODEL
ip -4 addr show vmbr0
ip -4 route show default
qm list
pvesh get /cluster/nextid
```

| Commande | Ce qu'elle affiche |
|---|---|
| `pvesm status` | les stockages déclarés dans Proxmox, leur taille et leur remplissage |
| `lsblk -o NAME,SIZE,TYPE,MOUNTPOINTS,MODEL` | les disques et leurs partitions (`lsblk` : *list block devices* ; `-o` choisit les colonnes : nom, taille, type, point de montage, modèle) |
| `ip -4 addr show vmbr0` | l'adresse IP du serveur sur le pont réseau `vmbr0` (`ip` est l'outil réseau de Linux ; `-4` : seulement les adresses IPv4, celles à quatre nombres) |
| `ip -4 route show default` | la route par défaut, c'est-à-dire la passerelle (ta box) |
| `qm list` | les VM existantes, avec leur numéro (`VMID`) |
| `pvesh get /cluster/nextid` | le premier numéro de VM libre |

**Résultat attendu** :
- `pvesm status` liste tes stockages avec la colonne `Status` à `active`.
- `lsblk` montre trois disques (le NVMe, souvent `nvme0n1`, le SSD et le HDD, souvent `sda` et `sdb`) ; la colonne `MODEL` aide à les reconnaître.
- `ip -4 addr show vmbr0` contient une ligne `inet 192.168.1.20/24` : l'adresse du serveur et la taille du réseau (`/24` : les adresses de `192.168.1.0` à `192.168.1.255`).
- `ip -4 route show default` affiche `default via 192.168.1.1 dev vmbr0` : `192.168.1.1` est ta passerelle.
- `qm list` montre tes VM existantes. **Ce lab utilise les numéros 9000 (le modèle) et 101 (la VM `dev`)** : si l'un d'eux est déjà pris, choisis-en un libre (`pvesh get /cluster/nextid` en propose un) et remplace-le dans **toutes** les commandes qui suivent. Une commande `qm set` lancée sur un numéro existant modifierait ta VM existante.

**Note** : l'adresse du serveur, le préfixe (`/24`), la passerelle, les numéros de VM que tu utiliseras, et pour chaque disque physique le stockage Proxmox qui l'utilise. Pour savoir si un disque est libre : **ton nœud → Disks** ; la colonne **Usage** indique `No` pour un disque inutilisé, sinon son usage (`LVM`, `ext4`, `ZFS`…).

**A3 (facultatif). Si le SSD ou le HDD n'est utilisé par aucun stockage.**

> ⚠️ **Cette étape efface le disque choisi.** Ne la fais que si `lsblk` montre que ce disque n'a **ni partition utile ni point de montage**, et si tu es certain qu'il ne contient rien que tu veuilles garder. En cas de doute, arrête-toi et demande de l'aide (demande T de `docs/METHODE.md`). Le lab fonctionne aussi sans : tu mettras alors `/data` et les sauvegardes sur le stockage du NVMe.

- **SSD → stockage de disques de VM** : **ton nœud → Disks → LVM-Thin → Create: Thinpool**, choisis le SSD, nomme-le `ssd-data`, coche **Add Storage**. Cette fenêtre ne propose que les disques **vides** ; si ton disque n'y apparaît pas alors que tu es sûr de vouloir l'effacer, **ton nœud → Disks → (le disque) → Wipe Disk** l'efface d'abord (⚠️ définitif).
- **HDD → stockage de sauvegardes** : **ton nœud → Disks → Directory → Create: Directory**, choisis le HDD, système de fichiers `ext4`, nom `hdd-backup`, coche **Add Storage**. Puis **Datacenter → Storage → hdd-backup → Edit**, et dans **Content**, garde seulement **VZDump backup file** (les fichiers de sauvegarde).

**Vérifier** : `pvesm status` affiche les nouveaux stockages, `active`.

---

## Étape B · Une clé SSH sur ton ordinateur (15 min)

Tu vas créer une **paire de clés** : une clé privée, qui ne quitte jamais ton ordinateur, et une clé publique, que tu donneras à la VM (cours §6).

Ouvre un terminal **sur ton ordinateur** (Windows : **PowerShell** ; macOS : **Terminal** ; Linux : ton terminal habituel). La commande est la même partout :

```bash
ssh-keygen -t ed25519 -C "homelab"
```

- `-t ed25519` : le type de clé (Ed25519, l'algorithme moderne recommandé : clé courte, rapide et sûre).
- `-C "homelab"` : un commentaire, pour reconnaître la clé plus tard.

La commande pose trois questions :
1. *Enter file in which to save the key* : appuie sur Entrée (emplacement par défaut, `~/.ssh/id_ed25519`, soit `C:\Users\<toi>\.ssh\id_ed25519` sous Windows). Si elle répond `Overwrite (y/n)?`, tu as **déjà** une clé à cet endroit : réponds `n` et garde-la (l'écraser couperait tes accès existants).
2. *Enter passphrase* : choisis une **phrase de passe** (elle chiffre la clé privée sur ton disque : si quelqu'un vole le fichier, il ne peut pas s'en servir). Rien ne s'affiche pendant la frappe : c'est normal.
3. *Enter same passphrase again* : retape-la.

**Résultat attendu** (sortie réelle sur la machine de génération du module, avec le chemin remplacé par celui d'un utilisateur `ml` ; ton empreinte sera différente, et un petit dessin, le *randomart*, suit) :

```text
Generating public/private ed25519 key pair.
Your identification has been saved in /home/ml/.ssh/id_ed25519
Your public key has been saved in /home/ml/.ssh/id_ed25519.pub
The key fingerprint is:
SHA256:PWgruyYgACVcxmKdA+OH9obv5ZMyyB03X8+V77PTIk4 homelab
```

Affiche ta clé **publique** et copie-la (une seule ligne, qui commence par `ssh-ed25519`). `cat` (macOS et Linux) et `type` (Windows) affichent le contenu d'un fichier texte ; `~` et `$HOME` désignent ton dossier personnel :

```bash
cat ~/.ssh/id_ed25519.pub        # macOS et Linux
type $HOME\.ssh\id_ed25519.pub   # Windows PowerShell
```

Le dossier `.ssh` est **caché** (son nom commence par un point) : `ls` ne le montre pas, `ls -a` si.

> ⚠️ **Piège** — Ne copie jamais le fichier **sans** `.pub` : c'est la clé privée. Elle ne doit jamais être collée nulle part, ni envoyée, ni versionnée.

**Pour ne pas retaper la phrase de passe à chaque connexion**, confie la clé à l'**agent SSH** (un petit programme qui garde la clé déverrouillée pendant ta session) :
- macOS et Linux : `ssh-add ~/.ssh/id_ed25519`. Sous Linux, si la réponse est `Could not open a connection to your authentication agent`, démarre d'abord l'agent avec `eval "$(ssh-agent -s)"`. Sous macOS, `ssh-add --apple-use-keychain ~/.ssh/id_ed25519` garde la phrase de passe dans le trousseau, même après un redémarrage ;
- Windows (PowerShell **en administrateur**, une seule fois) : `Get-Service ssh-agent | Set-Service -StartupType Automatic` puis `Start-Service ssh-agent` ; ensuite, dans un PowerShell normal : `ssh-add $HOME\.ssh\id_ed25519`.

---

## Étape C · Un modèle de VM à partir de l'image cloud d'Ubuntu (P01.7, 30 min)

Tout se passe dans le **Shell du serveur** (étape A2).

**C1. Télécharger l'image et vérifier son empreinte.**

```bash
cd /var/lib/vz/template/iso/
wget https://cloud-images.ubuntu.com/releases/resolute/release/ubuntu-26.04-server-cloudimg-amd64.img
wget https://cloud-images.ubuntu.com/releases/resolute/release/SHA256SUMS
sha256sum --check --ignore-missing SHA256SUMS
```

- `wget <adresse>` télécharge un fichier dans le dossier courant ; `/var/lib/vz/template/iso/` est le dossier des images du stockage `local`.
- `resolute` est le nom de code d'Ubuntu 26.04 LTS (« Resolute Raccoon »).
- `SHA256SUMS` contient l'empreinte officielle de chaque fichier ; `sha256sum --check` recalcule celle du fichier téléchargé et la compare (`--ignore-missing` : ne vérifie que les fichiers présents).

**Résultat attendu** : une ligne `ubuntu-26.04-server-cloudimg-amd64.img: OK`. Si elle dit `FAILED`, le fichier est abîmé ou modifié : supprime-le et recommence le téléchargement.

> 💡 **Pourquoi une image « cloud » ?** — C'est un disque **déjà installé**, prévu pour être configuré au premier démarrage par **cloud-init** (cours §4) : pas d'installateur à suivre écran par écran. Le dossier propose aussi `ubuntu-26.04-server-cloudimg-amd64v3.img`, une variante compilée pour les processeurs de niveau x86-64-v3 : garde l'image standard, qui démarre avec n'importe quel type de CPU.

**C2. Créer le modèle.** Chaque option est expliquée sous la commande. La barre oblique inverse `\` en fin de ligne signifie « la commande continue à la ligne suivante » : les quatre premières lignes forment **une seule** commande (attention, aucun espace après le `\`). Si le numéro 9000 est pris (étape A2), remplace-le partout.

```bash
qm create 9000 --name ubuntu-2604-modele --ostype l26 \
  --cpu host --cores 2 --memory 2048 \
  --net0 virtio,bridge=vmbr0 \
  --scsihw virtio-scsi-single --agent enabled=1 \
  --serial0 socket --vga serial0
qm set 9000 --scsi0 local-lvm:0,import-from=/var/lib/vz/template/iso/ubuntu-26.04-server-cloudimg-amd64.img,discard=on,ssd=1
qm set 9000 --ide2 local-lvm:cloudinit
qm set 9000 --boot order=scsi0
qm template 9000
```

| Option | Ce qu'elle fait |
|---|---|
| `qm create 9000` | crée la VM numéro 9000 (`qm` est l'outil en ligne de commande des VM de Proxmox ; les modèles prennent souvent des numéros à partir de 9000, pour les reconnaître) |
| `--ostype l26` | système invité Linux récent (Proxmox adapte quelques réglages) |
| `--cpu host` | la VM voit **toutes** les instructions du vrai processeur, AVX-512 compris (cours §4 ; tu mesureras l'effet à l'étape G) |
| `--cores 2 --memory 2048` | 2 cœurs et 2 Go pour le modèle ; la VM `dev` aura plus |
| `--net0 virtio,bridge=vmbr0` | une carte réseau virtuelle rapide (virtio), branchée sur le pont `vmbr0`, donc sur ton réseau domestique |
| `--scsihw virtio-scsi-single` | le contrôleur de disque virtuel conseillé |
| `--agent enabled=1` | prévoit l'**agent invité** (installé à l'étape F) : un petit programme, dans la VM, qui permet à Proxmox d'afficher son adresse IP et de l'arrêter proprement ; il appartient à QEMU, le logiciel qui simule le matériel des VM pour KVM |
| `--serial0 socket --vga serial0` | une console texte, que les images cloud utilisent |
| `--scsi0 local-lvm:0,import-from=…` | crée le disque de la VM sur `local-lvm` (le NVMe) en y **important** l'image ; `discard=on` : le système invité peut signaler l'espace qu'il libère (le stockage le récupère) ; `ssd=1` : le disque se présente à la VM comme un SSD |
| `--ide2 local-lvm:cloudinit` | un petit lecteur virtuel où Proxmox écrit la configuration cloud-init |
| `--boot order=scsi0` | démarrer sur ce disque |
| `qm template 9000` | transforme la VM en **modèle** : on ne la démarre plus, on la clone |

**Résultat attendu** : chaque commande se termine sans message d'erreur (`import-from` affiche la progression de la copie). Dans l'interface web, la machine `9000 (ubuntu-2604-modele)` apparaît avec une icône de modèle.

> ⚠️ **Piège : le nom du stockage** — Si ton stockage de disques ne s'appelle pas `local-lvm` (par exemple `local-zfs` sur une installation ZFS), remplace-le dans les deux commandes `qm set`. Le message `storage 'local-lvm' does not exist` signale cette erreur.

---

## Étape D · La VM `dev` (P01.7, 30 min)

**D1. Cloner le modèle et dimensionner la VM.**

```bash
qm clone 9000 101 --name dev --full 1
qm set 101 --cores 12 --memory 49152
qm resize 101 scsi0 100G
qm set 101 --scsi1 ssd-data:200,discard=on,ssd=1
```

- `--full 1` : un clone **complet** (une copie indépendante du disque du modèle).
- `--cores 12 --memory 49152` : 12 cœurs virtuels et 48 Gio (48 × 1024 Mio) de mémoire. Ton serveur a 16 threads et 128 Go : il en reste pour les autres VM et pour Proxmox lui-même.
- `qm resize 101 scsi0 100G` : agrandit le disque système à 100 Gio (l'image cloud fait quelques Gio).
- `--scsi1 ssd-data:200` : un **deuxième disque** de 200 Gio sur le stockage du SSD, pour les données (`/data`). Sans stockage sur le SSD (étape A3 sautée), utilise `local-lvm:200`.

> ⚠️ **Snapshots et type de stockage** — Les snapshots des étapes H et I exigent que **tous** les disques de la VM soient sur un stockage qui les permet : LVM-Thin, ZFS, ou un stockage Directory au format qcow2. Si ton stockage SSD est de type Directory, ajoute `,format=qcow2` : `--scsi1 <stockage>:200,format=qcow2,discard=on,ssd=1`. Sinon, Proxmox refusera le snapshot (`snapshot feature is not available`).

**D2. La configuration cloud-init.** Choisis d'abord l'adresse de la VM.

> ⚠️ **Choisir l'adresse de la VM** — Garde les trois premiers nombres de ton réseau (étape A2) et choisis le dernier **hors de la plage que ta box distribue automatiquement** (sa page d'administration, rubrique DHCP, donne cette plage, par exemple `.100` à `.199` ; elle liste aussi les appareils connectés). Vérifie qu'elle est libre depuis le Shell du serveur : `ping -c 2 192.168.1.50` (`ping` envoie de petits messages à une adresse ; `-c 2` : deux messages) doit répondre `Destination Host Unreachable` ou `100% packet loss`. Si une machine répond, choisis une autre adresse. Un ordinateur Windows peut ignorer `ping` : vérifie aussi la liste des appareils de ta box.

Puis, dans l'interface web : **VM 101 → Cloud-Init**. Double-clique sur chaque ligne :

| Ligne | Valeur | Pourquoi |
|---|---|---|
| User | `ml` | l'utilisateur créé au premier démarrage |
| Password | un mot de passe solide | pour la console de secours (et pour `sudo`, si tu fais l'étape facultative H7) ; la connexion SSH par mot de passe reste **désactivée** |
| SSH public key | colle ta clé publique (étape B) | la seule façon de se connecter en SSH |
| IP Config (net0) | IPv4 **Static** : `192.168.1.50/24`, Gateway `192.168.1.1` | une adresse fixe, que tu retrouveras toujours |

Clique ensuite sur **Regenerate Image**.

**D3. Démarrer et suivre le premier démarrage.**

```bash
qm start 101
qm terminal 101      # la console série ; Ctrl+O pour en sortir
```

**Résultat attendu** : des messages de démarrage défilent, puis cloud-init configure la machine. Proxmox lui demande aussi d'installer les mises à jour (option **Upgrade packages**, cochée par défaut) : le premier démarrage peut prendre **plusieurs minutes**. L'invite `dev login:` apparaît, et une ligne `Cloud-init v. … finished` s'affiche quand tout est terminé (parfois après l'invite). Sors de la console avec **Ctrl+O**.

---

## Étape E · Se connecter, nommer le serveur, travailler depuis VS Code (P01.8, 30 min)

**E1. Première connexion.** Sur **ton ordinateur** (`ml@192.168.1.50` se lit « l'utilisateur `ml` sur la machine `192.168.1.50` ») :

```bash
ssh ml@192.168.1.50
```

La première fois, SSH affiche l'**empreinte de la clé du serveur** et demande `Are you sure you want to continue connecting (yes/no/[fingerprint])?`. Tape `yes` : ton ordinateur enregistre cette empreinte dans `~/.ssh/known_hosts`, et vérifiera à chaque connexion que c'est bien le même serveur (cours §6).

**Résultat attendu** : l'invite devient `ml@dev:~$`. Tu es dans la VM.

**E2. Un nom court.** Toujours sur ton ordinateur, crée le fichier `~/.ssh/config` (sans extension) et ouvre-le :
- **Windows** (PowerShell) : `New-Item -ItemType File -Force $HOME\.ssh\config` crée le fichier vide, puis `notepad $HOME\.ssh\config` l'ouvre dans le Bloc-notes ;
- **macOS et Linux** : `nano ~/.ssh/config`. `nano` est un éditeur de texte dans le terminal : tape le texte, puis **Ctrl+O** et **Entrée** pour enregistrer, **Ctrl+X** pour quitter.

Écris-y (adapte l'adresse) :

```text
Host dev
    HostName 192.168.1.50
    User ml
    Port 22
    IdentityFile ~/.ssh/id_ed25519
```

**Vérifier** : `ls -a ~/.ssh` (Windows : `ls $HOME\.ssh`) montre un fichier `config`, **sans** `.txt` à la fin ; `ssh dev` te connecte directement. `exit` (ou Ctrl+D) ferme la session.

> ⚠️ **Piège : `config.txt`** — Si `ssh dev` répond `Could not resolve hostname dev`, le fichier a sans doute été enregistré sous le nom `config.txt`. Renomme-le : `Rename-Item $HOME\.ssh\config.txt config` (Windows).

**E3. VS Code Remote-SSH.**
1. Installe [Visual Studio Code](https://code.visualstudio.com/) sur ton ordinateur, puis l'extension **Remote - SSH** (éditeur : Microsoft) depuis le panneau Extensions.
2. Touche **F1**, tape `Remote-SSH: Connect to Host…`, choisis `dev`.
3. La première fois, VS Code installe son petit serveur dans la VM (une minute). En bas à gauche s'affiche `SSH: dev`.
4. **File → Open Folder** : `/home/ml`. **Terminal → New Terminal** ouvre un terminal **dans la VM**.

**Résultat attendu** : tu édites des fichiers de la VM comme s'ils étaient sur ton ordinateur ; le terminal intégré affiche `ml@dev:~$`.

---

## Étape F · Découvrir la VM, monter /data, installer le workbook (P01.7, 45 min)

Toutes les commandes de cette étape se lancent **dans la VM** (terminal VS Code ou `ssh dev`).

**F1. Mettre à jour et installer l'agent invité.**

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y qemu-guest-agent htop tmux
sudo reboot
```

- `sudo` exécute la commande avec les droits d'administrateur. Sur une VM créée par cloud-init, l'utilisateur `ml` a le droit d'utiliser `sudo` **sans mot de passe** : pratique, mais quiconque obtient ta clé SSH devient administrateur (l'étape facultative H7 le change).
- `&&` enchaîne deux commandes : la seconde ne s'exécute que si la première a réussi.
- `apt update` récupère la liste des paquets disponibles ; `apt full-upgrade -y` installe toutes les mises à jour (`-y` : répond oui aux questions).
- `sudo reboot` redémarre la VM pour démarrer l'agent ; reconnecte-toi au bout d'une minute.

**Vérifier** : dans l'interface web, **VM 101 → Summary** affiche maintenant les adresses IP de la VM (c'est l'agent qui les fournit).

**F2. Les ressources de la VM.**

```bash
nproc                # nombre de cœurs vus par la VM : 12
free -h              # mémoire : environ 47 Gi au total
df -h /              # disque système : environ 97 G
lscpu | grep -o 'avx512[a-z0-9_]*' | sort -u   # les extensions AVX-512 visibles
```

La dernière ligne enchaîne trois commandes avec `|` (le *pipe*, cours §7) : `lscpu` décrit le processeur ; `grep -o 'avx512[a-z0-9_]*'` ne garde que les mots qui commencent par `avx512` (`-o` : seulement la partie qui correspond, pas toute la ligne) ; `sort -u` les trie et supprime les doublons.

**Résultat attendu** : `nproc` affiche `12` ; la commande `lscpu` liste plusieurs extensions, dont `avx512f` et `avx512_vnni`. Si elle n'affiche rien, le type de CPU n'est pas `host` (voir le piège du cours §4).

**F3. Préparer le disque de données.** Le deuxième disque (200 Gio) est vide : il faut le **formater** (y créer un système de fichiers) et le **monter** (le rattacher à un dossier).

```bash
lsblk -o NAME,SIZE,TYPE,MOUNTPOINTS
```

**Résultat attendu** : `sda` (100G) avec ses partitions, dont une montée sur `/`, et `sdb` (200G) **sans partition ni point de montage**. C'est `sdb`.

> ⚠️ **Vérifie deux fois le nom du disque** — `mkfs` efface le disque qu'on lui donne. Ici, c'est un disque virtuel neuf ; mais prends l'habitude de toujours relire `lsblk` avant un `mkfs`, et de prendre un snapshot avant de modifier `/etc/fstab` (une erreur dans ce fichier peut gêner le démarrage).

```bash
sudo mkfs.ext4 -L data /dev/sdb          # crée un système de fichiers ext4 nommé « data »
sudo mkdir -p /data                       # le dossier de montage
echo 'LABEL=data /data ext4 defaults,nofail 0 2' | sudo tee -a /etc/fstab
sudo systemctl daemon-reload
sudo mount -a                             # monte tout ce que liste /etc/fstab
sudo chown ml:ml /data                    # /data appartient à ml
df -h /data
```

- `/etc/fstab` liste les disques à monter à chaque démarrage, une ligne par disque, avec six champs : le disque (`LABEL=data` le désigne par son nom, plus robuste que `/dev/sdb`, car les lettres peuvent changer), le dossier de montage, le système de fichiers, les options (`defaults` ; `nofail` : la VM démarre quand même si ce disque manque), puis deux nombres (`0` : pas de sauvegarde par l'ancien outil `dump` ; `2` : vérifier ce disque au démarrage, après le disque système).
- `echo '…'` écrit le texte ; `| sudo tee -a /etc/fstab` l'ajoute (`-a`, *append*) à la fin du fichier, avec les droits d'administrateur.
- `systemctl daemon-reload` demande à systemd de relire `/etc/fstab` ; `mount -a` monte ce qui ne l'est pas encore ; `mkdir -p` crée un dossier (sans erreur s'il existe) ; `chown` change son propriétaire (cours §7).

**Vérifier** : `cat /etc/fstab` montre **une seule** ligne `LABEL=data` (si tu as lancé la commande `echo` deux fois, supprime le doublon avec `sudo nano /etc/fstab`) ; `df -h /data` affiche environ 196G ; après `sudo reboot`, `/data` est toujours monté.

**F4. Installer le workbook.**

> ⚠️ **Le réflexe « curl | sh »** — La première commande télécharge un script et l'exécute aussitôt. Ne fais jamais cela avec une adresse que tu n'as pas vérifiée : ici, c'est le site officiel d'uv (`astral.sh`). Pour lire le script avant de l'exécuter : `curl -LsSf https://astral.sh/uv/install.sh | less` (flèches pour défiler, `q` pour quitter).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # installe uv (cours §10)
source $HOME/.local/bin/env                           # ajoute ~/.local/bin au PATH de ce terminal
git clone https://github.com/cemah2/WorkbookProdIA.git
cd WorkbookProdIA
uv venv --python 3.13 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
python 00_setup/check_env.py
python tools/start_module.py P01
```

- `curl` télécharge une adresse web : `-L` suit les redirections, `-s` n'affiche pas la progression, `-S` affiche quand même les erreurs, `-f` échoue proprement si le serveur répond par une erreur ; `| sh` passe le script téléchargé à l'interpréteur de commandes.
- uv s'installe dans `~/.local/bin`. Le terminal cherche les programmes dans une liste de dossiers, le **PATH** (une **variable d'environnement** : une valeur nommée que les programmes lancés depuis ce terminal peuvent lire ; `$HOME`, ton dossier personnel, en est une autre). `source $HOME/.local/bin/env` exécute ce petit fichier **dans le terminal courant**, ce qui ajoute `~/.local/bin` au PATH.
- `git clone` copie le dépôt du workbook ; le reste est expliqué au cours §10.

**Résultat attendu** : `check_env.py` affiche ✅ pour Python 3.13, les paquets, git, uv, l'AVX-512 (avec VNNI) et environ 47 Gio de mémoire ; ⚠️ pour Docker (installé au module P03). `start_module.py P01` copie le kit du lab et les katas dans `mon_travail/P01_homelab/`.

---

## Étape G · Mesurer l'effet du type de CPU 📏 🔮 (P01.9, 30 min)

Tu vas mesurer la vitesse d'un produit de matrices NumPy avec le type de CPU `host`, puis avec le type par défaut de Proxmox, `x86-64-v2-AES`.

**G1. Avec `host`.** Dans la VM :

```bash
cd ~/WorkbookProdIA && source .venv/bin/activate
python mon_travail/P01_homelab/lab/bench_matmul.py
```

Note la ligne affichée dans le tableau de ta feuille de réponses (colonnes `kernel`, `threads`, `GFLOP/s`). Le `kernel` est la variante de la bibliothèque de calcul (OpenBLAS) choisie par NumPy d'après les instructions que le CPU expose.

**G2. 🔮 Prédis** avant de continuer, dans ta feuille de réponses : avec le type `x86-64-v2-AES`, (a) quel `kernel` OpenBLAS choisira-t-il : le même, ou un plus ancien ? (b) la vitesse sera-t-elle à peu près la même, divisée par environ 1,5, ou divisée par 3 ou plus ?

**G3. Avec `x86-64-v2-AES`.** Arrête la VM (`sudo poweroff`), puis dans le Shell du serveur :

```bash
qm set 101 --cpu x86-64-v2-AES
qm start 101
```

Reconnecte-toi (`ssh dev`), réactive l'environnement (`cd ~/WorkbookProdIA && source .venv/bin/activate`), relance `python mon_travail/P01_homelab/lab/bench_matmul.py` et `python 00_setup/check_env.py` (regarde la ligne AVX-512). Note les résultats.

**G4. Revenir à `host`.**

```bash
qm shutdown 101 && qm set 101 --cpu host && qm start 101
```

**Vérifier** : `lscpu | grep -c avx512` dans la VM affiche de nouveau un nombre supérieur à 0.

> 💡 **Simuler sans redémarrer** — La variable d'environnement `OPENBLAS_CORETYPE` force le choix du `kernel` : `OPENBLAS_CORETYPE=Nehalem python mon_travail/P01_homelab/lab/bench_matmul.py` (écrire `NOM=valeur` devant une commande donne cette variable à cette seule commande) imite un processeur sans AVX. C'est ainsi que la référence de la solution a été mesurée sur la machine de génération.

---

## Étape H · Durcir l'accès (P01.10, 45 min)

Prends d'abord un **snapshot** (interface web : **VM 101 → Snapshots → Take Snapshot**, nom `avant-durcissement`). Si quelque chose tourne mal, tu reviendras à cet état en un clic (étape I).

**H1. Vérifier que SSH refuse les mots de passe.** Dans la VM (`sshd -T` affiche la configuration **effective** du serveur SSH, une fois tous ses fichiers lus ; `grep -Ei` ne garde que les lignes qui correspondent au motif, sans tenir compte des majuscules, `-i`, avec un motif « étendu », `-E`, où `|` signifie « ou ») :

```bash
sudo sshd -T | grep -Ei '^(passwordauthentication|permitrootlogin|pubkeyauthentication)'
```

**Résultat attendu** : `passwordauthentication no`, `pubkeyauthentication yes` et `permitrootlogin without-password` (ou `no`). Les images cloud d'Ubuntu désactivent déjà la connexion par mot de passe ; tu viens de le **vérifier**, ce qui est le vrai réflexe.

Si `passwordauthentication` vaut `yes` : `sudo nano /etc/ssh/sshd_config.d/10-durcissement.conf`, écris la ligne `PasswordAuthentication no`, enregistre (**Ctrl+O**, **Entrée**) et quitte (**Ctrl+X**) ; puis `sudo systemctl restart ssh`, et revérifie.

> ⚠️ **Ne ferme pas ta session** pendant que tu modifies SSH : ouvre une **deuxième** connexion (`ssh dev` dans un autre terminal) pour vérifier que tu peux encore entrer. Si la deuxième échoue, corrige depuis la première, ou reviens au snapshot.

**H2. Le pare-feu.**

```bash
sudo ufw allow OpenSSH       # autorise d'abord SSH, sinon tu te bloques dehors
sudo ufw enable              # active le pare-feu (répond y)
sudo ufw status verbose
```

**Résultat attendu** : `Status: active`, une politique par défaut `deny (incoming)` et une règle `22/tcp (OpenSSH) ALLOW IN Anywhere`. Les connexions déjà ouvertes survivent à `ufw enable` ; ce sont les **nouvelles** qui seraient bloquées sans la règle OpenSSH. Vérifie donc qu'un **nouveau** `ssh dev`, depuis un autre terminal, fonctionne toujours.

**H3. fail2ban.** Il bannit temporairement une adresse qui accumule les échecs de connexion.

```bash
sudo apt install -y fail2ban
sudo systemctl enable --now fail2ban
sudo fail2ban-client status sshd
```

**Résultat attendu** : `Status for the jail: sshd` avec des compteurs `Currently failed` et `Currently banned` (à 0 pour l'instant).

**H4. Les mises à jour de sécurité automatiques.**

```bash
systemctl status unattended-upgrades --no-pager
```

(`--no-pager` affiche tout d'un coup, au lieu d'ouvrir un afficheur page par page.)

**Résultat attendu** : `active (running)` : Ubuntu installe déjà seul les correctifs de sécurité. Sinon : `sudo apt install unattended-upgrades` puis `sudo dpkg-reconfigure -plow unattended-upgrades` (`dpkg-reconfigure` repose les questions de configuration d'un paquet ; `-plow` les pose toutes ; réponds Oui).

**H5. Le serveur Proxmox lui-même.**
- Dans ta box, **aucune redirection de port** vers le serveur (ni 8006, ni 22) : l'interface Proxmox ne doit jamais être joignable depuis Internet.
- Active la double authentification de `root` : **Datacenter → Permissions → Two Factor → Add → TOTP**, et scanne le code avec une application d'authentification sur ton téléphone (TOTP : un code à six chiffres qui change toutes les 30 secondes). Ajoute ensuite des **codes de récupération** : **Add → Recovery Keys** ; imprime-les ou range-les en lieu sûr (sans eux, perdre ton téléphone te bloquerait hors de l'interface). Avant de fermer ta session, vérifie la connexion dans une **fenêtre de navigation privée**.

**H6 (facultatif). Accéder au homelab depuis l'extérieur avec Tailscale.** Si tu veux travailler hors de chez toi, n'ouvre pas de port : installe un VPN. [Tailscale](https://tailscale.com/) crée un réseau privé chiffré entre tes appareils (offre personnelle gratuite).

```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
```

`tailscale up` affiche une adresse web : ouvre-la pour relier la VM à ton compte. Installe aussi Tailscale sur ton ordinateur avec le même compte ; la VM est alors joignable par son adresse Tailscale (`tailscale ip -4` dans la VM l'affiche), même hors de chez toi.

> ⚠️ **Le réflexe « curl | sh »** (étape F4) — Ici, l'adresse officielle est celle de Tailscale.

**H7 (facultatif). Exiger le mot de passe pour `sudo`.** Par défaut, `ml` utilise `sudo` sans mot de passe (étape F1). Pour qu'une clé SSH volée ne suffise pas à devenir administrateur :

> ⚠️ Prends un snapshot avant. Si tu ne connais pas le mot de passe de `ml` (étape D2), tu perdrais l'accès à `sudo` : le snapshot est alors ton seul recours.

```bash
groups                                  # doit contenir « sudo »
su - ml -c true                         # demande le mot de passe de ml : vérifie que tu le connais
sudo rm /etc/sudoers.d/90-cloud-init-users
```

Dans une **deuxième** session : `sudo -k` (oublie les droits mémorisés), puis `sudo whoami` doit demander le mot de passe et afficher `root`. À valider sur ton homelab : ce réglage de cloud-init peut varier selon la version d'Ubuntu.

---

## Étape I · Snapshot, restauration et sauvegarde (P01.11, 30 min)

**I1. Une erreur volontaire.** Prends un snapshot `avant-erreur` (**VM 101 → Snapshots → Take Snapshot** ; la case **Include RAM** enregistre aussi la mémoire, pour retrouver la VM allumée au même instant ; laisse-la décochée ici). Puis, dans la VM, simule une fausse manipulation (`rm` supprime un fichier, **sans corbeille** : ⚠️ ne l'utilise jamais au hasard) :

```bash
sudo rm /usr/bin/htop
htop
```

**Résultat attendu** : un message d'erreur, `bash: /usr/bin/htop: No such file or directory` ou `Command 'htop' not found, but can be installed with: …` selon ce que le terminal a gardé en mémoire.

**I2. Revenir en arrière.** Dans l'interface web : **VM 101 → Snapshots → avant-erreur → Rollback** (confirme). La VM revient à l'état du snapshot ; comme il a été pris sans la mémoire, elle reste **arrêtée** : clique sur **Start**, puis reconnecte-toi.

**Vérifier** : `htop` se lance de nouveau (`q` pour quitter).

En ligne de commande, sur le serveur, c'est `qm snapshot 101 <nom>`, `qm listsnapshot 101` et `qm rollback 101 <nom>`.

**I3. Une sauvegarde planifiée vers le HDD.** Un snapshot vit **sur le même disque** que la VM : si le NVMe meurt, il meurt avec (cours §9). La sauvegarde, elle, est une copie complète sur un autre disque.

**Datacenter → Backup → Add** :

| Champ | Valeur |
|---|---|
| Node | ton nœud |
| Storage | `hdd-backup` (sinon `local`, en sachant que ce n'est alors pas un autre disque) |
| Schedule | `sun 03:00` (chaque dimanche à 3 h) |
| Selection mode | Include selected VMs : coche `101` |
| Mode | Snapshot (la VM continue de tourner pendant la sauvegarde) |
| Retention (onglet) | Keep Last : `4` |

Clique sur **Create**, sélectionne la tâche, puis **Run now** pour une première sauvegarde.

**Vérifier** : la tâche se termine par `TASK OK` (panneau du bas) ; le stockage `hdd-backup` → **Backups** liste un fichier `vzdump-qemu-101-…`, avec sa taille dans la colonne **Size**.

Supprime les snapshots de test (`avant-erreur`) une fois le lab fini : un snapshot gardé longtemps consomme de la place et ralentit un peu les écritures.

---

## Étape J · JupyterLab dans la VM, derrière un tunnel SSH (P01.8, 30 min)

Tu vas lancer JupyterLab **en service** dans la VM, à l'écoute de `127.0.0.1` seulement (donc invisible depuis le réseau), et y accéder depuis ton ordinateur par un **tunnel SSH** (cours §6 et §8).

**J1. Installer le service.** Dans la VM (`cp` copie un fichier ; `systemctl --user` gère tes services personnels, cours §7) :

```bash
mkdir -p ~/.config/systemd/user
cp ~/WorkbookProdIA/mon_travail/P01_homelab/lab/jupyter.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now jupyter
sudo loginctl enable-linger ml          # le service tourne même quand tu n'es pas connecté
systemctl --user status jupyter --no-pager
```

**Résultat attendu** : `active (running)`.

**J2. Le jeton d'accès.** JupyterLab protège l'accès par un jeton (*token*) :

```bash
journalctl --user -u jupyter --no-pager | grep -m1 'token='   # -m1 : s'arrête à la première ligne trouvée
```

Copie l'adresse qui contient `?token=…`. Si la commande n'affiche rien, `~/WorkbookProdIA/.venv/bin/jupyter server list` donne la même adresse.

**J3. Le tunnel.** Sur **ton ordinateur**, ajoute à `~/.ssh/config` un **deuxième** bloc, réservé au tunnel :

```text
Host dev-jupyter
    HostName 192.168.1.50
    User ml
    IdentityFile ~/.ssh/id_ed25519
    LocalForward 8888 localhost:8888
```

Un alias à part évite que chaque `ssh dev` (et VS Code) essaie d'ouvrir le même tunnel : le deuxième afficherait `bind [127.0.0.1]:8888: Address already in use` et `Could not request local forwarding` (sans gravité, mais déroutant). Connecte-toi avec `ssh dev-jupyter` et laisse cette session ouverte. Ouvre dans ton navigateur l'adresse copiée (`http://127.0.0.1:8888/lab?token=…`).

**Résultat attendu** : JupyterLab s'affiche ; un notebook créé ici s'exécute **dans la VM**, avec ses 12 cœurs et ses 48 Go.

**Vérifier que Jupyter n'est pas exposé** : depuis ton ordinateur, `http://192.168.1.50:8888` ne doit **pas** répondre (le service n'écoute que sur `127.0.0.1` de la VM, et le pare-feu bloque le port).

---

## Récapitulatif et nettoyage

À la fin du lab, ton homelab compte :
- un modèle `9000` et la VM `dev` (`101`), en type de CPU `host`, avec `/data` sur le SSD ;
- un accès par clé SSH, un nom court (`ssh dev`), VS Code et JupyterLab à distance ;
- un pare-feu, fail2ban, les mises à jour automatiques, la double authentification sur Proxmox ;
- une sauvegarde hebdomadaire sur le HDD.

**Nettoyage** : supprime les snapshots de test ; garde `avant-durcissement` seulement jusqu'à ce que tout fonctionne. Garde l'image cloud dans `local` : elle resservira pour les VM `services`, `worker-1` et `worker-2` des modules suivants.
