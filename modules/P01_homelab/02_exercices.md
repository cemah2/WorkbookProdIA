# P01 · Ton homelab : Proxmox, Linux et accès distant — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P01_homelab/06_mes_reponses.md` (créée par `python tools/start_module.py P01`, étape F4 du lab), et le code des katas dans `mon_travail/P01_homelab/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`.
> **Ordre conseillé** : les questions P01.1 à P01.6 au fil de la lecture de la fiche ; le lab (P01.7 à P01.11) ensuite ; les entretiens (P01.16 à P01.18) à la fin. **Les katas P01.12 à P01.15 se font après le chapitre 0A de workbookIA, juste après le module P00** : ils demandent du Python et l'outil de tests présenté en P00.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P01.1 | VM, LXC ou Docker ? | 🧠 | ★ | 5 min |
| P01.2 | Clé publique, clé privée | 🧠 | ★ | 5 min |
| P01.3 | Lire une adresse | 🧠 | ★★ | 8 min |
| P01.4 | Lire des droits Linux | 🧠 | ★★ | 8 min |
| P01.5 | Processus, signaux et tmux | 🧠 | ★ | 5 min |
| P01.6 | Snapshot ou sauvegarde ? | 🧠 | ★ | 5 min |
| P01.7 | Créer la VM `dev` | 🧪 | ★★ | 2 h |
| P01.8 | SSH, VS Code et JupyterLab à distance | 🧪 | ★★ | 1 h 15 |
| P01.9 | L'effet du type de CPU | 📏 🔮 | ★★ | 30 min |
| P01.10 | Durcir l'accès | 🧪 | ★★ | 45 min |
| P01.11 | Snapshot, restauration et sauvegarde | 🧪 | ★ | 30 min |
| P01.12 | Lire les jeux d'instructions du CPU | 🔨 | ★★ | 25 min |
| P01.13 | Surveiller les disques avec `df` | 🔨 | ★★ | 25 min |
| P01.14 | Générer un bloc `~/.ssh/config` | 🔨 | ★★ | 25 min |
| P01.15 | Le script de sauvegarde bogué | 🐛 | ★★ | 20 min |
| P01.16 | « VM ou conteneur ? » | 💼 | ★ | 5 min |
| P01.17 | « Le serveur ne répond plus en SSH » | 💼 | ★★ | 10 min |
| P01.18 | « Comment sécurises-tu un serveur ? » | 💼 | ★★ | 10 min |

---

## 🧠 Compréhension

### P01.1 — VM, LXC ou Docker ? 🧠 ★ ⏱️ 5 min
*P01 §2*

Pour chaque besoin, choisis la solution la plus adaptée : (A) une VM Proxmox ; (B) un conteneur LXC Proxmox ; (C) un conteneur Docker. Justifie en une phrase.

a) Faire tourner Windows 11 sur ton serveur, pour tester un logiciel.
b) Livrer ton API de prédiction à un collègue, pour qu'elle tourne à l'identique sur sa machine.
c) Ta machine de travail, dans laquelle tu installeras Docker au module P03.
d) Un tout petit serveur DNS pour ton réseau domestique, qui doit consommer le moins de mémoire possible.
e) Vrai ou faux : un conteneur Docker embarque son propre noyau Linux.

### P01.2 — Clé publique, clé privée 🧠 ★ ⏱️ 5 min
*P01 §6*

Vrai ou faux ? Justifie en une phrase.

a) Je colle ma clé **publique** dans l'onglet Cloud-Init de la VM.
b) Pour me connecter depuis mon nouvel ordinateur portable, je copie ma clé **privée** dessus par e-mail.
c) Quelqu'un qui connaît ma clé publique peut se connecter à mes serveurs.
d) SSH refuse une clé privée lisible par tous les utilisateurs de l'ordinateur.
e) Le fichier `~/.ssh/known_hosts` contient les clés publiques des personnes autorisées à se connecter à la VM.

### P01.3 — Lire une adresse 🧠 ★★ ⏱️ 8 min
*P01 §5*

Ton serveur Proxmox est en `192.168.1.20/24`, ta box en `192.168.1.1`, ta VM en `192.168.1.50`.

a) Que désignent `192.168.1.20` et `8006` dans `https://192.168.1.20:8006` ?
b) La VM peut-elle prendre l'adresse `192.168.2.50` avec ce réseau en `/24` ? Pourquoi ?
c) Dans la VM, JupyterLab écoute sur `127.0.0.1:8888`. Depuis ton ordinateur, `http://192.168.1.50:8888` ne répond pas. Est-ce un bug ?
d) Depuis Internet (ton téléphone en 4G, wifi coupé), peux-tu joindre `192.168.1.50` ? Pourquoi ?
e) Associe chaque message à sa cause la plus probable : (1) `Connection refused` ; (2) `No route to host` ; (3) `Could not resolve hostname dve`. Causes : (A) faute de frappe dans l'alias ; (B) VM éteinte ; (C) la VM répond, mais aucun service n'écoute sur ce port.

### P01.4 — Lire des droits Linux 🧠 ★★ ⏱️ 8 min
*P01 §7*

Voici une sortie de `ls -l` :

```text
-rw------- 1 ml ml   411 Nov 27 10:12 id_ed25519
-rwxr-x--- 1 ml ml   812 Nov 27 10:15 backup.sh
drwxr-xr-x 3 ml ml  4096 Nov 27 10:20 projets
-rw-r--r-- 1 root root 92 Nov 27 09:00 config.yaml
```

a) Qui peut lire `id_ed25519` ? Pourquoi est-ce indispensable pour une clé privée ?
b) Un utilisateur `alice`, membre du groupe `ml`, peut-il exécuter `backup.sh` ? Le modifier ?
c) Que signifie le `d` au début de la ligne `projets` ?
d) L'utilisateur `ml` peut-il modifier `config.yaml` sans `sudo` ?
e) Quel nombre donner à `chmod` pour obtenir `rwxr-x---` ?

### P01.5 — Processus, signaux et tmux 🧠 ★ ⏱️ 5 min
*P01 §7*

a) Un entraînement ne répond plus. Dans quel ordre essaies-tu `kill -9 <PID>` et `kill <PID>`, et pourquoi ?
b) Tu lances un entraînement de 3 h par SSH, puis ta connexion wifi coupe. Que devient-il si tu l'as lancé (1) directement dans le terminal ? (2) dans une session `tmux` ?
c) Quelle combinaison détache une session `tmux` sans l'arrêter ?
d) Dans `free -h`, quelle colonne regardes-tu pour savoir combien de mémoire un nouveau programme peut utiliser ?

### P01.6 — Snapshot ou sauvegarde ? 🧠 ★ ⏱️ 5 min
*P01 §3 et §9*

a) Tu t'apprêtes à modifier la configuration SSH de la VM. Snapshot ou sauvegarde ?
b) Le NVMe du serveur tombe en panne. Lesquels des deux te permettent de récupérer la VM `dev` ?
c) Pourquoi ne faut-il pas garder des dizaines de snapshots pendant des mois ?
d) Énonce la règle 3-2-1. Lesquels de ses trois chiffres ton homelab ne satisfait-il pas encore à la fin du lab ?

---

## 🧪 Lab

Les exercices P01.7 à P01.11 se font en suivant `03_lab.md`. Note dans ta feuille de réponses ce que le lab demande de noter.

### P01.7 — Créer la VM `dev` 🧪 ★★ ⏱️ 2 h
*P01 §3, §4, §7 et §10 · lab, étapes A à D et F*

Fais l'état des lieux de ton serveur, crée le modèle Ubuntu 26.04 et la VM `dev`, monte `/data` et installe le workbook. Note : la version de Proxmox, tes stockages et leur disque, les adresses (serveur, box, VM) et la sortie de `python 00_setup/check_env.py`.

### P01.8 — SSH, VS Code et JupyterLab à distance 🧪 ★★ ⏱️ 1 h 15
*P01 §6 et §8 · lab, étapes B, E et J*

Crée ta paire de clés, connecte-toi par `ssh dev`, ouvre la VM dans VS Code, et accède à JupyterLab par un tunnel (`ssh dev-jupyter`). Note ton fichier `~/.ssh/config` final (sans rien de secret : il n'en contient pas).

### P01.9 — L'effet du type de CPU 📏 🔮 ★★ ⏱️ 30 min
*P01 §4 · lab, étape G*

Écris ta prédiction **avant** l'étape G3, puis remplis le tableau :

| Type de CPU | `kernel` | `threads` | GFLOP/s | AVX-512 selon `check_env.py` |
|---|---|---|---|---|
| `host` | | | | |
| `x86-64-v2-AES` | | | | |

Calcule le rapport des vitesses (`host` / `x86-64-v2-AES`) et compare-le à ta prédiction, puis à la mesure de référence donnée dans la solution.

### P01.10 — Durcir l'accès 🧪 ★★ ⏱️ 45 min
*P01 §9 · lab, étape H*

Vérifie SSH, active le pare-feu et fail2ban, contrôle les mises à jour automatiques, protège Proxmox. Note les lignes clés de `sshd -T`, `ufw status verbose` et `fail2ban-client status sshd`.

### P01.11 — Snapshot, restauration et sauvegarde 🧪 ★ ⏱️ 30 min
*P01 §9 · lab, étape I*

Provoque une erreur volontaire, reviens en arrière par un snapshot, puis crée la sauvegarde hebdomadaire et lance-la une fois. Note le nom du fichier de sauvegarde créé et sa taille.

---

## 🔨 Katas (après le chapitre 0A et le module P00)

Les katas sont dans `mon_travail/P01_homelab/katas/`. Pour chacun : lis la docstring (le contrat), écris le code, puis lance :

```bash
python -m pytest modules/P01_homelab -q
```

### P01.12 — Lire les jeux d'instructions du CPU 🔨 ★★ ⏱️ 25 min
*P01 §4 · `katas/cpu_info.py`*

Écris `cpu_flags(cpuinfo)`, qui extrait les flags du premier processeur d'un texte au format de `/proc/cpuinfo`, et `x86_64_level(flags)`, qui en déduit le niveau x86-64 (1 à 4) d'après le dictionnaire fourni `LEVEL_FLAGS`.

Un des tests compare ton résultat, calculé sur le `/proc/cpuinfo` de ta machine, à celui de la bibliothèque C du système (glibc), qui fait le même calcul pour choisir ses versions optimisées. Sur la VM `dev` en type `host`, tu dois trouver 4.

### P01.13 — Surveiller les disques avec `df` 🔨 ★★ ⏱️ 25 min
*P01 §7 · `katas/disk_usage.py`*

Écris `parse_df(output)`, qui transforme la sortie de `df -P -B1` en une liste de dictionnaires, et `full_filesystems(entries, threshold)`, qui liste les points de montage remplis à `threshold` % ou plus. Attention au point de montage, qui peut contenir des espaces, et à la capacité `-`.

Un des tests compare ta lecture de `df` sur `/` à `shutil.disk_usage`, qui interroge directement le noyau.

### P01.14 — Générer un bloc `~/.ssh/config` 🔨 ★★ ⏱️ 25 min
*P01 §6 · `katas/ssh_config.py`*

Écris `ssh_config_block(...)`, qui produit le bloc `Host` d'un serveur, avec validation des arguments (alias sans espace ni joker, ports entre 1 et 65535…). Un des tests fait lire ton bloc au vrai client SSH (`ssh -G`).

### P01.15 — Le script de sauvegarde bogué 🐛 ★★ ⏱️ 20 min
*P01 §7 · `katas/backup.sh`*

Le script `backup.sh` archive un dossier, mais ses trois tests échouent. Lis son contrat (les commentaires en tête), lis les messages des ❌, puis corrige le script. Pour l'essayer à la main : `bash mon_travail/P01_homelab/katas/backup.sh <dossier> <destination>`, puis `echo $?` pour voir son code de sortie.

---

## 💼 Entretien

Réponds **à voix haute**, en 60 secondes, puis compare avec la réponse modèle.

### P01.16 — « VM ou conteneur ? » 💼 ★ ⏱️ 5 min
*P01 §2*

« Quelle est la différence entre une machine virtuelle et un conteneur ? Quand choisiriez-vous l'un ou l'autre ? »

### P01.17 — « Le serveur ne répond plus en SSH » 💼 ★★ ⏱️ 10 min
*P01 §5, §6 et §7*

« Vous n'arrivez plus à vous connecter en SSH à un serveur de calcul qui marchait hier. Comment procédez-vous ? »

### P01.18 — « Comment sécurises-tu un serveur ? » 💼 ★★ ⏱️ 10 min
*P01 §9*

« On vous confie un serveur Linux neuf, qui hébergera des données et un modèle. Quelles sont les premières mesures de sécurité que vous prenez ? »
