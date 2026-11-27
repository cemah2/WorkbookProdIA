# P01 · Ton homelab — indices

> Mode d'emploi : bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3. La solution (`05_solutions.md`) seulement après.

### P01.1 — VM, LXC ou Docker ?
1. Le tableau de P01 §2 compare les trois : noyau, contenu, isolation, usage typique.
2. Pose-toi deux questions : faut-il un **autre noyau** (un autre système) ? Livre-t-on **une application** ou une **machine** ?
3. Windows a son propre noyau : seule une VM peut le faire tourner. Docker « emballe » une application ; LXC imite une petite machine Linux.

### P01.2 — Clé publique, clé privée
1. Relis la définition et l'intuition du cadenas en P01 §6.
2. Ce qui est **public** peut être donné à tous ; ce qui est **privé** ne quitte jamais ton ordinateur.
3. `known_hosts` concerne l'autre sens de la vérification : qui est le **serveur**, pas qui est l'utilisateur.

### P01.3 — Lire une adresse
1. P01 §5 : adresse IP, préfixe, port, `localhost`, NAT, et le tableau des messages d'erreur.
2. Avec `/24`, les **trois** premiers nombres sont ceux du réseau. Un service qui écoute sur `127.0.0.1` n'accepte que les connexions venues de la même machine.
3. Pour d) : quelle machine fait le lien entre ton réseau privé et Internet, et laisse-t-elle entrer des connexions qu'on ne lui a pas demandé de transmettre ?

### P01.4 — Lire des droits Linux
1. P01 §7, « Utilisateurs, `sudo` et droits » : un caractère de type, puis trois groupes `rwx` (propriétaire, groupe, autres).
2. Découpe chaque ligne : `-` `rw-` `---` `---` pour la première. Pour un dossier, `x` permet d'y entrer.
3. Pour e) : r = 4, w = 2, x = 1 ; additionne dans chaque groupe (`rwx` = 7).

### P01.5 — Processus, signaux et tmux
1. P01 §7 : « Processus et signaux », « Les ressources de la machine » et « `tmux` ».
2. `SIGTERM` laisse au programme le temps de s'arrêter proprement ; `SIGKILL` non. Un programme lancé dans une session SSH est rattaché à cette session.
3. La combinaison `tmux` commence par Ctrl+B ; dans `free`, une colonne tient compte du cache que Linux peut libérer.

### P01.6 — Snapshot ou sauvegarde ?
1. Le tableau « Snapshot ou sauvegarde » de P01 §9.
2. Où est enregistré un snapshot ? Où est enregistrée une sauvegarde `vzdump` vers `hdd-backup` ?
3. Pour d) : compte les copies, les supports et les lieux à la fin de l'étape I du lab.

### P01.7 — Créer la VM `dev`
1. Suis `03_lab.md` dans l'ordre ; chaque étape donne le résultat attendu.
2. La plupart des erreurs viennent d'un nom de stockage (`pvesm status`) ou d'une adresse IP (étape A2) différents des exemples.
3. Si la VM ne démarre pas ou reste muette : `qm terminal 101` montre la console ; vérifie aussi l'onglet **Hardware** (disque `scsi0`, ordre de démarrage) et **Cloud-Init** (puis **Regenerate Image**).

### P01.8 — SSH, VS Code et JupyterLab à distance
1. Étapes B, E et J du lab ; P01 §6 pour le principe des clés et du tunnel.
2. `Permission denied (publickey)` : la clé publique de l'onglet Cloud-Init n'est pas celle de ton fichier `.pub`, ou l'utilisateur n'est pas `ml`. `ssh -v dev` détaille chaque étape de la connexion.
3. Le tunnel ne fonctionne que si la session `ssh dev` qui l'a ouvert est toujours active, et si JupyterLab tourne (`systemctl --user status jupyter`).

### P01.9 — L'effet du type de CPU
1. P01 §4, « Le type de CPU » : quelles instructions voit une VM en `x86-64-v2-AES` ?
2. NumPy choisit sa variante de calcul (le `kernel` OpenBLAS) d'après les instructions visibles. Le tableau de la fiche donne les vitesses mesurées pour trois variantes.
3. Compte le nombre de nombres traités par instruction dans chaque cas (§4, l'intuition des instructions vectorielles), et souviens-toi que le niveau 2 n'a pas non plus les instructions FMA (une multiplication et une addition en une seule instruction). Ta prédiction doit porter sur un **ordre de grandeur**, pas sur une valeur exacte.

### P01.10 — Durcir l'accès
1. Étape H du lab ; P01 §9 pour le pourquoi de chaque mesure.
2. Toujours dans cet ordre : snapshot, autoriser SSH (`ufw allow OpenSSH`), puis activer le pare-feu ; garder une session ouverte et vérifier depuis une deuxième.
3. Bloqué dehors : console de Proxmox (**VM 101 → Console**, connexion avec le mot de passe de `ml`), ou **Rollback** du snapshot `avant-durcissement`.

### P01.11 — Snapshot, restauration et sauvegarde
1. Étape I du lab.
2. Le snapshot se prend et se restaure dans **VM 101 → Snapshots** ; la sauvegarde se planifie dans **Datacenter → Backup**.
3. Si **Run now** échoue : lis le journal de la tâche (double-clic dans le panneau du bas) ; la cause la plus fréquente est un stockage qui n'accepte pas le contenu « VZDump backup file ».

### P01.12 — Lire les jeux d'instructions du CPU
1. Lis le contrat de `cpu_flags` : la ligne à trouver commence par la clé `flags`, suivie de tabulations, d'un deux-points et de la liste.
2. Pour `cpu_flags` : parcours les lignes (`splitlines()`), coupe chacune au premier `:` (`partition(":")`), compare la clé **nettoyée** à `"flags"`. Pour `x86_64_level` : teste les niveaux 2, 3, 4 dans l'ordre et arrête-toi au premier incomplet ; l'opérateur `<=` entre deux ensembles teste l'inclusion.
3. Squelette :
   ```python
   for line in cpuinfo.splitlines():
       key, sep, value = line.partition(":")
       if sep and key.strip() == "flags":
           return ...
   raise ValueError(...)
   ```

### P01.13 — Surveiller les disques avec `df`
1. Lis le contrat de `parse_df` : une ligne d'en-tête, puis six colonnes, la dernière pouvant contenir des espaces.
2. `line.split(maxsplit=5)` découpe aux espaces au plus 5 fois : les cinq premières colonnes, puis tout le reste de la ligne en une seule chaîne. La capacité `31%` devient un entier avec `int(capacity.rstrip("%"))`.
3. Squelette :
   ```python
   filesystem, size, used, available, capacity, mountpoint = line.split(maxsplit=5)
   entry = {"filesystem": filesystem, "size": int(size), ...,
            "use_percent": None if capacity == "-" else ..., "mountpoint": mountpoint}
   ```

### P01.14 — Générer un bloc `~/.ssh/config`
1. Lis le contrat : l'ordre exact des lignes, quatre espaces, un saut de ligne final, et la liste des cas qui lèvent `ValueError`.
2. Valide d'abord tous les arguments (une petite fonction d'aide pour « chaîne non vide sans espace », une autre pour « port entre 1 et 65535 »), puis construis une liste de lignes et assemble-la avec `"\n".join(lines) + "\n"`.
3. Pour détecter un espace : `any(c.isspace() for c in value)` ; les lignes de tunnel : `f"    LocalForward {local_port} {remote_host}:{remote_port}"`.

### P01.15 — Le script de sauvegarde bogué
1. Relis le contrat en tête du script, puis les trois règles de P01 §7, « Un script bash robuste », et les constructions de base juste avant. Chaque test vérifie une phrase du contrat ; le message `basename: extra operand` est un indice.
2. Il manque : des guillemets autour de chaque variable, la création du dossier de destination, la vérification que la source existe, et l'arrêt au premier échec.
3. Les lignes à ajouter ou corriger : `set -euo pipefail` en tête ; `if [[ ! -d "$SRC" ]]; then echo "…" >&2; exit 1; fi` ; `mkdir -p "$DEST"` ; `NAME=$(basename "$SRC")` ; et des guillemets dans la commande `tar`, y compris autour de `$(dirname "$SRC")`.
