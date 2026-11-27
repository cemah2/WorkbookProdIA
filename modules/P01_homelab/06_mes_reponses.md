# P01 · Mes réponses

> Ta copie personnelle (`mon_travail/P01_homelab/06_mes_reponses.md`). Le code des katas va dans `katas/`.

## P01.1 — VM, LXC ou Docker ?

a)
b)
c)
d)
e)

## P01.2 — Clé publique, clé privée

a)
b)
c)
d)
e)

## P01.3 — Lire une adresse

a)
b)
c)
d)
e)

## P01.4 — Lire des droits Linux

a)
b)
c)
d)
e)

## P01.5 — Processus, signaux et tmux

a)
b)
c)
d)

## P01.6 — Snapshot ou sauvegarde ?

a)
b)
c)
d)

## P01.7 — Créer la VM `dev`

| Élément | Valeur |
|---|---|
| Version de Proxmox | |
| Stockage des disques de VM (et disque physique) | |
| Stockage des données (SSD) | |
| Stockage des sauvegardes (HDD) | |
| Adresse du serveur / préfixe | |
| Passerelle (box) | |
| Adresse de la VM `dev` | |

Sortie de `python 00_setup/check_env.py` (lignes importantes) :

```text

```

## P01.8 — SSH, VS Code et JupyterLab

Mon bloc `~/.ssh/config` :

```text

```

## P01.9 — L'effet du type de CPU

🔮 Ma prédiction (avant l'étape G3) : (a) kernel : … (b) vitesse : …

| Type de CPU | `kernel` | `threads` | GFLOP/s | AVX-512 selon `check_env.py` |
|---|---|---|---|---|
| `host` | | | | |
| `x86-64-v2-AES` | | | | |

Rapport des vitesses : … Comparaison avec ma prédiction et avec la fiche :

## P01.10 — Durcir l'accès

```text
(lignes clés de sshd -T, ufw status verbose, fail2ban-client status sshd)
```

## P01.11 — Snapshot, restauration et sauvegarde

Fichier de sauvegarde créé et sa taille :

## P01.12 à P01.15 — Katas

Notes (ce qui a coincé, ce que j'ai appris) :

## P01.16 à P01.18 — Entretien

Mots-clés de mes réponses :
