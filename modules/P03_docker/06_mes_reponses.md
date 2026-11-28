# P03 · Mes réponses

> Ta copie personnelle (`mon_travail/P03_docker/06_mes_reponses.md`). Les fichiers des katas vont dans `katas/`.

## P03.1 — Image, conteneur, registre

a)
b)
c)
d)
e)
f)

## P03.2 — Quelles couches sont reconstruites ?

a)
b)
c)
d)
e)
f)

## P03.3 — `CMD`, `ENTRYPOINT` et signaux

a)
b)
c)
d)
e)

## P03.4 — Volume, bind mount ou rien ?

a) 1.
   2.
   3.
   4.
b)
c)

## P03.5 — Ports, réseaux et noms

a)
b)
c)
d)
e)

## P03.6 — Une image sûre

a)
b)
c)
d)
e)

## P03.7 — Le Dockerfile de `wordstore`

> Kata : ton fichier est `katas/wordstore.Dockerfile`. Note ici ce qui t'a bloqué, et ce que tu as appris.

## P03.8 — Le `.dockerignore` d'un projet de ML

> Kata : ton fichier est `katas/.dockerignore`. Note ici ce qui t'a bloqué, et ce que tu as appris.

## P03.9 — `wordstore` et PostgreSQL avec Compose

> Kata : ton fichier est `katas/compose.yaml`. Note ici ce qui t'a bloqué, et ce que tu as appris.

## P03.10 — Le Dockerfile qui reconstruit tout

> Kata : ton fichier est `katas/cache.Dockerfile`. Note ici ce qui t'a bloqué, et ce que tu as appris.

## P03.11 — Installer Docker et conteneuriser `textstats`

Bloc `Server` de `docker version` :

```text

```

🔮 Ma prédiction (étape C1) :

Taille du contexte mesurée sans `.dockerignore` : … ; avec : …

Sortie de `textstats` dans un conteneur :

```text

```

## P03.12 — Taille et temps de build : naïf, cache, multi-étapes

🔮 Mes prédictions (étape D3) :

(a)
(b)

| Version | `DISK USAGE` | `CONTENT SIZE` | Build à froid | Après modification du code | Installation au second build |
|---|---|---|---|---|---|
| naïve | | | | | |
| *slim* | | | | | |
| multi-étapes | | | | | |

Ce qui explique les écarts (trois phrases) :

## P03.13 — Le conteneur qui ne voit pas sa base

🔮 Mon hypothèse (avant de lire les journaux) :

Cause 1 (et la ligne de journal qui la révèle) :

Cause 2 (et la ligne de journal qui la révèle) :

Mes corrections :

## P03.14 — Un registre privé sur la VM `services`

Sur `dev`, à travers le tunnel (`curl -s localhost:5000/v2/textstats/tags/list`) :

Sur `services`, `textstats` lancé depuis l'image du registre :

```text

```

Depuis mon ordinateur, `http://192.168.1.51:5000/v2/_catalog` :

## P03.15 — « Écrivez le Dockerfile d'une API Python »

Points clés de ma réponse (après l'avoir dite à voix haute) :

Ce que j'ai oublié, par rapport à la réponse modèle :

## P03.16 — « Où mettez-vous les secrets d'un conteneur ? »

Points clés de ma réponse (après l'avoir dite à voix haute) :

Ce que j'ai oublié, par rapport à la réponse modèle :

## P03.17 — « Votre conteneur redémarre en boucle »

Points clés de ma réponse (après l'avoir dite à voix haute) :

Ce que j'ai oublié, par rapport à la réponse modèle :
