# P04 · Lab — lire, interroger, valider et versionner le journal de TriVision (exercices P04.15 à P04.17)

| | |
|---|---|
| **Machines** | 🖥️ la VM `dev` (étapes A à F), puis la VM `services` (étape G) |
| **Durée** | 4 h environ, en trois séances possibles : A à D (1 h 30), E et F (1 h 15), G (1 h 15) |
| **Ce qui change** | sur `dev` : cinq paquets Python de plus dans le `.venv` du workbook, le dossier `/data/trivision` (environ 160 Mo), un conteneur PostgreSQL et son volume (environ 400 Mo), l'outil `dvc` (dans `~/.local/bin`), un nouveau projet git `~/projets/trivision-data` (environ 370 Mo : deux versions du journal et le cache de DVC) ; sur `services` : un conteneur Garage et ses deux volumes |
| **Prérequis** | P03 (Docker et Compose sur `dev` et sur `services`, fichier de mot de passe, tunnel SSH de `dev` vers `services`) ; pour l'étape E, le kata P04.9 réussi ; les sections du cours indiquées à chaque étape |
| **Snapshot conseillé** | de la VM `services` avant l'étape G (un nouveau service à côté du registre de P03) |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération du module (2 vCPU, 8 Gio de mémoire, Python 3.13, Docker Engine 29.9.3, Compose 5.7.1, PostgreSQL 18.7, Garage 2.6.0, DVC 3.67.1). Le générateur est **déterministe** (même graine, mêmes données) : tu dois retrouver exactement les mêmes nombres de lignes, les mêmes tailles de fichiers, les mêmes moyennes et les mêmes empreintes (seules exceptions : le numéro du doublon signalé à l'étape F4 et les **estimations** du planificateur de PostgreSQL à l'étape F5, qui reposent sur un échantillon tiré au hasard). Les **durées**, elles, dépendent de la machine : ta VM `dev` (12 vCPU) sera plus rapide, surtout pour les outils qui travaillent sur plusieurs cœurs (PyArrow, DuckDB, Polars, PostgreSQL).

> ⚠️ **Une commande à la fois** — Colle les commandes une par une et lis le résultat de chacune. Si une commande affiche une erreur, arrête-toi et corrige avant de continuer.

---

## Étape A · Préparer l'environnement et les données (P04.15, 20 min)

*Cours §1.*

**A1. Les nouveaux paquets.** Dans la VM `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
uv pip install -r requirements.txt
```

`git pull` récupère le module P04 et le nouveau `requirements.txt`, qui ajoute cinq paquets (`# P04` en commentaire) : PyArrow, DuckDB, Polars, pandera et psycopg. `uv pip install -r` installe ce qui manque dans l'environnement actif, aux versions figées.

**Résultat attendu** : quelques lignes `+ duckdb==2.0.1`, `+ polars==2.2.0`, `+ pandera==0.36.0`, `+ psycopg==3.3.9`, `+ pyarrow==26.0.1` (et leurs dépendances). Vérifie :

```bash
python -c "import pyarrow, duckdb, polars, pandera, psycopg; print(pyarrow.__version__, duckdb.__version__, polars.__version__, pandera.__version__, psycopg.__version__)"
```

**Résultat attendu** : `26.0.1 2.0.1 2.2.0 0.36.0 3.3.9`.

**A2. Le module.**

```bash
python tools/start_module.py P04
```

**Résultat attendu** : la liste des fichiers copiés dans `mon_travail/P04_donnees/` : les huit katas, la feuille de réponses, et le dossier `lab/` (le générateur, six scripts, les dossiers `postgres/` et `garage/`).

**A3. Générer le journal.** `/data` est le disque de données de la VM, sur le SSD (P01, étape F) :

```bash
mkdir -p /data/trivision
cd ~/WorkbookProdIA/mon_travail/P04_donnees/lab
python make_trivision.py --out /data/trivision/raw
ls -lh /data/trivision/raw
head -3 /data/trivision/raw/events.csv
```

- `mkdir -p` crée le dossier (et ses parents), sans erreur s'il existe déjà ;
- `--out` : le dossier où écrire les trois fichiers ; les autres options gardent leur valeur par défaut (`--rows 2000000`, `--seed 2026`) ;
- `head -3` affiche les trois premières lignes d'un fichier.

**Résultat attendu** (quelques secondes) :

```text
2001988 events written to /data/trivision/raw/events.csv
total 106M
-rw-r--r-- 1 root root  227 Nov 28 02:05 classes.csv
-rw-r--r-- 1 root root 106M Nov 28 02:05 events.csv
-rw-r--r-- 1 root root  145 Nov 28 02:05 lines.csv
"event_id","ts","line_id","class_id","confidence","latency_ms","weight_g","checked_class_id"
1,2026-03-02T00:00:00.338Z,4,8,0.9504,11.84,60.4,
2,2026-03-02T00:00:01.813Z,2,1,0.8123,74.1,46.4,
```

(Chez toi, le propriétaire est `ml` et la date est la tienne.) 2 001 988 événements et non 2 000 000 : le générateur a ajouté 1 988 événements **renvoyés** (des doublons), comme un vrai système de journalisation qui renvoie un message quand il n'a pas reçu d'accusé de réception (cours §1). La dernière colonne est vide : l'objet n'a pas été vérifié par un opérateur.

---

## Étape B · 📏🔮 CSV ou Parquet (P04.15, 30 min)

*Cours §2 et §3.*

**B1. 🔮 Prédis avant de mesurer.** Écris tes trois réponses dans ta feuille (P04.15), **avant** l'étape B2 :

1. `events.csv` pèse 105,1 Mio. Le même tableau en Parquet compressé avec zstd pèsera environ : a) 100 Mio ; b) 50 Mio ; c) 25 Mio ; d) 5 Mio.
2. Lire **une seule colonne** (`latency_ms`) : Parquet sera plus rapide que le CSV lu avec `usecols` de : a) moins de 3 fois ; b) 3 à 10 fois ; c) 10 à 100 fois ; d) plus de 100 fois.
3. `pd.read_csv` avec `parse_dates=["ts"]`, comparé au même appel sans : a) même durée ; b) environ 1,5 fois plus lent ; c) environ 3 fois plus lent ; d) plus de 10 fois plus lent.

**B2. Mesurer.** Le script `bench_formats.py` lit le CSV de plusieurs façons, écrit deux fichiers Parquet (snappy et zstd), puis relit. Chaque durée est la **meilleure de trois** exécutions : la première paie aussi la lecture du disque, les suivantes trouvent le fichier dans le cache du système (la mémoire où Linux garde les fichiers lus récemment). Lis le script (une cinquantaine de lignes), puis :

```bash
python bench_formats.py /data/trivision
```

**Résultat attendu** (machine de génération, une demi-minute environ) :

```text
read_csv, ts left as text              1.25 s
read_csv, parse_dates=['ts']           4.33 s
read_csv engine='pyarrow'              0.26 s   (ts: datetime64[ns, UTC])
rows: 2,001,988   in memory:   122.2 MiB
to_parquet snappy                      0.27 s
to_parquet zstd                        0.31 s
size events.csv               105.1 MiB
size events_snappy.parquet     33.0 MiB
size events.parquet            26.4 MiB
read_parquet (all columns)             0.08 s
one column from CSV (usecols)          0.34 s
one column from Parquet (columns=)    0.011 s
```

Remplis le tableau 📏 de ta feuille (colonne « ta VM `dev` ») et compare à tes prédictions. Les tailles doivent être identiques aux octets près ; les durées, plus courtes chez toi.

**B3. Comprendre.** Deux constats demandent une explication.

*Pourquoi le moteur `pyarrow` est-il si rapide ?* Il lit le fichier avec plusieurs threads, et il **reconnaît seul** les dates au format ISO 8601 (`2026-03-02T00:00:00.338Z`) : la colonne `ts` arrive déjà en `datetime64[ns, UTC]`. Avec le moteur par défaut (`c`), c'est la conversion des dates qui coûte cher : 1,25 s sans, 4,33 s avec.

> ⚠️ **`engine="pyarrow"` et `parse_dates`** — N'ajoute pas `parse_dates=["ts"]` au moteur `pyarrow` : pandas reconvertirait la colonne déjà convertie. À la génération, `pd.read_csv(csv, parse_dates=["ts"], engine="pyarrow")` a pris 5,19 s, contre 0,26 s sans `parse_dates`.

*Pourquoi Parquet est-il quatre fois plus petit ?* Regarde l'intérieur du fichier :

```bash
python inspect_parquet.py /data/trivision/events.parquet
```

**Résultat attendu** :

```text
rows: 2,001,988   row groups: 2   columns: 8
column                stored    encoded  min .. max (row group 0)
event_id             2.5 MiB   15.8 MiB  1 .. 1047612
ts                  13.0 MiB   15.8 MiB  2026-03-02 00:00:00.338000+00:00 .. 2026-03-16 16:06:46.301000+00:00
line_id              0.6 MiB    0.7 MiB  1 .. 9
class_id             0.7 MiB    0.7 MiB  1 .. 8
confidence           3.2 MiB    3.2 MiB  0.1332 .. 1.7
latency_ms           3.2 MiB    3.3 MiB  -1.0 .. 122.93
weight_g             3.1 MiB    3.2 MiB  2.9 .. 817.4
checked_class_id     0.2 MiB    0.3 MiB  1.0 .. 8.0
```

- `encoded` : la taille après l'**encodage** (cours §2) ; `stored` : la taille sur le disque, après la compression zstd.
- `line_id` et `class_id` : 2 millions d'entiers de 8 octets (15,3 Mio en mémoire) deviennent 0,7 Mio grâce à l'encodage par **dictionnaire** : peu de valeurs différentes, chacune remplacée par un petit code.
- `event_id` : l'encodage n'y gagne rien (15,8 Mio), mais zstd compresse très bien des entiers qui se suivent (2,5 Mio).
- `ts` : des instants presque tous différents, au millième de seconde : ni l'un ni l'autre n'aide beaucoup. C'est la plus grosse colonne.
- Les colonnes `min .. max` sont les **statistiques** du premier groupe de lignes (*row group*). Les lignes sont rangées par date : le groupe 0 couvre du 2 au 16 mars. Une requête sur le 10 mars peut sauter le groupe 1 sans le lire. Elles révèlent déjà deux défauts du journal : une `confidence` de 1,7 et une latence de −1.

---

## Étape C · SQL sur les fichiers avec DuckDB (P04.15, 25 min)

*Cours §4.*

**C1. 🔮 Prédis.** La même requête SQL (un filtre, un regroupement par ligne, une moyenne) lancée par DuckDB sur `events.csv` puis sur `events.parquet` : Parquet sera plus rapide de : a) moins de 2 fois ; b) 2 à 5 fois ; c) 5 à 50 fois ; d) plus de 50 fois.

**C2. Le script.** Lis `duck.py`. Il lance la requête sur les deux fichiers (deux fois chacune, pour mesurer avec le fichier en cache), puis une jointure avec les deux petites tables, dont il récupère le résultat en DataFrame pandas (`.df()`). `.fetchall()` renvoie le résultat sous forme de liste Python de tuples (une ligne = un tuple) ; `GROUP BY ALL` est un raccourci propre à DuckDB : regrouper par toutes les colonnes du `SELECT` qui ne sont pas des agrégats (ici `l.site, c.name`) :

```bash
python duck.py /data/trivision
```

**Résultat attendu** :

```text
CSV      0.215 s  [(1, 599805, 23.99), (2, 599838, 24.02), (3, 499548, 27.0), (4, 299756, 24.03), (9, 1049, 24.67)]
Parquet  0.015 s  [(1, 599805, 23.99), (2, 599838, 24.02), (3, 499548, 27.0), (4, 299756, 24.03), (9, 1049, 24.67)]
       site        name       n
0      Lyon  bottle_pet  264324
1      Lyon      carton  215862
2      Lyon       paper  180153
3  Grenoble  bottle_pet  176005
4  Grenoble      carton  144471
```

Trois choses à remarquer :
- les deux fichiers donnent **exactement** le même résultat : seul le temps change ;
- la ligne de convoyage 3 est plus lente (27 ms en moyenne contre 24) ;
- une ligne **9** apparaît, avec 1 049 événements : il n'existe que quatre lignes. Ce défaut sera attrapé à l'étape E.

**C3. À toi.** Lance Python dans le dossier des données, puis écris tes requêtes en SQL :

```bash
cd /data/trivision
python
```

```python
import duckdb

duckdb.sql("SELECT count(*) FROM 'events.parquet'").show()
```

`duckdb.sql(...)` lance la requête dans une base en mémoire ; `.show()` affiche le résultat sous forme de tableau. Un nom de fichier entre apostrophes se lit comme une table ; `read_csv('raw/classes.csv')` lit un CSV. Écris maintenant, en ne gardant que les événements valides (`confidence` entre 0 et 1, `latency_ms` positive ou nulle) :

1. pour chaque **nom** de classe (table `classes`), le nombre d'événements et la part de prédictions peu sûres (`confidence < 0.6`), arrondie à 3 décimales, de la plus forte à la plus faible ;
2. pour chaque ligne (sur **tous** les événements, cette fois), le nombre d'événements, le nombre de poids manquants (`weight_g IS NULL`) et leur pourcentage, arrondi à 2 décimales.

Les outils SQL utiles sont au cours §4 (jointure, `CASE WHEN`, `count(*) FILTER (WHERE …)`). `exit()` (ou Ctrl+D) quitte Python. **Résultat attendu** : pour 1), huit classes, toutes entre 0,070 et 0,072 (`glass_jar` en tête avec 120 023 événements) : dans ce journal synthétique, aucune classe n'est plus difficile qu'une autre ; un vrai journal montrerait des écarts. Pour 2), avec `.show()` (la deuxième ligne de l'en-tête donne le type de chaque colonne) :

```text
┌─────────┬──────────┬───────────┬─────────────┐
│ line_id │ n_events │ n_missing │ pct_missing │
│  int64  │  int64   │   int64   │   double    │
├─────────┼──────────┼───────────┼─────────────┤
│       1 │   600405 │         0 │         0.0 │
│       2 │   600413 │         0 │         0.0 │
│       3 │   500039 │         0 │         0.0 │
│       4 │   300082 │     18043 │        6.01 │
│       9 │     1049 │         7 │        0.67 │
└─────────┴──────────┴───────────┴─────────────┘
```

La balance de la ligne 4 perd 6 % des pesées. Ce n'est **pas** un défaut des données : le journal dit la vérité sur une balance en panne. Une valeur manquante légitime se garde (et se signale au service maintenance) ; une valeur impossible se retire. Les requêtes de référence sont dans `05_solutions.md` (P04.15).

---

## Étape D · Polars en mode paresseux (P04.15, 15 min)

*Cours §6.*

**D1. Le plan.** Lis `polars_lazy.py` : la requête est **décrite** (`scan_parquet`, `filter`, `group_by`, `agg`, `sort`), puis `explain()` affiche ce que Polars **va** faire, et `collect()` l'exécute.

```bash
cd ~/WorkbookProdIA/mon_travail/P04_donnees/lab
python polars_lazy.py /data/trivision
```

**Résultat attendu** :

```text
SORT BY [col("line_id")]
  AGGREGATE[maintain_order: false]
    [len().alias("n_events"), col("latency_ms").quantile([0.95]).alias("p95_latency_ms")] BY [col("line_id")]
    FROM
    simple π 2/2 ["line_id", "latency_ms"]
      Parquet SCAN [/data/trivision/events.parquet]
      PROJECT 3/8 COLUMNS
      SELECTION: (col("confidence").is_between([0.0, 1.0]) & (col("latency_ms") >= 0.0))
      ESTIMATED ROWS: 2001988
collect: 0.079 s
shape: (5, 3)
┌─────────┬──────────┬────────────────┐
│ line_id ┆ n_events ┆ p95_latency_ms │
│ ---     ┆ ---      ┆ ---            │
│ i64     ┆ u32      ┆ f64            │
╞═════════╪══════════╪════════════════╡
│ 1       ┆ 599805   ┆ 46.46          │
│ 2       ┆ 599838   ┆ 46.63          │
│ 3       ┆ 499548   ┆ 49.52          │
│ 4       ┆ 299756   ┆ 46.52          │
│ 9       ┆ 1049     ┆ 46.42          │
└─────────┴──────────┴────────────────┘
```

Le plan se lit **de bas en haut** :
- `Parquet SCAN` … `PROJECT 3/8 COLUMNS` : le lecteur ne lira que 3 colonnes sur 8 (`confidence`, `latency_ms`, `line_id`) : Polars a vu que les autres ne servent à rien (*projection pushdown*) ;
- `SELECTION:` : le filtre est appliqué **pendant** la lecture, pas après (*predicate pushdown*) ;
- `simple π 2/2` : après le filtre, seules 2 colonnes continuent (π, la lettre grecque pi, note une projection : un choix de colonnes) ;
- `AGGREGATE[maintain_order: false]` : le regroupement ne garantit **aucun ordre** des groupes ; c'est pour cela que la requête finit par `sort`.

Le 95ᵉ centile (`quantile(0.95)`, cours §6) de la ligne 3 dépasse celui des autres de 3 ms : la moyenne de l'étape C le laissait déjà deviner.

**D2. CSV ou Parquet, en paresseux.** Dans une copie du script (`cp polars_lazy.py polars_csv.py`), remplace `pl.scan_parquet(root / "events.parquet")` par `pl.scan_csv(root / "raw" / "events.csv")`, et lance-la. **Résultat attendu** : le même tableau ; dans le plan, `Csv SCAN` avec toujours `PROJECT 3/8 COLUMNS` (un CSV se lit pourtant ligne par ligne : Polars découpe les lignes, puis ne **convertit** que les trois colonnes utiles), et `ESTIMATED ROWS: 2204818` (une estimation tirée de la taille du fichier). Pour comparer honnêtement, lance chaque version deux fois et garde la seconde durée (le fichier est alors dans le cache du système ; le 0,079 s de l'étape D1 était une première exécution). À la génération : 0,140 s pour le CSV, 0,045 s pour le Parquet.

---

## Étape E · Valider le journal (P04.16, 15 min)

*Cours §7 · Il te faut le kata P04.9 réussi : `python -m pytest modules/P04_donnees/tests/test_schema.py -q` doit être vert.*

**E1. Lancer la validation.** Le script `validate.py` importe **ton** schéma (`../katas/schema.py`), lit `events.parquet` et valide tout le tableau en mode `lazy=True` (toutes les erreurs, pas seulement la première), puis résume les erreurs par colonne et par règle :

```bash
python validate.py /data/trivision
```

**Résultat attendu** (une seconde) :

```text
column      check                                           
confidence  in_range(0, 1)                                       954
event_id    field_uniqueness                                    3976
latency_ms  greater_than_or_equal_to(0)                         1038
line_id     isin([1, 2, 3, 4])                                  1049
ts          less_than_or_equal_to(2030-01-01 00:00:00+00:00)     190
7201 invalid rows out of 2,001,988
```

**E2. Lire le résultat.** Compare avec la liste des défauts plantés, dans l'en-tête de `make_trivision.py`. Réponds dans ta feuille (P04.16) :
- pourquoi 3 976 erreurs d'unicité pour 1 988 événements renvoyés ?
- pourquoi `weight_g` n'apparaît-il pas, alors que 18 050 poids manquent ?
- que faire des 7 201 lignes invalides : les corriger, les supprimer, ou les mettre de côté ?

Tu vas maintenant charger ce journal **tel quel** dans une base PostgreSQL, voir la base refuser les doublons, puis le nettoyer en SQL.

---

## Étape F · 🧪 PostgreSQL dans Docker (P04.16, 1 h)

*Cours §5.*

**F1. Démarrer la base.** Le fichier `postgres/compose.yaml` décrit un service `db` (image `postgres:18`) : mot de passe par un secret, données dans un volume nommé, port 5432 publié sur `127.0.0.1` seulement, `healthcheck` (P03 §6). Lis-le, puis :

```bash
cd ~/WorkbookProdIA/mon_travail/P04_donnees/lab/postgres
openssl rand -hex 16 > db_password.txt && chmod 644 db_password.txt
docker compose up -d --wait
docker compose ps --format "table {{.Name}}\t{{.Status}}\t{{.Ports}}"
docker compose exec db postgres --version
```

- `openssl rand -hex 16` tire 16 octets au hasard et les écrit en hexadécimal (32 caractères) : un mot de passe que personne ne devinera ; `chmod 644` le rend lisible par l'utilisateur du conteneur (P03 §4, piège « un fichier monté illisible ») ;
- `--wait` rend la main quand le service est en bonne santé ;
- `--format "table …"` choisit les colonnes affichées.

**Résultat attendu** (au premier lancement, des lignes `Network …`, `Volume …` et `Container … Created`, `Starting`, `Started` s'affichent d'abord) :

```text
 Container postgres-db-1 Waiting 
 Container postgres-db-1 Healthy 
NAME            STATUS                   PORTS
postgres-db-1   Up 2 seconds (healthy)   127.0.0.1:5432->5432/tcp
postgres (PostgreSQL) 18.7 (Debian 18.7-1.pgdg13+5)
```

(Le nom du conteneur vient du dossier : `postgres-db-1`. Le numéro de version peut être plus récent chez toi.)

> ⚠️ **Le fichier de mot de passe reste local** — Tu commites ton travail de `mon_travail/` (P00) : `db_password.txt` ne doit pas partir avec. Le `.gitignore` du workbook l'exclut (règle `*password*.txt`, ajoutée avec ce module) ; vérifie-le : `git -C ~/WorkbookProdIA check-ignore -v mon_travail/P04_donnees/lab/postgres/db_password.txt` doit afficher la règle. Une ligne vide voudrait dire que le fichier **serait** commité.

**F2. Charger le journal.** Lis `load_pg.py` : il crée les trois tables (la table `events` **sans aucune contrainte**, parce que le journal brut contient des doublons et des erreurs), puis envoie chaque CSV avec la commande `COPY` (cours §5), par blocs de 1 Mio, dans **une seule transaction** :

```bash
cd ..
python load_pg.py /data/trivision postgres/db_password.txt
```

**Résultat attendu** :

```text
lines            4 rows    0.00 s
classes          8 rows    0.00 s
events   2,001,988 rows    2.16 s
```

**F3. Explorer avec `psql`.** `psql` est le client en ligne de commande de PostgreSQL ; il est déjà dans l'image, on le lance **dans** le conteneur :

```bash
docker compose -f postgres/compose.yaml exec db psql -U trivision -d trivision
```

(`-f` : le fichier Compose à utiliser ; `-U` : l'utilisateur ; `-d` : la base.) L'invite devient `trivision=#`. Les commandes qui commencent par `\` sont propres à `psql` ; tout le reste est du SQL, **terminé par un point-virgule**. Tape :

```text
\dt
\d events
```

**Résultat attendu** : la liste des trois tables (`classes`, `events`, `lines`, propriétaire `trivision`), puis les huit colonnes d'`events` avec leurs types (`bigint`, `timestamp with time zone`, `integer`, `double precision`) et une colonne `Nullable` vide : aucune contrainte.

**F4. La base refuse les doublons.** Une **clé primaire** (cours §5) impose qu'un `event_id` soit unique et jamais vide :

```sql
ALTER TABLE events ADD PRIMARY KEY (event_id);
```

**Résultat attendu** :

```text
ERROR:  could not create unique index "events_pkey"
DETAIL:  Key (event_id)=(2380) is duplicated.
```

(Le numéro peut différer, avec parfois une ligne `CONTEXT:  parallel worker` : PostgreSQL construit l'index avec plusieurs processus, et c'est le premier qui tombe sur un doublon qui le signale.) La base refuse d'imposer une règle que les données violent déjà, et donne le premier contre-exemple. La table n'a pas changé.

**F5. Un index, et le plan de la requête.** Une requête typique : combien d'objets la ligne 3 a-t-elle triés le 10 mars, et en combien de temps en moyenne ? `EXPLAIN ANALYZE` exécute la requête et affiche **comment** PostgreSQL l'a faite, avec les durées. Lance-la deux fois (la première lit le disque, la seconde trouve les données en mémoire) :

```sql
EXPLAIN (ANALYZE, BUFFERS OFF)
SELECT count(*), round(avg(latency_ms)::numeric, 2)
FROM events
WHERE line_id = 3 AND ts >= '2026-03-10' AND ts < '2026-03-11';
```

(`BUFFERS OFF` masque les compteurs de mémoire, pour un plan plus court ; `::numeric` convertit en nombre décimal exact, que `round(…, 2)` sait arrondir.) **Résultat attendu** (extrait de la seconde exécution) :

```text
   ->  Parallel Seq Scan on events  (cost=0.00..33429.83 rows=7634 width=8) (actual time=31.548..62.853 rows=5981.33 loops=3)
         Filter: ((ts >= '2026-03-10 00:00:00+00'::timestamp with time zone) AND (ts < '2026-03-11 00:00:00+00'::timestamp with time zone) AND (line_id = 3))
         Rows Removed by Filter: 661348
 Execution Time: 67.755 ms
```

Les estimations (`cost=…`, `rows=7634`) peuvent différer un peu chez toi : `ANALYZE` calcule ses statistiques sur un échantillon tiré au hasard. Les valeurs réelles (`actual … rows=5981.33`, `Rows Removed by Filter: 661348`) sont, elles, identiques. `Parallel Seq Scan` : trois processus (`loops=3`) lisent **toute** la table, chacun un tiers, et jettent 661 348 lignes chacun pour en garder environ 6 000. Crée un index sur les deux colonnes du filtre, mets à jour les statistiques, et relance la même requête (deux fois) :

```sql
\timing on
CREATE INDEX events_line_ts ON events (line_id, ts);
ANALYZE events;
```

(`\timing on` fait afficher par `psql` la durée de chaque commande.)

**Résultat attendu** : `CREATE INDEX` en 0,8 s environ (`Time: 780.769 ms`), puis, pour la requête :

```text
   ->  Bitmap Heap Scan on events  (cost=503.39..20112.99 rows=17801 width=8) (actual time=0.560..2.611 rows=17944.00 loops=1)
         ->  Bitmap Index Scan on events_line_ts  (cost=0.00..498.94 rows=17801 width=0) (actual time=0.492..0.493 rows=17944.00 loops=1)
 Execution Time: 3.802 ms
```

L'index trouve directement les 17 944 lignes concernées (`Bitmap Index Scan`), puis PostgreSQL ne lit que les blocs de la table qui les contiennent (`Bitmap Heap Scan`) : 3,8 ms au lieu de 68 ms. Le prix : l'index occupe de la place (`SELECT pg_size_pretty(pg_relation_size('events_line_ts'));` → `60 MB`, pour une table de `147 MB`) et doit être tenu à jour à chaque insertion. Lance la requête sans `EXPLAIN` : `17944 | 27.09`.

**F6. Nettoyer en SQL.** On construit une table propre : les événements valides, chacun **une** fois (sa première occurrence, la plus ancienne), puis on lui impose les règles :

```sql
CREATE TABLE events_clean AS
SELECT DISTINCT ON (event_id) *
FROM events
WHERE confidence BETWEEN 0 AND 1
  AND latency_ms >= 0
  AND line_id IN (SELECT line_id FROM lines)
  AND ts <= now()
ORDER BY event_id, ts;
ALTER TABLE events_clean ADD PRIMARY KEY (event_id);
ALTER TABLE events_clean
    ADD FOREIGN KEY (line_id) REFERENCES lines (line_id),
    ADD CHECK (confidence BETWEEN 0 AND 1);
SELECT count(*) FROM events_clean;
```

- `DISTINCT ON (event_id)` (propre à PostgreSQL) garde **une** ligne par `event_id` : la première dans l'ordre de `ORDER BY`, ici la plus ancienne (`ts` croissant) ;
- `line_id IN (SELECT line_id FROM lines)` : seulement les lignes de convoyage qui existent (une **sous-requête**) ;
- `now()` : l'instant présent ;
- `FOREIGN KEY … REFERENCES` : une **clé étrangère** (cours §5) ; `CHECK` : une règle sur les valeurs.

**Résultat attendu** : `SELECT 1996772` (en 5 s environ), deux fois `ALTER TABLE` (la seconde commande pose deux contraintes d'un coup), puis `1996772`. Essaie maintenant d'insérer trois événements fautifs, l'un après l'autre :

```sql
INSERT INTO events_clean (event_id, ts, line_id, class_id, confidence, latency_ms) VALUES (5, now(), 1, 1, 0.9, 20);
INSERT INTO events_clean (event_id, ts, line_id, class_id, confidence, latency_ms) VALUES (99999999, now(), 1, 1, 1.7, 20);
INSERT INTO events_clean (event_id, ts, line_id, class_id, confidence, latency_ms) VALUES (99999999, now(), 9, 1, 0.9, 20);
```

**Résultat attendu** : trois refus, chacun avec la règle violée :

```text
ERROR:  duplicate key value violates unique constraint "events_clean_pkey"
DETAIL:  Key (event_id)=(5) already exists.
ERROR:  new row for relation "events_clean" violates check constraint "events_clean_confidence_check"
DETAIL:  Failing row contains (99999999, 2026-11-28 01:15:48.701004+00, 1, 1, 1.7, 20, null, null).
ERROR:  insert or update on table "events_clean" violates foreign key constraint "events_clean_line_id_fkey"
DETAIL:  Key (line_id)=(9) is not present in table "lines".
```

**F7. Une jointure.** La part d'objets recyclables par site, sur la table propre (c'est la requête de ton kata P04.7, sur PostgreSQL cette fois) :

```sql
SELECT l.site, count(*) AS n_events,
       round(avg(CASE WHEN c.recyclable THEN 1.0 ELSE 0.0 END), 3) AS recyclable_share
FROM events_clean AS e
JOIN lines AS l USING (line_id)
JOIN classes AS c USING (class_id)
GROUP BY l.site
ORDER BY l.site;
```

**Résultat attendu** :

```text
   site   | n_events | recyclable_share 
----------+----------+------------------
 Grenoble |   798460 |            0.800
 Lyon     |  1198312 |            0.800
(2 rows)
```

`\q` quitte `psql`.

---

## Étape G · 🧪 Versionner les données avec DVC et Garage (P04.17, 1 h 15)

*Cours §8.*

```mermaid
flowchart LR
    subgraph DEV["VM dev"]
        G["projet git<br/>~/projets/trivision-data<br/>data/raw.dvc"] --- D["data/raw/<br/>(ignoré par git)"]
        C[(".dvc/cache")]
        T["127.0.0.1:3900"]
    end
    subgraph SRV["VM services"]
        GA["conteneur Garage<br/>API S3 sur 127.0.0.1:3900<br/>bucket trivision-data"]
    end
    GH["GitHub<br/>(le code et les .dvc,<br/>jamais les données)"]
    G -- "git push" --> GH
    C -- "dvc push / dvc pull" --> T
    T -- "tunnel SSH" --> GA
```

**G1. Snapshot et kit.** Dans Proxmox : **VM 102 (`services`) → Snapshots → Take Snapshot**, nom `avant-garage`. Puis, **sur `dev`**, copie le kit Garage sur `services` (le bloc `Host services` de ton `~/.ssh/config` sur `dev` date de P03, étape G4) :

```bash
scp -r ~/WorkbookProdIA/mon_travail/P04_donnees/lab/garage services:~/
ssh services
```

**G2. Les secrets de Garage.** Sur `services`, dans `~/garage` : lis `garage.toml` (chaque ligne est commentée) et `compose.yaml`. Garage a besoin de quatre secrets, qu'on écrit dans un fichier `.env`, lu par Compose (`env_file: .env`) et jamais versionné :

```bash
cd ~/garage
{
  echo "GARAGE_RPC_SECRET=$(openssl rand -hex 32)"
  echo "GARAGE_ADMIN_TOKEN=$(openssl rand -base64 32)"
  echo "GARAGE_DEFAULT_ACCESS_KEY=GK$(openssl rand -hex 12)"
  echo "GARAGE_DEFAULT_SECRET_KEY=$(openssl rand -hex 32)"
} > .env
chmod 600 .env
sed 's/=.*/=…/' .env
```

- `{ …; } > .env` : les quatre `echo` écrivent dans le même fichier ; `$(…)` est remplacé par ce qu'affiche la commande entre parenthèses ;
- `GARAGE_RPC_SECRET` : le secret partagé entre les nœuds d'un cluster Garage (64 caractères hexadécimaux, exigés) ;
- `GARAGE_ADMIN_TOKEN` : le jeton de l'API d'administration ;
- `GARAGE_DEFAULT_ACCESS_KEY` et `GARAGE_DEFAULT_SECRET_KEY` : la **clé d'accès** S3 que Garage crée au démarrage (cours §8) ; l'identifiant doit commencer par `GK` et compter 24 caractères hexadécimaux ensuite ;
- `chmod 600` : lisible par toi seul ;
- `sed 's/=.*/=…/'` affiche les noms des variables en masquant les valeurs, pour vérifier sans les montrer.

**Résultat attendu** : les quatre noms, chacun suivi de `=…`.

**G3. Démarrer Garage.**

```bash
docker compose up -d
docker compose ps --format "table {{.Name}}\t{{.Status}}\t{{.Ports}}"
docker compose logs | grep "Creating default"
docker compose exec garage /garage bucket list
```

**Résultat attendu** :

```text
NAME              STATUS         PORTS
garage-garage-1   Up 5 seconds   127.0.0.1:3900->3900/tcp
garage-1  | … INFO garage::server: Creating default access key `GK26074f34198c11cbedba0d6c`
garage-1  | … INFO garage::server: Creating default bucket `trivision-data`
…
ID                Created     Global aliases  Local aliases
804058ee5df33ea7  2026-11-28  trivision-data
```

(Ton identifiant de clé et celui du bucket sont différents. La commande `garage` affiche d'abord deux lignes `INFO`, `Connected to 127.0.0.1:3901, negotiating handshake...` puis `Connection established to …` : elle se connecte au serveur comme le ferait un autre nœud.) `docker compose exec garage /garage status` montre le nœud, en bonne santé, et la place disponible.

> ⚠️ **`Address family not supported by protocol`** — La documentation de Garage écrit les adresses d'écoute `[::]:3900` (IPv6). Là où IPv6 est désactivé, Garage s'arrête avec ce message et le conteneur redémarre en boucle (`Restarting (139)`). Le `garage.toml` du kit écoute donc sur `0.0.0.0` (IPv4), qui marche partout.

`exit` pour revenir sur `dev`.

**G4. Le tunnel depuis `dev`.** Comme pour le registre de P03 (étape G5), dans `~/.ssh/config` **de la VM `dev`** :

```text
Host services-s3
    HostName 192.168.1.51
    User ml
    IdentityFile ~/.ssh/id_ed25519
    LocalForward 127.0.0.1:3900 127.0.0.1:3900
    ExitOnForwardFailure yes
```

```bash
ssh -fN services-s3
curl -s http://127.0.0.1:3900/; echo
```

**Résultat attendu** : une réponse XML de Garage, qui refuse une demande sans clé : `<Code>AccessDenied</Code><Message>Forbidden: Garage does not support anonymous access yet</Message>`. Le refus prouve que le tunnel fonctionne : c'est bien Garage qui répond.

**G5. Installer DVC.** DVC est un outil en ligne de commande, qu'on installe **à part** de l'environnement du workbook avec `uv tool install` : uv lui crée un environnement Python isolé, et place la commande `dvc` dans `~/.local/bin`. `[s3]` ajoute la prise en charge des stockages S3 :

```bash
uv tool install --python 3.13 "dvc[s3]==3.67.1"
dvc --version
```

**Résultat attendu** : une longue liste de paquets installés, puis `Installed 1 executable: dvc`, et `3.67.1`. Si `dvc` est introuvable (`command not found`), uv a affiché un avertissement `~/.local/bin is not on your PATH` : lance `uv tool update-shell`, puis ouvre un nouveau terminal.

**G6. Le projet de données.** Un dépôt git à part, qui ne contiendra que la **description** des données :

```bash
mkdir -p ~/projets/trivision-data && cd ~/projets/trivision-data
git init -b main
dvc config --global core.analytics false
dvc init
git status --short
git commit -m "Initialise DVC"
```

- `dvc config --global core.analytics false` : DVC envoie par défaut des statistiques d'usage anonymes ; on les coupe **avant** la première commande, pour tous tes projets (`--global` écrit dans `~/.config/dvc/config`) ;
- `dvc init` crée le dossier `.dvc/` (configuration et cache) et le fichier `.dvcignore`, et les ajoute lui-même à l'index de git.

**Résultat attendu** : `Initialized empty Git repository in …`, `Initialized DVC repository.` (suivi de quelques liens vers la documentation), puis `A  .dvc/.gitignore`, `A  .dvc/config`, `A  .dvcignore`, et le commit (`3 files changed`).

**G7. Suivre les données.**

```bash
python ~/WorkbookProdIA/mon_travail/P04_donnees/lab/make_trivision.py --out data/raw
dvc add data/raw
cat data/raw.dvc data/.gitignore
md5sum data/raw/events.csv
git add data/raw.dvc data/.gitignore
git commit -m "TriVision log v1 (seed 2026)"
git tag data-v1
```

(`python` est celui du `.venv` du workbook, s'il est encore activé ; sinon, `source ~/WorkbookProdIA/.venv/bin/activate` d'abord.) **Résultat attendu** :

```text
2001988 events written to data/raw/events.csv

To track the changes with git, run:

	git add data/.gitignore data/raw.dvc
…
outs:
- md5: 111692d56df923882706b11a99d845e3.dir
  size: 110241273
  nfiles: 3
  hash: md5
  path: raw
/raw
d87a2649b7f03684fce8831b9596a0eb  data/raw/events.csv
```

- `dvc add` a calculé l'**empreinte MD5** (cours §8) de chaque fichier, rangé une copie dans le cache `.dvc/cache/files/md5/` (le fichier `events.csv` y est sous le nom `d8/7a2649b7f03684fce8831b9596a0eb` : son empreinte), et écrit le petit fichier `data/raw.dvc` ;
- `.dir` : l'empreinte du **dossier**, celle de la liste de ses fichiers et de leurs empreintes ;
- `data/.gitignore` contient `/raw` : git ignorera les données elles-mêmes ;
- `git tag data-v1` donne un nom à ce commit, pour le retrouver.

Tu dois retrouver **exactement** ces empreintes : même générateur, même graine, mêmes octets.

**G8. Le stockage distant.** Déclare le bucket de Garage comme *remote* de DVC (cours §8), et donne-lui la clé d'accès sans l'écrire dans un fichier versionné :

```bash
dvc remote add -d garage s3://trivision-data/dvc
dvc remote modify garage endpointurl http://127.0.0.1:3900
dvc remote modify garage region garage
ssh services 'grep ^GARAGE_DEFAULT_ ~/garage/.env' > ~/.garage-dvc.env && chmod 600 ~/.garage-dvc.env
set -a && source ~/.garage-dvc.env && set +a
dvc remote modify --local garage access_key_id "$GARAGE_DEFAULT_ACCESS_KEY"
dvc remote modify --local garage secret_access_key "$GARAGE_DEFAULT_SECRET_KEY"
cat .dvc/config
```

- `-d` : le remote par défaut ; `s3://trivision-data/dvc` : le bucket `trivision-data`, préfixe `dvc/` ;
- `endpointurl` : l'adresse du service S3 (ici Garage, à travers le tunnel ; sans elle, DVC irait chez Amazon) ; `region garage` : la région annoncée par Garage (`s3_region` dans `garage.toml`) ;
- `ssh services '…' > ~/.garage-dvc.env` lance `grep` **sur `services`** et écrit sa sortie **sur `dev`** : seules les deux lignes de la clé S3 voyagent, par SSH ; `set -a` exporte les variables lues par `source` ;
- `--local` écrit dans `.dvc/config.local`, un fichier que `.dvc/.gitignore` exclut de git. Les valeurs passent par des variables : elles n'apparaissent pas dans l'historique du shell.

**Résultat attendu** : `Setting 'garage' as a default remote.`, puis :

```text
[core]
    remote = garage
['remote "garage"']
    url = s3://trivision-data/dvc
    endpointurl = http://127.0.0.1:3900
    region = garage
```

Aucun secret dans ce fichier. Commite-le, puis envoie les données :

```bash
git add .dvc/config && git commit -m "DVC remote: Garage on services"
dvc push
```

**Résultat attendu** : `4 files pushed` (en deux secondes environ) : les trois fichiers et la liste du dossier. Sur `services`, `docker compose exec garage /garage bucket info trivision-data` (dans `~/garage`) affiche `Size: 110.2 MB (105.1 MiB)` et `Objects: 4`.

**G9. Perdre et retrouver.** Simule un disque perdu : efface les données **et** le cache local, puis récupère tout depuis Garage :

```bash
rm -rf data/raw .dvc/cache
dvc status
dvc pull
md5sum data/raw/events.csv
```

**Résultat attendu** :

```text
data/raw.dvc:
	changed outs:
		not in cache:       data/raw
A       data/raw/
4 files fetched and 3 files added
d87a2649b7f03684fce8831b9596a0eb  data/raw/events.csv
```

La même empreinte : ce sont exactement les mêmes octets.

**G10. Une deuxième version.** Un mois plus tard, le journal a grandi. 🔮 Avant de lancer `dvc push`, prédis combien de fichiers il enverra (la sortie a la forme `N files pushed`) : a) 1 ; b) 2 ; c) 4 ; d) 6.

```bash
python ~/WorkbookProdIA/mon_travail/P04_donnees/lab/make_trivision.py --rows 2500000 --seed 2027 --out data/raw
dvc status
dvc add data/raw
git diff data/raw.dvc
git commit -am "TriVision log v2 (2.5 M events, seed 2027)"
git tag data-v2
dvc push
```

**Résultat attendu** : `2502453 events written…`, puis `dvc status` signale `modified: data/raw`, et `git diff` montre que seules deux lignes ont changé :

```text
-- md5: 111692d56df923882706b11a99d845e3.dir
-  size: 110241273
+- md5: a8c7420d0d5bb85499d48e613f2323f9.dir
+  size: 138075656
```

Compare la sortie de `dvc push` à ta prédiction, et explique-la (05_solutions.md, P04.17).

**G11. Revenir à la version 1.** Le fichier `.dvc` d'un commit désigne une version des données ; `dvc checkout` remet dans `data/raw` la version que désigne le `.dvc` présent :

```bash
git checkout data-v1 -- data/raw.dvc
dvc checkout
wc -l data/raw/events.csv
git checkout main -- data/raw.dvc
dvc checkout
wc -l data/raw/events.csv
git status --short
```

- `git checkout data-v1 -- data/raw.dvc` remplace **ce seul fichier** par sa version du tag `data-v1` ;
- `wc -l` compte les lignes d'un fichier (l'en-tête compris).

**Résultat attendu** : `dvc checkout` affiche `M       data/raw/` (le dossier a changé), puis `2001989 data/raw/events.csv` : la version 1, retrouvée dans le cache sans rien télécharger. Au retour, de nouveau `M       data/raw/`, `2502454 data/raw/events.csv`, et un `git status` vide : tout est revenu sur `main`.

**G12. La fiche des données.** Écris `README.md` à la racine du projet : la **fiche des données** (*data card*, cours §8), en suivant le modèle du cours. Commite-la. Si tu veux montrer ce projet sur GitHub, crée un dépôt et pousse-le comme en P02 : seuls le code, les `.dvc` et la fiche partent, jamais les données ni la clé (vérifie avec `git ls-files`).

**Vérifier** : depuis ton ordinateur, Garage ne doit **pas** répondre (il n'écoute que sur la boucle locale de `services`) :

```bash
curl -s --max-time 5 http://192.168.1.51:3900/; echo "code=$?"
```

**Résultat attendu** : `code=28` ou `code=7`, comme pour le registre de P03 (sous Windows : `curl.exe`).

---

## Récapitulatif et nettoyage

À la fin du lab :
- le journal de TriVision existe en CSV et en Parquet dans `/data/trivision`, et tu sais ce que chaque format coûte ;
- tu l'as interrogé en SQL avec DuckDB, en Polars paresseux, et validé avec ton schéma pandera ;
- une base PostgreSQL 18 contient le journal brut et une table propre, avec clé primaire, clé étrangère, règle `CHECK` et index ;
- Garage tourne sur `services`, et le projet `trivision-data` versionne deux versions du journal avec DVC.

**Nettoyage** (sur `dev`) :

```bash
pkill -f "ssh -fN services-s3"
cd ~/WorkbookProdIA/mon_travail/P04_donnees/lab/postgres
docker compose down          # garde le volume ; ajoute -v pour effacer la base
rm /data/trivision/events_snappy.parquet
```

**Garde** Garage sur `services` (le module P05 y rangera les fichiers de MLflow), le projet `trivision-data` et `/data/trivision`. Rouvre le tunnel avec `ssh -fN services-s3` quand tu en as besoin. Supprime le snapshot `avant-garage` quand tout fonctionne.
