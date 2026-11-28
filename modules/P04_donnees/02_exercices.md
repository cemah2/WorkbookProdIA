# P04 · Les données en pratique — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P04_donnees/06_mes_reponses.md` (créée par `python tools/start_module.py P04`, étape A2 du lab), et tes katas dans `mon_travail/P04_donnees/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`.
> **Ordre conseillé** : l'étape A du lab d'abord (elle installe les paquets dont les katas ont besoin) ; les questions P04.1 à P04.6 au fil de la lecture de la fiche ; les katas P04.7 à P04.14 ; la suite du lab (P04.15 à P04.17 ; l'étape E demande le kata P04.9) ; les entretiens (P04.18 à P04.20) à la fin.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P04.1 | Lignes ou colonnes ? | 🧠 | ★ | 8 min |
| P04.2 | La mémoire d'un `DataFrame` | 🧠 | ★★ | 12 min |
| P04.3 | Prédire le résultat d'une requête | 🧠 | ★★ | 15 min |
| P04.4 | Lire un plan d'exécution | 🧠 | ★★ | 10 min |
| P04.5 | pandas, Polars, DuckDB ou PostgreSQL ? | 🧠 | ★★ | 10 min |
| P04.6 | Valider et versionner | 🧠 | ★ | 10 min |
| P04.7 | Cinq requêtes SQL sur le journal | 🔨 | ★★ | 30 min |
| P04.8 | Porter un rapport pandas en Polars | 🔨 | ★★ | 20 min |
| P04.9 | Le schéma des événements | 🔨 | ★★ | 20 min |
| P04.10 | Des statistiques lues par morceaux | 🔨 | ★★ | 20 min |
| P04.11 | Un dataset Parquet partitionné par jour | 🔨 | ★★ | 20 min |
| P04.12 | Des types plus légers | 🔨 | ★ | 15 min |
| P04.13 | Le nettoyage qui laisse tout passer | 🐛 | ★★ | 15 min |
| P04.14 | La jointure qui duplique des lignes | 🐛 | ★★ | 10 min |
| P04.15 | CSV ou Parquet ; DuckDB et Polars sur les fichiers | 📏 🔮 | ★★ | 1 h 30 |
| P04.16 | Valider, puis charger le journal dans PostgreSQL | 🧪 | ★★ | 1 h 15 |
| P04.17 | Versionner les données avec DVC et Garage | 🧪 | ★★ | 1 h 15 |
| P04.18 | « Votre jeu de données ne tient pas en mémoire » | 💼 | ★★ | 5 min |
| P04.19 | « Comment savez-vous que vos données d'entraînement sont bonnes ? » | 💼 | ★★ | 5 min |
| P04.20 | « Sur quelles données ce modèle a-t-il été entraîné ? » | 💼 | ★★ | 5 min |

---

## 🧠 Compréhension

### P04.1 — Lignes ou colonnes ? 🧠 ★ ⏱️ 8 min
*P04 §2*

Vrai ou faux ? Justifie en une phrase.

a) Un fichier Parquet est plus petit que le CSV équivalent uniquement parce qu'il est compressé.
b) Pour lire une seule colonne d'un fichier Parquet, le lecteur doit quand même décompresser tout le fichier.
c) Un fichier Parquet garde le type de chaque colonne ; un CSV, non.
d) Arrow est un format de fichier pour le disque, concurrent de Parquet.
e) Grâce aux statistiques d'un groupe de lignes, un lecteur peut sauter ce groupe sans le lire quand un filtre exclut toutes ses valeurs.
f) Pour ajouter les événements du jour, on ajoute des lignes à la fin du fichier Parquet existant.

### P04.2 — La mémoire d'un `DataFrame` 🧠 ★★ ⏱️ 12 min
*P04 §3*

Un journal de TriVision sur un an compte **50 millions** d'événements, avec les huit colonnes du cours (§1).

a) Lu tel quel (trois colonnes `int64`, quatre `float64`, `ts` en `datetime64[ns, UTC]`, 8 octets par valeur), combien occupe-t-il en mémoire ? Donne le résultat en Gio (1 Gio = 2³⁰ octets), à 0,01 près.
b) On choisit : `event_id` en `int32`, `line_id` et `class_id` en `int8`, les quatre colonnes à virgule en `float32`, `ts` inchangé. Combien d'octets par ligne, et combien de Gio en tout ?
c) Quel type choisis-tu pour : 1) un code postal ; 2) un identifiant de commande qui peut atteindre 3 milliards ; 3) le site (Lyon ou Grenoble) sur 50 millions de lignes ; 4) un montant en euros, au centime près ?
d) Une lecture par morceaux donne, pour la ligne 1 : 400 événements de latence moyenne 20 ms dans le premier morceau, 100 événements de latence moyenne 30 ms dans le second. Quelle est la latence moyenne de la ligne 1 ? Que donnerait la moyenne des deux moyennes ?

### P04.3 — Prédire le résultat d'une requête 🧠 ★★ ⏱️ 15 min
*P04 §4*

Avec les deux petites tables du cours §4 (`lines` : 4 tapis ; `events` : 8 événements, dont l'événement 7 sur le tapis 9), prédis **sur papier** le résultat de chaque requête, puis vérifie-le avec DuckDB (le script de création des tables est dans le cours).

a) `SELECT class, count(*) AS n FROM events GROUP BY class HAVING count(*) >= 2 ORDER BY n DESC, class;`
b) `SELECT count(*) AS n FROM events WHERE checked_class <> class;` (`<>` signifie « différent de »)
c) `SELECT l.site, count(*) AS n FROM events AS e JOIN lines AS l USING (line_id) GROUP BY l.site ORDER BY l.site;`
d) La même requête que c), avec `LEFT JOIN` à la place de `JOIN`.
e) `SELECT event_id FROM (SELECT event_id, RANK() OVER (ORDER BY confidence DESC) AS r FROM events) WHERE r <= 2 ORDER BY event_id;`
f) Si l'événement 6 avait une confiance de 0,97 (comme l'événement 4), combien de lignes donnerait la requête e) avec `r <= 1` ? Et avec `ROW_NUMBER()` à la place de `RANK()` ?

### P04.4 — Lire un plan d'exécution 🧠 ★★ ⏱️ 10 min
*P04 §5*

Reprends les deux plans du cours §5 (la requête sur la ligne 3 le 10 mars, sans puis avec l'index `events_line_ts`).

a) Dans le premier plan, combien de lignes de la table ont été lues en tout, à peu près ? Explique le calcul à partir de `rows`, `Rows Removed by Filter` et `loops`.
b) Dans le second plan, compare les lignes **estimées** et **réelles** du `Bitmap Index Scan`. Les statistiques du planificateur sont-elles bonnes ?
c) Pourquoi ne pas créer un index sur chacune des huit colonnes, « pour être tranquille » ?
d) Tu viens de charger 10 millions d'événements de plus. Le plan d'une requête annonce `rows=7634` là où il y a en réalité 40 000 lignes. Quelle commande lances-tu, et pourquoi ?
e) Un collègue crée un index sur `(ts, line_id)` au lieu de `(line_id, ts)`. Pour la requête « ligne 3, le 10 mars », lequel des deux index est le mieux adapté ? Justifie avec l'image de l'annuaire.

### P04.5 — pandas, Polars, DuckDB ou PostgreSQL ? 🧠 ★★ ⏱️ 10 min
*P04 §4 à §6*

a) Pour chaque situation, choisis l'outil le plus adapté et justifie en une phrase :
1. Un fichier Parquet de 40 Gio sur la VM `dev` (48 Gio de mémoire) : le p95 de la latence par ligne et par jour.
2. L'API de TriVision écrit 50 événements par seconde, lus en même temps par un tableau de bord et par le service qualité ; un événement dont la ligne n'existe pas doit être refusé.
3. Un tableau de 20 000 lignes à préparer pour scikit-learn, dans un notebook.
4. Un collègue t'envoie douze fichiers CSV mensuels et te demande de vérifier un chiffre par une jointure avec la table des lignes, en SQL.
5. Une préparation de données en Python (filtres, colonnes calculées, regroupements) sur 300 millions de lignes, lancée chaque nuit.

b) Réécris sans `apply` : `df["low"] = df["confidence"].apply(lambda c: 1 if c < 0.6 else 0)`.

c) Depuis la mise à jour vers Polars 2, un test compare `events.group_by("line_id").agg(n=pl.len()).collect()["n"].to_list()` à une liste attendue, et échoue une fois sur trois. Pourquoi, et comment le corriger ?

### P04.6 — Valider et versionner 🧠 ★ ⏱️ 10 min
*P04 §1, §7 et §8*

a) Pour chacun des cinq défauts plantés dans le journal (cours §1), donne la règle pandera qui l'attrape. Et pour les poids manquants de la ligne 4 ?

b) Vrai ou faux ? Justifie en une phrase.
1. `schema.validate(df, lazy=True)` corrige les valeurs fausses.
2. Le fichier `data/raw.dvc` contient les données, compressées.
3. `dvc push` envoie le code sur GitHub.
4. `git checkout data-v1` suffit à retrouver dans `data/raw` les données de la version 1.
5. Changer un seul octet de `events.csv` change son empreinte MD5.
6. La clé secrète de Garage se règle avec `dvc remote modify --local`.

c) Pour chaque élément, dis où il doit vivre : dans git, dans Garage (par DVC), ou nulle part en dehors de la machine. `make_trivision.py` ; `data/raw/events.csv` ; `data/raw.dvc` ; `.dvc/config` ; `.dvc/config.local` ; le `.env` de Garage ; `README.md` (la fiche des données) ; `db_password.txt`.

---

## 🔨 Katas et 🐛 débogage

Les katas sont dans `mon_travail/P04_donnees/katas/`. Le contrat complet est dans la docstring de chaque fonction. Pour les tester tous :

```bash
python -m pytest modules/P04_donnees -q
```

Pour un seul kata, donne son fichier de tests : `python -m pytest modules/P04_donnees/tests/test_queries.py -q` (de même `test_polars_port.py`, `test_schema.py`, `test_chunks.py`, `test_formats.py`, `test_dtypes.py`, `test_clean_pipeline.py`, `test_join_bug.py`). Les tests construisent leurs propres petites données : ils ne lisent pas `/data/trivision`. Les deux katas 🐛 contiennent déjà du code (avec des bugs) : avant correction, leurs tests apparaissent en ❌, pas en ⏳.

### P04.7 — Cinq requêtes SQL sur le journal 🔨 ★★ ⏱️ 30 min
*P04 §4 · `katas/queries.py`*

Chaque fonction renvoie le **texte** d'une requête SQL (une chaîne Python) sur les tables `events`, `lines` et `classes` : nombre d'événements et latence moyenne par ligne (lignes inconnues comprises) ; les trois classes les plus sûres d'au moins trois événements ; la part d'objets recyclables par site ; l'accord entre le modèle et les opérateurs ; les deux événements les plus lents de chaque ligne (fonction de fenêtre).

Les tests créent les trois tables dans DuckDB (80 événements, dont des lignes et une classe inconnues, des vérifications manquantes et des latences ex æquo), lancent ta requête, et comparent son résultat, colonne par colonne et ligne par ligne, à un calcul pandas. Pour essayer une requête à la main sur le vrai journal (après l'étape A du lab), crée trois **vues** (des noms donnés à une requête, qui se lisent comme des tables), puis lance ta requête :

```python
import duckdb
from queries import events_per_line  # run Python in mon_travail/P04_donnees/katas

duckdb.sql("CREATE VIEW events AS SELECT * FROM read_csv('/data/trivision/raw/events.csv')")
duckdb.sql("CREATE VIEW lines AS SELECT * FROM read_csv('/data/trivision/raw/lines.csv')")
duckdb.sql("CREATE VIEW classes AS SELECT * FROM read_csv('/data/trivision/raw/classes.csv')")
duckdb.sql(events_per_line()).show()
```

### P04.8 — Porter un rapport pandas en Polars 🔨 ★★ ⏱️ 20 min
*P04 §6 · `katas/polars_port.py`*

La fonction fournie `daily_quality_pandas` calcule, par jour et par ligne, le nombre d'événements valides, la confiance moyenne, la part de prédictions peu sûres et la latence maximale. Écris `daily_quality_polars`, qui reçoit un `LazyFrame` et rend le **même** tableau, en un seul `collect()`. Les tests comparent ton résultat à celui de pandas (l'oracle), y compris l'ordre des lignes sur une entrée mélangée.

### P04.9 — Le schéma des événements 🔨 ★★ ⏱️ 20 min
*P04 §7 · `katas/schema.py`*

Écris le schéma pandera que tout lot d'événements doit respecter : colonnes et types exacts, `event_id` unique, pas de date après 2030, ligne et classes connues, confiance dans [0, 1], latence et poids positifs ou nuls, valeurs manquantes permises seulement pour le poids et la classe vérifiée. Les tests vérifient qu'un tableau propre (avec des poids manquants) est **accepté**, et que dix copies corrompues, chacune d'une seule façon, sont **refusées**. Tu t'en serviras sur le vrai journal à l'étape E du lab.

### P04.10 — Des statistiques lues par morceaux 🔨 ★★ ⏱️ 20 min
*P04 §3 · `katas/chunks.py`*

Écris `stats_by_line(path, chunksize)` : le nombre d'événements et la latence moyenne **exacte** de chaque ligne, en lisant le CSV par morceaux et seulement les deux colonnes utiles. Un test vérifie, en espionnant `pd.read_csv`, que tu passes bien `usecols` et `chunksize` ; un autre construit un fichier dont les premiers morceaux ne contiennent que la ligne 1 : la moyenne des moyennes y est fausse.

### P04.11 — Un dataset Parquet partitionné par jour 🔨 ★★ ⏱️ 20 min
*P04 §2 · `katas/formats.py`*

Écris `write_partitioned` (un dossier `day=AAAA-MM-JJ` par jour, compression zstd) et `read_day` (les lignes d'un jour, quelques colonnes, triées). Le dernier test abîme les fichiers d'un **autre** jour avant la lecture : ta fonction ne doit même pas les ouvrir (élagage de partitions).

### P04.12 — Des types plus légers 🔨 ★ ⏱️ 15 min
*P04 §3 · `katas/dtypes.py`*

Écris `optimize_dtypes(df)` : une copie de `df` où les entiers prennent le plus petit type possible, les nombres à virgule passent en `float32`, et le texte répétitif en `category`, sans changer les valeurs ni modifier `df`. Les tests vérifient les types obtenus, les valeurs, et une réduction de la mémoire.

### P04.13 — Le nettoyage qui laisse tout passer 🐛 ★★ ⏱️ 15 min
*P04 §1, §3 et §7 · `katas/clean_pipeline.py`*

`clean_events` doit retirer les événements renvoyés, les confiances hors de [0, 1], les latences négatives, les lignes inconnues et les dates futures. Il s'exécute sans erreur… et laisse passer trois sortes de défauts. Trouve les trois bugs et corrige-les. Les tests ajoutent à un tableau propre des événements renvoyés (avec un `ts` décalé de 5 ms), des confiances de 1,7 et −0,2, et une latence de −0,5.

### P04.14 — La jointure qui duplique des lignes 🐛 ★★ ⏱️ 10 min
*P04 §4 · `katas/join_bug.py`*

`events_with_class_names` ajoute à chaque événement le nom **actuel** de sa classe, à partir d'un **historique** des noms (une classe renommée y a plusieurs lignes). Le résultat contient plus de lignes que d'événements. Corrige la fonction, et fais vérifier par pandas que la table de droite n'a plus de doublon sur la clé.

---

## 🧪 Lab (`03_lab.md`)

### P04.15 — CSV ou Parquet ; DuckDB et Polars sur les fichiers 📏 🔮 ★★ ⏱️ 1 h 30
*P04 §1 à §4 et §6 · lab, étapes A à D*

Génère le journal, mesure ce que coûtent CSV et Parquet (taille, lecture complète, lecture d'une colonne, conversion des dates), regarde l'intérieur d'un fichier Parquet, puis interroge les fichiers en SQL avec DuckDB et en Polars paresseux.

**Livrable** : tes quatre prédictions 🔮 (étapes B1 et C1) ; le tableau 📏 rempli avec tes mesures et en trois phrases ce qui explique les écarts ; tes deux requêtes SQL de l'étape C3 et leurs résultats ; le plan de l'étape D2 et la ligne qui montre que seules 3 colonnes sur 8 sont converties.

### P04.16 — Valider, puis charger le journal dans PostgreSQL 🧪 ★★ ⏱️ 1 h 15
*P04 §5 et §7 · lab, étapes E et F*

Valide le journal avec ton schéma (kata P04.9), puis charge-le dans PostgreSQL 18 lancé avec Compose ; constate le refus de la clé primaire, mesure l'effet d'un index avec `EXPLAIN ANALYZE`, et construis une table propre protégée par des contraintes.

**Livrable** : le résumé de la validation et tes réponses aux trois questions de l'étape E2 ; le message de refus de la clé primaire ; les durées `Execution Time` sans et avec l'index, et le nom du nœud de chaque plan ; le nombre de lignes de `events_clean` et les trois messages de refus de l'étape F6.

### P04.17 — Versionner les données avec DVC et Garage 🧪 ★★ ⏱️ 1 h 15
*P04 §8 · lab, étape G*

Installe Garage sur la VM `services`, ouvre un tunnel depuis `dev`, puis versionne deux versions du journal avec DVC : `dvc add`, `dvc push`, perte simulée et `dvc pull`, retour à la version 1 avec `dvc checkout`. Écris la fiche des données.

**Livrable** : le contenu de `data/raw.dvc` (version 1) et l'empreinte de `events.csv` ; la sortie de `dvc push` pour la version 2, ta prédiction 🔮 et son explication ; la sortie de `git ls-files` du projet `trivision-data` ; ta fiche des données (`README.md`).

---

## 💼 Entretien

Réponds **à voix haute**, en 60 secondes, puis compare avec la réponse modèle.

### P04.18 — « Votre jeu de données ne tient pas en mémoire » 💼 ★★ ⏱️ 5 min
*P04 §2, §3 et §6*

« Vous devez calculer des statistiques par client sur un fichier CSV de 80 Go, sur une machine de 32 Go de mémoire. `pd.read_csv` plante. Que faites-vous ? »

### P04.19 — « Comment savez-vous que vos données d'entraînement sont bonnes ? » 💼 ★★ ⏱️ 5 min
*P04 §1 et §7*

« Vos données d'entraînement viennent des journaux de production d'une autre équipe. Comment vous assurez-vous qu'elles sont saines avant d'entraîner un modèle, et qu'elles le restent ? »

### P04.20 — « Sur quelles données ce modèle a-t-il été entraîné ? » 💼 ★★ ⏱️ 5 min
*P04 §8*

« Un client conteste une décision du modèle déployé il y a six mois. On vous demande de prouver sur quelles données il a été entraîné, et de pouvoir le réentraîner à l'identique. Comment votre équipe s'organise-t-elle pour pouvoir répondre ? »
