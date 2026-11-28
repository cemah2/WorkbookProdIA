# P04 · Les données en pratique — indices

> Mode d'emploi : bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3. La solution (`05_solutions.md`) seulement après.

### P04.1 — Lignes ou colonnes ?
1. P04 §2 : l'intuition de l'armoire à tiroirs, « Encoder, puis compresser », « Lire moins », la définition d'Arrow et les pièges.
2. Parquet réduit la taille en deux étapes (lesquelles ?) et range chaque colonne à part ; le pied de page contient le schéma et des statistiques par groupe de lignes.
3. Pour f) : regarde le piège « Un Parquet ne se complète pas » et le paragraphe « Partitionner ».

### P04.2 — La mémoire d'un `DataFrame`
1. P04 §3 : la définition des types (octets par valeur et plages), l'exemple `category`, et le piège de la moyenne des moyennes.
2. Mémoire = octets par ligne × nombre de lignes ; 1 Gio = 1 073 741 824 octets. Pour c), regarde la plage de `int32` et le piège sur `float32`.
3. Pour b) : additionne les octets de chaque colonne (4 pour un `int32`, 8 pour `ts`, 1 pour un `int8`, 4 pour un `float32`), puis multiplie par le nombre de lignes. Pour d) : la moyenne exacte est la somme des latences divisée par le nombre d'événements ; retrouve la somme de chaque morceau à partir de sa moyenne et de son compte.

### P04.3 — Prédire le résultat d'une requête
1. P04 §4 : l'ordre d'exécution des clauses, les valeurs manquantes (`NULL`), les deux sortes de jointures et la définition des fonctions de fenêtre.
2. Recopie les deux tables sur une feuille et applique les clauses dans l'ordre d'exécution : `FROM` (et la jointure), `WHERE`, `GROUP BY`, `HAVING`, `SELECT`, `ORDER BY`. Une comparaison avec `NULL` n'est jamais vraie.
3. Pour b) : seules trois lignes ont une `checked_class` ; compare-la à `class` pour chacune. Pour d) : dans un `LEFT JOIN` partant de `events`, que devient `l.site` pour l'événement 7, et comment `GROUP BY` traite-t-il ce `NULL` ? Pour f) : `RANK()` donne le même rang aux ex æquo, `ROW_NUMBER()` jamais.

### P04.4 — Lire un plan d'exécution
1. P04 §5 : le paragraphe « Comment lire une ligne de plan », la définition de l'index et le piège sur l'index de chaque colonne.
2. Dans un nœud parallèle, `rows` et `Rows Removed by Filter` sont des moyennes **par processus** ; `loops` donne le nombre de processus. Le planificateur estime à partir de statistiques, que `ANALYZE` met à jour.
3. Pour a) : additionne, pour un processus, les lignes gardées et les lignes rejetées, puis multiplie par le nombre de processus. Pour e) : avec `(ts, line_id)`, les entrées du 10 mars sont-elles contiguës pour la ligne 3 seule, ou mélangées avec celles des autres lignes ?

### P04.5 — pandas, Polars, DuckDB ou PostgreSQL ?
1. P04 §6, le tableau « Quand changer d'outil », et P04 §5 (pourquoi un serveur).
2. Pose deux questions à chaque situation : les données tiennent-elles en mémoire ? Plusieurs programmes écrivent-ils en même temps, avec des règles à faire respecter ?
3. Pour b) : une comparaison sur toute la colonne donne une colonne de booléens, qu'on convertit en entiers. Pour c) : regarde le piège « l'ordre des lignes » et ce qu'affiche le plan (`maintain_order`).

### P04.6 — Valider et versionner
1. P04 §1 (le tableau des défauts), §7 (les checks de pandera, `nullable`) et §8 (le fichier `.dvc`, les commandes de DVC, les pièges).
2. Chaque défaut viole une seule règle : unicité, intervalle, borne inférieure, liste de valeurs permises, borne supérieure. Le fichier `.dvc` ne contient que des métadonnées.
3. Pour c) : un secret ne quitte jamais la machine ; ce qui décrit les données (petit, texte) va dans git ; les données elles-mêmes vont dans le remote.

### P04.7 — Cinq requêtes SQL sur le journal
1. P04 §4 : `GROUP BY` et `HAVING`, les jointures, le piège de la division entière, les fonctions de fenêtre et les CTE.
2. Lis bien chaque docstring : les colonnes du résultat, leur ordre, l'arrondi et le tri sont imposés. Une proportion est la moyenne d'une colonne qui vaut 1 ou 0 : `avg(CASE WHEN … THEN 1.0 ELSE 0.0 END)`.
3. Pour `slowest_per_line` : la fonction de fenêtre (`ROW_NUMBER() OVER (PARTITION BY … ORDER BY …)`, avec un critère de départage) se calcule dans une CTE ; le filtre sur le rang se fait dans la requête qui suit, puisqu'une fenêtre est calculée après `WHERE`. Pour `operator_agreement` : ne garder que les événements vérifiés **avant** de regrouper. Pour `events_per_line` : quelle sorte de jointure éviterait de perdre les lignes inconnues… et en faut-il une ?

### P04.8 — Porter un rapport pandas en Polars
1. P04 §6 : les expressions, `filter`, `with_columns`, `group_by(...).agg(...)`, le mode paresseux et le piège de l'ordre des lignes.
2. Traduis la fonction pandas étape par étape : le filtre, la colonne `day`, le regroupement sur deux colonnes, quatre agrégats, le tri, puis un seul `collect()`.
3. Les briques : `pl.col("confidence").is_between(0, 1)`, `pl.col("ts").dt.date()`, `pl.len()`, `(pl.col("confidence") < 0.6).mean()` (la moyenne d'une colonne de booléens est une proportion), `.sort("day", "line_id")`.

### P04.9 — Le schéma des événements
1. P04 §7 : l'exemple minimal, et la docstring du kata (le tableau des colonnes).
2. Un `pa.Column` par ligne du tableau de la docstring, avec son type en texte (`"int64"`, `"float64"`) et ses checks ; `nullable=True` seulement là où c'est écrit ; `strict=True` pour le schéma.
3. Pour `ts` : le type `pd.DatetimeTZDtype("ns", "UTC")` et `pa.Check.le(pd.Timestamp("2030-01-01", tz="UTC"))`. Pour `line_id` : `pa.Check.isin(KNOWN_LINES)`.

### P04.10 — Des statistiques lues par morceaux
1. P04 §3 : « Lire par morceaux » (l'exemple de comptage) et le piège de la moyenne des moyennes.
2. Pour chaque morceau, calcule par ligne la **somme** et le **compte** des latences ; garde ces résultats partiels ; à la fin, additionne-les par ligne et divise.
3. `chunk.groupby("line_id")["latency_ms"].agg(["sum", "count"])` donne un petit tableau par morceau ; `pd.concat(parts).groupby(level=0).sum()` additionne tous les morceaux par ligne.

### P04.11 — Un dataset Parquet partitionné par jour
1. P04 §2 : le paragraphe « Partitionner ».
2. Pour écrire : ajoute la colonne `day` en texte, puis `to_parquet` avec `partition_cols` et `compression`. Pour lire : `read_parquet` avec `columns` et `filters`, puis un tri.
3. `events["ts"].dt.strftime("%Y-%m-%d")` donne le jour en texte ; `filters=[("day", "==", day)]` ; `sort_values("event_id", ignore_index=True)`. Si le dernier test échoue, c'est que ta fonction lit tout le dossier puis filtre en pandas.

### P04.12 — Des types plus légers
1. P04 §3 : la définition des types, l'exemple `category`, les pièges ; la docstring du kata (les règles colonne par colonne).
2. Pars d'une copie (`df.copy()`) ; parcours les colonnes ; teste le type de chacune avec `pandas.api.types` (`is_integer_dtype`, `is_float_dtype`, `is_object_dtype`).
3. `pd.to_numeric(col, downcast="integer")` ; `col.astype("float32")` ; `col.nunique(dropna=False) <= len(col) / 2` avant `astype("category")`. Une colonne `bool` est numérique (`is_numeric_dtype`) mais pas entière (`is_integer_dtype`) : laisse-la telle quelle.

### P04.13 — Le nettoyage qui laisse tout passer
1. P04 §1 (les événements renvoyés : qu'est-ce qui change entre l'original et sa copie ?) et la règle de chaque défaut dans la docstring.
2. Lance les tests : chacun nomme le défaut qui passe. Pour chaque ligne de filtre, essaie-la à la main sur une valeur fautive (1,7 ; −0,5) et demande-toi si elle est gardée.
3. `drop_duplicates()` compare des lignes **entières** ; `|` veut dire « ou » ; quelle latence négative passe le filtre `> -1` ?

### P04.14 — La jointure qui duplique des lignes
1. P04 §4 (la jointure, et « Comment vérifier » : compter les lignes avant et après) ; le tableau des pièges (« plus de lignes après une jointure qu'avant »).
2. Une jointure copie un événement autant de fois que sa clé apparaît à droite. Ne garde qu'une ligne par `class_id` dans l'historique, la plus récente, **avant** la jointure.
3. Trie l'historique par `valid_from`, puis `drop_duplicates` : quels `subset` et quel `keep` pour garder le nom le plus récent ? À la jointure, l'option `validate=` (cours §4, « En pandas ») fait vérifier la clé.

### P04.15 — CSV ou Parquet ; DuckDB et Polars sur les fichiers
1. P04 §2 et §3 pour les prédictions ; le lab, étapes A à D, pour les commandes.
2. Pour la taille, pense aux trois effets : nombres binaires au lieu de texte, encodage par dictionnaire, compression. Pour une colonne, compare ce que chaque lecteur doit parcourir : tout le fichier, ou un seul bloc par groupe de lignes.
3. Pour C3 : la requête 1 est une jointure avec `read_csv('raw/classes.csv')`, un `WHERE` et une moyenne de `CASE WHEN` ; la requête 2 utilise `count(*) FILTER (WHERE weight_g IS NULL)`.

### P04.16 — Valider, puis charger le journal dans PostgreSQL
1. P04 §5 et §7 ; le lab, étapes E et F.
2. Pour E2 : regarde ce que contient `failure_cases` pour un doublon (cours §7, exemple minimal), et la déclaration de `weight_g` dans ton schéma. Pour F : si `load_pg.py` ne se connecte pas, vérifie `docker compose ps` (le service doit être `healthy`) et le chemin du fichier de mot de passe.
3. Pour E2, troisième question : il n'y a pas une seule bonne réponse ; distingue ce qu'on peut corriger sans inventer (rien, ici, sauf les doublons) de ce qu'il faut retirer, et pense à garder une trace (une quarantaine).

### P04.17 — Versionner les données avec DVC et Garage
1. P04 §8 ; le lab, étape G.
2. Pour la prédiction de G10 : DVC range chaque fichier sous son empreinte ; quels fichiers de `data/raw` ont changé entre les deux générations, et qu'est-ce qui décrit le dossier lui-même ?
3. Si `dvc push` affiche `Could not connect to the endpoint URL`, le tunnel est fermé (`ssh -fN services-s3`) ; s'il affiche une erreur d'accès refusé (`403`), vérifie les deux valeurs de `.dvc/config.local` et la région.
