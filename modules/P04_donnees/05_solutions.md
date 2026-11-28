# P04 · Les données en pratique — solutions

> À lire **après** avoir cherché (règle : 15 min, indice 1 ; 5 min, indice 2, puis indice 3). Les mesures citées viennent de la machine de génération du module (2 vCPU, 8 Gio de mémoire) : tes durées seront différentes, tes tailles, comptes et empreintes identiques.

### P04.1 — Lignes ou colonnes ?

a) **Faux.** Trois effets s'ajoutent : les nombres sont stockés en binaire (8 octets pour un `float64`, au lieu d'une dizaine de caractères), chaque colonne est **encodée** (dictionnaire, plages) avant d'être compressée, puis compressée. Pour `line_id`, l'encodage seul fait passer 15,3 Mio à 0,7 Mio ; zstd n'y gagne presque plus rien (lab, étape B3).
b) **Faux.** Chaque colonne est un bloc à part dans chaque groupe de lignes ; le pied de page dit où il se trouve : le lecteur ne lit et ne décompresse que ces blocs.
c) **Vrai.** Le schéma (noms et types) est dans le pied de page ; un CSV ne contient que des caractères, et le lecteur doit deviner (`07000` devient `7000`).
d) **Faux.** Arrow est le format **en mémoire** ; Parquet est le format **sur disque**. Les deux sont complémentaires : lire un Parquet, c'est le décoder vers Arrow.
e) **Vrai.** Si le filtre demande le 10 mars et que le maximum de `ts` dans un groupe est le 9 mars, ce groupe est sauté sans être lu.
f) **Faux.** Un fichier Parquet ne se complète pas (son pied de page, à la fin, décrit tout le fichier) : on écrit un **nouveau** fichier, par exemple une nouvelle partition `day=…`.

**Erreur fréquente** : penser que « colonnes » veut dire « un fichier par colonne ». Le fichier est unique ; c'est son organisation **interne** qui est par colonnes.

### P04.2 — La mémoire d'un `DataFrame`

a) 8 colonnes × 8 octets = 64 octets par ligne ; 64 × 50 000 000 = 3 200 000 000 octets = **2,98 Gio**.
b) `event_id` 4 + `ts` 8 + `line_id` 1 + `class_id` 1 + 4 colonnes × 4 = **30 octets** par ligne ; 30 × 50 000 000 = 1 500 000 000 octets = **1,40 Gio** (53 % de moins).
c) 1) du **texte** (`object` ou `category` s'il y a peu de codes différents), jamais un entier : le zéro initial compte ; 2) **`int64`** : `int32` s'arrête à 2 147 483 647 ; 3) **`category`** (deux valeurs : 50 millions de codes d'un octet) ; 4) un **entier de centimes** (`int64`), pas un `float32` (7 chiffres significatifs : faux dès 100 000,00 €), ni même un `float64` pour des calculs comptables (0,1 n'a pas de valeur exacte en binaire).
d) Somme des latences : 400 × 20 + 100 × 30 = 11 000 ms pour 500 événements, soit **22 ms**. La moyenne des moyennes donnerait (20 + 30) / 2 = **25 ms** : elle donne autant de poids aux 100 événements du second morceau qu'aux 400 du premier.

**Variante** : `datetime64[ns]` coûte 8 octets ; pour un journal à la seconde près, on pourrait stocker le nombre de secondes depuis le début du mois en `int32` (4 octets). On le fait rarement : la clarté vaut plus que 4 octets.

### P04.3 — Prédire le résultat d'une requête

Les tables se créent avec le code du cours §4 ; chaque réponse a été vérifiée avec DuckDB 2.0.1.

a) `carton 4`, puis `bottle 3`. `film` (1 événement) est éliminé par `HAVING`.
b) **`1`**. Seuls trois événements ont une `checked_class` : 2 (`bottle`/`bottle`), 4 (`carton`/`carton`), 5 (`film`/`paper`). Pour les cinq autres, `checked_class <> class` compare avec `NULL` et vaut « inconnu » : la ligne n'est pas gardée. Réponse fréquente mais fausse : 6.
c) `Grenoble 2`, `Lyon 5`. La jointure interne perd l'événement 7 (tapis 9) ; le tapis 4 n'a aucun événement, il n'apparaît pas. Sans `ORDER BY`, l'ordre des deux lignes ne serait pas garanti.
d) `Grenoble 2`, `Lyon 5`, et une troisième ligne **`NULL 1`** : l'événement 7 est gardé, avec `site` à `NULL`, et `GROUP BY` réunit les `NULL` dans un groupe (DuckDB le trie en dernier).
e) `4` et `6` (confiances 0,97 et 0,93).
f) Avec `RANK()`, **2 lignes** (les événements 4 et 6, tous deux au rang 1) ; avec `ROW_NUMBER()`, **1 ligne** (l'un des deux, au hasard de l'exécution, puisque rien ne les départage : il faudrait ajouter `event_id` dans le `ORDER BY` de la fenêtre).

**Erreurs fréquentes** : appliquer `SELECT` avant `WHERE` ; oublier que `NULL <> 'x'` n'est pas vrai ; croire qu'une jointure externe partant de `events` fait apparaître le tapis 4 (il faudrait partir de `lines`).

### P04.4 — Lire un plan d'exécution

a) Chacun des 3 processus (`loops=3`) a lu en moyenne 5 981 lignes gardées et 661 348 lignes rejetées : (5 981 + 661 348) × 3 ≈ **2 002 000** lignes, c'est-à-dire **toute** la table (2 001 988 lignes).
b) **17 801** estimées, **17 944** réelles : moins de 1 % d'écart, les statistiques sont bonnes (`ANALYZE` venait d'être lancé). Un écart d'un facteur 10 ou plus signalerait des statistiques périmées.
c) Chaque index est mis à jour à **chaque** écriture (ralentit les insertions de l'application), prend de la **place** (60 Mo pour un seul index du lab, sur une table de 147 Mo), et la plupart ne serviraient jamais : le planificateur n'utilise un index que pour un filtre ou une jointure sur ses colonnes. On indexe les colonnes des requêtes fréquentes, après avoir lu leur plan.
d) **`ANALYZE events;`** : il met à jour les statistiques du planificateur, qui ne connaît pas encore les 10 millions de nouvelles lignes. Avec de mauvaises estimations, il peut choisir un mauvais plan (ignorer un index utile, ou l'inverse). PostgreSQL le fait aussi automatiquement (l'*autovacuum*), mais pas forcément juste après un gros chargement.
e) **`(line_id, ts)`**. Il est trié par tapis, puis par instant : les entrées « ligne 3, le 10 mars » sont **contiguës**, une seule descente dans l'arbre suffit (`Index Searches: 1`). Avec `(ts, line_id)`, les entrées du 10 mars sont contiguës mais mélangent les cinq tapis : PostgreSQL parcourt toutes les entrées de la journée et ne garde qu'un cinquième d'entre elles. Dans l'image de l'annuaire, `(line_id, ts)` range les entrées par tapis, puis par instant : tout ce que tu cherches est sur la même page. `(ts, line_id)` les range par instant d'abord : les entrées du 10 mars de la ligne 3 sont dispersées parmi celles des quatre autres tapis. L'index `(ts, line_id)` serait le bon choix pour des requêtes « tous les tapis, sur une heure ».

### P04.5 — pandas, Polars, DuckDB ou PostgreSQL ?

a)
1. **DuckDB** ou **Polars paresseux** : le fichier approche la taille de la mémoire ; les deux lisent seulement les colonnes utiles et traitent en flux, sur tous les cœurs. pandas chargerait tout (plus de 40 Gio en mémoire, sans compter les copies).
2. **PostgreSQL** : plusieurs programmes écrivent et lisent en même temps, et une clé étrangère vers la table des tapis refuse un événement dont le tapis n'existe pas.
3. **pandas** : petit volume, et scikit-learn attend des tableaux NumPy ou des `DataFrame` pandas.
4. **DuckDB** : `SELECT … FROM read_csv('mois_*.csv') JOIN read_csv('lines.csv') …` lit les douze fichiers d'un coup (le `*` désigne tous les fichiers dont le nom correspond), sans rien installer de plus que le paquet Python.
5. **Polars paresseux** (ou DuckDB) : un pipeline en Python, optimisé en entier avant l'exécution, en flux, sur 300 millions de lignes.

b) `df["low"] = (df["confidence"] < 0.6).astype(int)`. La comparaison donne une colonne de booléens en une opération ; `astype(int)` convertit `True` en 1 et `False` en 0.

c) Depuis Polars 2.0, `collect()` utilise le moteur en flux, et `group_by` ne garantit **aucun ordre** des groupes (`AGGREGATE[maintain_order: false]` dans le plan) : la liste sort dans un ordre qui change d'une exécution à l'autre. Correction : `.sort("line_id")` avant `collect()` (ou `group_by("line_id", maintain_order=True)`), puis comparer aux valeurs attendues triées de la même façon.

### P04.6 — Valider et versionner

a) Renvoyés : `unique=True` sur `event_id`. Confiance de 1,7 : `Check.between(0, 1)`. Latence de −1 : `Check.ge(0)`. Tapis 9 : `Check.isin([1, 2, 3, 4])`. Date en 2099 : `Check.le(pd.Timestamp("2030-01-01", tz="UTC"))`. Poids manquants : **aucune** règle ne doit les refuser, d'où `nullable=True` sur `weight_g` (avec `Check.ge(0)` pour les poids présents).

b)
1. **Faux** : pandera vérifie et rapporte (`failure_cases`), il ne modifie rien. Corriger ou retirer est ta décision.
2. **Faux** : il contient l'empreinte MD5, la taille, le nombre de fichiers et le chemin : quelques lignes de texte.
3. **Faux** : `dvc push` envoie le contenu du cache au remote DVC (Garage) ; le code et le `.dvc` partent par `git push`.
4. **Faux** : git remet le fichier `data/raw.dvc` de la version 1 ; il faut ensuite `dvc checkout` pour que `data/raw` contienne les données qu'il désigne.
5. **Vrai** : c'est la propriété des fonctions de hachage ; c'est ce qui permet de reconnaître une version.
6. **Vrai** : `--local` l'écrit dans `.dvc/config.local`, que `.dvc/.gitignore` exclut de git.

c) Dans **git** : `make_trivision.py`, `data/raw.dvc`, `.dvc/config`, `README.md`. Dans **Garage** (par `dvc push`) : le contenu de `data/raw/` (dont `events.csv`). **Nulle part** en dehors de la machine : `.dvc/config.local`, le `.env` de Garage, `db_password.txt` (des secrets).

### P04.7 — Cinq requêtes SQL sur le journal

La référence (`solutions/katas/queries.py`), sans les chaînes Python qui l'entourent :

```sql
-- events_per_line
SELECT line_id, COUNT(*) AS n_events, ROUND(AVG(latency_ms), 2) AS mean_latency_ms
FROM events
GROUP BY line_id
ORDER BY line_id;

-- confident_classes
SELECT class_id, COUNT(*) AS n_events, ROUND(AVG(confidence), 3) AS mean_confidence
FROM events
GROUP BY class_id
HAVING COUNT(*) >= 3
ORDER BY mean_confidence DESC, class_id
LIMIT 3;

-- recyclable_share_per_site
SELECT l.site, COUNT(*) AS n_events,
       ROUND(AVG(CASE WHEN c.recyclable THEN 1.0 ELSE 0.0 END), 3) AS recyclable_share
FROM events AS e
JOIN lines AS l ON l.line_id = e.line_id
JOIN classes AS c ON c.class_id = e.class_id
GROUP BY l.site
ORDER BY l.site;

-- operator_agreement
SELECT class_id, COUNT(*) AS n_checked,
       ROUND(AVG(CASE WHEN checked_class_id = class_id THEN 1.0 ELSE 0.0 END), 3) AS agreement
FROM events
WHERE checked_class_id IS NOT NULL
GROUP BY class_id
ORDER BY class_id;

-- slowest_per_line
WITH ranked AS (
    SELECT line_id,
           ROW_NUMBER() OVER (PARTITION BY line_id ORDER BY latency_ms DESC, event_id) AS rank,
           event_id, latency_ms
    FROM events
)
SELECT line_id, rank, event_id, latency_ms
FROM ranked
WHERE rank <= 2
ORDER BY line_id, rank;
```

- `events_per_line` n'a besoin d'**aucune** jointure : regrouper `events` garde naturellement le tapis inconnu. Une jointure interne avec `lines` le perdrait.
- `recyclable_share_per_site` utilise, au contraire, des jointures **internes** : un événement sans tapis ou sans classe connus n'a ni site ni recyclabilité, il est écarté (c'est le contrat).
- `HAVING` filtre les groupes **après** le comptage ; `LIMIT 3` vient après le tri.
- Le `event_id` du `ORDER BY` de la fenêtre départage les latences ex æquo (les tests en ont forcé deux sur le tapis 1).

**Erreurs fréquentes** : `WHERE COUNT(*) >= 3` (`Binder Error: WHERE clause cannot contain aggregates!`) ; oublier `WHERE checked_class_id IS NOT NULL` (les événements non vérifiés comptent alors comme des désaccords, et `n_checked` compte tous les événements) ; `RANK()` au lieu de `ROW_NUMBER()` (les deux événements ex æquo du tapis 1 sont tous deux au rang 1, au lieu des rangs 1 et 2) ; `AVG(recyclable)` sur un booléen (refusé par PostgreSQL : `function avg(boolean) does not exist`) ; une jointure `LEFT JOIN lines` dans `events_per_line` qui fonctionne, mais ne sert à rien.

Sur PostgreSQL (lab, étape F), les deux premières requêtes échoueraient (`function round(double precision, integer) does not exist`) : il y faut `ROUND(AVG(latency_ms)::numeric, 2)` (cours §5).

**Variante** : `count(*) FILTER (WHERE checked_class_id = class_id) * 1.0 / count(*)` calcule le même accord, avec la clause `FILTER` (SQL standard, comprise par DuckDB et PostgreSQL).

### P04.8 — Porter un rapport pandas en Polars

```python
def daily_quality_polars(events: pl.LazyFrame) -> pl.DataFrame:
    return (
        events.filter(pl.col("confidence").is_between(0, 1) & (pl.col("latency_ms") >= 0))
        .with_columns(day=pl.col("ts").dt.date())
        .group_by("day", "line_id")
        .agg(
            n_events=pl.len(),
            mean_confidence=pl.col("confidence").mean(),
            low_conf_share=(pl.col("confidence") < 0.6).mean(),
            max_latency_ms=pl.col("latency_ms").max(),
        )
        .sort("day", "line_id")  # a lazy group_by gives its groups in any order
        .collect()
    )
```

- `is_between(0, 1)` inclut les deux bornes par défaut, comme `between` en pandas.
- La moyenne d'une expression booléenne est la proportion de `True` : pas besoin de la colonne intermédiaire `low_conf` de la version pandas.
- Les noms des arguments de `agg` (`n_events=…`) nomment les colonnes ; leur ordre fixe celui des colonnes du résultat.
- Un seul `collect()`, à la fin : tout le plan est optimisé d'un coup.

**Erreurs fréquentes** : oublier le `sort` (le test sur une entrée mélangée échoue, parfois seulement : c'est le pire des cas) ; appeler `collect()` au début puis travailler en mode immédiat (le test passe, mais le kata demandait le mode paresseux, et l'optimiseur ne sert plus) ; `pl.count()` sans argument (``TypeError: `pl.count()` takes at least one argument. If you want to count the number of rows, please use `pl.len()` instead.``) ; `dt.day()` au lieu de `dt.date()` (le numéro du jour dans le mois, de 1 à 31 : deux mois différents se mélangeraient).

**Variante** : `print(query.explain())` avant le `collect()` montre que le filtre est descendu dans la lecture.

### P04.9 — Le schéma des événements

```python
def events_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "event_id": pa.Column("int64", unique=True),
            "ts": pa.Column(
                pd.DatetimeTZDtype("ns", "UTC"),
                pa.Check.le(pd.Timestamp("2030-01-01", tz="UTC")),
            ),
            "line_id": pa.Column("int64", pa.Check.isin(KNOWN_LINES)),
            "class_id": pa.Column("int64", pa.Check.isin(CLASS_IDS)),
            "confidence": pa.Column("float64", pa.Check.between(0, 1)),
            "latency_ms": pa.Column("float64", pa.Check.ge(0)),
            "weight_g": pa.Column("float64", pa.Check.ge(0), nullable=True),
            "checked_class_id": pa.Column("float64", pa.Check.isin(CLASS_IDS), nullable=True),
        },
        strict=True,
    )
```

- `checked_class_id` est en `float64` : une colonne d'entiers avec des valeurs manquantes devient `float64` à la lecture d'un CSV (cours §3). `Check.isin(CLASS_IDS)` accepte `3.0` (égal à `3`) ; les valeurs manquantes ne sont pas soumises au check, grâce à `nullable=True`.
- La comparaison de `ts` se fait avec un instant **avec fuseau** (`tz="UTC"`). Avec `pd.Timestamp("2030-01-01")` (sans fuseau), le check lui-même plante, et pandera refuse **tous** les tableaux : `Error while executing check function: TypeError("Invalid comparison between dtype=datetime64[ns, UTC] and Timestamp")`.
- `strict=True` refuse la colonne `operator` ajoutée par le dernier test.

**Erreurs fréquentes** : oublier `nullable=True` sur `weight_g` (le tableau propre, avec 5 % de poids manquants, est refusé : c'est le premier test) ; `int` pour `checked_class_id` ; `Check.in_range(0, 1)` est équivalent à `between` (les deux sont acceptés) ; oublier `strict=True`.

**Variante** : `pa.DataFrameModel`, une écriture du même schéma sous forme de classe avec des annotations de type (documentation de pandera).

### P04.10 — Des statistiques lues par morceaux

```python
def stats_by_line(path: Path, chunksize: int = 100_000) -> pd.DataFrame:
    partials = []
    reader = pd.read_csv(path, usecols=["line_id", "latency_ms"], chunksize=chunksize)
    for chunk in reader:  # only `chunksize` rows in memory at a time
        partials.append(chunk.groupby("line_id")["latency_ms"].agg(["sum", "count"]))
    total = pd.concat(partials).groupby(level=0).sum()
    result = pd.DataFrame(
        {
            "line_id": total.index,
            "n_events": total["count"].to_numpy(),
            "mean_latency_ms": (total["sum"] / total["count"]).to_numpy(),
        }
    )
    return result.sort_values("line_id", ignore_index=True)
```

- `pd.concat(partials)` empile les petits tableaux (un par morceau, indexés par `line_id`) ; `groupby(level=0).sum()` additionne les lignes qui ont le même index.
- La mémoire ne dépend plus de la taille du fichier, mais de `chunksize` (et du nombre de lignes de tri, minuscule).

**Erreurs fréquentes** : la moyenne des moyennes (le test `test_exact_statistics` l'attrape : la ligne 1 n'est que dans les premiers morceaux) ; lire avec `pd.read_csv(path)` puis découper (toute la mémoire est déjà prise ; le test espion le voit) ; `usecols` oublié.

**Variante** : `duckdb.sql(f"SELECT line_id, count(*), avg(latency_ms) FROM read_csv('{path}') GROUP BY 1 ORDER BY 1").df()` fait le même calcul, en flux et sur tous les cœurs : en pratique, c'est souvent la meilleure solution.

### P04.11 — Un dataset Parquet partitionné par jour

```python
def write_partitioned(events: pd.DataFrame, root: Path) -> None:
    with_day = events.assign(day=events["ts"].dt.strftime("%Y-%m-%d"))
    with_day.to_parquet(root, partition_cols=["day"], compression="zstd", index=False)


def read_day(root: Path, day: str, columns: list[str]) -> pd.DataFrame:
    df = pd.read_parquet(root, columns=columns, filters=[("day", "==", day)])
    return df.sort_values("event_id", ignore_index=True)[columns]
```

- `assign` renvoie une copie avec la nouvelle colonne : `events` n'est pas modifié.
- `filters` est traduit par PyArrow en élagage de partitions : seuls les fichiers de `day=2026-03-03/` sont ouverts. Le test qui abîme un autre jour le prouve.
- `[columns]` à la fin remet les colonnes dans l'ordre demandé.

**Erreurs fréquentes** : `pd.read_parquet(root)` puis un filtre pandas (lit tout, et plante sur le fichier abîmé) ; un jour écrit `day=2026-3-3` (sans zéros : `strftime("%Y-%m-%d")` les met) ; la colonne `day` laissée dans le résultat de `read_day`.

**Variante** : avec DuckDB, `SELECT … FROM read_parquet('root/*/*.parquet', hive_partitioning = true) WHERE day = '2026-03-03'` profite du même élagage.

### P04.12 — Des types plus légers

```python
def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for name in out.columns:
        col = out[name]
        if types.is_bool_dtype(col):
            continue
        if types.is_integer_dtype(col):
            out[name] = pd.to_numeric(col, downcast="integer")
        elif types.is_float_dtype(col):
            out[name] = col.astype("float32")
        elif types.is_object_dtype(col) and col.nunique(dropna=False) <= len(col) / 2:
            out[name] = col.astype("category")
    return out
```

(`types` est `pandas.api.types`.) Sur le tableau des tests (2 000 lignes), la mémoire passe à 48 % de l'original : `event_id` en `int16`, `line_id` et `class_id` en `int8`, `site` en `category` ; `comment` (toutes les valeurs différentes) reste en `object` et pèse à lui seul plus que tout le reste (sans lui, on tomberait à 25 %).

**Erreurs fréquentes** : modifier `df` au lieu d'une copie ; vouloir « alléger » la colonne `bool` (elle tient déjà en un octet ; `is_integer_dtype` est d'ailleurs faux pour elle, et le test vérifie qu'elle reste `bool`) ; passer en `category` une colonne presque unique ; `astype("int8")` sans vérifier la plage (`300` deviendrait `44` sans erreur).

### P04.13 — Le nettoyage qui laisse tout passer

Les trois bugs, et la correction :

| Ligne fautive | Pourquoi elle laisse passer | Correction |
|---|---|---|
| `drop_duplicates()` | elle compare des lignes **entières** ; la copie renvoyée a un autre `ts` (+ 5 ms), elle n'est donc pas un doublon exact | `drop_duplicates(subset="event_id", keep="first")`, après le tri par `ts` |
| `(conf >= 0) \| (conf <= 1)` | `\|` veut dire « ou » : tout nombre est ≥ 0 **ou** ≤ 1, rien n'est retiré | `&` (« et »), ou `between(0, 1)` |
| `latency_ms > -1` | une latence de −0,5 est > −1 | `latency_ms >= 0` |

```python
def clean_events(events: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    ordered = events.sort_values(["ts", "event_id"])
    clean = ordered.drop_duplicates(subset="event_id", keep="first")
    valid = (
        clean["confidence"].between(0, 1)
        & (clean["latency_ms"] >= 0)
        & clean["line_id"].isin(KNOWN_LINES)
        & (clean["ts"] <= now)
    )
    return clean[valid].reset_index(drop=True)
```

Les poids manquants ne sont soumis à aucune règle : ils restent. Le test de comptage part de 402 lignes (400 événements et 2 copies renvoyées) et attend 395 événements : les 2 copies et les 5 événements fautifs sont retirés.

**Variante** : écrire ces règles une seule fois, dans le schéma pandera de P04.9, et les utiliser pour **séparer** les lignes valides des invalides (la quarantaine) plutôt que les jeter.

### P04.14 — La jointure qui duplique des lignes

```python
def events_with_class_names(events: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    current = classes.sort_values("valid_from").drop_duplicates(subset="class_id", keep="last")[
        ["class_id", "name"]
    ]
    merged = events.merge(current, on="class_id", how="left", validate="many_to_one")
    return merged.reset_index(drop=True)
```

- La classe 2 a deux noms dans l'historique, la classe 3 en a trois : chaque événement de classe 3 était copié trois fois (525 lignes pour 300 événements).
- `validate="many_to_one"` fait vérifier par pandas que la clé est unique **à droite** : sinon, `MergeError: Merge keys are not unique in right dataset; not a many-to-one merge`. Une protection qui coûte une ligne.
- `how="left"` garde les événements de classe inconnue (0), avec un nom manquant.

**Erreurs fréquentes** : `drop_duplicates("class_id")` sans trier d'abord (garde le premier nom **rencontré**, pas le plus récent : le test mélange l'historique) ; `how="inner"` (perd la classe inconnue) ; dédoublonner **après** la jointure, sur `event_id` (marche par hasard, mais garde un nom au hasard).

### P04.15 — CSV ou Parquet ; DuckDB et Polars sur les fichiers

**Réponses 🔮** :
1. **c) 25 Mio** : 26,4 Mio mesurés (4,0 fois moins que le CSV ; 33,0 Mio avec snappy).
2. **c) 10 à 100 fois** : 0,34 s pour le CSV avec `usecols` (il faut quand même découper toutes les lignes du fichier), 0,011 s pour le Parquet (un bloc par groupe de lignes) : environ 30 fois.
3. **c) environ 3 fois** : 4,33 s contre 1,25 s. La conversion de 2 millions de textes en dates domine la lecture. Le moteur `pyarrow`, lui, lit tout en 0,26 s, dates comprises.
4. (étape C1) **c) 5 à 50 fois** : 0,215 s sur le CSV, 0,015 s sur le Parquet, soit environ 14 fois.

**Le tableau de référence** (machine de génération, 2 vCPU, meilleure de trois exécutions) :

| Mesure | Génération |
|---|---|
| `read_csv`, `ts` en texte | 1,25 s |
| `read_csv`, `parse_dates=["ts"]` | 4,33 s |
| `read_csv`, `engine="pyarrow"` | 0,26 s |
| `to_parquet` snappy / zstd | 0,27 s / 0,31 s |
| taille CSV / Parquet snappy / Parquet zstd | 105,1 / 33,0 / 26,4 Mio |
| `read_parquet` (tout) | 0,08 s |
| une colonne : CSV (`usecols`) / Parquet | 0,34 s / 0,011 s |
| DuckDB : CSV / Parquet | 0,215 s / 0,015 s |
| Polars paresseux : CSV / Parquet (étape D2) | 0,140 s / 0,045 s |

**Ce qui explique les écarts** : le CSV est du texte qu'il faut découper et convertir caractère par caractère, en entier même pour une seule colonne ; le Parquet est binaire, rangé par colonnes, encodé et compressé, avec des statistiques. Les moteurs qui travaillent sur plusieurs cœurs (PyArrow, DuckDB, Polars) gagnent encore sur la lecture du CSV : sur ta VM à 12 vCPU, l'écart entre le moteur `c` de pandas (un seul cœur) et les autres sera encore plus grand.

**Étape C3** (`solutions/lab/step_c.sql`) :

```sql
-- 1. Share of low-confidence predictions (confidence < 0.6) per class, valid events only.
SELECT c.name,
       count(*) AS n_events,
       round(avg(CASE WHEN e.confidence < 0.6 THEN 1.0 ELSE 0.0 END), 3) AS low_conf_share
FROM 'events.parquet' AS e
JOIN read_csv('raw/classes.csv') AS c USING (class_id)
WHERE e.confidence BETWEEN 0 AND 1 AND e.latency_ms >= 0
GROUP BY c.name
ORDER BY low_conf_share DESC;

-- 2. Missing weights per line: which scale has a problem?
SELECT line_id,
       count(*) AS n_events,
       count(*) FILTER (WHERE weight_g IS NULL) AS n_missing,
       round(100.0 * count(*) FILTER (WHERE weight_g IS NULL) / count(*), 2) AS pct_missing
FROM 'events.parquet'
GROUP BY line_id
ORDER BY line_id;
```

Résultat de la requête 1 : `glass_jar` 120 023 événements, 0,072 ; puis `paper`, `carton`, `bottle_pet`, `tetrapak` à 0,071 ; `other`, `film_pe`, `can_alu` à 0,070. `count(*) FILTER (WHERE …)` ne compte que les lignes qui vérifient la condition.

**Étape D2** : la ligne `PROJECT 3/8 COLUMNS` sous `Csv SCAN [/data/trivision/raw/events.csv]`.

### P04.16 — Valider, puis charger le journal dans PostgreSQL

**Étape E2** :
- **3 976 = 2 × 1 988** : pandera signale **chaque** ligne dont l'`event_id` apparaît plusieurs fois, l'original comme la copie renvoyée (cours §7 : les deux copies du doublon figurent dans `failure_cases`).
- **`weight_g`** n'apparaît pas parce que ton schéma le déclare `nullable=True` : un poids manquant n'est pas une erreur, et les poids présents sont tous positifs.
- **Les lignes invalides** : on ne peut rien **corriger** sans inventer (quelle était la vraie confiance ?), sauf les doublons, dont on garde la première occurrence. Le reste se **retire** des données d'entraînement, mais se **garde** dans une table de quarantaine, avec la raison du rejet ; on compte les rejets à chaque lot, et une hausse brutale déclenche une alerte (une nouvelle version du modèle qui écrit des confiances fausses, un tapis de test resté branché). Les 1 049 événements du tapis 9 méritent une question à l'équipe de l'usine.

**Étape F** : le refus de la clé primaire (`could not create unique index "events_pkey"`, `Key (event_id)=(…) is duplicated.`) ; `Parallel Seq Scan`, environ 68 ms, puis `Bitmap Index Scan` et `Bitmap Heap Scan`, environ 3,8 ms. `events_clean` contient **1 996 772** lignes : 2 000 000 événements distincts (2 001 988 lignes moins les 1 988 copies renvoyées), moins 3 228 événements invalides (953 confiances hors de [0, 1], 1 038 latences négatives, 1 047 tapis 9 et 190 dates futures, parmi les premières occurrences). Les trois refus de l'étape F6 : clé primaire (`duplicate key value violates unique constraint "events_clean_pkey"`), règle `CHECK` (`violates check constraint "events_clean_confidence_check"`), clé étrangère (`violates foreign key constraint "events_clean_line_id_fkey"`).

**Erreurs fréquentes** : `psql` qui attend la suite d'une commande (l'invite devient `trivision-#` : il manque le point-virgule) ; `load_pg.py` qui échoue avec `connection refused` (la base n'est pas encore démarrée, ou le port n'est pas publié : `docker compose ps`) ; une requête lancée une seule fois avant de conclure (la première lit le disque).

### P04.17 — Versionner les données avec DVC et Garage

**Ce qui est attendu** : le fichier `data/raw.dvc` de la version 1 (`md5: 111692d56df923882706b11a99d845e3.dir`, `size: 110241273`, `nfiles: 3`), l'empreinte `d87a2649b7f03684fce8831b9596a0eb` de `events.csv`, identique avant et après la perte simulée.

**Réponse 🔮 (G10)** : **b) 2 fichiers** (`2 files pushed`). DVC range chaque fichier sous son empreinte : `lines.csv` et `classes.csv` n'ont pas changé (le générateur les écrit toujours à l'identique), ils sont déjà dans Garage et ne repartent pas. Seuls partent le nouveau `events.csv` et la nouvelle **liste du dossier** (le fichier `.dir`, qui décrit les trois fichiers et leurs empreintes). Le bucket passe de 4 à 6 objets (236,8 Mio) : les deux versions y sont, sans doublon.

**`git ls-files`** : `.dvc/.gitignore`, `.dvc/config`, `.dvcignore`, `README.md`, `data/.gitignore`, `data/raw.dvc`. Ni données, ni `config.local`.

**Une fiche des données correcte** reprend les rubriques du modèle (cours §8) avec des faits vérifiables : la commande de génération exacte (graine, nombre de lignes), les tables et les unités (millisecondes, grammes, UTC), les défauts connus avec leurs ordres de grandeur (ceux de l'étape E), la mention « synthétique, sans donnée personnelle », et comment reproduire (`dvc pull`, tags `data-v1` et `data-v2`, empreintes).

**Erreurs fréquentes** : la clé S3 écrite sans `--local` (elle apparaît dans `cat .dvc/config` : la retirer avec `dvc remote modify --unset garage access_key_id`, puis la remettre avec `--local`, et changer la clé dans Garage si un commit l'a déjà emportée) ; `dvc push` qui échoue avec `Could not connect to the endpoint URL` (tunnel fermé) ; une mauvaise région (`us-east-1`, la valeur par défaut d'Amazon, au lieu de `garage`) : `[Errno 22] Bad Request: An error occurred (400) when calling the HeadObject operation: Bad Request` ; lancer `dvc` dans `~/WorkbookProdIA` au lieu du projet de données (`ERROR: you are not inside of a DVC repository`).

**Variante** : `dvc import` et `dvc get` récupèrent les données d'un **autre** projet DVC (par exemple, le projet d'entraînement de P05 qui importe `trivision-data` à un tag précis) : c'est ainsi qu'on relie un modèle à une version de ses données.

### P04.18 — « Votre jeu de données ne tient pas en mémoire »

**Réponse modèle (60 s)** : « D'abord, je ne charge que ce qui sert : les colonnes utiles, avec des types adaptés, des entiers courts, des catégories pour le texte répétitif, ce qui divise souvent la mémoire par deux ou plus. Ensuite, je convertis une fois le CSV en Parquet, partitionné si c'est un historique : c'est plusieurs fois plus petit, on ne lit que les colonnes demandées, et les filtres sautent des blocs entiers. Pour le calcul, plutôt qu'une boucle par morceaux en pandas, j'utilise un moteur qui traite en flux sur tous les cœurs : DuckDB en SQL ou Polars en mode paresseux, qui savent travailler sur des données plus grosses que la mémoire. Si je dois boucler moi-même, je combine des sommes et des comptes, jamais des moyennes de morceaux. Et je mets au point le code sur un échantillon avant de lancer le calcul complet. »

**Relances probables** : « et si c'est 8 To ? » (on passe à un moteur distribué sur plusieurs machines, comme Spark, ou à un entrepôt de données ; mais beaucoup de « big data » tient sur une machine avec le bon format) ; « comment calculez-vous une médiane par morceaux ? » (impossible exactement en un passage avec une mémoire bornée : un algorithme approché, ou un moteur qui trie sur disque) ; « pourquoi Parquet plutôt que de la compression gzip sur le CSV ? » (gzip réduit la taille mais il faut toujours tout décompresser et tout découper).

**Erreur qui coûte cher** : proposer d'acheter plus de mémoire avant d'avoir regardé les types et les colonnes, ou la moyenne des moyennes.

### P04.19 — « Comment savez-vous que vos données d'entraînement sont bonnes ? »

**Réponse modèle (60 s)** : « Je ne fais pas confiance par défaut. Je commence par un profil : nombre de lignes, doublons, valeurs manquantes par colonne, valeurs hors des plages possibles, références vers des tables qui n'existent pas. Ensuite, j'écris ces attentes sous forme de règles automatiques, un schéma pandera ou des tests de données : types, unicité de l'identifiant, intervalles, valeurs permises, et je décide colonne par colonne si une valeur manquante est légitime. Ces règles tournent à chaque étape du pipeline, à l'arrivée des données, après mes transformations et avant l'entraînement. Les lignes rejetées vont en quarantaine avec leur raison, on les compte à chaque lot, et une hausse déclenche une alerte. Enfin, je versionne les données utilisées et je documente leurs défauts connus dans une fiche, et idéalement on formalise un contrat de données avec l'équipe qui les produit. »

**Relances probables** : « et les erreurs qui respectent toutes les règles ? » (des étiquettes fausses, un changement de distribution : on compare les distributions entre lots, on vérifie un échantillon à la main ; ce sera le sujet de la surveillance, en P12) ; « que faites-vous si 10 % des lignes sont rejetées ? » (on n'entraîne pas en silence : on remonte à la source, on mesure l'effet, on décide avec l'équipe qui produit les données).

**Erreur qui coûte cher** : « je regarde les données dans un notebook » sans rien d'automatique, ou supprimer silencieusement les lignes gênantes.

### P04.20 — « Sur quelles données ce modèle a-t-il été entraîné ? »

**Réponse modèle (60 s)** : « Il faut que la réponse existe avant la question. Les données sont versionnées, avec DVC par exemple : git garde un petit fichier qui contient l'empreinte de chaque version des données, et les données elles-mêmes sont sur un stockage objet, S3 ou équivalent. Chaque entraînement part d'un commit précis : le code, la configuration et le fichier qui désigne les données. Le modèle enregistré garde ce numéro de commit et l'empreinte des données, par exemple dans le suivi d'expériences comme MLflow. Pour répondre au client, je retrouve le modèle déployé, son commit, et je récupère exactement les mêmes octets avec `git checkout` puis `dvc pull` ; les empreintes prouvent que rien n'a changé. Pour réentraîner à l'identique, il faut aussi l'environnement figé et les graines aléatoires. Et une fiche des données documente leur provenance, leurs défauts connus et leurs conditions d'usage. »

**Relances probables** : « et si les données contenaient des données personnelles qu'il faut effacer ? » (conflit entre traçabilité et droit à l'effacement : règles de conservation, pseudonymisation, et documenter la version qui a été supprimée) ; « combien de temps garder chaque version ? » (une politique de conservation, selon les obligations légales et le coût du stockage).

**Erreur qui coûte cher** : « on garde les données dans un dossier partagé » (qui peut être modifié sans trace), ou confondre versionner le code et versionner les données.
