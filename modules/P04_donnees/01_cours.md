# P04 · Les données en pratique — fiche de cours

| | |
|---|---|
| **Durée** | 10 h 30 : lecture 2 h 45, questions 1 h, katas 2 h 30, lab 4 h, entretiens 15 min |
| **Métiers** | ML Engineer (et tous les métiers de l'IA : les données passent avant le modèle) |
| **Quand** | après le checkpoint CP1 de workbookIA (fin de la partie I) ; après les modules P00 à P03 |
| **Prérequis** | workbookIA 0A (§100.9 : pandas, `read_csv`, `groupby`, valeurs manquantes et doublons) et ch. 2 (moyenne, médiane, dispersion) ; P02 (git, pytest), P03 (Docker, Compose, VM `services`, tunnel SSH) |
| **Matériel** | 🖥️ la VM `dev` (étapes A à F du lab), puis la VM `services` (étape G) ; pas de GPU |

## Ce que tu sauras faire

1. **Décrire** un jeu de données en tables, colonnes, types et clés, et **repérer** ses défauts (§1).
2. **Choisir** entre CSV, Parquet et Arrow, et **expliquer** ce qui rend Parquet petit et rapide (§2).
3. **Lire** un fichier trop gros pour la mémoire : colonnes utiles, types adaptés, lecture par morceaux (§3).
4. **Écrire** des requêtes SQL (`SELECT`, `WHERE`, `GROUP BY`, `JOIN`, fonctions de fenêtre) et les lancer directement sur des fichiers avec DuckDB (§4).
5. **Faire tourner** PostgreSQL dans Docker, y **charger** un jeu de données, poser des contraintes et un index, et **lire** un plan d'exécution (§5).
6. **Écrire** du pandas vectorisé, **porter** un calcul en Polars paresseux, et **choisir** l'outil adapté à un problème (§6).
7. **Valider** un tableau avec un schéma pandera avant de s'en servir (§7).
8. **Versionner** un jeu de données avec DVC sur un stockage objet S3 de ton homelab (Garage), et le **documenter** par une fiche des données (§8).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Un jeu de données réel contient des **défauts** : doublons, valeurs impossibles, références inconnues, dates absurdes. Les trouver fait partie du travail (§1).
2. **CSV** est du texte, lu ligne par ligne, sans types ; **Parquet** range les données **par colonne**, encodées, compressées, avec leurs types et des statistiques : il est plus petit, et on n'y lit que les colonnes utiles (§2).
3. **Arrow** est le format en colonnes **en mémoire** que pandas, Polars et DuckDB savent s'échanger sans copie (§2).
4. Pour un gros fichier : ne lire que les **colonnes** utiles, choisir des **types** légers (`int8`, `float32`, `category`), lire par **morceaux**, et combiner des sommes, jamais des moyennes (§3).
5. **SQL** décrit le résultat voulu ; `WHERE` filtre les lignes, `GROUP BY` regroupe, `HAVING` filtre les groupes, `JOIN` relie deux tables, une **fonction de fenêtre** calcule sur un groupe sans le réduire à une ligne (§4).
6. **DuckDB** lance du SQL dans ton programme, directement sur des fichiers CSV ou Parquet ; **PostgreSQL** est un serveur partagé, avec transactions, **contraintes** et **index** (§4, §5).
7. `EXPLAIN ANALYZE` montre **comment** une base exécute une requête : un parcours complet de la table, ou un index (§5).
8. En pandas, on **vectorise** (une opération sur toute la colonne) au lieu de boucler ; **Polars** en mode **paresseux** optimise la requête entière avant de la lancer, mais ne garantit l'ordre des lignes qu'après un tri explicite (§6).
9. Un **schéma** pandera écrit les règles que les données doivent respecter, et les vérifie toutes d'un coup (`lazy=True`) avant tout usage (§7).
10. **DVC** versionne les données à côté de git : git garde un petit fichier `.dvc` avec l'**empreinte** des données, qui vont dans un **stockage objet** S3 (Garage sur ton homelab) ; une **fiche des données** dit d'où elles viennent et ce qu'elles valent (§8).

---

## §1 · Le journal de TriVision

**Pourquoi.** Un ingénieur ML passe une grande partie de son temps sur les données, bien plus que sur les modèles : les récupérer, les lire assez vite, les interroger, vérifier qu'elles sont saines, et retrouver plus tard **lesquelles** ont servi à entraîner tel modèle. Un modèle appris sur des données fausses donne des prédictions fausses, sans aucun message d'erreur. Ce module pratique tout cela sur un vrai volume : 2 millions de lignes.

> 🔗 **Pont** — workbookIA 0A, §100.9 : un `DataFrame` pandas, `read_csv`, `head`, `info`, `describe` (§100.9.1), les valeurs manquantes et les doublons (§100.9.3), `groupby` (§100.9.4). Ce module suppose ces bases et va plus loin : plus gros, plus vite, plus sûr.

**Le scénario.** TriVision, le fil rouge du workbook, trie des objets sur des tapis roulants. À chaque objet vu par une caméra, le modèle de vision prédit sa **classe** (bouteille, canette, carton…) et le système écrit une ligne dans un **journal** (*log*). Ce journal est la matière première de l'ingénieur : il dit si le modèle se trompe, si une ligne de tri ralentit, si un capteur tombe en panne. Le vrai modèle de vision viendra plus tard (P08) ; ici, un générateur produit un journal **synthétique** (fabriqué par un programme), réaliste et reproductible : `make_trivision.py`, dans le kit du lab.

> 💡 **Intuition** — Le journal est le **livre de bord** d'un navire : une ligne par événement, dans l'ordre, avec l'heure, sans jamais effacer. Comme un vrai livre de bord tenu par plusieurs personnes, il contient des ratures : une entrée recopiée deux fois, une heure impossible, un nom de port inconnu. L'analogie s'arrête là : un journal informatique est écrit par des programmes, en continu (ici, un objet toutes les 4 à 8 secondes sur chaque tapis, jour et nuit : 2 millions d'événements en 4 semaines), et personne ne le relit à la main.

> 📖 **Définition** — Un **jeu de données** (*dataset*) est un ensemble de données rassemblées pour un usage. Les données **tabulaires** sont rangées en **tables** : chaque **ligne** (*row*, ou enregistrement) décrit une chose (un événement), chaque **colonne** (*column*, ou champ) une propriété, avec un **type** (entier, nombre à virgule, texte, date). Le **schéma** d'une table est la liste de ses colonnes et de leurs types. Une **clé primaire** (*primary key*) est une colonne dont la valeur identifie chaque ligne de façon unique ; une **clé étrangère** (*foreign key*) est une colonne qui fait référence à la clé primaire d'une autre table.

**Les trois tables.** Le générateur écrit trois fichiers CSV :

| Table | Lignes | Colonnes |
|---|---|---|
| `lines` (les tapis de tri) | 4 | `line_id` (clé primaire), `site` (Lyon ou Grenoble), `conveyor_speed_mps` (vitesse du tapis, en mètres par seconde), `installed_on` (date d'installation) |
| `classes` (les classes d'objets) | 8 | `class_id` (clé primaire), `name` (`bottle_pet`, `can_alu`, `carton`, `glass_jar`, `paper`, `film_pe`, `tetrapak`, `other`), `material`, `recyclable` (vrai ou faux) |
| `events` (le journal, du 2 au 29 mars 2026) | 2 001 988 | `event_id` (identifiant de l'événement), `ts` (l'instant, en temps universel), `line_id` et `class_id` (clés étrangères), `confidence` (la confiance du modèle dans sa prédiction, entre 0 et 1), `latency_ms` (le temps de la prédiction, en millisecondes), `weight_g` (le poids de l'objet, en grammes, mesuré par une balance), `checked_class_id` (la classe corrigée par un opérateur, pour les 5 % d'objets vérifiés ; vide sinon) |

```mermaid
erDiagram
    lines ||--o{ events : "line_id"
    classes ||--o{ events : "class_id"
    lines {
        int line_id PK
        text site
        float conveyor_speed_mps
        date installed_on
    }
    classes {
        int class_id PK
        text name
        text material
        bool recyclable
    }
    events {
        int event_id
        timestamp ts
        int line_id FK
        int class_id FK
        float confidence
        float latency_ms
        float weight_g
        int checked_class_id
    }
```

(Ce schéma se lit : une ligne de `lines` correspond à zéro, un ou plusieurs événements de `events` ; `PK` marque une clé primaire, `FK` une clé étrangère.)

**L'heure.** La colonne `ts` (pour *timestamp*, horodatage) est écrite au format **ISO 8601**, la norme internationale des dates : `2026-03-02T00:00:00.338Z` se lit « 2 mars 2026, 0 h 00 min 00,338 s » ; le `T` sépare la date de l'heure, et le `Z` signifie **UTC** (le temps universel, sans heure d'été). Un journal se tient toujours en UTC : en heure locale, la nuit du passage à l'heure d'hiver contient deux fois la même heure.

**Les défauts plantés.** Comme un vrai journal, celui-ci contient des erreurs, que tu vas apprendre à trouver :

| Défaut | Combien | D'où ça vient, dans la vraie vie |
|---|---|---|
| événements **renvoyés** : même `event_id`, `ts` décalé de 5 ms | 1 988 (0,1 %) | le capteur n'a pas reçu l'accusé de réception et renvoie le message |
| `confidence` hors de [0, 1] (1,7) | environ 0,05 % | un bug dans la version du modèle qui écrit le journal |
| `latency_ms` négative (−1) | environ 0,05 % | une valeur « code » (−1 pour « pas mesuré »), une horloge qui a reculé |
| `line_id` inconnu (9) | environ 0,05 % | un tapis de test branché sur le réseau de production |
| `ts` en 2099 | environ 0,01 % | une horloge mal réglée |
| `weight_g` manquant sur 6 % de la ligne 4 | — | **pas un défaut** : la balance de la ligne 4 tombe parfois en panne, le journal le dit honnêtement |

La dernière ligne compte : une **valeur manquante légitime** se garde (et se signale), une **valeur impossible** se retire. Confondre les deux, c'est soit garder des erreurs, soit jeter de l'information.

**Exemple minimal.** Les trois premières lignes du fichier (lab, étape A3) :

```text
"event_id","ts","line_id","class_id","confidence","latency_ms","weight_g","checked_class_id"
1,2026-03-02T00:00:00.338Z,4,8,0.9504,11.84,60.4,
2,2026-03-02T00:00:01.813Z,2,1,0.8123,74.1,46.4,
```

La première ligne donne les noms des colonnes, entre guillemets (PyArrow, qui écrit le fichier, en met autour des textes de l'en-tête ; tout lecteur de CSV les retire). Le premier événement : un objet de classe 8 (`other`) sur la ligne 4, prédit avec une confiance de 0,95 en 11,84 ms, pesant 60,4 g, non vérifié (dernier champ vide).

**Comment vérifier.** Après la génération : `wc -l events.csv` (qui compte les lignes d'un fichier) doit compter 2 001 989 lignes (l'en-tête compris), et le lab donne les empreintes exactes des fichiers (§8) : le générateur est **déterministe**, la même graine (`--seed`) donne les mêmes octets.

> ⚠️ **Piège : la ligne d'en-tête** — Un fichier CSV commence presque toujours par une ligne de noms de colonnes. `wc -l` la compte ; pandas la lit comme des noms (`header=0` par défaut). Un fichier **sans** en-tête lu sans `header=None` perd sa première ligne de données, qui devient… les noms des colonnes. Symptôme : des colonnes nommées `1`, `2026-03-02T00:00:00.338Z`, `4`.

> 🏭 **En entreprise** — Tu ne choisis presque jamais tes données : elles viennent d'applications écrites par d'autres équipes, avec leurs bugs. Les données de production arrivent en continu dans un **lac de données** (*data lake* : un grand stockage de fichiers bruts, souvent en Parquet) ou un **entrepôt de données** (*data warehouse* : une base analytique). Le réflexe attendu d'un ingénieur ML : **ne jamais faire confiance**, mesurer d'abord (combien de lignes, de doublons, de valeurs manquantes, de valeurs impossibles), et écrire ces vérifications sous forme de règles automatiques (§7).

Exercices : P04.6, P04.13, lab A.

---

## §2 · Formats : CSV, Parquet, Arrow

**Pourquoi.** Le CSV est partout, parce que tout le monde sait l'ouvrir. Mais pour 2 millions de lignes, il est **gros** (105 Mio ici ; un **Mio**, ou mébioctet, vaut 1 024 × 1 024 octets), **lent** à lire (il faut découper et convertir chaque caractère), et il **perd les types** : à la relecture, pandas doit deviner, et se trompe.

**Exemple minimal : un CSV perd les types.** Un petit tableau avec un code postal et une date, écrit en CSV puis relu (sortie réelle) :

```python
import pandas as pd

df = pd.DataFrame(
    {
        "site": ["Lyon", "Grenoble"],
        "postcode": ["07000", "38000"],
        "installed_on": pd.to_datetime(["2024-05-13", "2025-02-03"]),
        "speed_mps": [0.8, 1.2],
    }
)
df.to_csv("sites.csv", index=False)
back = pd.read_csv("sites.csv")
print(back.dtypes.to_dict())
print(back["postcode"].tolist())
```

```text
{'site': dtype('O'), 'postcode': dtype('int64'), 'installed_on': dtype('O'), 'speed_mps': dtype('float64')}
[7000, 38000]
```

Le code postal `07000` est devenu l'entier `7000` (le zéro a disparu), et la date est revenue sous forme de texte (`dtype('O')`, *object* : des objets Python quelconques, ici des chaînes). Le fichier ne contient que des caractères : `07000` pourrait être un nombre ou un texte, il n'en sait rien. Si l'on garde le CSV, il faut le dire **à chaque lecture** :

```python
back = pd.read_csv("sites.csv", parse_dates=["installed_on"], dtype={"postcode": str})
print(back.dtypes.to_dict())
print(back["postcode"].tolist())
```

```text
{'site': dtype('O'), 'postcode': dtype('O'), 'installed_on': dtype('<M8[ns]'), 'speed_mps': dtype('float64')}
['07000', '38000']
```

`parse_dates=["installed_on"]` convertit la colonne en dates (`<M8[ns]` est le nom court, chez NumPy, de `datetime64[ns]` : un instant à la nanoseconde près) ; `dtype={"postcode": str}` impose le texte pour le code postal. Cela marche, mais il faut le savoir et le répéter partout, et la conversion des dates est lente (§3). Le même tableau écrit avec `df.to_parquet("sites.parquet")` et relu avec `pd.read_parquet` retrouve `['07000', '38000']` et une colonne de dates : Parquet **enregistre les types**.

> 💡 **Intuition** — Un CSV est une **lettre** : pour retrouver une information, on la lit du début à la fin. Un fichier Parquet est une **armoire à tiroirs**, un tiroir par colonne, avec sur le dessus une **fiche** qui dit ce que contient chaque tiroir (son type, sa plus petite et sa plus grande valeur). Pour la latence seule, on ouvre un seul tiroir. L'analogie s'arrête là : les tiroirs sont en plus **compactés** (encodés et compressés), et l'armoire est découpée en plusieurs **meubles** (les groupes de lignes) qui ont chacun leur fiche.

> 📖 **Définition** — Un format **orienté lignes** (*row-oriented*), comme CSV, écrit les données ligne après ligne. Un format **orienté colonnes** (*columnar*) écrit toutes les valeurs d'une colonne ensemble. **Parquet** (Apache Parquet) est un format de fichier orienté colonnes : le fichier est découpé en **groupes de lignes** (*row groups*, d'environ un million de lignes par défaut avec PyArrow, la bibliothèque Python d'Apache Arrow présentée plus bas) ; dans chaque groupe, chaque colonne forme un **bloc de colonne** (*column chunk*), encodé puis compressé ; à la fin du fichier, un **pied de page** (*footer*) contient le schéma (noms et types) et des **statistiques** par bloc (minimum, maximum, nombre de valeurs manquantes).

```mermaid
flowchart TB
    subgraph CSV["events.csv : ligne après ligne"]
        R1["1,2026-03-02T00:00:00.338Z,4,8,0.9504,…"] --- R2["2,2026-03-02T00:00:01.813Z,2,1,0.8123,…"] --- R3["…"]
    end
    subgraph PQ["events.parquet : colonne après colonne"]
        subgraph RG0["groupe de lignes 0 (1 048 576 lignes)"]
            C1["event_id"] --- C2["ts"] --- C3["line_id"] --- C4["…"]
        end
        subgraph RG1["groupe de lignes 1 (le reste)"]
            D1["event_id"] --- D2["ts"] --- D3["line_id"] --- D4["…"]
        end
        F["pied de page : schéma, statistiques min/max de chaque bloc"]
    end
```

**Encoder, puis compresser.** Parquet réduit la taille en deux étapes :
- l'**encodage** profite de la structure d'une colonne. L'encodage par **dictionnaire** remplace chaque valeur par un petit code quand il y a peu de valeurs différentes : `line_id` ne prend que 5 valeurs, chacune tient en 3 bits au lieu de 64. Le **RLE** (*run-length encoding*, encodage par plages) écrit « 500 fois la valeur 3 » au lieu de répéter 500 fois `3` ;
- la **compression** (un algorithme général, qui repère les motifs répétés dans des octets) réduit encore. **snappy** compresse vite mais moins ; **zstd** (*Zstandard*) compresse mieux pour un coût de calcul un peu plus élevé. C'est un choix à l'écriture, noté dans le fichier : la lecture le retrouve seule.

**Lire moins.** Grâce au rangement par colonne, `pd.read_parquet(path, columns=["latency_ms"])` ne lit **que** les octets de cette colonne. Grâce aux statistiques, un filtre (« les événements du 10 mars ») permet de **sauter** les groupes de lignes dont le minimum et le maximum excluent la valeur cherchée. Le lab (étape B) mesure les deux.

> 📖 **Définition** — **Apache Arrow** est un format **en mémoire** orienté colonnes, standardisé : une colonne y est un bloc contigu de valeurs du même type, avec un masque des valeurs manquantes. PyArrow (la bibliothèque Python d'Arrow), Polars, DuckDB et pandas (avec `engine="pyarrow"`, §3) savent lire et écrire ce format, et s'échanger des tableaux **sans copie** ni conversion. Parquet est pour le **disque**, Arrow pour la **mémoire** : lire un Parquet, c'est le décoder vers Arrow.

**Partitionner.** Pour un journal qui grandit chaque jour, on écrit souvent **un dossier par jour**, dans le style dit « Hive » (du nom d'un outil qui l'a popularisé) : `events/day=2026-03-02/part-0.parquet`, `events/day=2026-03-03/…`. Le nom du dossier porte la valeur de la colonne `day`. Un lecteur à qui l'on demande le 3 mars ne regarde que le dossier `day=2026-03-03` et n'ouvre même pas les autres : c'est l'**élagage de partitions** (*partition pruning*). pandas l'écrit avec `df.to_parquet(root, partition_cols=["day"])` et le lit avec `pd.read_parquet(root, filters=[("day", "==", "2026-03-03")])`. Le kata P04.11 le pratique.

**Comment vérifier.** Le pied de page se lit sans décoder les données :

```python
import pyarrow.parquet as pq

meta = pq.ParquetFile("events.parquet").metadata
print(meta.num_rows, meta.num_row_groups)  # 2001988 2
print(meta.row_group(0).column(5).compression)  # ZSTD (column 5 = latency_ms, from 0)
print(pq.ParquetFile("events.parquet").schema_arrow)  # les noms et les types
```

Le script `inspect_parquet.py` du lab affiche, pour chaque colonne, la taille encodée, la taille compressée et les statistiques.

> ⚠️ **Pièges** —
> - **Un CSV « français »** : séparateur `;` et virgule décimale (`0,95`). `pd.read_csv` lit alors une seule colonne, ou des nombres en texte. Remède : `pd.read_csv(path, sep=";", decimal=",")`.
> - **L'encodage des caractères** : un fichier écrit en Latin-1 (ancien encodage de Windows) et lu en UTF-8 (l'encodage universel, par défaut) déclenche `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9 in position …` (`0xe9` est le `é` en Latin-1). Remède : `encoding="latin-1"`, et réécrire le fichier en UTF-8.
> - **Un Parquet ne s'ouvre pas dans un éditeur** : c'est du binaire. On l'inspecte avec PyArrow, DuckDB ou Polars.
> - **Un Parquet ne se complète pas** : on n'ajoute pas de lignes à un fichier existant. On écrit un **nouveau** fichier (une nouvelle partition), d'où le partitionnement par jour.
> - **Des milliers de petits fichiers** (quelques Ko chacun) : chaque ouverture coûte, et les statistiques ne servent plus à rien. Vise des fichiers de quelques dizaines à quelques centaines de Mio.

> 🏭 **En entreprise** — Parquet est le format standard des lacs de données. Au-dessus, des **formats de tables** (*table formats* : Delta Lake, Apache Iceberg) ajoutent à une collection de fichiers Parquet un journal des modifications : transactions, historique, retour à une version passée. Tu les croiseras en poste ; le principe de base reste celui de ce module.

Exercices : P04.1, P04.11, P04.15.

---

## §3 · Lire de gros fichiers sans saturer la mémoire

**Pourquoi.** Le journal de TriVision tient en mémoire : 122 Mio. Celui d'une vraie usine, avec vingt tapis à un objet par seconde pendant un an, compterait 630 millions d'événements : à 64 octets par ligne, environ 38 Gio. `pd.read_csv` essaie de tout charger, la mémoire de la VM se remplit, et Linux tue le processus. Symptôme : le terminal affiche simplement `Killed` (le même tueur que l'`OOMKilled` des conteneurs, P03 §8), ou Python lève `MemoryError`.

> 💡 **Intuition** — Un **déménagement**. On ne porte pas tous les cartons d'un coup : on fait des **voyages** (la lecture par morceaux). On n'emporte que ce qui sert (les **colonnes** utiles). Et on range serré, dans des cartons à la bonne taille (les **types** légers). L'analogie s'arrête là : certains calculs ne se font pas carton par carton (une médiane exacte, par exemple, a besoin de toutes les valeurs à la fois).

**Mesurer d'abord.** `df.info(memory_usage="deep")` donne les types et la mémoire occupée (sortie réelle, le journal lu avec `pd.read_csv("events.csv", engine="pyarrow")`, un moteur de lecture rapide présenté plus bas) :

```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 2001988 entries, 0 to 2001987
Data columns (total 8 columns):
 #   Column            Dtype              
---  ------            -----              
 0   event_id          int64              
 1   ts                datetime64[ns, UTC]
 2   line_id           int64              
 3   class_id          int64              
 4   confidence        float64            
 5   latency_ms        float64            
 6   weight_g          float64            
 7   checked_class_id  float64            
dtypes: datetime64[ns, UTC](1), float64(4), int64(3)
memory usage: 122.2 MB
```

`datetime64[ns, UTC]` est un instant, à la nanoseconde (`ns`) près, en UTC. Huit colonnes de 8 octets par valeur, 2 millions de lignes : 8 × 8 × 2 001 988 octets ≈ 122,2 Mio. (pandas écrit `MB`, mais divise par 1 024 × 1 024 : ce sont des Mio.)

> 📖 **Définition** — Le **type** (*dtype*) d'une colonne fixe la place de chaque valeur. Un entier `int8` tient en 1 octet (de −128 à 127), `int16` en 2 (jusqu'à 32 767), `int32` en 4 (environ ±2,1 milliards), `int64` en 8. Un `float32` tient en 4 octets et garde environ 7 chiffres significatifs, un `float64` en 8 octets et environ 16 chiffres. Le type **`category`** stocke une colonne de texte répétitif comme une petite liste de valeurs distinctes (les **catégories**) et, pour chaque ligne, un petit entier qui désigne sa catégorie (le **code**). Le **downcasting** consiste à passer au plus petit type qui contient toutes les valeurs.

**Exemple : le texte coûte cher.** On ajoute à chaque événement le nom de son site, puis on compare deux types pour cette colonne (sortie réelle) :

```python
events = pd.read_csv("events.csv", engine="pyarrow")
lines = pd.read_csv("lines.csv")
with_site = events.merge(lines[["line_id", "site"]], on="line_id", how="left")
site = with_site["site"]
print(f"site as {site.dtype}: {site.memory_usage(deep=True) / 2**20:.1f} MiB")
cat = site.astype("category")
print(f"site as {cat.dtype}: {cat.memory_usage(deep=True) / 2**20:.1f} MiB")
print(cat.cat.categories.tolist(), cat.cat.codes.dtype)
```

```text
site as object: 104.2 MiB
site as category: 1.9 MiB
['Grenoble', 'Lyon'] int8
```

`merge` est la jointure de pandas (§4) : pour chaque événement, il cherche dans `lines` la ligne de même `line_id` et recopie son `site` ; `.cat` donne accès aux propriétés d'une colonne `category` (ses catégories, le type de ses codes). En `object`, chaque ligne pointe vers un objet chaîne Python complet (plus de 50 octets) : une seule colonne de texte pèse presque autant que tout le reste du tableau. En `category`, deux chaînes et 2 millions de codes `int8` d'un octet. De même, `line_id` passe de 15,3 Mio (`int64`) à 1,9 Mio (`int8`). Le kata P04.12 automatise ces choix.

**Ne lire que l'utile.** Deux options de `pd.read_csv` :
- `usecols=["line_id", "latency_ms"]` : seules ces colonnes sont converties et gardées ;
- `dtype={"line_id": "int8"}` : le type choisi dès la lecture, sans passer par `int64`.

**Lire par morceaux.** Avec `chunksize`, `pd.read_csv` ne renvoie plus un `DataFrame` mais un **itérateur** : chaque tour de boucle donne un `DataFrame` de `chunksize` lignes, et seul ce morceau est en mémoire. Exemple : compter les événements de chaque ligne de tri.

```python
counts = None
for chunk in pd.read_csv("events.csv", usecols=["line_id"], chunksize=500_000):
    part = chunk["line_id"].value_counts()  # the counts of this chunk
    counts = part if counts is None else counts.add(part, fill_value=0)
print(counts.sort_index())
```

`value_counts()` compte chaque valeur du morceau ; `counts.add(part, fill_value=0)` additionne deux séries **valeur par valeur** (ici, `line_id` par `line_id`), en comptant 0 pour un `line_id` absent d'un des deux morceaux (sans `fill_value`, la somme vaudrait `NaN`, la valeur manquante). Les **comptes** s'additionnent ainsi d'un morceau à l'autre. Les **moyennes**, non.

> ⚠️ **Piège : la moyenne des moyennes** — Deux morceaux : le premier contient 3 événements de la ligne 1 (latences 10, 10, 10), le second 1 seul (latence 30). Les moyennes des morceaux valent 10 et 30 ; leur moyenne, 20. La vraie moyenne vaut (10 + 10 + 10 + 30) / 4 = 15. Les morceaux n'ont pas le même nombre de lignes de chaque groupe : il faut garder, par groupe, la **somme** et le **compte**, les additionner, et diviser à la fin. Le kata P04.10 te le fait faire ; ses tests construisent exprès des morceaux déséquilibrés.

**Le moteur de lecture.** `pd.read_csv(path, engine="pyarrow")` confie la lecture à PyArrow, qui travaille sur plusieurs cœurs et reconnaît seul les dates au format ISO 8601. La conversion des dates est souvent l'étape la plus lente d'une lecture de CSV avec le moteur par défaut : le lab (étape B) te fait mesurer de combien.

**Comment vérifier.** `df.info(memory_usage="deep")` avant et après ; pour le processus entier, `free -h` ou `htop` dans un autre terminal (P01). Après un changement de type, vérifie que les **valeurs** n'ont pas changé : `(old == new).all()` pour des entiers, `np.allclose(old, new)` pour des nombres à virgule (égaux à une petite tolérance près).

> ⚠️ **Pièges** —
> - **`memory_usage()` sans `deep=True`** ne compte que les pointeurs d'une colonne `object`, pas les chaînes : 15,3 Mio annoncés pour la colonne `site`, au lieu de 104,2.
> - **Un entier avec des valeurs manquantes** : NumPy n'a pas d'entier « vide », pandas passe la colonne en `float64` (c'est le cas de `checked_class_id`). Pour garder des entiers, le type `Int64` (avec un I majuscule) accepte la valeur manquante de pandas, `pd.NA`.
> - **`category` sur une colonne presque unique** (un identifiant, un commentaire libre) : la liste des catégories est aussi grosse que la colonne, plus les codes. Ne l'utilise que pour des valeurs répétées.
> - **`float32` pour de l'argent ou des identifiants** : 7 chiffres significatifs seulement : `int(np.float32(123456789))` vaut `123456792`. Garde `float32` pour des mesures physiques ; pour de l'argent, compte en **centimes**, dans un entier (`int64`) : même un `float64` ne représente pas exactement 0,10 €.

> 🏭 **En entreprise** — Avant d'écrire une boucle sur des morceaux, demande-toi si un moteur ne le fait pas mieux : DuckDB (§4) et Polars (§6) traitent des fichiers plus gros que la mémoire en **flux** (*streaming*), sur tous les cœurs. On travaille aussi d'abord sur un **échantillon** (quelques centaines de milliers de lignes), puis on lance le traitement complet une fois le code juste.

Exercices : P04.2, P04.10, P04.12, P04.15.

---

## §4 · SQL avec DuckDB

**Pourquoi.** Le **SQL** (*Structured Query Language*, langage de requêtes structuré) est la langue commune des données : toutes les bases de données le parlent, la plupart des équipes de données l'utilisent chaque jour, et presque tous les entretiens d'ingénieur ML ou de data contiennent une question de SQL. **DuckDB** permet de l'utiliser **directement sur tes fichiers**, sans installer de serveur.

> 💡 **Intuition** — En pandas, tu écris **comment** faire : filtre ceci, regroupe cela, calcule ensuite. En SQL, tu écris **ce que tu veux** : « le nombre d'événements par ligne, pour les événements valides, du plus grand au plus petit ». C'est la différence entre suivre une recette et passer commande au restaurant : la cuisine (le **moteur** de la base) choisit seule la meilleure façon de préparer le plat. L'analogie s'arrête là : pour écrire une bonne commande, il faut quand même savoir ce que la cuisine sait faire vite (§5).

> 📖 **Définition** — Une **requête** SQL `SELECT` décrit un tableau résultat. Ses **clauses**, dans l'ordre d'écriture : `SELECT` (les colonnes du résultat), `FROM` (les tables), `WHERE` (le filtre des lignes), `GROUP BY` (les groupes), `HAVING` (le filtre des groupes), `ORDER BY` (le tri), `LIMIT` (le nombre maximal de lignes). Une **fonction d'agrégation** (`count`, `sum`, `avg`, `min`, `max`) réduit un groupe de lignes à une valeur. **DuckDB** est un système de gestion de base de données **analytique** et **embarqué** (*in-process*) : il tourne à l'intérieur de ton programme Python, sans serveur, range ses données par colonnes, et sait lire directement des fichiers CSV et Parquet.

**L'ordre d'exécution** n'est pas l'ordre d'écriture : la base fait `FROM` (et les jointures), puis `WHERE`, puis `GROUP BY`, puis `HAVING`, puis `SELECT`, puis `ORDER BY`, puis `LIMIT`. Cela explique deux erreurs fréquentes (encadré plus bas).

**Exemple minimal.** Pour vérifier à la main, deux toutes petites tables, créées par le code ci-dessous (l'exercice P04.3 les réutilise) : `lines` (4 tapis, dont le tapis 4 sans aucun événement) et `events` (8 événements, dont un sur un tapis 9 inconnu, et une colonne `checked_class` souvent vide).

```python
import duckdb

con = duckdb.connect()  # a database in memory
con.sql("""
CREATE TABLE lines AS SELECT * FROM (VALUES
  (1, 'Lyon'), (2, 'Lyon'), (3, 'Grenoble'), (4, 'Grenoble')) AS t(line_id, site);
CREATE TABLE events AS SELECT * FROM (VALUES
  (1, 1, 'carton', 0.91, 20, NULL),
  (2, 1, 'bottle', 0.55, 25, 'bottle'),
  (3, 2, 'carton', 0.88, 30, NULL),
  (4, 2, 'carton', 0.97, 22, 'carton'),
  (5, 3, 'film',   0.42, 41, 'paper'),
  (6, 3, 'bottle', 0.93, 35, NULL),
  (7, 9, 'carton', 0.80, 28, NULL),
  (8, 1, 'bottle', 0.75, 24, NULL)
) AS t(event_id, line_id, class, confidence, latency_ms, checked_class);
""")
print(
    con.sql(
        "SELECT event_id, class, confidence FROM events "
        "WHERE confidence >= 0.9 ORDER BY confidence DESC"
    )
    .df()
    .to_string(index=False)
)
```

`CREATE TABLE nom AS SELECT …` crée une table remplie par le résultat d'une requête ; `SELECT *` prend toutes les colonnes ; `VALUES (…), (…)` écrit des lignes à la main ; `AS t(…)` nomme les colonnes ; `NULL` est la valeur **manquante** du SQL. `ORDER BY confidence DESC` trie par ordre décroissant (`ASC`, croissant, est la valeur par défaut). `.df()` renvoie le résultat sous forme de `DataFrame` pandas, que `to_string(index=False)` affiche sans les numéros de ligne de pandas (`.show()` l'affiche directement, en tableau encadré). Les sorties suivantes sont réelles :

```text
 event_id  class  confidence
        4 carton        0.97
        6 bottle        0.93
        1 carton        0.91
```

**Regrouper et filtrer les groupes.**

```sql
SELECT line_id, count(*) AS n, round(avg(latency_ms), 1) AS mean_latency
FROM events GROUP BY line_id ORDER BY line_id;
```

```text
 line_id  n  mean_latency
       1  3          23.0
       2  2          26.0
       3  2          38.0
       9  1          28.0
```

Ajouter `HAVING count(*) >= 3` (après le `GROUP BY` ; `count(*)` compte les lignes du groupe) ne garde que les groupes d'au moins trois lignes : ici, la seule ligne 1. `AS n` donne un nom à une colonne calculée.

**Les valeurs manquantes.** En SQL, une comparaison avec `NULL` ne vaut ni vrai ni faux, mais « inconnu » : `WHERE checked_class = NULL` ne garde **aucune** ligne (résultat : `0`). Il faut écrire `WHERE checked_class IS NULL` (résultat : `5`), ou `IS NOT NULL`. Dans un tri croissant, DuckDB et PostgreSQL placent les `NULL` en dernier.

> 📖 **Définition** — Une **jointure** (`JOIN … ON …`) relie chaque ligne d'une table aux lignes d'une autre qui vérifient la condition. La **jointure interne** (`JOIN`, ou `INNER JOIN`) ne garde que les lignes qui ont un correspondant des deux côtés. La **jointure externe gauche** (`LEFT JOIN`) garde **toutes** les lignes de la table de gauche ; quand il n'y a pas de correspondant, les colonnes de droite valent `NULL`. `USING (line_id)` est un raccourci de `ON a.line_id = b.line_id` quand la colonne porte le même nom des deux côtés.

```sql
SELECT e.event_id, e.line_id, l.site
FROM events AS e JOIN lines AS l ON e.line_id = l.line_id
ORDER BY e.event_id;
```

Le résultat compte 7 lignes : l'événement 7 (tapis 9) a disparu, faute de tapis 9 dans `lines`. (`AS e` donne un alias court à la table, et `e.line_id` désigne la colonne `line_id` de `e`.) Dans l'autre sens, pour compter les événements de **chaque** tapis, y compris ceux qui n'en ont aucun, on part de `lines` avec un `LEFT JOIN` :

```sql
SELECT l.line_id, l.site, count(e.event_id) AS n
FROM lines AS l LEFT JOIN events AS e ON e.line_id = l.line_id
GROUP BY l.line_id, l.site ORDER BY l.line_id;
```

```text
 line_id     site  n
       1     Lyon  3
       2     Lyon  2
       3 Grenoble  2
       4 Grenoble  0
```

Avec `count(*)` au lieu de `count(e.event_id)`, le tapis 4 afficherait `1` : `count(*)` compte les lignes, et le `LEFT JOIN` en a créé une (remplie de `NULL`) ; `count(colonne)` ne compte que les valeurs non manquantes.

**En pandas**, la jointure s'appelle `merge` : `events.merge(lines, on="line_id", how="inner")` correspond au `JOIN`, et `how="left"` au `LEFT JOIN` (la table sur laquelle on appelle `merge` est la table de gauche). L'option `validate="many_to_one"` fait vérifier que la clé est **unique à droite** (plusieurs événements par tapis, mais un seul tapis par `line_id`) ; sinon pandas s'arrête : `MergeError: Merge keys are not unique in right dataset; not a many-to-one merge`. Sans cette vérification, une clé en double à droite **copie** en silence les lignes de gauche (P04.14).

**Conditions, proportions, sous-requêtes.** `CASE WHEN condition THEN valeur ELSE autre END` vaut `valeur` quand la condition est vraie, `autre` sinon (on peut enchaîner plusieurs `WHEN` : `CASE WHEN confidence >= 0.9 THEN 'sure' WHEN confidence >= 0.6 THEN 'ok' ELSE 'doubtful' END`). La moyenne d'un `CASE` qui vaut 1,0 ou 0,0 est une **proportion**. `count(*) FILTER (WHERE condition)` ne compte que les lignes qui vérifient la condition. `x BETWEEN a AND b` équivaut à `x >= a AND x <= b`. Exemple (sortie réelle) :

```sql
SELECT line_id,
       count(*) AS n,
       avg(CASE WHEN confidence < 0.6 THEN 1.0 ELSE 0.0 END) AS low_share,
       count(*) FILTER (WHERE checked_class IS NOT NULL) AS n_checked
FROM events
WHERE latency_ms BETWEEN 20 AND 40
GROUP BY line_id ORDER BY line_id;
```

```text
 line_id  n  low_share  n_checked
       1  3   0.333333          1
       2  2   0.000000          1
       3  1   0.000000          0
       9  1   0.000000          0
```

Sur le tapis 1, trois événements ont une latence entre 20 et 40 ms ; un sur trois (l'événement 2, à 0,55) a une confiance sous 0,6, et un seul a été vérifié. Une **sous-requête** est une requête entre parenthèses, utilisée dans une autre : `SELECT avg(latency_ms) FROM events WHERE line_id IN (SELECT line_id FROM lines WHERE site = 'Lyon')` donne la latence moyenne des tapis de Lyon (`24.2`).

> 📖 **Définition** — Une **fonction de fenêtre** (*window function*) calcule, pour chaque ligne, une valeur sur un ensemble de lignes liées (sa **fenêtre**), **sans** réduire le groupe à une ligne comme le fait `GROUP BY`. `OVER (PARTITION BY line_id ORDER BY latency_ms DESC)` définit la fenêtre : les lignes du même tapis, triées par latence décroissante. `ROW_NUMBER()` numérote 1, 2, 3… dans cet ordre ; `RANK()` donne le même rang aux ex æquo (1, 1, 3) ; `avg(…) OVER (PARTITION BY line_id)` met à côté de chaque ligne la moyenne de son tapis.

```sql
SELECT event_id, line_id, latency_ms,
       ROW_NUMBER() OVER (PARTITION BY line_id ORDER BY latency_ms DESC) AS rank_in_line,
       round(avg(latency_ms) OVER (PARTITION BY line_id), 1) AS line_mean
FROM events ORDER BY line_id, rank_in_line;
```

```text
 event_id  line_id  latency_ms  rank_in_line  line_mean
        2        1          25             1       23.0
        8        1          24             2       23.0
        1        1          20             3       23.0
        3        2          30             1       26.0
        4        2          22             2       26.0
        5        3          41             1       38.0
        6        3          35             2       38.0
        7        9          28             1       28.0
```

Pour garder les deux événements les plus lents de chaque tapis, on filtre ensuite `rank_in_line <= 2`. Mais une fonction de fenêtre est calculée **après** `WHERE` : il faut passer par une sous-requête, ou mieux par une **CTE**.

> 📖 **Définition** — Une **CTE** (*Common Table Expression*, expression de table commune) nomme un résultat intermédiaire avec `WITH nom AS (…)`, puis l'utilise comme une table dans la requête qui suit. Elle rend une requête longue lisible, étape par étape.

```sql
WITH per_line AS (
    SELECT line_id, avg(confidence) AS mean_conf FROM events GROUP BY line_id
)
SELECT l.site, round(avg(p.mean_conf), 3) AS mean_of_line_means
FROM per_line AS p JOIN lines AS l USING (line_id)
GROUP BY l.site ORDER BY l.site;
```

```text
    site  mean_of_line_means
Grenoble               0.675
    Lyon               0.831
```

Attention : c'est une **moyenne de moyennes** (le piège du §3). La confiance moyenne des cinq événements de Lyon vaut 0,812, pas 0,831 : le tapis 2 (deux événements) pèse ici autant que le tapis 1 (trois événements). Les deux nombres sont justes ; ils ne répondent pas à la même question.

**Sur les vrais fichiers.** DuckDB lit un fichier comme une table : `FROM 'events.parquet'`, ou `FROM read_csv('raw/events.csv')`. La même requête marche sur les deux formats ; le lab (étape C) compare les durées. Le kata P04.7 te fait écrire cinq requêtes (agrégats, jointures, fenêtre), vérifiées contre un calcul pandas.

**Comment vérifier.** Sur un petit échantillon, refais le calcul à la main ou en pandas. Après une jointure, compare les **nombres de lignes** avant et après : une jointure ne devrait pas en créer si la table de droite a une clé unique (P04.14). Trie toujours (`ORDER BY`) : une table SQL n'a **pas d'ordre**, deux exécutions peuvent rendre les lignes différemment.

> ⚠️ **Pièges** —
> - **Un agrégat dans `WHERE`** : `WHERE count(*) >= 2` donne `Binder Error: WHERE clause cannot contain aggregates!` (`WHERE` passe avant le regroupement). Remède : `HAVING`.
> - **Une colonne ni regroupée ni agrégée** : `SELECT line_id, count(*) FROM events` sans `GROUP BY` donne `Binder Error: column "line_id" must appear in the GROUP BY clause or must be part of an aggregate function.`
> - **`= NULL`** ne trouve jamais rien : `IS NULL`.
> - **`count(*)` après un `LEFT JOIN`** compte les lignes vides : `count(colonne_de_droite)`.
> - **Les ex æquo** : `RANK()` donne deux fois le rang 1 ; pour exactement N lignes par groupe, `ROW_NUMBER()` avec un critère de départage (`ORDER BY latency_ms DESC, event_id`).
> - **La division entière** : dans beaucoup de bases (PostgreSQL notamment), `1 / 2` vaut `0`. Écris `1.0 / 2`, ou fais une moyenne de `1.0` et `0.0` (`avg(CASE WHEN … THEN 1.0 ELSE 0.0 END)`) pour une proportion.

> 🏭 **En entreprise** — Les entrepôts de données (BigQuery, Snowflake, Redshift) se pilotent en SQL ; l'outil **dbt** organise des centaines de requêtes en chaîne, testées et versionnées. En entretien, la question classique est « le N-ième plus grand par groupe » : une fonction de fenêtre dans une CTE. DuckDB sert à l'analyse locale, aux tests de pipelines dans la CI (rien à installer), et de plus en plus en production pour des traitements de taille moyenne.

> 🕰️ **Mise à jour (2026) — DuckDB 2.0** — DuckDB 2.0.0 est sortie le 21 octobre 2026, version à support long (LTS) jusqu'en octobre 2027 au moins. Nouveautés : un mode serveur (protocole *Quack*, instruction `CONNECT`), des entrées-sorties asynchrones, un type `VARIANT` pour les données semi-structurées. Changement important : un fichier de base de données **écrit** par DuckDB 2.0 ne s'ouvre plus avec une version 1.x (la lecture des fichiers 1.x reste possible). Ce module n'utilise que des bases en mémoire et des fichiers CSV et Parquet, que toutes les versions lisent. Le workbook fige `duckdb==2.0.1`. *Source :* [annonce de DuckDB 2.0.0](https://duckdb.org/2026/10/21/announcing-duckdb-200).

Exercices : P04.3, P04.7, P04.15.

---

## §5 · PostgreSQL dans Docker

**Pourquoi.** DuckDB sert un programme à la fois, pour **analyser**. Mais l'application de TriVision qui **écrit** les événements, celle qui affiche les tableaux de bord, et le serveur MLflow du module P05 doivent lire et écrire **en même temps** dans la même base, sans se marcher dessus, et la base doit **refuser** une donnée qui viole une règle. Il faut un serveur de base de données.

> 💡 **Intuition** — DuckDB est ton **carnet personnel** : rapide, dans ta poche, mais à toi seul. PostgreSQL est le **registre de la mairie**, tenu par un greffier : plusieurs personnes peuvent demander à y écrire en même temps, le greffier les fait passer l'une après l'autre, vérifie chaque inscription (pas deux fois le même numéro, pas de commune inconnue) et refuse ce qui est faux. L'analogie s'arrête là : le greffier traite des milliers de demandes par seconde, et en parallèle quand elles ne se gênent pas.

> 📖 **Définition** — **PostgreSQL** est un système de gestion de base de données **relationnel** (organisé en tables reliées par des clés) en mode **client-serveur** : un processus serveur garde les données et répond aux requêtes que lui envoient des **clients** par le réseau (port 5432 par défaut). Une **transaction** est un groupe d'opérations qui réussissent **toutes** (`COMMIT`) ou ne laissent **aucune** trace (`ROLLBACK`). Une **contrainte** est une règle que la base fait respecter à chaque écriture : `PRIMARY KEY` (unique et jamais vide), `FOREIGN KEY … REFERENCES` (la valeur doit exister dans l'autre table), `NOT NULL`, `UNIQUE`, `CHECK (condition)`. **psycopg** est la bibliothèque Python qui parle à PostgreSQL ; **psql** est son client en ligne de commande.

> 🔗 **Pont** — P03 §6 : un service PostgreSQL dans un `compose.yaml`, avec un secret pour le mot de passe, un volume nommé sur `/var/lib/postgresql` (PostgreSQL 18 et plus), et un `healthcheck` avec `pg_isready`. Le fichier `postgres/compose.yaml` du lab reprend exactement ce modèle, avec en plus le port 5432 publié sur `127.0.0.1` pour tes scripts Python.

**Lignes ou colonnes, encore.** PostgreSQL range ses tables **par lignes** : écrire ou lire un événement entier est rapide, c'est ce que fait une application (on parle d'**OLTP**, *online transaction processing*). DuckDB range **par colonnes** : parcourir une colonne sur des millions de lignes est rapide, c'est ce que fait une analyse (**OLAP**, *online analytical processing*). Le même dilemme qu'entre CSV et Parquet (§2).

**Charger vite : `COPY`.** La commande `COPY table FROM STDIN` reçoit un flux de données (un CSV, par exemple) et l'écrit d'un bloc. psycopg l'expose ainsi (extrait de `load_pg.py`) :

```python
with cur.copy("COPY events FROM STDIN WITH (FORMAT csv, HEADER true)") as copy:
    with path.open("rb") as f:
        while data := f.read(1 << 20):  # 1 MiB at a time: memory stays small
            copy.write(data)
```

`cur` est un **curseur**, l'objet de psycopg qui envoie les commandes à la base ; `STDIN` (*standard input*, l'entrée standard) signifie que les données arrivent par la connexion, envoyées par le programme ; `open("rb")` ouvre le fichier en lecture (`r`), en binaire (`b`, sans conversion du texte) ; `1 << 20` vaut 2²⁰ = 1 048 576 octets ; `while data := f.read(…)` lit un bloc et s'arrête quand le fichier est fini (`:=` affecte et teste en même temps). Mesure réelle (machine de génération, base sur la même machine) pour les 100 000 premiers événements (µs : microseconde, un millionième de seconde) :

| Méthode | Durée | Par ligne |
|---|---|---|
| un `INSERT` par ligne (10 000 lignes seulement) | 1,22 s | 122 µs |
| `cur.executemany("INSERT …", rows)` | 1,10 s | 11 µs |
| `COPY` | 0,10 s | 1 µs |

Un `INSERT` par ligne fait un aller-retour entre Python et le serveur à chaque fois ; sur un vrai réseau, chaque aller-retour coûte encore plus. Le lab charge les 2 millions d'événements avec `COPY` en 2,2 s.

**Les contraintes au travail.** Le journal brut contient des doublons : la base refuse d'y poser une clé primaire (lab, étape F4) :

```text
ERROR:  could not create unique index "events_pkey"
DETAIL:  Key (event_id)=(2380) is duplicated.
```

(Le numéro du doublon signalé varie d'une exécution à l'autre : plusieurs processus construisent l'index, et le premier qui en trouve un le signale.) Sur une table nettoyée, avec clé primaire, clé étrangère et règle `CHECK`, chaque écriture fautive est refusée avec la règle violée (étape F6), par exemple :

```text
ERROR:  insert or update on table "events_clean" violates foreign key constraint "events_clean_line_id_fkey"
DETAIL:  Key (line_id)=(9) is not present in table "lines".
```

> 💡 **Intuition** — Un **index** est l'index à la fin d'un livre : pour trouver « transaction », tu ne relis pas les 400 pages, tu regardes la liste triée des mots, qui donne les numéros de pages. L'analogie s'arrête là : l'index d'une base se met à jour à chaque écriture, ce qui ralentit les écritures, et prend de la place.

> 📖 **Définition** — Un **index** est une structure annexe, triée, qui permet de trouver les lignes correspondant à une valeur sans parcourir toute la table ; celui de PostgreSQL par défaut est un **arbre B** (*B-tree*). Le **planificateur** (*query planner*) de la base choisit, pour chaque requête, un **plan d'exécution** : parcourir toute la table (*Seq Scan*, *sequential scan*) ou passer par un index (*Index Scan*, *Bitmap Index Scan*), en estimant le coût de chaque option à partir de **statistiques** sur les données (mises à jour par `ANALYZE`). `EXPLAIN` affiche le plan choisi ; `EXPLAIN ANALYZE` exécute aussi la requête et ajoute les durées et les nombres de lignes réels.

**Exemple : un index à deux colonnes.** Combien d'objets la ligne 3 a-t-elle triés le 10 mars ? Sans index, le plan (extrait, lab étape F5) :

```text
   ->  Parallel Seq Scan on events  (cost=0.00..33429.83 rows=7634 width=8) (actual time=31.548..62.853 rows=5981.33 loops=3)
         Rows Removed by Filter: 661348
 Execution Time: 67.755 ms
```

Trois processus lisent chacun un tiers de la table et jettent 661 348 lignes chacun. Après `CREATE INDEX events_line_ts ON events (line_id, ts);` et `ANALYZE events;` :

```text
   ->  Bitmap Heap Scan on events  (cost=503.39..20112.99 rows=17801 width=8) (actual time=0.560..2.611 rows=17944.00 loops=1)
         ->  Bitmap Index Scan on events_line_ts  (cost=0.00..498.94 rows=17801 width=0) (actual time=0.492..0.493 rows=17944.00 loops=1)
 Execution Time: 3.802 ms
```

Comment lire une ligne de plan : `cost=503.39..20112.99` est l'estimation du planificateur (une unité arbitraire : coût de démarrage, puis coût total) ; `rows=17801` le nombre de lignes **estimé** ; `width` la taille moyenne d'une ligne produite, en octets ; `actual time=0.560..2.611` les durées **réelles** en millisecondes (première ligne produite, dernière ligne) ; `rows=17944.00` le nombre **réel** ; `loops` le nombre d'exécutions de ce nœud. Les nœuds indentés sous un autre l'alimentent : on lit le plan de l'intérieur vers l'extérieur. Ici, le `Bitmap Index Scan` parcourt l'index et dresse la liste des blocs de la table qui contiennent des lignes voulues ; le `Bitmap Heap Scan` lit ensuite ces blocs seulement (le *heap*, ou tas, est la table elle-même) et revérifie la condition (`Recheck Cond`). Une grosse différence entre lignes estimées et réelles signale des statistiques périmées (`ANALYZE`).

L'index est sur `(line_id, ts)`, dans cet ordre : il est trié d'abord par tapis, puis par instant, comme un annuaire trié par nom puis par prénom. Il sert directement aux requêtes qui filtrent sur `line_id` seul, ou sur `line_id` et un intervalle de `ts`. Pour un filtre sur `ts` seul, il faut chercher le prénom dans chaque nom : longtemps, PostgreSQL y renonçait et lisait toute la table. Depuis la version 18, il sait faire un **saut** (*skip scan*) quand la première colonne a peu de valeurs différentes : une recherche par tapis. Mesure réelle (juste après le chargement, la création de l'index et `ANALYZE`) pour une heure du 10 mars, tous tapis confondus :

```sql
EXPLAIN (ANALYZE, BUFFERS OFF)
SELECT count(*) FROM events WHERE ts >= '2026-03-10 10:00' AND ts < '2026-03-10 11:00';
```

```text
   ->  Bitmap Heap Scan on events  (cost=106.85..8355.67 rows=3149 width=0) (actual time=0.176..0.389 rows=2974.00 loops=1)
         ->  Bitmap Index Scan on events_line_ts  (cost=0.00..106.06 rows=3149 width=0) (actual time=0.163..0.163 rows=2974.00 loops=1)
               Index Cond: ((ts >= '2026-03-10 10:00:00+00'::timestamp with time zone) AND (ts < '2026-03-10 11:00:00+00'::timestamp with time zone))
               Index Searches: 8
 Execution Time: 0.546 ms
```

`Index Searches: 8` : huit descentes dans l'arbre (environ une par valeur de `line_id`) au lieu d'une. Avec une première colonne à des milliers de valeurs (un identifiant de client), le saut ne paierait plus : l'ordre des colonnes d'un index reste une décision à prendre en regardant les requêtes. (Plus tard, une fois la table « nettoyée » par `VACUUM`, que PostgreSQL lance aussi seul de temps en temps, le même plan devient un `Index Only Scan` : la réponse se trouve tout entière dans l'index, la table n'est même pas lue.)

**Comment vérifier.** `docker compose ps` (le service est `healthy`), `\dt` et `\d table` dans `psql` (les tables, leurs colonnes, leurs index), `SELECT count(*) FROM table`, et `EXPLAIN ANALYZE` pour toute requête lente.

> ⚠️ **Pièges** —
> - **Le mot de passe dans le code** : il finit dans git. Lis-le dans un fichier ignoré par git ou un secret (P03 §6), comme `load_pg.py`.
> - **Le port publié sur toutes les interfaces** (`"5432:5432"`) : Docker contourne `ufw` (P03 §5) et ta base devient joignable par tout le réseau. Publie sur `127.0.0.1`.
> - **Une erreur au milieu d'une transaction** dans `psql` : toutes les commandes suivantes échouent avec `ERROR:  current transaction is aborted, commands ignored until end of transaction block`. Remède : `ROLLBACK;`. Avec psycopg, `with psycopg.connect(...) as conn:` valide la transaction à la fin du bloc, ou l'annule si une exception s'est produite.
> - **`ROUND` sur un nombre à virgule** : `SELECT ROUND(AVG(latency_ms), 2) FROM events;` donne `ERROR:  function round(double precision, integer) does not exist` (DuckDB, lui, l'accepte). PostgreSQL n'arrondit à N décimales que le type décimal exact `numeric` : `ROUND(AVG(latency_ms)::numeric, 2)` (`::` convertit vers un type). Une moyenne de `1.0` et `0.0` est déjà un `numeric`.
> - **Oublier `ANALYZE`** après un gros chargement : le planificateur estime mal et peut ignorer un index utile.
> - **Indexer toutes les colonnes** : chaque index ralentit chaque écriture et prend de la place (60 Mio pour l'index du lab, sur une table de 147 Mio ; `psql` les écrit `60 MB` et `147 MB`). On indexe les colonnes des filtres et des jointures fréquents, après avoir lu le plan.

> 🏭 **En entreprise** — En production, PostgreSQL tourne souvent en service géré (Amazon RDS, Google Cloud SQL, Azure Database) : sauvegardes, mises à jour et réplication sont assurées par le fournisseur. Les changements de schéma passent par des **migrations** versionnées (avec l'outil Alembic en Python, par exemple), les sauvegardes par `pg_dump`, et une base n'est jamais exposée directement sur Internet. MLflow (P05) et beaucoup d'outils de MLOps rangent leurs métadonnées dans PostgreSQL.

Exercices : P04.4, P04.16.

---

## §6 · pandas performant et Polars

**Pourquoi.** Le même calcul peut prendre 2 ms ou une demi-minute selon la façon de l'écrire. Sur 2 millions de lignes, la différence se voit ; sur 200 millions, elle décide si le traitement se termine.

> 💡 **Intuition** — Boucler sur les lignes, c'est passer les objets **un par un** à un employé qui, pour chacun, lit la consigne, prend l'objet, le traite et le pose. **Vectoriser**, c'est donner **tout le carton** à une machine qui applique la même opération à tous les objets d'un coup. L'analogie s'arrête là : la machine (du code **compilé**, c'est-à-dire traduit à l'avance en instructions du processeur, écrit en C ou en Rust, deux langages bien plus rapides que Python) ne sait faire que des opérations prévues d'avance ; pour une logique vraiment particulière, il faut parfois revenir à Python.

> 📖 **Définition** — Une opération **vectorisée** s'applique à une colonne entière en un seul appel (`df["weight_g"] / 1000`), exécuté par du code compilé sur un tableau contigu. `apply` avec une fonction Python, `iterrows` et `itertuples` appellent du code Python **ligne par ligne** : chaque appel coûte des centaines de nanosecondes à quelques microsecondes.

**Exemple : convertir 2 millions de poids en kilogrammes** (mesures réelles, machine de génération, meilleure de trois exécutions) :

| Écriture | Durée |
|---|---|
| `df["weight_g"] / 1000` (vectorisé) | 0,0021 s |
| `[w / 1000 for w in df["weight_g"]]` (liste en compréhension) | 0,119 s |
| `df["weight_g"].apply(lambda w: w / 1000)` | 0,254 s |
| `for row in df.itertuples()` (sur 100 000 lignes seulement) | 0,070 s |
| `for _, row in df.iterrows()` (sur 100 000 lignes seulement) | 1,368 s |

La version vectorisée est environ 120 fois plus rapide que `apply`. `iterrows` construit une `Series` pandas complète pour chaque ligne : 13,7 µs par ligne, soit environ 27 s pour le journal entier.

**Polars.** Polars est une bibliothèque de `DataFrame` écrite en Rust, qui range ses données au format Arrow (§2) et utilise tous les cœurs. On y écrit des **expressions** : `pl.col("latency_ms").mean()` décrit un calcul sur une colonne, que Polars exécute ensuite. Mode **immédiat** (*eager*), proche de pandas (sortie réelle) :

```python
import polars as pl

events = pl.read_parquet("events.parquet")  # eager: everything is read now
daily = (
    events.filter(pl.col("line_id") == 3)
    .with_columns(day=pl.col("ts").dt.date())  # a new column: the date of ts
    .group_by("day")
    .agg(n=pl.len(), mean_latency=pl.col("latency_ms").mean().round(2))
    .sort("day")
    .head(3)
)
print(daily)
```

```text
shape: (3, 3)
┌────────────┬───────┬──────────────┐
│ day        ┆ n     ┆ mean_latency │
│ ---        ┆ ---   ┆ ---          │
│ date       ┆ u32   ┆ f64          │
╞════════════╪═══════╪══════════════╡
│ 2026-03-02 ┆ 17482 ┆ 26.95        │
│ 2026-03-03 ┆ 17823 ┆ 26.88        │
│ 2026-03-04 ┆ 17698 ┆ 26.91        │
└────────────┴───────┴──────────────┘
```

`filter` garde des lignes, `with_columns` ajoute ou remplace des colonnes, `group_by(...).agg(...)` regroupe et agrège, `pl.len()` compte les lignes du groupe. Sous chaque nom de colonne, Polars affiche son type : `date`, `u32` (entier positif sur 32 bits), `f64` (nombre à virgule sur 64 bits, le `float64` de pandas).

> 🔗 **Pont** — workbookIA ch. 2, §2.3, encadré « Rappel maths — percentiles et quantiles » : le percentile 90 est la valeur sous laquelle se trouvent environ 90 % des données ; le quantile 0,9 est la même chose sur une échelle de 0 à 1. Ici, on utilise le **95ᵉ centile** (*p95*, `quantile(0.95)`) de la latence. En production, on surveille le p95 ou le p99 plutôt que la moyenne : une moyenne de 24 ms peut cacher 5 % d'objets traités en plus de 46 ms, assez pour qu'un objet rapide dépasse le point d'éjection du tapis.

Le même filtre suivi d'un regroupement sur tout le journal (le p95 de la latence par tapis) a pris 0,122 s en pandas et 0,030 s en Polars, les données étant déjà en mémoire.

> 📖 **Définition** — En mode **paresseux** (*lazy*), Polars n'exécute rien tout de suite : `pl.scan_parquet(...)` (ou `scan_csv`, ou `df.lazy()`) renvoie un `LazyFrame`, sur lequel on enchaîne les mêmes opérations, qui construisent un **plan de requête**. L'**optimiseur** réécrit ce plan avant de le lancer : il ne lit que les colonnes utiles (*projection pushdown*), applique les filtres pendant la lecture (*predicate pushdown*), supprime les calculs inutiles. `explain()` affiche le plan optimisé ; `collect()` l'exécute et renvoie un `DataFrame`. Depuis Polars 2.0, `collect()` utilise par défaut le **moteur en flux** (*streaming engine*) : les données passent par morceaux, ce qui permet de traiter des fichiers plus gros que la mémoire.

**Exemple : un plan.** Les événements du 2 mars, trois colonnes (sortie réelle) :

```python
from datetime import datetime, timezone

lazy = (
    pl.scan_parquet("events.parquet")
    .filter(pl.col("ts") < datetime(2026, 3, 3, tzinfo=timezone.utc))
    .select("event_id", "line_id", "latency_ms")
)
print(lazy.explain())
print(lazy.collect().shape)
```

```text
simple π 3/3 ["event_id", "line_id", ... 1 other column]
  Parquet SCAN [events.parquet]
  PROJECT 4/8 COLUMNS
  SELECTION: col("ts") < 2026-03-03 00:00:00 UTC
  ESTIMATED ROWS: 2001988
(71067, 3)
```

Le plan se lit de bas en haut : le lecteur Parquet ne lira que 4 colonnes sur 8 (les trois demandées, plus `ts` pour le filtre), et appliquera le filtre pendant la lecture ; ensuite, seules les 3 colonnes demandées continuent (`π`, la lettre pi, note un choix de colonnes). Le lab (étape D) lit un plan plus complet.

> ⚠️ **Piège : l'ordre des lignes** — Avec le moteur en flux, `group_by` et `join` ne garantissent **aucun ordre** des lignes du résultat : deux exécutions peuvent rendre les groupes dans un ordre différent. Le plan l'annonce : `AGGREGATE[maintain_order: false]`. Remède : un `sort` explicite à la fin, ou `group_by(..., maintain_order=True)` (plus lent). Un test qui compare des résultats ligne à ligne sans trier échoue au hasard. Le kata P04.8 l'exige.

**Quand changer d'outil.**

| Outil | Pour | Limites |
|---|---|---|
| pandas | les données qui tiennent largement en mémoire ; l'écosystème (scikit-learn, graphiques, notebooks) ; le code existant | un seul cœur pour l'essentiel ; tout en mémoire ; vite lent hors des opérations vectorisées |
| Polars | les gros volumes sur une machine ; les traitements en chaîne, optimisés en mode paresseux ; plus gros que la mémoire en flux | moins connu des autres outils (on convertit avec `to_pandas()` avant scikit-learn) |
| DuckDB | le SQL ; les jointures et agrégats sur des fichiers, même plus gros que la mémoire | un seul programme à la fois écrit dans une base |
| PostgreSQL | les données partagées, écrites par des applications ; les contraintes ; les transactions | un serveur à faire tourner ; moins rapide pour les grosses analyses |

Polars et DuckDB s'échangent des tableaux Arrow : on peut écrire une étape en SQL et la suivante en Polars, sans copie.

**Comment vérifier.** Mesure avec `time.perf_counter()`, en gardant la meilleure de plusieurs exécutions ; compare le résultat à une version simple et sûre (pandas sur un échantillon) avec `np.allclose` ou `polars.testing.assert_frame_equal`, après avoir **trié** les deux.

> ⚠️ **Pièges** —
> - **`map_elements` en Polars** (l'équivalent de `apply`) appelle Python ligne par ligne : il annule l'intérêt de Polars. Cherche l'expression qui fait la même chose.
> - **`collect()` deux fois** : le plan est exécuté deux fois. Garde le résultat dans une variable.
> - **Des allers-retours pandas ↔ Polars** à chaque étape : chaque conversion coûte. Convertis une fois, au bord.
> - **`pl.read_csv` ne convertit pas les dates** par défaut : `ts` arrive en texte (`String`). Utilise `try_parse_dates=True`, ou un `schema`.

> 🕰️ **Mise à jour (2026) — pandas 3.0 et Polars 2.0** — **pandas 3.0.0** (21 janvier 2026) range désormais le texte dans un type dédié, `str`, au lieu de `object`, et applique partout la **copie à l'écriture** (*Copy-on-Write*) : un sous-tableau extrait se comporte toujours comme une copie, et l'avertissement `SettingWithCopyWarning` (qui signalait qu'on modifiait peut-être une copie au lieu de l'original) disparaît. Le workbook reste sur **pandas 2.2.3**, la version de workbookIA (un seul environnement pour les trois dépôts) : tes colonnes de texte y sont des `object`, comme dans ce cours. **Polars 2.0** (6 octobre 2026) a rendu le moteur en flux par défaut pour `collect()`, d'où le piège de l'ordre des lignes ; le workbook fige `polars==2.2.0`. *Sources :* [pandas 3.0 released](https://pandas.pydata.org/community/blog/pandas-3.0.html) ; [guide de migration vers Polars 2](https://docs.pola.rs/releases/upgrade/2/).

> 🏭 **En entreprise** — On attend d'un ingénieur ML qu'il ne laisse pas de boucle Python sur des millions de lignes dans un pipeline, qu'il sache dire pourquoi un traitement est lent (mémoire ? un seul cœur ? une conversion ?) et qu'il choisisse l'outil en connaissance de cause. pandas reste partout ; Polars et DuckDB gagnent du terrain pour la préparation des données d'entraînement.

Exercices : P04.5, P04.8, P04.15.

---

## §7 · Valider les données avec pandera

**Pourquoi.** Une `confidence` de 1,7 ou un tapis 9 inconnu ne font planter **aucun** calcul : la moyenne est juste un peu fausse, le modèle apprend un peu de bruit, et personne ne le voit. Il faut des règles écrites, vérifiées **automatiquement**, à l'entrée de chaque étape, comme les tests vérifient le code (P02).

> 💡 **Intuition** — Le **contrôle à l'embarquement** d'un aéroport : une liste de règles (un billet valide, une pièce d'identité, pas de liquide de plus de 100 ml), appliquée à chaque passager **avant** qu'il monte dans l'avion, et non une fois en vol. L'analogie s'arrête là : ici, on peut aussi contrôler tous les passagers d'un coup et rendre la liste complète des problèmes.

> 📖 **Définition** — Un **schéma de validation** décrit ce qu'un tableau doit respecter : ses colonnes, leurs types, et des **contraintes** sur les valeurs (intervalle, liste de valeurs permises, unicité, valeurs manquantes autorisées ou non). **pandera** est une bibliothèque Python qui écrit ces schémas en code : un `DataFrameSchema` contient des `Column(type, checks, nullable=..., unique=...)`, chaque `Check` étant une règle (`Check.between(0, 1)`, `Check.ge(0)`, `Check.isin([...])`, `Check.le(...)`). `schema.validate(df)` renvoie le tableau s'il respecte tout, et lève une exception sinon. Un **test de données** est une vérification de ce genre, lancée automatiquement dans un pipeline.

**Exemple minimal** (sortie réelle) :

```python
import pandas as pd
import pandera.pandas as pa

schema = pa.DataFrameSchema(
    {
        "event_id": pa.Column(int, unique=True),
        "confidence": pa.Column(float, pa.Check.between(0, 1)),
        "weight_g": pa.Column(float, pa.Check.ge(0), nullable=True),
    },
    strict=True,
)
df = pd.DataFrame(
    {
        "event_id": [1, 2, 2, 4],
        "confidence": [0.91, 1.7, 0.88, 0.42],
        "weight_g": [12.5, None, -3.0, 40.0],
    }
)
try:
    schema.validate(df, lazy=True)
except pa.errors.SchemaErrors as exc:
    print(exc.failure_cases[["column", "check", "index", "failure_case"]].to_string(index=False))
```

```text
    column                       check  index  failure_case
  event_id            field_uniqueness      1           2.0
  event_id            field_uniqueness      2           2.0
confidence              in_range(0, 1)      1           1.7
  weight_g greater_than_or_equal_to(0)      2          -3.0
```

Ligne par ligne :
- `import pandera.pandas as pa` : l'interface de pandera pour les `DataFrame` pandas (pandera sait aussi valider des tableaux Polars) ;
- `pa.Column(int, unique=True)` : des entiers, sans doublon ;
- `nullable=True` : les valeurs manquantes sont permises dans `weight_g` (le poids manquant de la deuxième ligne n'est pas signalé) ; **par défaut, elles sont interdites** ;
- `strict=True` : une colonne absente du schéma est une erreur ;
- `lazy=True` : vérifier **toutes** les règles et rassembler tous les échecs dans une seule exception `SchemaErrors` (au pluriel), au lieu de s'arrêter au premier. Sans `lazy=True`, la première règle violée lève `SchemaError` (au singulier) : `series 'event_id' contains duplicate values: …` ;
- `exc.failure_cases` : un `DataFrame`, une ligne par valeur fautive, avec la colonne, la règle, l'index de la ligne et la valeur. Les deux copies du doublon y figurent.

**Où valider.** À chaque frontière : à l'**arrivée** des données brutes (rejeter ou mettre de côté ce qui est faux), après chaque **transformation** (un bug de ton code peut créer des erreurs), et juste **avant l'entraînement**. Ce qu'on fait des lignes rejetées est une décision : les **supprimer**, les **corriger** (rarement possible), ou les mettre en **quarantaine** (une table à part, examinée plus tard) ; dans tous les cas, on les **compte** et on alerte si leur proportion augmente.

**Comment vérifier.** Un schéma se teste comme du code : il doit **accepter** un tableau propre, et **refuser** chaque corruption, une par une (le tableau propre, avec un doublon ; avec une date en 2099 ; …). C'est exactement ce que font les tests du kata P04.9 : dix copies corrompues, chacune doit être refusée.

> ⚠️ **Pièges** —
> - **`nullable` oublié** : `nullable=False` par défaut ; une colonne qui a le droit d'être vide (`weight_g`) fait échouer toute la validation. À l'inverse, `nullable=True` partout laisse passer des colonnes vides par erreur.
> - **Le type** : une colonne d'entiers avec une valeur manquante devient `float64` en pandas (§3) ; `pa.Column(int)` la refuse. Déclare `float` et `nullable=True`, ou le type `Int64`.
> - **Les dates avec fuseau** : une colonne lue depuis des dates ISO 8601 en `Z` est en `datetime64[ns, UTC]`. Dans le schéma, son type s'écrit `pd.DatetimeTZDtype("ns", "UTC")` (ou le texte `"datetime64[ns, UTC]"`), et toute borne doit avoir le même fuseau : `pd.Timestamp("2030-01-01", tz="UTC")`. Avec une borne sans fuseau, c'est le check lui-même qui plante, et pandera refuse **tous** les tableaux ; `failure_cases` contient alors `TypeError("Invalid comparison between dtype=datetime64[ns, UTC] and Timestamp")`.
> - **Des règles trop strictes** : un schéma qui refuse des données légitimes (un poids manquant, une latence de 0) déclenche des alertes que l'équipe finit par ignorer. Chaque règle doit correspondre à une vraie impossibilité.
> - **Valider un échantillon** : un défaut à 0,01 % (les dates en 2099) passe dans un échantillon de mille lignes. Valide tout, ou un échantillon assez grand, et toujours les données d'entraînement complètes.

> 🏭 **En entreprise** — D'autres outils font le même travail : Great Expectations (des « attentes » sur les données, avec des rapports), les tests de dbt (en SQL), Soda. Les équipes écrivent des **contrats de données** (*data contracts*) : l'équipe qui produit des données s'engage sur leur schéma et leurs règles, l'équipe qui les consomme les vérifie. En entretien, « comment savez-vous que vos données d'entraînement sont bonnes ? » attend : des règles écrites, automatiques, à chaque étape, et des chiffres suivis dans le temps (P04.19).

Exercices : P04.6, P04.9, P04.13, P04.16.

---

## §8 · Versionner les données : DVC et Garage

**Pourquoi.** Dans six mois, quelqu'un demandera : « le modèle en production, il a été entraîné sur quelles données ? ». git versionne le code, mais pas les données : il garde une copie complète de chaque version de chaque fichier, ce qui devient énorme, et GitHub refuse les fichiers de plus de 100 Mio. Il faut versionner les données **à côté** du code, avec un lien précis entre les deux.

> 💡 **Intuition** — Les **étiquettes de bagages** à l'aéroport. Tu ne gardes pas ta valise sur toi : elle part en soute (le **stockage distant**), et tu gardes un petit ticket (le fichier **`.dvc`**) avec un numéro qui la désigne sans ambiguïté (l'**empreinte**). Le ticket tient dans ta poche (dans git) ; avec lui, tu retrouves exactement ta valise. L'analogie s'arrête là : ici, deux valises au contenu identique ont le même numéro, et la soute n'en garde qu'une.

> 📖 **Définition** — Une **empreinte** (*hash*) est une suite de caractères de taille fixe calculée à partir du contenu d'un fichier, par une **fonction de hachage** : changer un seul octet du fichier change complètement l'empreinte. DVC utilise **MD5** (32 caractères **hexadécimaux** : les chiffres de 0 à 9 et les lettres de a à f) ; la commande `md5sum fichier` la calcule. MD5 n'est plus considéré comme sûr contre un attaquant qui fabrique exprès deux fichiers de même empreinte, mais il suffit pour reconnaître des versions de données. **DVC** (*Data Version Control*) est un outil en ligne de commande, qui travaille avec git : `dvc add data/raw` calcule l'empreinte des données, en range une copie dans un **cache** local (`.dvc/cache`), et écrit un petit fichier texte `data/raw.dvc` qui contient l'empreinte ; c'est ce fichier que git versionne. Un **remote** DVC est un stockage distant où `dvc push` envoie le contenu du cache, et d'où `dvc pull` le récupère.

**Exemple : le fichier `.dvc`** (lab, étape G7, sortie réelle) :

```text
outs:
- md5: 111692d56df923882706b11a99d845e3.dir
  size: 110241273
  nfiles: 3
  hash: md5
  path: raw
```

Le dossier `data/raw` (3 fichiers, 110 241 273 octets) a pour empreinte `111692…e3.dir` : celle de la **liste** de ses fichiers et de leurs empreintes. Le fichier `events.csv` lui-même a l'empreinte `d87a2649…eb`, et c'est sous ce nom qu'il est rangé dans le cache et dans le remote : on parle de **stockage adressé par le contenu** (*content-addressable storage*). Deux conséquences : un fichier identique n'est stocké qu'une fois, même s'il apparaît dans dix versions ; et on peut vérifier à tout moment qu'un fichier est intact en recalculant son empreinte.

**La traçabilité.** Un commit git contient le code **et** les fichiers `.dvc` : `git checkout <commit>` puis `dvc checkout` remettent ensemble le code et les données de ce moment. Un **tag** git (`git tag data-v1`) nomme une version. C'est ce qui permet de répondre à la question de l'introduction : le modèle a été entraîné au commit X, dont `data/raw.dvc` désigne les données d'empreinte Y, que `dvc pull` récupère à l'identique.

```mermaid
flowchart LR
    W["data/raw/<br/>(espace de travail)"] -- "dvc add" --> C[(".dvc/cache<br/>(par empreinte)")]
    W -. "empreinte" .-> F["data/raw.dvc"]
    F -- "git commit / git push" --> GIT["dépôt git<br/>(GitHub)"]
    C -- "dvc push" --> R[("remote S3<br/>(Garage)")]
    R -- "dvc pull" --> C
    C -- "dvc checkout" --> W
```

> 📖 **Définition** — Un **stockage objet** (*object storage*) range des **objets** (un contenu binaire et quelques métadonnées) dans des **buckets** (des conteneurs nommés), chaque objet désigné par une **clé** (un nom, qui peut contenir des `/` : `dvc/files/md5/d8/7a2649…`). Il n'y a pas de vrais dossiers, et on ne modifie pas un objet : on le remplace. **S3** (*Simple Storage Service*) est le service de stockage objet d'Amazon ; son **API** (son interface de programmation, par requêtes HTTP, le protocole du web) est devenue un standard, que parlent beaucoup d'autres logiciels. Un client S3 a besoin d'une **URL de service** (*endpoint*), d'une **région** (un nom, ici `garage`), et d'une **clé d'accès** en deux parties : un identifiant (*access key ID*) et un secret (*secret access key*). **Garage** est un logiciel libre de stockage objet compatible S3, léger, écrit en Rust par l'association française Deuxfleurs, conçu pour l'auto-hébergement.

**Garage sur ton homelab.** Le lab (étape G) lance Garage sur la VM `services`, dans Docker, en mode **un seul nœud** (une seule machine, une seule copie des données : les sauvegardes Proxmox de la VM les protègent). Au démarrage, Garage crée un bucket `trivision-data` et une clé d'accès, à partir de variables lues dans un fichier `.env` jamais versionné. L'API S3 n'écoute que sur la boucle locale de `services` ; la VM `dev` y accède par un **tunnel SSH**, comme le registre de P03 §7. DVC n'en sait rien : il parle S3 à `http://127.0.0.1:3900`.

> 🕰️ **Mise à jour (2026) — MinIO, puis Garage** — Pendant des années, le stockage S3 auto-hébergé de référence était MinIO, et le plan de ce workbook le prévoyait. Son éditeur a cessé de publier des images Docker et des binaires de l'édition communautaire en octobre 2025, l'a mise en mode maintenance le 3 décembre 2025, puis a archivé son dépôt (en lecture seule depuis février 2026, archivé de nouveau le 25 avril 2026) : plus de correctifs de sécurité. Le workbook utilise donc **Garage** (`dxflrs/garage:v2.6.0`, licence AGPL-3.0). Tout ce que tu apprends ici vaut pour n'importe quel service compatible S3 (Amazon S3, Google Cloud Storage, Ceph, SeaweedFS…) : seuls l'URL de service et la clé changent. *Sources :* [dépôt minio/minio](https://github.com/minio/minio) ; [InfoQ, décembre 2025](https://infoq.com/news/2025/12/minio-s3-api-alternatives/) ; [documentation de Garage](https://garagehq.deuxfleurs.fr/documentation/quick-start/).

**Les commandes de DVC** (toutes pratiquées au lab, étape G) :

| Commande | Ce qu'elle fait |
|---|---|
| `dvc init` | prépare un dépôt git pour DVC (dossier `.dvc/`, fichier `.dvcignore`) |
| `dvc add data/raw` | calcule les empreintes, copie dans le cache, écrit `data/raw.dvc` et ajoute `data/raw` au `.gitignore` |
| `dvc remote add -d nom s3://bucket/préfixe` | déclare le remote par défaut ; `dvc remote modify` règle ses options (`endpointurl`, `region`), et `--local` écrit dans `.dvc/config.local`, ignoré par git, pour les secrets |
| `dvc push` / `dvc pull` | envoie le cache au remote / récupère du remote ce qui manque, puis le place dans l'espace de travail |
| `dvc status` | ce qui a changé entre l'espace de travail, le cache et les fichiers `.dvc` |
| `dvc checkout` | remet dans l'espace de travail la version que désignent les fichiers `.dvc` présents |

**Comment vérifier.** `dvc status` affiche `Data and pipelines are up to date.` quand tout concorde ; `md5sum` recalcule une empreinte ; côté Garage, `docker compose exec garage /garage bucket info trivision-data` (sur `services`, dans le dossier du `compose.yaml`) donne la taille et le nombre d'objets du bucket ; `git ls-files` liste ce que git versionne : des `.dvc`, jamais les données.

> ⚠️ **Pièges** —
> - **`git push` sans `dvc push`** : le collègue récupère un `.dvc` qui désigne des données absentes du remote. Son `dvc pull` affiche `WARNING: Some of the cache files do not exist neither locally nor on remote. Missing cache files:` puis `ERROR: failed to pull data from the cloud - Checkout failed for following targets:`. Remède : toujours `dvc push` avant `git push` (un hook `pre-push` de pre-commit, P02, peut l'imposer).
> - **Le tunnel fermé** (ou Garage arrêté) : `ERROR: failed to connect to s3 (trivision-data/dvc/files/md5) - Could not connect to the endpoint URL: "http://127.0.0.1:3900/…"`. Remède : `ssh -fN services-s3`.
> - **La clé dans `.dvc/config`** (sans `--local`) : elle part dans git, donc sur GitHub. Vérifie avec `cat .dvc/config` avant chaque commit ; si c'est arrivé, change la clé dans Garage.
> - **Les données commitées dans git par erreur** (un `git add data/` avant `dvc add`) : l'historique de git les garde, même après suppression. Remède : ne jamais `git add` un dossier de données ; `dvc add` écrit lui-même la règle du `.gitignore`.
> - **Le cache double l'espace disque** : `dvc add` **copie** les données dans `.dvc/cache` (sur un système de fichiers ext4, celui de ta VM). Pour de gros volumes, DVC sait utiliser des liens à la place (option `cache.type`, documentation de DVC).

> 🧩 **Le minimum à savoir — la fiche des données** — Un jeu de données versionné doit aussi être **documenté**. Une **fiche des données** (*data card*, ou *datasheet*) répond en une page à : d'où viennent les données, et quand ; ce qu'elles contiennent (tables, colonnes, unités, volumes) ; comment elles ont été produites ; leurs **défauts connus** et leurs limites ; les conditions d'usage (licence, données personnelles) ; et comment les obtenir à l'identique (commandes et empreintes). Le chapitre 29 de workbookIA (« Datasets et préparation du projet final », section « Au-delà du livre : documenter et télécharger ») approfondira ; pour ce module, ce modèle suffit, à mettre dans le `README.md` du projet de données :
>
> ```markdown
> # TriVision — journal de tri (synthétique)
> - **Provenance** : généré par make_trivision.py (WorkbookProdIA P04), graine 2026 ; v2 : graine 2027, 2,5 M de lignes.
> - **Contenu** : lines (4), classes (8), events (2 001 988 en v1) ; colonnes, types et unités : …
> - **Défauts connus** : 1 988 événements renvoyés, confidences > 1, latences négatives, ligne 9 inconnue, dates en 2099 ; poids manquants sur 6 % de la ligne 4 (légitime).
> - **Usage** : apprentissage ; aucune donnée personnelle ; ne décrit aucune usine réelle.
> - **Reproduire** : dvc pull (remote Garage de services) ; tag data-v1 ; md5 de events.csv : d87a2649b7f03684fce8831b9596a0eb.
> ```

> 🏭 **En entreprise** — DVC est très répandu pour les projets de ML ; d'autres outils versionnent les données autrement : lakeFS (des branches git sur un lac de données entier), le « voyage dans le temps » des formats de tables Delta Lake et Iceberg (§2), les versions du Hub de Hugging Face. Les données vivent sur Amazon S3, Google Cloud Storage ou Azure Blob Storage, avec des règles de conservation (combien de temps garder chaque version, ce qui coûte de l'argent). Un recruteur attend que tu saches **retrouver les données exactes** d'un modèle (P04.20), et que tu n'aies jamais mis un jeu de données ni une clé dans git.

Exercices : P04.6, P04.17.

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause | Remède |
|---|---|---|
| `07000` devient `7000`, les dates sont du texte | le CSV ne garde pas les types | `dtype=`, `parse_dates=`, ou Parquet (§2) |
| une seule colonne, ou des nombres en texte | CSV à `;` et virgule décimale | `sep=";"`, `decimal=","` (§2) |
| `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9` | fichier en Latin-1 | `encoding="latin-1"` (§2) |
| `Killed`, ou `MemoryError` | le fichier ne tient pas en mémoire | `usecols`, types légers, `chunksize`, ou DuckDB / Polars (§3) |
| une moyenne fausse après une lecture par morceaux | moyenne des moyennes | sommes et comptes, divisés à la fin (§3) |
| `Binder Error: WHERE clause cannot contain aggregates!` | agrégat dans `WHERE` | `HAVING` (§4) |
| un filtre `= NULL` ne trouve rien | `NULL` ne se compare pas | `IS NULL` (§4) |
| un groupe vide compté 1 | `count(*)` après un `LEFT JOIN` | `count(colonne)` (§4) |
| plus de lignes après une jointure qu'avant | clé non unique à droite | dédoublonner avant, `validate="many_to_one"` en pandas (§4, P04.14) |
| `current transaction is aborted, commands ignored…` | une erreur plus tôt dans la transaction | `ROLLBACK;` (§5) |
| une requête lente, `Seq Scan` dans le plan | pas d'index sur le filtre | `CREATE INDEX`, puis `ANALYZE` (§5) |
| un calcul pandas très lent | `apply`, `iterrows`, boucle Python | opération vectorisée (§6) |
| des lignes dans un ordre différent à chaque exécution (Polars) | `group_by` ou `join` sans ordre garanti | `sort` explicite (§6) |
| toute la validation échoue sur une colonne qui peut être vide | `nullable=False` par défaut | `nullable=True` pour cette colonne (§7) |
| `failed to pull data from the cloud` chez un collègue | `git push` sans `dvc push` | `dvc push`, puis `git push` (§8) |
| `Could not connect to the endpoint URL` | tunnel fermé, Garage arrêté | `ssh -fN services-s3` (§8) |

## Auto-évaluation

Coche honnêtement ; reviens sur la section indiquée pour chaque « pas encore ».

- [ ] Je sais expliquer pourquoi Parquet est plus petit et plus rapide à lire qu'un CSV, en citant l'encodage, la compression, le rangement par colonnes et les statistiques (§2).
- [ ] Je sais réduire la mémoire d'un `DataFrame` et calculer une moyenne exacte en lisant un fichier par morceaux (§3).
- [ ] Je sais écrire une requête avec `GROUP BY`, `HAVING`, une jointure externe et une fonction de fenêtre, et prédire son résultat sur une petite table (§4).
- [ ] Je sais lancer PostgreSQL dans Docker, y charger un CSV avec `COPY`, poser une clé primaire, et lire la différence entre un `Seq Scan` et un `Index Scan` (§5).
- [ ] Je sais réécrire un `apply` en opération vectorisée, et porter un calcul pandas en Polars paresseux avec un ordre de lignes garanti (§6).
- [ ] Je sais écrire un schéma pandera et dire quoi faire des lignes rejetées (§7).
- [ ] Je sais versionner un dossier de données avec DVC, l'envoyer sur un remote S3, revenir à une version précédente, et écrire sa fiche (§8).

## Pour aller plus loin

- [Documentation d'Apache Parquet](https://parquet.apache.org/docs/) : le format en détail (groupes de lignes, encodages, statistiques).
- [Documentation de DuckDB](https://duckdb.org/docs/) : le SQL de DuckDB, la lecture de fichiers CSV et Parquet, les fonctions de fenêtre.
- [Documentation de PostgreSQL, « Using EXPLAIN »](https://www.postgresql.org/docs/current/using-explain.html) : lire un plan d'exécution, nœud par nœud.
- [Guide de l'utilisateur de Polars](https://docs.pola.rs/) : expressions, mode paresseux, moteur en flux.
- [Documentation de pandera](https://pandera.readthedocs.io/) : schémas, checks, validation de tableaux pandas et Polars.
- [Documentation de DVC](https://doc.dvc.org/) et [documentation de Garage](https://garagehq.deuxfleurs.fr/documentation/quick-start/) : versionner les données, et le stockage S3 de ton homelab.
