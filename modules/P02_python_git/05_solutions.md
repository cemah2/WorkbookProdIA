# P02 · Python et git de pro — solutions

> Lis un corrigé **après** avoir vraiment essayé. Le code de référence des katas est dans `solutions/katas/`, celui du lab dans `solutions/lab/`.

### P02.1 — Bornes et verrou

a) **pandas 2.2.3**, la version du verrou. `uv sync` installe exactement ce que dit `uv.lock`, tant que le verrou reste compatible avec `pyproject.toml` (2.2.3 respecte bien `>=2.2`). Il ne va pas chercher de version plus récente : c'est tout l'intérêt du verrou, tout le monde obtient la même chose.
b) `uv lock --upgrade` **recalcule** le verrou avec les versions les plus récentes permises par les bornes : pandas passe en 3.1.0 (qui respecte `>=2.2`), ainsi que toutes les autres dépendances qui ont une version plus récente. Un changement de version majeure (2 → 3) peut casser du code : avant de commiter le nouveau `uv.lock`, lance les tests (`uv run pytest`) et lis les notes de version de pandas. Pour ne mettre à jour qu'une seule bibliothèque : `uv lock --upgrade-package pandas`.
c) On versionne **`pyproject.toml`**, **`uv.lock`** et **`.python-version`** (ils décrivent le projet et permettent de le reconstruire). On ne versionne **ni** `.venv/`, `__pycache__/` et `.coverage` (ils se reconstruisent, et dépendent de la machine), **ni** `.env` (il contient des secrets).
d) **Vrai** : `uv add` écrit la borne dans `pyproject.toml`, recalcule `uv.lock`, puis installe la bibliothèque dans `.venv/`.
e) Sans `--locked`, si `uv.lock` ne correspond plus à `pyproject.toml` (tu as ajouté une dépendance sans commiter le nouveau verrou), `uv sync` recalculerait un verrou en silence, et la CI testerait d'autres versions que celles de ton dépôt. Avec `--locked`, la CI **échoue** et te signale l'oubli.

**Erreur fréquente** : croire que `>=2.2` installe « la dernière version ». C'est vrai à la création du verrou, plus ensuite : c'est le verrou qui décide, jusqu'au prochain `uv lock --upgrade`.

### P02.2 — Quel environnement, quelle commande ?

a) `uv pip install` a installé `requests` dans l'environnement **activé**, celui du workbook (`~/WorkbookProdIA/.venv`). `uv run`, lui, utilise l'environnement **du projet** (`textstats/.venv`), où `requests` n'est pas. Il fallait, dans le dossier du projet, `uv add requests` : la dépendance est alors déclarée, verrouillée et installée au bon endroit.
b) 1 → `uv add --dev pytest` ; 2 → `uv sync` (`uv run` le ferait aussi automatiquement avant de lancer sa commande) ; 3 → `uv run pytest` ; 4 → `uv init --lib nom` ; 5 → `uv remove requests`.
c) `python -c "import sys; print(sys.prefix)"` (ou `uv run python -c "…"` pour l'environnement du projet). `which python` donne aussi le chemin de l'interpréteur que le terminal trouve en premier.
d) **Faux** : `uv run` trouve et synchronise tout seul l'environnement du projet ; l'activation reste possible, mais inutile.
e) Il se **reconstruit** en quelques secondes à partir de `uv.lock` ; il **dépend de la machine** (chemins absolus, fichiers compilés pour un système et un processeur donnés) et ne marcherait pas ailleurs ; il est **lourd** (des centaines de mégaoctets dès qu'on installe PyTorch).

### P02.3 — Pourquoi cet import échoue-t-il ?

Vérifié sur la machine de génération, avec exactement cette structure :

| Commande | Premier dossier de `sys.path` | `import helpers` |
|---|---|---|
| a) `python scripts/run.py` | `proj/scripts/`, le dossier du script | ❌ `ModuleNotFoundError` |
| b) `python -m pytest` | `proj/`, le dossier courant | ✅ `1 passed` |
| c) `pytest` | ni l'un ni l'autre : pytest ajoute le dossier du fichier de test, `proj/tests/` | ❌ `1 error` |
| d) `cd tests && python -m pytest` | `proj/tests/`, le dossier courant | ❌ `1 error` |

e) **Oui** : une fois le projet installé dans son environnement, `helpers` est trouvé comme n'importe quelle bibliothèque installée, quel que soit le dossier courant et la façon de lancer Python (pourvu qu'on utilise l'environnement du projet, par exemple avec `uv run`).
f) Les tests importent alors le paquet **installé**, exactement comme le fera un utilisateur. Un fichier oublié dans le paquet ou une dépendance non déclarée font échouer **tes** tests, au lieu d'échouer chez l'utilisateur. Sans layout `src/`, les tests importeraient le dossier local par hasard, et masqueraient ces oublis.

### P02.4 — Lire ruff et mypy

a) `stats.py:11:26` : le fichier, la ligne 11, la colonne 26 (le `[` de `items=[]`).
- **I001** : le bloc d'imports n'est pas trié (ordre alphabétique : `json` avant `os`).
- **F401** (deux fois) : `os` et `json` sont importés mais jamais utilisés.
- **B006** : une valeur par défaut mutable (une liste) dans la signature de `add_item`.
- **mypy `return-value`** : la ligne 7 renvoie `None`, alors que l'annotation promet un `float`.
- **mypy `no-untyped-def`** : en mode strict, `add_item` doit annoncer les types de ses paramètres et de son résultat.

b) **Vrais bugs** : B006 et le `return None`. La liste par défaut est créée **une seule fois**, quand Python lit la définition de la fonction, puis partagée par tous les appels : `print(add_item(1))` affiche `[1]`, puis `print(add_item(2))` affiche `[1, 2]` (sortie réelle). Et `mean([]) + 1` planterait (`TypeError`) chez l'appelant, qui faisait confiance à l'annotation. **Propreté** : I001, les deux F401 (un import inutile ne casse rien, mais encombre et peut cacher un oubli), et `no-untyped-def` (une information manquante, pas un bug en soi).
c) `ruff check --fix` retire les deux imports inutilisés (le bloc d'imports devient vide, donc I001 disparaît aussi) : sortie réelle `Found 3 errors (2 fixed, 1 remaining).` Il ne touche pas à B006 sans `--unsafe-fixes`, parce que la correction (remplacer `[]` par `None` et créer la liste dans la fonction) **change le comportement** du programme : un code qui comptait, à tort, sur la liste partagée ne ferait plus la même chose. ruff ne fait seul que les corrections qui ne changent pas ce que fait le programme.
d) Deux corrections :
```python
def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean of an empty list")  # 1. refuser la liste vide
    return sum(values) / len(values)


def mean_or_none(values: list[float]) -> float | None:  # 2. annoncer le None
    if not values:
        return None
    return sum(values) / len(values)
```
La première est en général préférable : la moyenne d'une liste vide n'a pas de sens, et l'erreur apparaît immédiatement, à l'endroit fautif. Avec la seconde, chaque appelant doit gérer le `None` (mypy l'y obligera, c'est déjà mieux que rien).
e) **Faux** : pre-commit ne vérifie que les fichiers du commit (ceux que tu as ajoutés avec `git add`). `pre-commit run --all-files` les vérifie tous, ce qu'on fait juste après l'installation, et ce que fait la CI (avec ruff).

### P02.5 — Choisir ses cas de test

a) Six cas suffisent :

| Entrée | Attendu | Ce qu'il vérifie |
|---|---|---|
| `-5` | `0` | la classe « en dessous » |
| `0` | `0` | la limite basse (un `<` à la place de `<=` ne change rien ici, mais une borne mal placée, si) |
| `42.5` | `42.5` | la classe « dedans » : la valeur passe telle quelle |
| `100` | `100` | la limite haute |
| `250` | `100` | la classe « au-dessus » |
| `float("nan")` | `ValueError` | la règle d'erreur |

b) Les cinquante cas sont dans **la même** classe (« dedans ») : ils vérifient cinquante fois la même chose. Ni les limites, ni les valeurs hors de l'intervalle, ni NaN ne sont testés. La couverture n'atteindra **pas** 100 % : les lignes qui traitent les valeurs négatives, celles au-dessus de 100 et NaN ne sont jamais exécutées, et la colonne `Missing` de pytest-cov les montrerait.
c)
```python
import math

import pytest


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        pytest.param(-5, 0, id="en-dessous"),
        pytest.param(42.5, 42.5, id="dedans"),
        pytest.param(250, 100, id="au-dessus"),
    ],
)
def test_clip_percent(x, expected):
    assert clip_percent(x) == pytest.approx(expected)


def test_clip_percent_rejects_nan():
    with pytest.raises(ValueError):
        clip_percent(math.nan)
```
d) (1) `tmp_path` ; (2) `capsys` ; (3) `monkeypatch` (`monkeypatch.setenv("VAR", "valeur")`) ; (4) `caplog`.
e) **Oui**, les lignes exécutées comptent dans la couverture. Mais le test ne vérifie **qu'une** chose : que l'appel ne lève pas d'exception. Si `clip_percent(42)` renvoyait 0, il passerait quand même.

### P02.6 — Merge, rebase, squash et conflits

a) **Merge** : git crée un commit de fusion M, qui a deux parents (C et E). D et E gardent leurs identifiants :
```text
*   M  Merge branch 'feature'
|\
| * E
| * D
* | C
|/
* B
* A
```
**Rebase** : D et E sont rejoués par-dessus C et deviennent D' et E', de **nouveaux** commits (nouveaux identifiants) ; l'historique est une ligne droite A → B → C → D' → E'. Un `git merge feature` depuis `main` se contente ensuite d'avancer `main` jusqu'à E' (*fast-forward*), sans commit de fusion.
b) Ta collègue a les anciens commits D et E ; ta branche contient désormais D' et E', qu'elle n'a jamais vus. Son prochain `git pull` mélange les deux versions (commits en double, conflits), et si elle a ajouté ses propres commits sur l'ancienne branche, les remettre d'aplomb demande de l'aide. C'est la règle d'or : on ne rebase pas une branche que d'autres ont récupérée.
c) **Un seul** : les 7 commits sont combinés en un commit unique, ajouté au bout de `main` (sans commit de fusion).
d) Ouvrir `config.yaml` ; décider de la bonne version de chaque zone en conflit ; supprimer les marqueurs `<<<<<<<`, `=======`, `>>>>>>>` ; `git add config.yaml` ; `git commit` (ou `git commit --no-edit`). Pour tout annuler : `git merge --abort`.
e) **Faux** : git fusionne seul les modifications de lignes **différentes** du même fichier. Il y a conflit seulement quand les deux branches ont modifié les mêmes lignes (ou des lignes voisines).
f) **Non.** Le fichier reste dans l'historique (`git log -p` l'affiche), et toute personne qui a cloné ou récupéré le dépôt l'a. Sur un dépôt public, des robots cherchent ces clés en permanence. Il faut **révoquer** la clé tout de suite (sur le site du service) et en créer une nouvelle, rangée dans l'environnement ; réécrire l'historique (outil `git filter-repo`) ne suffit pas, car la clé doit être considérée comme volée.

### P02.7 — Les fréquences des mots

```python
def word_frequencies(text, top=None, min_length=1):
    if top is not None and top < 1:
        raise ValueError(f"top must be at least 1, got {top}")
    if min_length < 1:
        raise ValueError(f"min_length must be at least 1, got {min_length}")
    counts = Counter(word for word in tokenize(text) if len(word) >= min_length)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked if top is None else ranked[:top]
```

- `Counter(...)` reçoit les mots déjà filtrés et compte les occurrences.
- La clé `(-nombre, mot)` trie par nombre **décroissant** (l'opposé d'un grand nombre est petit, donc il passe en premier), puis par mot **croissant** en cas d'égalité.
- `counts.most_common(top)` serait tentant, mais il départage les égalités par ordre d'apparition dans le texte, pas par ordre alphabétique : le test des égalités échouerait.

**Erreurs fréquentes** : `sorted(..., key=lambda item: (item[1], item[0]), reverse=True)`, qui inverse aussi l'ordre alphabétique ; oublier que `top=None` signifie « tout » ; valider les arguments après avoir compté (on fait le travail pour rien, et une erreur pourrait passer inaperçue).

### P02.8 — La ligne de commande `textstats`

La référence complète est dans `solutions/katas/textstats.py`. Les deux points délicats :

```python
def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main(argv=None):
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # --help (code 0) or invalid arguments (code 2)
        return exc.code if isinstance(exc.code, int) else 2
    if not args.file.is_file():
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 1
    ...
```

- `type=_positive_int` : argparse appelle la fonction sur le texte de l'option ; une `ArgumentTypeError` devient le message `argument --top: must be at least 1, got 0` et le code 2.
- argparse termine le programme par `SystemExit` quand il affiche l'aide ou une erreur. On l'attrape pour **renvoyer** le code, ce qui permet de tester `main` comme une fonction ordinaire. Le `isinstance` satisfait mypy : `exc.code` est annoncé comme `str | int | None` ; un simple `return exc.code` fonctionnerait aux tests, mais mypy le refuserait au lab.
- Le message d'erreur va sur **stderr** : un `textstats absent.txt --json > out.json` ne doit pas écrire le message dans le fichier JSON.

**Erreurs fréquentes** : `type=int` seul, qui accepte `--top 0` ; appeler `sys.exit(1)` dans `main` (le test reçoit une exception au lieu d'un code) ; écrire l'erreur sur stdout ; `json.dumps` sans `ensure_ascii=False`, qui écrit `"été"` au lieu de `"été"`.

### P02.9 — Des cas de test qui attrapent les bugs

Une solution (celle de `solutions/katas/slug_cases.py`), avec le bug que chaque cas attrape :

```python
return [
    ("hello world", "hello-world"),  # le cas donné : n'attrape aucun bug seul
    ("Hello World", "hello-world"),  # règle 2 : no_lowercase
    ("été à Noël", "ete-a-noel"),  # règle 1 : accents_dropped (et règle 2)
    ("deep   learning", "deep-learning"),  # règle 3 : one_dash_per_character
    ("model_v2_final", "model-v2-final"),  # règle 3 : keeps_underscores
    ("Python 3.13", "python-3-13"),  # règle 3 : drops_digits
    ("  --Bonjour!--  ", "bonjour"),  # règle 4 : no_strip
    ("", ""),  # cas limite : texte vide
    ("!!! ???", ""),  # cas limite : que des séparateurs
]
```

La démarche compte plus que la liste : pour chaque règle, un texte où une erreur sur **cette** règle changerait le résultat. Le texte `"hello world"` n'attrape rien parce qu'il ne contient ni majuscule, ni accent, ni suite de séparateurs, ni chiffre, ni séparateur au bord : toutes les versions boguées donnent le bon résultat sur lui. C'est le piège des tests « trop gentils ».

**Erreurs fréquentes** : calculer un slug attendu de tête, sans appliquer les règles dans l'ordre (`"Été"` donne `"ete"`, pas `"t"` ni `"été"`) ; tester six fois la même règle.

### P02.10 — Un logger bien configuré

```python
def get_logger(name, level="INFO", stream=None):
    level_name = level.upper()
    if level_name not in LEVELS:
        raise ValueError(f"unknown log level {level!r}; expected one of {', '.join(LEVELS)}")
    logger = logging.getLogger(name)  # always the same object for the same name
    for handler in list(logger.handlers):  # remove the handlers of a previous call
        logger.removeHandler(handler)
        handler.close()
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(logging.Formatter(FORMAT))
    logger.addHandler(handler)
    logger.setLevel(level_name)
    logger.propagate = False  # the root logger would print it a second time
    return logger
```

- `list(logger.handlers)` : on parcourt une **copie** de la liste, parce qu'on la modifie pendant la boucle.
- `sys.stderr` est lu **pendant l'appel**. Avec `def get_logger(..., stream=sys.stderr)`, la valeur par défaut serait figée au chargement du module, avant que pytest (fixture `capsys`) ou un autre programme ne remplace `sys.stderr`.

**Erreurs fréquentes** : appeler `logging.basicConfig(...)`, qui configure le logger **racine**, commun à tout le programme et à toutes les bibliothèques (et ne fait plus rien au deuxième appel) ; ajouter un handler à chaque appel (messages en double) ; oublier `propagate`.

### P02.11 — La configuration par l'environnement

La référence complète est dans `solutions/katas/settings.py`. Le cœur :

```python
if env is None:
    env = os.environ  # read now, not when the module was imported


def get(name: str, default: str) -> str:
    return env.get(name, default).strip()


raw_batch = get("TEXTSTATS_BATCH_SIZE", "32")
try:
    batch_size = int(raw_batch)
except ValueError:
    batch_size = 0  # handled by the check just below
if batch_size < 1:
    raise ValueError(f"TEXTSTATS_BATCH_SIZE must be an integer >= 1, got {raw_batch!r}")
```

- Une seule vérification `batch_size < 1` couvre à la fois `"abc"` (pas un entier), `"0"` et `"-3"`.
- `parse_bool` compare `value.strip().lower()` à deux ensembles de mots (`{"1", "true", "yes", "on"}` et `{"0", "false", "no", "off"}`), et lève `ValueError` pour tout le reste.
- Le message nomme toujours la variable : la personne qui lance le programme sait quoi corriger sans lire le code.

**Erreurs fréquentes** : `bool("false")`, qui vaut `True` (toute chaîne non vide est « vraie » en Python) ; lire `os.environ` au chargement du module (les tests, et `monkeypatch`, arrivent trop tard) ; un message `invalid literal for int() with base 10: 'abc'` qui ne dit pas de quelle variable il s'agit.

### P02.12 — La CI rouge

Les quatre problèmes :
1. **Événements** : il manque `pull_request:` ; sans lui, la CI ne vérifie pas les pull requests, qui sont justement faites pour être vérifiées avant la fusion.
2. **Matrice** : `[3.13, 3.10]` contient deux défauts. Sans guillemets, YAML lit `3.10` comme le nombre 3,1 (et `3.13` comme un nombre, pas un texte : P02 §9) ; et le contrat demande 3.13 et **3.14**, pas 3.10. Correct : `["3.13", "3.14"]`. (Python 3.10 ou 3.12 échoueraient de toute façon : le projet exige `>=3.13`.)
3. **Installation** : l'étape `uv sync --locked` manque. (`uv run` installerait bien le projet tout seul, mais sans vérifier que `uv.lock` est à jour.)
4. **Vérifications** : `uv run ruff format --check .` manque, et l'ordre est faux : ruff (lint puis formatage) avant les tests.

Le fichier corrigé (`solutions/katas/ci.yml`) :

```yaml
name: ci

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        # Quotes: without them, YAML reads 3.10 as the number 3.1.
        python-version: ["3.13", "3.14"]
    steps:
      - uses: actions/checkout@v7
      - uses: astral-sh/setup-uv@v10.4.0
        with:
          python-version: ${{ matrix.python-version }}
      - name: Install the locked dependencies
        run: uv sync --locked
      - name: Lint
        run: uv run ruff check .
      - name: Check the formatting
        run: uv run ruff format --check .
      - name: Tests
        run: uv run pytest
```

Les lignes `name:` sont facultatives : elles donnent un titre lisible à chaque étape dans l'onglet **Actions**.

### P02.13 — Un projet type, avec une CI verte

**Ce qui est attendu** : un dépôt GitHub public `textstats`, avec la structure de P02 §1, une coche verte sur le dernier commit (les deux jobs `test (3.13)` et `test (3.14)`), et un `uv run textstats fichier.txt` qui marche dans la VM. Le projet de référence complet est dans `solutions/lab/textstats/` (code, tests, `pyproject.toml`, `uv.lock`, README, pre-commit et CI) ; avec ses neuf tests, il atteint 89 % de couverture (sortie réelle de l'étape C5).

**Réponse à la question 🔮 de l'étape C5** (sur la référence) : les lignes non couvertes (`cli.py` 17-18, 20, 48-49 ; `core.py` 23) sont les deux branches d'erreur de `_positive_int` (« pas un entier », « plus petit que 1 »), le bloc `except SystemExit` de `main` et la `ValueError` de `min_length` dans `word_frequencies` (celle de `top` est testée). Pour les couvrir : un test paramétré `main([fichier, "--top", valeur])` avec `"0"` et `"abc"` (code 2 attendu), et un test de `word_frequencies("a", min_length=0)`. Viser 100 % n'est pas une fin en soi (P02 §6), mais chaque ligne de la colonne `Missing` est une question : « ce cas mérite-t-il un test ? ». Ici, oui : ce sont des erreurs que les utilisateurs feront.

**Erreurs fréquentes** :
- oublier `--python 3.13` : le projet prend Python 3.15 ;
- garder `textstats = "textstats:main"` dans `pyproject.toml` (la commande affiche encore « Hello from textstats! ») ou oublier `uv sync` après l'avoir changé ;
- ne pas commiter `uv.lock` : la CI échoue sur `uv sync --locked` ;
- une matrice qui demande une version refusée par `requires-python` (3.12 pour un projet `>=3.13`) : ce job échoue dès l'installation ;
- oublier `__all__ = ["main"]` dans `__init__.py` : ruff signale `F401`, pre-commit refuse le commit ;
- commiter `.venv/` ou `.coverage` (vérifier `git status` avant chaque commit).

### P02.14 — L'import qui ne marche qu'à la racine

| Commande de D1 (depuis la racine sauf mention) | Premier dossier de `sys.path` (avant) | Avant | Après (`uv run …`, D2) |
|---|---|---|---|
| `python scripts/report.py 3 5 10` | `scripts/` | ❌ `ModuleNotFoundError` | ✅ `mean=6.00 spread=7.00` |
| `pytest -q` | `tests/` (ajouté par pytest) | ❌ `1 error` | ✅ `3 passed` |
| `python -m pytest -q` | la racine (dossier courant) | ✅ `3 passed` | ✅ `3 passed` |
| `cd tests && python -m pytest -q` | `tests/` (dossier courant) | ❌ `1 error` | ✅ `3 passed` |

**Réponse 🔮** : `python -m` place le **dossier courant** en tête de `sys.path` ; lancé depuis la racine, il y trouve `stats_utils.py` par hasard. La commande `pytest`, elle, ne met pas le dossier courant dans `sys.path`. Le projet ne marchait donc que dans un cas, fragile : le bon dossier **et** la bonne commande.

**La réparation** : avec `uv init --lib`, le module devient un paquet (`src/stats_utils/__init__.py`) déclaré dans `pyproject.toml` ; `uv add --dev pytest` crée l'environnement et y **installe** le projet. `import stats_utils` ne dépend plus du dossier courant ni de la commande : Python trouve le paquet installé. La référence est dans `solutions/lab/stats_report/`.

**Erreur fréquente** : « réparer » en ajoutant `sys.path.insert(0, "..")` en tête du script et des tests. Ça marche… jusqu'au jour où quelqu'un lance le script depuis un autre dossier. Le chemin calculé dépend encore du dossier courant ; l'installation, non.

### P02.15 — Une pull request et sa revue

Une solution pour `--exclude`, essayée sur la machine de génération (ruff, mypy et les onze tests au vert) :

```python
# core.py
def word_frequencies(
    text: str,
    top: int | None = None,
    min_length: int = 1,
    exclude: set[str] | None = None,
) -> list[tuple[str, int]]:
    ...
    excluded = {word.lower() for word in exclude or set()}
    counts = Counter(
        word for word in tokenize(text) if len(word) >= min_length and word not in excluded
    )
    ...


# cli.py (in build_parser, then in main)
parser.add_argument("--exclude", nargs="+", default=[], metavar="WORD", help="words to ignore")
frequencies = word_frequencies(
    text, top=args.top, min_length=args.min_length, exclude=set(args.exclude)
)
```

Sortie réelle : `uv run textstats /tmp/texte.txt --exclude le et --top 3` affiche `rat 2`, `chat 1`, `chien 1`.

- `exclude or set()` : si `exclude` vaut `None`, on prend un ensemble vide.
- Les mots exclus sont mis en minuscules, comme ceux du texte (`tokenize` met tout en minuscules) : `--exclude Le` exclut bien `le`.
- ⚠️ Avec `nargs="+"`, l'option avale tous les mots qui la suivent : `textstats --exclude le et texte.txt` prend `texte.txt` pour un mot à exclure, puis se plaint qu'il manque le fichier (code 2, sortie réelle : `error: the following arguments are required: file`). Mets le fichier avant l'option, ou sépare avec `--` (`textstats --exclude le et -- texte.txt`). C'est un bon point à signaler en revue, ou à documenter dans l'aide.

**Une bonne description de pull request** :
> **Quoi** : ajoute l'option `--exclude MOT [MOT …]`, qui ignore des mots (insensible à la casse).
> **Comment c'est testé** : `test_word_frequencies_exclude` (dans `core`) et `test_exclude_option` (dans la CLI) ; ruff et mypy au vert.
> **À noter** : le fichier doit être placé avant `--exclude` (ou après `--`).

**Une bonne revue** pose des questions précises : « que se passe-t-il avec `--exclude Le` ? », « faut-il documenter l'ordre des arguments dans l'aide ? », « le nom `excluded` est-il clair ? ». Elle vérifie que les tests couvrent le nouveau comportement, et que la PR ne fait qu'une chose.

### P02.16 — Résoudre un conflit

**Réponse 🔮 (F1)** : **oui pour `epochs: 20`**, non pour le learning rate. `epochs: 20` n'a été ajouté que d'un côté : git le garde sans rien demander. La ligne `learning_rate` a été modifiée des deux côtés : git ne peut pas choisir, c'est le conflit.

**La résolution** : garder `learning_rate: 0.003`, la valeur justifiée par le message du commit de `lr-tuning` (meilleure loss de validation), et `epochs: 20`. Les deux graphes réels sont dans le lab (étapes F2 et F3).

**La différence observée** : le merge garde les deux lignes de travail et ajoute un commit de fusion à deux parents ; l'histoire réelle (deux branches en parallèle) reste visible. Le rebase produit une ligne droite sans commit de fusion, mais le commit de `lr-tuning` a été **recréé** (nouvel identifiant) par-dessus `main`.

**Erreurs fréquentes** : laisser un marqueur `=======` dans le fichier (`git diff --check` le signale) ; pendant le rebase, se fier aux étiquettes (`HEAD` y désigne `main`, pas ta branche) au lieu de lire les valeurs ; terminer un rebase avec `git commit` au lieu de `git rebase --continue` ; choisir la valeur de `main` par réflexe, sans lire pourquoi l'autre branche l'avait changée.

### P02.17 — « Comment organisez-vous un projet Python ? »

**Réponse modèle (60 s)** : « Je crée le projet avec uv, en layout `src/`, comme un paquet installable : `pyproject.toml` déclare les dépendances avec des bornes, et `uv.lock`, versionné, fixe les versions exactes pour que toute l'équipe et la CI aient le même environnement. Le code est découpé en modules, avec une couche de logique testable séparée de l'interface (la ligne de commande ou l'API). Côté qualité : annotations de type vérifiées par mypy, ruff pour le lint et le formatage, le tout lancé par pre-commit avant chaque commit. Les tests sont avec pytest : fixtures, tests paramétrés, et la couverture pour repérer le code non testé. La configuration vient de variables d'environnement, validées au démarrage, sans aucun secret dans le dépôt, et les messages passent par `logging`. Enfin, chaque changement passe par une pull request relue, avec une CI GitHub Actions qui relance les mêmes contrôles et les tests. »

**Ce que le recruteur vérifie** : que tu sais **pourquoi** chaque outil est là (reproductibilité, détection précoce, revue centrée sur l'essentiel), pas seulement leurs noms. **Relance possible** : « pourquoi le layout `src/` ? » → les tests importent le paquet installé, comme un utilisateur (P02.3 f).

### P02.18 — « Merge ou rebase ? »

**Réponse modèle (60 s)** : « Les deux réunissent le travail de deux branches. Le merge crée un commit de fusion à deux parents : il conserve l'histoire telle qu'elle s'est passée, avec ses embranchements, et ne réécrit rien. Le rebase rejoue mes commits par-dessus la branche cible : l'historique devient linéaire, plus facile à lire, mais les commits rejoués sont de nouveaux commits. D'où la règle : je ne rebase jamais une branche que d'autres ont déjà récupérée. En pratique, je rebase ma branche personnelle sur `main` pour la mettre à jour avant d'ouvrir ou de finaliser une pull request, et la fusion dans `main` suit la convention de l'équipe, souvent un squash : une pull request devient un commit. »

**Ce que le recruteur vérifie** : la règle d'or, et que tu ne présentes pas l'un des deux comme « le bon ».

### P02.19 — « Tout passe chez moi, mais la CI est rouge »

**Réponse modèle (60 s)** : « Je commence par lire le journal de l'étape en échec : c'est la même sortie que dans un terminal, et elle dit souvent tout. Ensuite je cherche ce qui diffère entre ma machine et le runner, qui part d'une machine neuve. Les causes classiques : un fichier que je n'ai pas commité (un module, un fichier de données de test, ou `uv.lock` après avoir ajouté une dépendance, ce que `uv sync --locked` signale) ; une dépendance installée à la main chez moi mais pas déclarée ; une autre version de Python dans la matrice ; un test qui dépend de mon environnement : un chemin absolu, une variable d'environnement, le fuseau horaire, l'ordre des tests ou un fichier laissé par un test précédent. Pour reproduire, je repars d'un clone propre du dépôt avec `uv sync --locked` puis exactement les commandes du workflow. Je corrige la cause, et j'ajoute si besoin un test ou une étape de CI pour que ça ne se reproduise pas. »

**Ce que le recruteur vérifie** : une démarche (lire, comparer les environnements, reproduire proprement), pas une liste de recettes. Ne propose **jamais** de désactiver le test qui échoue sans comprendre pourquoi.
