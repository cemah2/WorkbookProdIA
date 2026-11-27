# P02 · Python et git de pro — fiche de cours

| | |
|---|---|
| **Durée** | 10 h : lecture 2 h, questions 1 h, katas 2 h 20, lab 4 h, entretiens 25 min |
| **Métiers** | tous |
| **Quand** | après le chapitre 0A de workbookIA (et le module P00) |
| **Prérequis** | workbookIA 0A en entier, en particulier §100.5.5 (docstrings et annotations de type), §100.6.1 (modules et imports), §100.7.1 (`@dataclass`), §100.11.1 et §100.11.2 (git, branches), §100.11.3 (pytest) ; le module P01 (VM `dev`, SSH, terminal) |
| **Matériel** | 🖥️ la VM `dev` ; un compte GitHub |

## Ce que tu sauras faire

1. **Créer** un projet Python avec uv : environnement virtuel, dépendances, fichier de verrouillage, version de Python fixée (§2).
2. **Organiser** un projet en paquet installable (layout `src/`) et **expliquer** pourquoi un import marche ou échoue (§3).
3. **Écrire** une ligne de commande avec `argparse` : arguments, validation, aide, codes de sortie, sorties standard et d'erreur (§4).
4. **Automatiser** la qualité : linter et formateur (ruff), vérification des types (mypy), contrôles avant chaque commit (pre-commit) (§5).
5. **Tester** sérieusement : fixtures, tests paramétrés, couverture, et des cas choisis pour attraper les bugs (§6).
6. **Remplacer** `print` par `logging`, et **lire** une configuration dans des variables d'environnement, validée tôt (§7).
7. **Travailler en équipe** avec git et GitHub : branches, pull requests (demandes de fusion relues par un collègue), revue de code, fusion ou rebase, conflits (§8).
8. **Mettre en place** une intégration continue (des tests relancés automatiquement à chaque modification) avec GitHub Actions et **lire** son résultat (§9).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Un **environnement virtuel** isole les bibliothèques d'un projet ; **uv** le crée, l'installe et le tient à jour pour toi (`uv add`, `uv sync`, `uv run`) (§2).
2. `pyproject.toml` dit ce que le projet **accepte** (des bornes) ; `uv.lock` dit ce qui a **marché** (des versions exactes) : on versionne les deux (§2).
3. Le **layout `src/`** et l'installation du projet garantissent qu'un import marche de partout, comme chez un utilisateur (§3).
4. Une ligne de commande renvoie un **code de sortie** (0 : succès) et sépare résultats (**stdout**) et erreurs (**stderr**) (§4).
5. **ruff** signale les erreurs probables et formate le code ; **mypy** vérifie les annotations de type ; **pre-commit** lance tout cela avant chaque commit (§5).
6. Les **fixtures** de pytest préparent le terrain (`tmp_path`, `capsys`, `monkeypatch`) ; **`parametrize`** lance un test sur plusieurs cas ; la **couverture** montre le code jamais exécuté (§6).
7. Un bon jeu de tests vise les **cas limites** et chaque règle de la spécification : il doit échouer sur toute version boguée (§6).
8. **`logging`** donne des messages datés, filtrables par niveau ; la configuration vient de l'**environnement**, jamais de secrets dans le code (§7).
9. En équipe, chaque changement vit sur une **branche**, passe par une **pull request** relue et testée, puis est fusionné (**merge**) ou rejoué (**rebase**) (§8).
10. L'**intégration continue** relance automatiquement installation, contrôles et tests à chaque push : une coche verte, ou un journal qui dit ce qui casse (§9).

---

## §1 · Du script au projet

**Pourquoi.** Un notebook ou un script isolé suffit pour explorer. Mais dès que le code doit être **réutilisé** (par toi dans trois mois, par un collègue, par un serveur), il faut savoir : avec quelles bibliothèques et quelles versions il marche, comment le lancer, comment vérifier qu'il marche encore après une modification. Un **projet** répond à ces trois questions par des fichiers, pas par la mémoire de son auteur.

> 💡 **Intuition** — Un script est une recette griffonnée sur un coin de table : elle marche chez toi, avec tes ustensiles. Un projet est la même recette, publiée : liste exacte des ingrédients (`pyproject.toml`, `uv.lock`), étapes numérotées (le code organisé), et une dégustation de contrôle à chaque modification (les tests et la CI). L'analogie s'arrête là : ici, la dégustation est automatique.

Ce que tu construis dans ce module, le projet `textstats` (lab, étapes B et C) :

```text
textstats/
├── pyproject.toml          la carte d'identité du projet : nom, dépendances, réglages des outils
├── uv.lock                 les versions exactes de toutes les dépendances
├── .python-version         la version de Python (3.13)
├── .gitignore              ce que git ignore (.venv/, caches, .coverage)
├── .pre-commit-config.yaml les contrôles lancés avant chaque commit
├── .github/workflows/ci.yml l'intégration continue
├── src/textstats/          le paquet : le code qu'on installe
│   ├── __init__.py
│   ├── core.py             la logique (fréquences des mots)
│   └── cli.py              la ligne de commande
└── tests/                  les tests
```

> 🧩 **Le minimum à savoir : TOML et YAML** — Les fichiers de configuration de ce module sont écrits dans deux formats texte. **TOML** (`pyproject.toml`) range des réglages `clé = valeur` dans des sections entre crochets : `[project]`, puis `name = "textstats"` ; une liste s'écrit `["a", "b"]`, un texte entre guillemets. **YAML** (`.pre-commit-config.yaml`, les workflows de la CI) structure les données par l'**indentation** (des espaces, jamais de tabulation) : `clé: valeur` ; un élément de liste commence par `- ` ; une liste courte peut s'écrire `[a, b]`. En YAML, un texte peut s'écrire sans guillemets, ce qui réserve des pièges (§9). `#` commence un commentaire dans les deux formats.

> 🏭 **En entreprise** — Un recruteur qui ouvre ton dépôt GitHub regarde d'abord cette structure : un `pyproject.toml`, des tests, une CI verte et un README qui dit comment lancer le projet. C'est le signe que tu sais livrer du code, pas seulement en écrire.

*Exercices : P02.7, P02.13, P02.17.*

## §2 · Les environnements virtuels et uv

### Le problème

> 🔗 **Pont** — workbookIA 0A §100.6.1 : les bibliothèques qui ne font pas partie de Python s'installent en plus, avec `pip install`.

Si tu installes toutes tes bibliothèques au même endroit, deux projets finissent par réclamer deux versions différentes de la même bibliothèque (le projet A a besoin de pandas 2.2, le projet B de pandas 3.0), et l'un des deux casse. Pire : ce qui marche sur ta machine dépend de tout ce que tu as installé un jour, et personne ne peut le reproduire.

> 📖 **Définition** — Un **environnement virtuel** (*virtual environment*) est un dossier, habituellement `.venv/`, qui contient un interpréteur Python et les bibliothèques d'**un seul** projet. Quand il est **activé** (ou quand on passe par `uv run`), la commande `python` désigne celui de ce dossier, avec ses bibliothèques.

On le voit avec `sys.prefix`, le dossier de l'installation de Python en cours (sortie réelle, dans un projet de la machine de génération, `/tmp/p02fix/stats_report`) :

```text
$ uv run python -c "import sys; print(sys.prefix); print(sys.base_prefix)"
/tmp/p02fix/stats_report/.venv
/usr/local
```

`sys.prefix` est l'environnement virtuel ; `sys.base_prefix`, le Python d'origine dont il est issu.

### uv : un seul outil pour tout

**uv** (édité par la société Astral, écrit dans le langage Rust, ce qui le rend très rapide) remplace plusieurs outils historiques (`pip`, l'installateur de paquets livré avec Python ; `venv`, `pip-tools`, `pyenv`) : il installe Python lui-même, crée l'environnement, résout les versions des dépendances et les installe, le tout très rapidement.

| Commande | Ce qu'elle fait |
|---|---|
| `uv init --package --python 3.13 nom` | crée un projet installable avec sa ligne de commande (`--lib` : une bibliothèque, sans commande) |
| `uv add requests` | ajoute une dépendance : l'écrit dans `pyproject.toml`, met à jour `uv.lock`, l'installe |
| `uv add --dev pytest` | ajoute une dépendance **de développement** (tests, outils), dans le groupe `dev` |
| `uv remove requests` | retire une dépendance |
| `uv sync` | rend `.venv/` exactement conforme à `uv.lock` (installe, met à jour ou supprime) |
| `uv sync --locked` | pareil, mais **échoue** si `uv.lock` ne correspond plus à `pyproject.toml` (utile en CI) |
| `uv run commande` | lance une commande dans l'environnement du projet, après l'avoir synchronisé si besoin |
| `uv lock` | met `uv.lock` en accord avec `pyproject.toml`, sans changer les versions déjà verrouillées qui restent permises |
| `uv lock --upgrade` | recalcule `uv.lock` avec les dernières versions permises par les bornes |
| `uv python install 3.13` | installe une version de Python |
| `uv pip install -r requirements.txt` | installe une liste de paquets dans l'environnement **activé**, à la manière de `pip` |

Avec `uv run`, tu n'as plus besoin d'activer l'environnement : `uv run pytest` lance toujours le pytest **du projet**, avec ses versions.

> 🔗 **Pont** — P01 §10 : l'environnement **du workbook** a été créé avec `uv venv`, puis rempli avec `uv pip install -r requirements.txt`. Le workbook n'est pas un projet installable mais une collection de modules : une liste de paquets suffit. Pour **ton** projet, on utilise `uv add` et `uv sync`, qui tiennent `pyproject.toml` et `uv.lock` à jour. Les deux environnements sont distincts : si celui du workbook est activé quand tu lances `uv run` dans ton projet, uv l'ignore et le signale (`warning: VIRTUAL_ENV=… does not match the project environment path .venv and will be ignored`) ; `deactivate` le désactive. Note qu'un environnement créé par uv ne contient pas la commande `pip` : on y installe avec `uv pip install` ou `uv add`.

> 🕰️ **Mise à jour** — uv évolue vite : une nouvelle version presque chaque semaine (0.13.10 le 24 novembre 2026 ; les sorties de ce module viennent de la 0.13.7). Sans version précisée, `uv init` prend le premier Python compatible déjà installé (sur la VM, celui d'Ubuntu, qui n'est pas forcément 3.13) et, s'il n'en trouve aucun, télécharge la version par défaut : Python 3.15 depuis uv 0.13 (9 octobre 2026). Passe donc toujours `--python 3.13` à `uv init` (ou écris la version avec `uv python pin 3.13`, dans le fichier `.python-version`) : la même version partout, sur ta VM comme dans la CI.

### `pyproject.toml` : bornes et verrou

`pyproject.toml` est le fichier standard de configuration d'un projet Python : son nom, sa version, la version de Python requise, ses dépendances, la commande qu'il fournit, et les réglages des outils (`[tool.ruff]`, `[tool.pytest.ini_options]`…).

> 📖 **Définition** — Une **borne** (*constraint*, dans `pyproject.toml`) dit quelles versions d'une dépendance le projet **accepte** : `ruff>=0.17.6` (au moins 0.17.6), `pytest==8.4.2` (exactement celle-là). Le **fichier de verrouillage** (*lock file*, `uv.lock`) dit quelles versions **exactes** ont été installées et ont marché, pour chaque dépendance **et** pour les dépendances des dépendances, avec leur empreinte.

Extrait réel du `uv.lock` du lab, qui décrit 25 paquets (plus le projet lui-même) pour seulement 5 dépendances de développement déclarées : les autres sont des dépendances **indirectes**, dont les outils ont eux-mêmes besoin :

```toml
name = "ruff"
version = "0.17.6"
source = { registry = "https://pypi.org/simple" }
```

On versionne **les deux** fichiers dans git : `pyproject.toml` pour l'intention, `uv.lock` pour que n'importe qui (un collègue, la CI, toi dans un an) installe exactement la même chose avec `uv sync`. On ne versionne **jamais** `.venv/` : il se reconstruit à partir du verrou, et il dépend de la machine.

> ⚠️ **Piège : installer dans le mauvais environnement** — Symptôme : `ModuleNotFoundError: No module named 'requests'` alors que tu viens de l'installer. Cause : `pip` ou `uv pip install` a installé dans un autre environnement (celui qui était activé) que celui qui exécute ton code. Remède : passer par `uv add` et `uv run`, qui visent toujours l'environnement du projet ; en cas de doute, `python -c "import sys; print(sys.prefix)"`.

> 🏭 **En entreprise** — L'écosystème a longtemps utilisé `pip` + `requirements.txt`, ou Poetry, ou conda (fréquent en data science pour les bibliothèques compilées). Tu les croiseras ; les idées sont les mêmes (bornes, verrou, environnement isolé). uv s'est imposé depuis 2024 par sa vitesse.

*Exercices : P02.1, P02.2, P02.13, P02.19.*

## §3 · La structure d'un projet : paquet, imports et layout `src/`

### Comment Python trouve un module

> 🔗 **Pont** — workbookIA 0A §100.6.1 : un module est un fichier, un paquet un dossier de modules, qu'on charge avec `import`.

Quand tu écris `import stats_utils`, Python cherche `stats_utils` dans une liste de dossiers, **`sys.path`**, dans l'ordre. Le premier élément de cette liste dépend de **la façon dont tu lances** Python :

| Lancement | Premier dossier de `sys.path` |
|---|---|
| `python scripts/report.py` | le dossier **du script** (`scripts/`) |
| `python -m pytest`, `python -c "…"` | le dossier **courant** |
| `pytest` (la commande) | ni l'un ni l'autre : pytest ajoute le dossier **du fichier de test** (par exemple `tests/`), pas la racine du projet |

Sorties réelles (machine de génération, dans un dossier `/tmp/syspath_demo` contenant `scripts/where.py`, qui affiche `sys.path[0]`) :

```text
$ python scripts/where.py
/tmp/syspath_demo/scripts
$ python -c "import sys; print(repr(sys.path[0]))"
''
```

(`''` désigne le dossier courant.) C'est exactement le piège de l'étape D du lab : un module posé à la racine du projet n'est trouvé que si l'on lance Python **depuis la racine**, **avec** `python -m`. Le moindre changement de dossier ou de commande le casse.

> 💡 **Intuition** — `sys.path` est la liste des étagères où Python cherche un livre. Lancer depuis la racine avec `python -m` pose la racine sur l'étagère par hasard ; tout le monde n'aura pas cette chance.

### La solution : installer le projet

> 📖 **Définition** — Un **paquet installable** est un projet qui déclare, dans `pyproject.toml`, un **système de construction** (*build backend* : ici `uv_build`) capable de l'installer dans un environnement. Une fois installé, `import textstats` marche **de partout**, comme pour n'importe quelle bibliothèque. uv l'installe en mode **éditable** (*editable install*) : l'environnement pointe vers ton dossier `src/`, donc une modification du code est visible immédiatement, sans réinstaller.

> 📖 **Définition** — Le **layout `src/`** range le paquet dans un sous-dossier `src/` (`src/textstats/…`) au lieu de la racine. (uv y ajoute un fichier vide `py.typed`, qui annonce à mypy, §5, que le paquet fournit des annotations de type.) Effet voulu : depuis la racine, `import textstats` **échoue** tant que le projet n'est pas installé. Tes tests importent donc le paquet **installé**, exactement comme un utilisateur, et un oubli (un fichier non déclaré, une dépendance manquante) se voit tout de suite, au lieu de se voir chez le client.

`uv init --package` crée directement ce layout. Les imports s'écrivent alors en **absolu**, à partir du nom du paquet : `from textstats.core import word_frequencies`, que le fichier qui importe soit dans `src/`, dans `tests/` ou n'importe où.

### Le point d'entrée en ligne de commande

La section `[project.scripts]` de `pyproject.toml` crée une **commande** à l'installation :

```toml
[project.scripts]
textstats = "textstats.cli:main"
```

Cette ligne veut dire : « installe une commande `textstats` qui appelle la fonction `main` du module `textstats.cli` ». Si `main` renvoie un entier, il devient le code de sortie de la commande (§4).

> ⚠️ **Piège : « ça marche avec `python -m pytest`, pas avec `pytest` »** — C'est le symptôme d'un projet non installé dont un module traîne à la racine. Ne corrige pas en bricolant `sys.path` dans le code : installe le projet (`uv sync`), avec un layout `src/`.

*Exercices : P02.3, P02.14, P02.17.*

## §4 · Une vraie ligne de commande

**Pourquoi.** Un programme lancé par un serveur, un script ou un collègue n'a pas d'interface graphique : il reçoit des **arguments**, écrit ses résultats, et signale par un code s'il a réussi. Bien faire ces trois choses le rend utilisable par d'autres programmes.

### argparse

Quand tu tapes `textstats livre.txt --top 3`, le programme reçoit la liste des mots tapés après son nom, `["livre.txt", "--top", "3"]` (en Python : `sys.argv[1:]`, où `sys.argv[0]` est le nom du programme). `argparse`, dans la bibliothèque standard, transforme cette liste de textes en un objet aux attributs typés, et produit gratuitement l'aide et les messages d'erreur.

```python
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(
    prog="textstats", description="Most frequent words of a UTF-8 text file."
)
parser.add_argument("file", type=Path, help="path of a UTF-8 text file")  # positionnel
parser.add_argument("--top", type=int, default=10, help="number of words (default: 10)")
parser.add_argument("--json", action="store_true", help="print JSON instead of text")  # drapeau
args = parser.parse_args(["texte.txt", "--top", "3"])
print(args.file, args.top, args.json)  # texte.txt 3 False
```

| Élément | Signification |
|---|---|
| `"file"` (sans tiret) | argument **positionnel**, obligatoire |
| `"--top"` | **option**, facultative, avec une valeur par défaut |
| `type=int` | argparse convertit le texte et refuse ce qui n'est pas un entier |
| `action="store_true"` | **drapeau** : `True` s'il est présent, sinon `False` |
| `nargs="+"` | l'option accepte un ou plusieurs mots (`--exclude le et`) |

Pour une règle plus fine, on écrit sa propre **fonction de conversion** : elle reçoit le texte tapé, renvoie la valeur convertie, ou lève `argparse.ArgumentTypeError` avec un message ; on la passe en `type=`. Par exemple, pour une proportion entre 0 et 1 :

```python
def probability(text: str) -> float:
    """argparse type: a number between 0 and 1."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {value}")
    return value


parser = argparse.ArgumentParser(prog="split")
parser.add_argument("--test-size", type=probability, default=0.2)
```

(`from None` cache l'erreur d'origine de `float`, sans intérêt pour l'utilisateur.) Avec `--test-size 1.5`, argparse affiche (sortie réelle) :

```text
usage: split [-h] [--test-size TEST_SIZE]
split: error: argument --test-size: must be between 0 and 1, got 1.5
```

L'aide est générée elle aussi (sortie réelle de `textstats --help`) :

```text
usage: textstats [-h] [--top TOP] [--min-length MIN_LENGTH] [--json] file

Most frequent words of a UTF-8 text file.

positional arguments:
  file                  path of a UTF-8 text file

options:
  -h, --help            show this help message and exit
  --top TOP             number of words (default: 10)
  --min-length MIN_LENGTH
                        ignore shorter words (default: 1)
  --json                print JSON instead of text
```

### Codes de sortie, stdout et stderr

> 🔗 **Pont** — P01 §7 : un programme se termine avec un **code de sortie**, 0 pour un succès ; `echo $?` l'affiche.

Un programme a deux sorties texte : la **sortie standard** (*stdout*), pour les **résultats**, et la **sortie d'erreur** (*stderr*), pour les **messages** (erreurs, avertissements, progression). On les sépare parce qu'on veut souvent rediriger les résultats sans les mélanger aux messages : `textstats livre.txt --json > resultats.json` écrit le JSON dans le fichier, et les erreurs restent visibles à l'écran. En Python : `print(…)` va sur stdout, `print(…, file=sys.stderr)` sur stderr.

| Code | Convention |
|---|---|
| 0 | succès |
| 1 | erreur d'exécution (fichier absent, données invalides…) |
| 2 | mauvaise utilisation (arguments invalides) : c'est le code qu'utilise argparse |

⚠️ argparse ne **renvoie** pas ce code : quand les arguments sont invalides, il affiche l'usage et le message sur stderr, puis **termine le programme** en levant l'exception `SystemExit(2)` ; pour `--help`, il affiche l'aide et lève `SystemExit(0)`. Pratique dans un script, gênant dans une fonction qu'on veut tester.

D'où l'habitude d'écrire une fonction `main(argv=None) -> int` qui **renvoie** son code, au lieu de terminer le programme : elle se teste simplement (`assert main(["absent.txt"]) == 1`). Elle attrape le `SystemExit` d'argparse pour en renvoyer le code :

```python
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)  # argv=None: the real command-line arguments
    except SystemExit as exc:  # --help (code 0) or invalid arguments (code 2)
        return exc.code if isinstance(exc.code, int) else 2
    ...  # the real work; print errors with file=sys.stderr and return 1
    return 0
```

(`exc.code` est le code passé à `SystemExit` ; il peut en théorie être `None` ou un texte, d'où le `isinstance`, que mypy exige, §5.) Avec `argv=None`, `parser.parse_args(None)` lit les vrais arguments de la ligne de commande ; un test, lui, passe sa propre liste. C'est le contrat du kata P02.8.

Reste à transmettre ce code au système quand on lance le fichier comme un script. On ajoute en bas du fichier :

```python
if __name__ == "__main__":
    raise SystemExit(main())
```

> 📖 **Définition** — **`__name__`** est une variable que Python définit dans chaque module : elle vaut le nom du module (`"textstats"`) quand le fichier est **importé**, et `"__main__"` quand il est **lancé** directement (`python textstats.py …`). Le bloc `if __name__ == "__main__":` ne s'exécute donc que dans le second cas : importer le fichier dans un test ne lance pas le programme. `raise SystemExit(code)` termine le programme avec ce code de sortie (c'est ce que fait `sys.exit(code)`).

Dans un projet installé, la commande créée par `[project.scripts]` (§3) appelle `main()` et transmet son code de la même façon.

> 💡 **Variante : typer** — La bibliothèque **typer** construit la même interface à partir des annotations de type d'une fonction (`def main(file: Path, top: int = 10, json: bool = False)`). C'est plus court ; argparse a l'avantage d'être toujours disponible, sans dépendance. Les deux se rencontrent en entreprise.

*Exercices : P02.8.*

## §5 · La qualité automatique : ruff, mypy, pre-commit

**Pourquoi.** Relire soi-même chaque espace, chaque import inutilisé et chaque variable mal nommée est lent et peu fiable. Des outils le font en une fraction de seconde, de la même façon pour toute l'équipe, ce qui libère la revue de code pour les vraies questions (la logique, la conception).

### ruff : linter et formateur

> 📖 **Définition** — Un **linter** lit le code sans l'exécuter et signale les erreurs probables et les mauvaises pratiques (import inutilisé, variable jamais utilisée, comparaison douteuse). Un **formateur** réécrit la mise en page du code (espaces, retours à la ligne, guillemets) selon un style fixe : plus aucun débat sur la présentation.

**ruff** (Astral, comme uv) fait les deux. Chaque règle a un code : `E501` (ligne trop longue), `F401` (import inutilisé), `I001` (imports mal triés), `B006` (une liste comme valeur par défaut, le piège de workbookIA 0A §100.5.1)… La section `[tool.ruff.lint]` de `pyproject.toml` choisit les familles de règles (`E`, `F`, `I`, `B`…). Pour ignorer une règle sur une seule ligne, on y ajoute un commentaire `# noqa: F401` (les fichiers de départ des katas l'utilisent pour des imports dont tu auras besoin plus tard). Sorties réelles du lab (extraits : ruff affiche aussi la ligne fautive et une suggestion `help:`) :

```text
$ uv run ruff check .
E501 Line too long (102 > 100)
  --> src/textstats/core.py:16:101
Found 1 error.
$ uv run ruff format --check .
1 file would be reformatted, 5 files already formatted
$ uv run ruff format .
1 file reformatted, 5 files left unchanged
```

`ruff check --fix` corrige automatiquement ce qui peut l'être sans risque (trier les imports, retirer un import inutilisé). Une correction qui pourrait changer ce que fait le programme est dite **non sûre** (*unsafe fix*) : ruff ne l'applique qu'avec `--unsafe-fixes`, et mieux vaut la relire.

### Les types et mypy

> 🔗 **Pont** — workbookIA 0A §100.5.5 : les **annotations de type** (`def mean(values: list[float]) -> float`) documentent ce qu'une fonction attend et renvoie. Python ne les vérifie pas à l'exécution.

> 📖 **Définition** — Un **vérificateur de types** (*type checker*) lit les annotations et signale les incohérences **avant** l'exécution : un argument du mauvais type, une fonction qui peut renvoyer `None` alors qu'on attend un `int`.

**mypy** est le vérificateur de référence ; en mode **strict** (`[tool.mypy] strict = true` dans `pyproject.toml`), il exige des annotations partout. On le lance sur le dossier du code : `uv run mypy src`. Sortie réelle, sur un fichier qui appelle `word_frequencies(…, top="2")` :

```text
src/textstats/demo_types.py:3: error: Argument "top" to "word_frequencies" has incompatible type "str"; expected "int | None"  [arg-type]
Found 1 error in 1 file (checked 4 source files)
```

Sans mypy, ce bug n'apparaîtrait qu'à l'exécution, quand `top < 1` comparerait une chaîne à un entier.

> 🕰️ **Mise à jour** — D'autres vérificateurs montent en puissance : **pyright** (Microsoft, écrit en TypeScript, intégré à VS Code via l'extension Pylance), et deux vérificateurs écrits en Rust, beaucoup plus rapides, encore jeunes fin 2026 : **ty** (Astral, en bêta : 0.0.112 le 26 novembre) et **Pyrefly** (Meta). Le workbook utilise mypy, stable et le plus répandu ; les annotations que tu écris servent pour tous.

### pre-commit : les contrôles avant chaque commit

> 📖 **Définition** — Un **hook git** est un script que git lance automatiquement à un moment donné, par exemple juste avant d'enregistrer un commit. **pre-commit** est un outil qui gère ces hooks à partir d'un fichier `.pre-commit-config.yaml` : il télécharge les outils demandés (ruff, contrôles d'espaces, de YAML, de gros fichiers) et les lance sur les fichiers que tu t'apprêtes à commiter. Si un contrôle échoue, **le commit n'a pas lieu**.

Un extrait du fichier du lab (chaque `repo` est un dépôt d'outils, épinglé à une version par `rev` ; chaque `id`, un contrôle) :

```yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v6.0.0
    hooks:
      - id: trailing-whitespace     # remove spaces at the end of lines
      - id: check-added-large-files # refuse big files (data, model weights)
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.17.6
    hooks:
      - id: ruff-check
        args: [--fix]
      - id: ruff-format
```

Trois commandes à connaître :

| Commande | Ce qu'elle fait |
|---|---|
| `pre-commit install` | installe le hook dans le dépôt (dans `.git/hooks/`) ; **sans elle, rien ne se passe** au commit. Une fois par clone du dépôt |
| `pre-commit run --all-files` | lance les contrôles sur tous les fichiers suivis par git, sans commiter (à faire après l'installation) |
| `git commit …` | lance les contrôles sur les fichiers du commit seulement, puis commite s'ils passent |

Quand un hook corrige un fichier (espaces en fin de ligne, formatage), le commit est refusé avec `files were modified by this hook` : tu regardes la correction (`git diff`), tu refais `git add` et `git commit`. C'est voulu : rien n'est enregistré sans que tu l'aies vu.

> 🏭 **En entreprise** — Les mêmes contrôles tournent à trois endroits : dans l'éditeur (en direct), dans pre-commit (avant le commit) et dans la CI (pour tout le monde, impossible à contourner). Si l'un est désactivé chez un développeur, la CI le rattrape.

*Exercices : P02.4, P02.13.*

## §6 · Des tests qui protègent vraiment

> 🔗 **Pont** — workbookIA 0A §100.11.3 : un test est une fonction `test_…` ; `assert`, `pytest.approx`, `pytest.raises` et `@pytest.mark.parametrize`. Ici, les outils qui rendent les tests de tout un projet efficaces.

### Les fixtures

> 📖 **Définition** — Une **fixture** est une fonction qui prépare quelque chose dont un test a besoin (un fichier, un objet, un état propre) ; le test la reçoit simplement en la nommant comme paramètre. pytest l'appelle avant le test, et la nettoie après.

pytest fournit des fixtures prêtes à l'emploi :

| Fixture | Ce qu'elle donne |
|---|---|
| `tmp_path` | un dossier temporaire neuf (un `Path`), supprimé plus tard : pour écrire des fichiers de test sans salir le projet |
| `capsys` | la capture de stdout et stderr : `capsys.readouterr().out` contient ce que le code a affiché |
| `monkeypatch` | modifier temporairement l'environnement (`monkeypatch.setenv("VAR", "1")`) ou un attribut ; tout est rétabli à la fin du test |
| `caplog` | la capture des messages de `logging` |

On écrit les siennes avec `@pytest.fixture`, et une fixture peut en utiliser une autre :

```python
@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "texte.txt"
    path.write_text("le chat et le chien et le rat", encoding="utf-8")
    return path


def test_text_output(sample, capsys):
    assert main([str(sample), "--top", "2"]) == 0
    assert capsys.readouterr().out == "le\t3\net\t2\n"
```

### Les tests paramétrés, avec des noms lisibles

`pytest.param(…, id="…")` nomme chaque cas : en cas d'échec, tu sais immédiatement lequel (sortie réelle de `pytest -v`, pour *verbose* : une ligne par test) :

```python
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("Le chat", ["le", "chat"], id="majuscules"),
        pytest.param("L'été 2026", ["l", "été", "2026"], id="accents-et-chiffres"),
        pytest.param("", [], id="texte-vide"),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected
```

```text
test_demo.py::test_tokenize[majuscules] PASSED                           [ 33%]
test_demo.py::test_tokenize[accents-et-chiffres] PASSED                  [ 66%]
test_demo.py::test_tokenize[texte-vide] PASSED                           [100%]
```

Les **marqueurs** (*markers*) étiquettent des tests : `@pytest.mark.skipif(condition, reason="…")` saute un test sous condition ; un marqueur `slow` déclaré dans la configuration permet `pytest -m "not slow"`.

### La couverture

> 📖 **Définition** — La **couverture** (*coverage*) mesure les lignes du code exécutées au moins une fois pendant les tests. Avec **pytest-cov** (`--cov=textstats --cov-report=term-missing`), pytest affiche un tableau par fichier, et la colonne `Missing` donne les lignes jamais exécutées.

> ⚠️ **Piège : 100 % de couverture, zéro garantie** — Une ligne exécutée n'est pas une ligne **vérifiée** : un test sans `assert` « couvre » du code sans rien tester. La couverture sert à trouver ce qui n'est **pas** testé (une branche d'erreur, un cas oublié), pas à prouver que tout est juste.

### Choisir ses cas de test

Quelques cas bien choisis valent mieux que cent cas semblables :
- **Les classes d'équivalence** : regroupe les entrées qui devraient se comporter pareil (un mot en minuscules, un mot en majuscules, un mot accentué) et prends **un** représentant de chaque groupe.
- **Les cas limites** : vide, un seul élément, valeurs égales, la plus petite et la plus grande valeur permises, juste en dehors (0 pour « au moins 1 »).
- **Une règle, un cas** : chaque phrase de la spécification mérite au moins un cas qui échouerait si elle était mal codée.
- **Les erreurs** : ce qui doit lever une exception, et avec quel message.

> 💡 **Le test du mutant** — Un bon jeu de tests doit **échouer** sur toute version légèrement fausse du code. C'est l'idée du *mutation testing* : on fabrique des copies du code avec un petit bug chacune (un `<` à la place d'un `<=`, une ligne supprimée) et on vérifie que les tests les attrapent. Le kata P02.9 te met dans ce rôle, et les tests du workbook sont eux-mêmes vérifiés ainsi : chacun doit échouer sur les fichiers de départ.

*Exercices : P02.5, P02.7, P02.9, P02.13.*

## §7 · Journaliser et configurer

### `logging` plutôt que `print`

**Pourquoi.** Des `print` semés dans le code ne disent ni **quand**, ni **où**, ni **à quel point** c'est grave ; on ne peut pas les éteindre sans modifier le code ; et ils se mélangent aux résultats sur stdout.

> 📖 **Définition** — Le module **`logging`** envoie des **messages de journal** avec un **niveau** (`DEBUG` < `INFO` < `WARNING` < `ERROR` < `CRITICAL`). Un **logger** (un par module, nommé `logging.getLogger(__name__)`) produit les messages ; un **handler** décide où ils vont (stderr, un fichier) ; un **formatter**, de quoi ils ont l'air. On règle le niveau à un seul endroit : tout ce qui est en dessous est ignoré.

Un exemple minimal, qui configure tout à la main :

```python
import logging
import sys

log = logging.getLogger("textstats.cli")  # the logger: always the same object for one name
handler = logging.StreamHandler(sys.stderr)  # the handler: write to stderr
fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"  # the formatter: time, level, name
handler.setFormatter(logging.Formatter(fmt, "%H:%M:%S"))
log.addHandler(handler)
log.setLevel("INFO")  # the level: DEBUG messages are ignored

log.debug("not shown: below INFO")
log.info("reading %s", "texte.txt")
log.warning("file is empty")
```

Sortie réelle :

```text
00:13:23 INFO textstats.cli: reading texte.txt
00:13:23 WARNING textstats.cli: file is empty
```

Le message `DEBUG` n'apparaît pas : il est sous le niveau choisi. En production, on passe à `WARNING` pour n'avoir que l'important ; pour déboguer, à `DEBUG`, sans toucher au code.

> ⚠️ **Piège : les messages en double** — Configurer deux fois le même logger lui ajoute un deuxième handler : chaque message s'affiche deux fois. Et un logger transmet aussi ses messages à son parent (`propagate`), qui peut les afficher à son tour. Le kata P02.10 traite les deux.

Bonne pratique : écrire `log.info("reading %s", path)` (les valeurs en arguments) plutôt qu'une f-string : le texte n'est construit que si le message est réellement écrit.

### La configuration par l'environnement

> 🔗 **Pont** — P01 §7 : une **variable d'environnement** est une valeur nommée que les programmes lancés depuis un terminal peuvent lire (`$HOME`, `$PATH`).

**Pourquoi.** Le même code tourne sur ta VM, dans la CI et sur un serveur, avec des réglages différents (dossier des données, niveau de journal, adresse d'une base de données, mot de passe). Ces réglages ne doivent pas être écrits dans le code : on les lit dans l'**environnement**. C'est une règle centrale des applications modernes (la méthode dite *twelve-factor app*).

En Python, `os.environ` est un dictionnaire des variables d'environnement : `os.environ.get("TEXTSTATS_BATCH_SIZE", "32")` renvoie la valeur, ou la valeur par défaut. Tout y est du **texte** : il faut convertir (`int(…)`) et **valider tôt**, au démarrage, avec un message qui nomme la variable fautive. Mieux vaut un programme qui refuse de démarrer avec `TEXTSTATS_BATCH_SIZE must be an integer >= 1, got 'abc'` qu'un programme qui plante au milieu de la nuit, trois heures plus tard.

> ⚠️ **Piège : les secrets dans git** — Mots de passe, clés d'API et jetons ne s'écrivent **jamais** dans le code ni dans un fichier versionné. On les met dans des variables d'environnement, souvent chargées depuis un fichier `.env` qui figure dans `.gitignore` (workbookIA 0A §100.11.1 : un secret commité reste dans l'historique, même supprimé ensuite). Un secret commité est donc à considérer comme volé : il faut le **révoquer** (l'annuler sur le site du service) et en créer un nouveau.

*Exercices : P02.10, P02.11.*

## §8 · git en équipe

> 🔗 **Pont** — workbookIA 0A §100.11.1 et §100.11.2 : commits, `push` et `pull`, `.gitignore`, branches (`git switch -c`, `git merge`).

### Le flux de travail par branches

En équipe, personne ne travaille directement sur `main` : `main` doit toujours marcher. Chaque changement suit le même chemin :

(`git push -u origin feature/x` envoie la branche sur GitHub, le dépôt distant nommé `origin`, et retient le lien avec `-u` : ensuite, `git push` suffit.)

```mermaid
flowchart LR
    A["git switch -c feature/x<br/>(une branche)"] --> B["commits"]
    B --> C["git push -u origin feature/x"]
    C --> D["pull request sur GitHub"]
    D --> E{"CI verte<br/>et revue approuvée ?"}
    E -- non --> B
    E -- oui --> F["fusion dans main"]
    F --> G["git switch main && git pull"]
```

> 📖 **Définition** — Une **pull request** (PR, *demande de fusion* ; GitLab dit *merge request*) est une page GitHub qui propose de fusionner une branche dans une autre. Elle montre les modifications ligne par ligne, lance la CI, et permet aux collègues de commenter, de demander des changements ou d'**approuver**.

### La revue de code

Relire le code d'un collègue (ou le sien, avec un regard neuf) est l'une des pratiques les plus efficaces pour trouver des bugs et diffuser les bonnes idées. Les questions à se poser :
- **Le but** : la PR fait-elle ce que dit sa description ? Une PR, un sujet (une PR qui fait trois choses est difficile à relire).
- **La justesse** : cas limites, erreurs, valeurs par défaut ; les tests couvrent-ils le nouveau comportement ?
- **La lisibilité** : noms clairs, fonctions courtes, pas de code mort.
- **Les risques** : secret, fichier lourd, dépendance ajoutée sans raison, changement de comportement non annoncé.

On commente le code, pas la personne : « que se passe-t-il si `exclude` contient des majuscules ? » plutôt que « c'est faux ».

### Fusion (merge) ou rebase

Quand deux branches ont avancé chacune de leur côté, il y a deux façons de les réunir. Les graphes réels de l'étape F du lab :

```text
merge :                                         rebase :
*   93f4b51 Merge branch 'lr-tuning'            * fb0f38f Lower the learning rate to 0.003
|\                                              * 817d77a Use learning rate 0.001 and 20 epochs
| * 53acfdc Lower the learning rate to 0.003    * ff6d60f Add the training configuration
* | d6994ac Use learning rate 0.001 and 20 epochs
|/
* ab80e11 Add the training configuration
```

> 📖 **Définition** — **`git merge`** réunit deux branches en créant un **commit de fusion**, qui a deux parents : l'histoire réelle est conservée, avec ses embranchements. **`git rebase main`** (lancé depuis une branche) **rejoue** les commits de la branche, un par un, par-dessus le dernier commit de `main` : l'histoire devient une ligne droite, mais les commits rejoués sont de **nouveaux** commits (leurs identifiants changent).

> ⚠️ **La règle d'or du rebase** — Ne rebase jamais une branche que d'autres personnes ont déjà récupérée : tu réécrirais une histoire qu'ils ont chez eux, et leurs prochains `pull` deviendraient un casse-tête. Rebaser **ta** branche, pas encore partagée ou seulement à toi, pour la remettre à jour avant une PR, est une pratique courante.

Sur GitHub, le bouton de fusion d'une PR propose trois options : **Create a merge commit** (merge), **Squash and merge** (tous les commits de la branche deviennent un seul commit sur `main` : historique propre, une PR = un commit) et **Rebase and merge**.

### Les conflits

Git fusionne seul les modifications qui touchent des lignes différentes. Quand **la même ligne** a été modifiée des deux côtés, il ne peut pas deviner : c'est un **conflit**. Il s'arrête et marque l'endroit dans le fichier (`HEAD` désigne le commit où tu te trouves : pendant un merge, le dernier commit de ta branche) :

```text
<<<<<<< HEAD
learning_rate: 0.001        ← ta version (la branche où tu es)
=======
learning_rate: 0.003        ← la version qui arrive
>>>>>>> lr-tuning
```

Résoudre, c'est **décider** : garder l'une, l'autre, ou un mélange des deux ; supprimer les trois lignes de marqueurs ; puis `git add fichier` (« résolu ») et `git commit` (pour un merge) ou `git rebase --continue` (pour un rebase). `git merge --abort` ou `git rebase --abort` annule tout et revient à l'état d'avant.

> ⚠️ **Piège : pendant un rebase, les côtés sont inversés** — Un rebase rejoue tes commits **par-dessus** l'autre branche : `HEAD` est alors l'autre branche, et la « version qui arrive » est **ton** commit. Sortie réelle, pendant `git rebase main` lancé depuis `lr-tuning` (lab, étape F3) :
>
> ```text
> <<<<<<< HEAD
> learning_rate: 0.001
> =======
> learning_rate: 0.003
> >>>>>>> c51e6a3 (Lower the learning rate to 0.003 (best validation loss))
> ```
>
> La valeur 0.001 (celle de `main`) est dans le bloc `HEAD`, bien que tu sois « sur » `lr-tuning`. Dans VS Code, **Accept Current** garderait donc 0.001. Lis les valeurs, pas les étiquettes.

> ⚠️ **Piège : résoudre sans comprendre** — Un conflit n'est pas une erreur technique à faire taire : c'est deux décisions contradictoires. Dans le lab, garder 0,001 « parce que c'est sur `main` » serait une erreur : le message du commit de `lr-tuning` dit pourquoi 0,003 est meilleur. En équipe, quand ce n'est pas clair, on demande à l'auteur de l'autre modification.

### Ce qui va dans git, et ce qui n'y va jamais

| Dans git | Jamais dans git (`.gitignore`) |
|---|---|
| le code, les tests, la documentation | `.venv/`, `__pycache__/`, les caches des outils, `.coverage` |
| `pyproject.toml`, `uv.lock`, `.python-version` | les données lourdes et les poids de modèles (stockage à part : modules P04 et P05) |
| les fichiers de configuration des outils et de la CI | les secrets : `.env`, clés, jetons |

Un **tag** marque un commit précis d'un nom durable, en général une version : `git tag v0.1.0` puis `git push --tags`.

> 🏭 **En entreprise** — « Merge ou rebase ? » est une question d'entretien classique (P02.18). Il n'y a pas de bonne réponse unique : chaque équipe choisit sa convention (souvent : rebase de sa branche avant la PR, puis squash à la fusion). Ce qu'on attend de toi, c'est de connaître la différence et la règle d'or.

*Exercices : P02.6, P02.15, P02.16, P02.18.*

## §9 · L'intégration continue avec GitHub Actions

> 📖 **Définition** — L'**intégration continue** (CI, *continuous integration*) consiste à installer le projet et à lancer automatiquement ses contrôles et ses tests **à chaque modification poussée**, sur une machine neuve. Si quelque chose casse, l'équipe le sait en quelques minutes, et la PR affiche une croix rouge au lieu d'une coche verte.

**GitHub Actions** est le système de CI intégré à GitHub. Son vocabulaire :

| Terme | Signification |
|---|---|
| **workflow** | un fichier YAML dans `.github/workflows/`, qui décrit une automatisation |
| **événement** (`on:`) | ce qui déclenche le workflow : `push` sur une branche, `pull_request`… |
| **job** | un ensemble d'étapes qui tourne sur une même machine |
| **runner** | la machine qui exécute le job (`runs-on: ubuntu-latest` : une machine neuve prêtée par GitHub) |
| **step** | une étape : une commande (`run:`) ou une **action** toute faite (`uses:`) |
| **action** | un module réutilisable : `actions/checkout` (récupère le code), `astral-sh/setup-uv` (installe uv et Python) |
| **matrice** (`strategy.matrix`) | lance le même job avec plusieurs valeurs (plusieurs versions de Python) |

Un workflow minimal, commenté (il lance les tests à chaque push sur `main`, avec une seule version de Python) :

```yaml
name: tests                      # the name shown in the Actions tab

on:                              # the events that start the workflow
  push:
    branches: [main]

jobs:
  test:                          # one job, named "test"
    runs-on: ubuntu-latest       # on a new Ubuntu machine lent by GitHub
    steps:
      - uses: actions/checkout@v7        # get the code of the repository
      - uses: astral-sh/setup-uv@v10.4.0 # install uv (and Python)
        with:
          python-version: "3.13"
      - run: uv run pytest               # a command, as in your terminal
```

`with:` passe des paramètres à une action. Dans une matrice (`strategy: matrix: python-version: […]`), on écrit `${{ matrix.python-version }}` à la place de `"3.13"` : GitHub remplace cette expression par chaque valeur de la matrice, une par job.

Le workflow du lab (le kata P02.12, corrigé) suit exactement les gestes que tu fais à la main : récupérer le code, installer uv, `uv sync --locked`, `ruff check`, `ruff format --check`, `pytest`. `--locked` fait échouer la CI si tu as oublié de commiter `uv.lock` après avoir changé les dépendances : sans lui, la CI testerait d'autres versions que les tiennes.

> 📖 **Définition** — Un **cache** de CI conserve des fichiers d'un passage à l'autre (ici, les paquets téléchargés par uv), pour ne pas tout retélécharger à chaque push. setup-uv l'active tout seul sur les runners de GitHub (option `enable-cache`, qui vaut `auto` par défaut) ; la clé du cache est calculée à partir de `uv.lock` : quand les dépendances changent, un nouveau cache est créé. Au tout premier passage, le message `No GitHub Actions cache found` est donc normal.

> 📖 **Épingler une action** — Le texte après `@` choisit la version de l'action. `actions/checkout@v7` désigne une **étiquette mobile** : les mainteneurs la déplacent à chaque correctif de la version 7 (7.0.0 le 18 juin 2026, puis 7.0.1). `astral-sh/setup-uv@v10.4.0` désigne une version **fixe**. Une action exécute du code dans ta CI, avec accès à ton dépôt : si son étiquette mobile était déplacée vers du code malveillant, ta CI l'exécuterait au passage suivant. Les projets exigeants épinglent donc chaque action à une version fixe, voire à l'**empreinte du commit** (`@cec2083…`, impossible à déplacer).

> 🕰️ **Mise à jour** — Pour cette raison, setup-uv ne publie plus d'étiquettes mobiles depuis sa version 8 (mars 2026) : `@v7` marche encore, mais reste bloqué sur une version ancienne ; il faut écrire la version complète (10.4.0 fin novembre 2026). Un tutoriel qui utilise `actions/checkout@v3` ou `@v4` fonctionne souvent encore, mais avec des avertissements.

> ⚠️ **Piège : le YAML qui lit 3.10 comme 3.1** — En YAML, `3.10` écrit sans guillemets est un **nombre**, qui vaut 3,1. Une matrice `python-version: [3.10, 3.11]` demande donc Python 3.1… et la CI échoue avec un message déroutant. Écris toujours les versions entre guillemets : `["3.13", "3.14"]`. (Autre bizarrerie du YAML : la clé `on` peut être lue comme le booléen « vrai » par certains outils ; GitHub, lui, la comprend correctement.)

> ⚠️ **Piège : une version de la matrice refusée par le projet** — La matrice ne peut demander que des versions permises par `requires-python` (dans `pyproject.toml`). Avec `>=3.13`, un job en Python 3.12 échoue dès l'installation (sortie réelle) : `error: The requested interpreter resolved to Python 3.12.3, which is incompatible with the project's Python requirement: >=3.13`. On teste en général la version minimale annoncée et une plus récente (ici 3.13 et 3.14).

**Lire un échec.** Dans l'onglet **Actions**, clique sur le workflow rouge, puis sur le job, puis sur l'étape marquée ❌ : son journal est exactement ce que tu verrais dans ton terminal. Reproduis la commande en local, corrige, pousse : la CI repart.

> ⚠️ **Piège : un runner auto-hébergé sur un dépôt public** — On peut brancher sa propre machine comme runner (pour un GPU, des données internes). Sur un dépôt public, n'importe qui peut ouvrir une PR, donc faire exécuter son code sur ta machine. À réserver aux dépôts **privés** (lab, étape G facultative).

*Exercices : P02.12, P02.13, P02.19.*

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause | Remède |
|---|---|---|
| `ModuleNotFoundError` alors que la bibliothèque est installée | installée dans un autre environnement | `uv add` et `uv run` ; vérifier `sys.prefix` |
| « ça marche avec `python -m pytest`, pas avec `pytest` » | module à la racine, projet non installé | layout `src/` et `uv sync` |
| Le projet n'est pas en Python 3.13 | `uv init` sans `--python` : uv prend le premier Python trouvé, ou télécharge 3.15 | `uv init --python 3.13`, ou `uv python pin 3.13` |
| Un job de la CI échoue dès `uv sync` (`incompatible with the project's Python requirement`) | version de la matrice refusée par `requires-python` | une matrice dans les versions permises (ici 3.13 et 3.14) |
| La CI échoue sur `uv sync --locked` | `uv.lock` pas commité ou pas à jour | `uv lock`, puis `git add uv.lock` |
| Le commit est refusé, `files were modified by this hook` | pre-commit a corrigé un fichier | regarder `git diff`, `git add`, recommencer le commit |
| Chaque message de journal apparaît deux fois | logger configuré deux fois, ou propagation au parent | un seul handler, `propagate = False` (kata P02.10) |
| `python-version: 3.1` dans les journaux de la CI | `3.10` sans guillemets en YAML | `"3.10"` |
| Des marqueurs `<<<<<<<` restent dans un fichier commité | conflit mal résolu | relire le fichier, supprimer les marqueurs ; `git diff --check` les signale |
| Un mot de passe a été commité | secret dans le code | le révoquer, le remplacer, le mettre dans l'environnement ; `.env` dans `.gitignore` |

## Auto-évaluation

- [ ] Je sais créer un projet avec uv, ajouter une dépendance et expliquer la différence entre `pyproject.toml` et `uv.lock`.
- [ ] Je sais expliquer pourquoi un import marche ou échoue, et ce qu'apporte le layout `src/`.
- [ ] Je sais écrire une ligne de commande avec argparse, avec des codes de sortie et des messages sur stderr.
- [ ] Je sais lancer ruff, mypy et pytest avec la couverture, et lire leurs résultats.
- [ ] Je sais écrire une fixture et un test paramétré, et choisir des cas qui attrapent les bugs.
- [ ] Je sais configurer `logging` et lire une configuration validée dans l'environnement.
- [ ] Je sais ouvrir une pull request, faire une revue, et expliquer merge, rebase et squash.
- [ ] Je sais résoudre un conflit, et lire le journal d'une CI en échec.

## Pour aller plus loin

- [Documentation de uv](https://docs.astral.sh/uv/) (en anglais), en particulier *Working on projects*.
- [Documentation de ruff](https://docs.astral.sh/ruff/) (en anglais) : la liste des règles, avec un exemple pour chacune.
- [Documentation de pytest](https://docs.pytest.org/) (en anglais) : *How to use fixtures*, *How to parametrize*.
- [Pro Git](https://git-scm.com/book/fr/v2) (en français) : chapitre 3, « Les branches avec Git ».
- [Documentation de GitHub Actions](https://docs.github.com/fr/actions) (en partie en français).
- [The Twelve-Factor App](https://12factor.net/fr/) (en français) : la configuration par l'environnement et dix autres règles des applications modernes.
