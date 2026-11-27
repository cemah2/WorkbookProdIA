# P02 · Python et git de pro — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P02_python_git/06_mes_reponses.md` (créée par `python tools/start_module.py P02`, étape A0 du lab), et le code des katas dans `mon_travail/P02_python_git/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`.
> **Ordre conseillé** : les questions P02.1 à P02.6 au fil de la lecture de la fiche ; les katas P02.7 à P02.12 ensuite (le lab réutilise leur code) ; le lab (P02.13 à P02.16) ; les entretiens (P02.17 à P02.19) à la fin.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P02.1 | Bornes et verrou | 🧠 | ★ | 8 min |
| P02.2 | Quel environnement, quelle commande ? | 🧠 | ★★ | 8 min |
| P02.3 | Pourquoi cet import échoue-t-il ? | 🧠 | ★★ | 10 min |
| P02.4 | Lire ruff et mypy | 🧠 | ★★ | 10 min |
| P02.5 | Choisir ses cas de test | 🧠 | ★★ | 10 min |
| P02.6 | Merge, rebase, squash et conflits | 🧠 | ★★ | 10 min |
| P02.7 | Les fréquences des mots | 🔨 | ★★ | 25 min |
| P02.8 | La ligne de commande `textstats` | 🔨 | ★★ | 30 min |
| P02.9 | Des cas de test qui attrapent les bugs | 🔨 | ★★ | 25 min |
| P02.10 | Un logger bien configuré | 🔨 | ★★ | 20 min |
| P02.11 | La configuration par l'environnement | 🔨 | ★★ | 25 min |
| P02.12 | La CI rouge | 🐛 | ★★ | 15 min |
| P02.13 | Un projet type, avec une CI verte | 🧪 | ★★ | 2 h 10 |
| P02.14 | L'import qui ne marche qu'à la racine | 🐛 | ★★ | 30 min |
| P02.15 | Une pull request et sa revue | 🧪 | ★★ | 45 min |
| P02.16 | Résoudre un conflit | 🧪 | ★ | 30 min |
| P02.17 | « Comment organisez-vous un projet Python ? » | 💼 | ★★ | 10 min |
| P02.18 | « Merge ou rebase ? » | 💼 | ★ | 5 min |
| P02.19 | « Tout passe chez moi, mais la CI est rouge » | 💼 | ★★ | 10 min |

---

## 🧠 Compréhension

### P02.1 — Bornes et verrou 🧠 ★ ⏱️ 8 min
*P02 §2*

Le `pyproject.toml` d'un projet contient `dependencies = ["pandas>=2.2"]`, et son `uv.lock` contient `pandas` en version `2.2.3`. Imagine qu'une version 3.1.0 de pandas vient de sortir.

a) Un collègue clone le dépôt et lance `uv sync`. Quelle version de pandas obtient-il ? Pourquoi ?
b) Tu lances `uv lock --upgrade`. Que se passe-t-il, et que dois-tu faire avant de commiter le résultat ?
c) Parmi ces fichiers et dossiers, lesquels versionnes-tu dans git : `pyproject.toml`, `uv.lock`, `.python-version`, `.venv/`, `__pycache__/`, `.coverage`, `.env` ?
d) Vrai ou faux : `uv add requests` modifie `pyproject.toml` **et** `uv.lock`.
e) Pourquoi la CI lance-t-elle `uv sync --locked` plutôt que `uv sync` ?

### P02.2 — Quel environnement, quelle commande ? 🧠 ★★ ⏱️ 8 min
*P02 §2*

a) Dans un terminal où l'environnement du workbook (`~/WorkbookProdIA/.venv`) est activé, tu tapes `uv pip install requests` (P01 §10). Puis, dans le dossier de ton projet `textstats`, `uv run python -c "import requests"` répond `ModuleNotFoundError: No module named 'requests'`. Pourquoi ? Quelle commande aurait-il fallu ?
b) Associe chaque besoin à une commande : `uv sync`, `uv add --dev pytest`, `uv run pytest`, `uv init --lib nom`, `uv remove requests`.
   1. Ajouter pytest, qui ne sert qu'aux tests.
   2. Après un `git pull`, `uv.lock` a changé : ton `.venv/` doit correspondre exactement au nouveau verrou.
   3. Lancer les tests du projet.
   4. Créer une bibliothèque, sans commande à lancer.
   5. Ne plus dépendre de `requests`.
c) Quelle commande affiche le dossier de l'installation de Python qui exécute ton code ?
d) Vrai ou faux : il faut activer l'environnement (`source .venv/bin/activate`) avant `uv run`.
e) Donne deux raisons de ne pas versionner `.venv/`.

### P02.3 — Pourquoi cet import échoue-t-il ? 🧠 ★★ ⏱️ 10 min
*P02 §3*

Un projet a cette structure ; `scripts/run.py` et `tests/test_helpers.py` commencent tous deux par `import helpers`.

```text
proj/
├── helpers.py
├── scripts/run.py
└── tests/test_helpers.py
```

Pour chaque commande, lancée depuis `proj/` sauf mention contraire, `import helpers` réussit-il ? Justifie avec le premier dossier de `sys.path`.

a) `python scripts/run.py`
b) `python -m pytest`
c) `pytest`
d) `cd tests && python -m pytest`
e) Le projet passe au layout `src/` (`src/helpers/__init__.py`) et devient installable ; tu lances `uv sync`. Depuis n'importe quel dossier, avec l'environnement du projet, `import helpers` réussit-il ?
f) Le layout `src/` fait **exprès** échouer `import helpers` depuis la racine tant que le projet n'est pas installé. Quel est l'intérêt ?

### P02.4 — Lire ruff et mypy 🧠 ★★ ⏱️ 10 min
*P02 §5 (et workbookIA 0A §100.5.1)*

Voici un fichier `stats.py` :

```python
import os
import json


def mean(values: list[float]) -> float:
    if len(values) == 0:
        return None
    return sum(values) / len(values)


def add_item(item, items=[]):
    items.append(item)
    return items
```

Et ce que répondent ruff (règles `E, F, W, I, B, UP` ; `--output-format concise` : une ligne par problème) et mypy en mode strict (sorties réelles) :

```text
$ ruff check --output-format concise stats.py
stats.py:1:1: I001 [*] Import block is un-sorted or un-formatted
stats.py:1:8: F401 [*] `os` imported but unused
stats.py:2:8: F401 [*] `json` imported but unused
stats.py:11:26: B006 Do not use mutable data structures for argument defaults
Found 4 errors.
[*] 3 fixable with `--fix` (1 unsafe fix available with `--fix --unsafe-fixes`).
$ mypy stats.py
stats.py:7: error: Incompatible return value type (got "None", expected "float")  [return-value]
stats.py:11: error: Function is missing a type annotation  [no-untyped-def]
Found 2 errors in 1 file (checked 1 source file)
```

a) Explique chaque message en une phrase. Que signifie `stats.py:11:26` ?
b) Parmi ces six messages, lesquels signalent un **vrai bug** (un résultat faux à l'exécution), et lesquels une question de propreté ? Pour B006, prédis ce qu'affichent `print(add_item(1))` puis `print(add_item(2))`.
c) Que corrigera `ruff check --fix` ? Pourquoi ne corrige-t-il pas B006 sans `--unsafe-fixes` ?
d) Propose deux corrections différentes de `mean` pour satisfaire mypy, et dis laquelle tu préfères.
e) Vrai ou faux : à chaque commit, pre-commit lance ses contrôles sur **tous** les fichiers du dépôt.

### P02.5 — Choisir ses cas de test 🧠 ★★ ⏱️ 10 min
*P02 §6*

Spécification : `clip_percent(x: float) -> float` renvoie `x` ramené dans l'intervalle [0, 100] (une valeur négative devient 0, une valeur au-dessus de 100 devient 100) ; elle lève `ValueError` si `x` est NaN (*not a number*, la valeur `float("nan")`).

a) Propose le plus petit jeu de cas (entrée, résultat attendu) qui teste chaque règle et chaque limite. Pour chacun, dis ce qu'il vérifie.
b) Un collègue a écrit cinquante tests, avec `x` = 1, 2, …, 50. Que penses-tu de son jeu de tests ? Sa couverture sera-t-elle de 100 % ?
c) Écris le décorateur `@pytest.mark.parametrize` (avec des `id` lisibles) pour trois de tes cas, et le corps du test.
d) Quelle fixture de pytest utiliser pour : (1) écrire un fichier temporaire ; (2) vérifier ce qu'une fonction affiche ; (3) définir une variable d'environnement le temps d'un test ; (4) vérifier un message de `logging` ?
e) Un test appelle `clip_percent(42)` sans aucun `assert`. Compte-t-il dans la couverture ? Que vérifie-t-il ?

### P02.6 — Merge, rebase, squash et conflits 🧠 ★★ ⏱️ 10 min
*P02 §8*

L'historique de `main` est A → B → C ; ta branche `feature` est partie de B et contient D → E.

a) Décris (ou dessine) l'historique après `git switch main && git merge feature`, puis, dans un autre scénario, après `git switch feature && git rebase main`. Quels commits ont de nouveaux identifiants ?
b) Une collègue a récupéré ta branche `feature` hier pour la tester. Aujourd'hui, tu la rebases sur `main` et tu la pousses en force (`git push --force`). Quel problème crées-tu ?
c) Une pull request contient 7 commits. Combien de commits ajoute-t-elle à `main` avec **Squash and merge** ?
d) `git merge lr-tuning` répond `CONFLICT (content): Merge conflict in config.yaml`. Liste les étapes pour terminer la fusion. Et pour tout annuler ?
e) Vrai ou faux : si deux branches modifient le même fichier, leur fusion produit forcément un conflit.
f) Tu as commité un fichier `.env` contenant une clé d'API, puis tu l'as supprimé au commit suivant et ajouté au `.gitignore`. Le problème est-il réglé ?

---

## 🔨 Katas (après le chapitre 0A et le module P00)

Les katas sont dans `mon_travail/P02_python_git/katas/`. Pour chacun : lis la docstring (le contrat), écris le code, puis lance :

```bash
python -m pytest modules/P02_python_git -q
```

Pour ne lancer que les tests d'un kata, donne le fichier de tests : `python -m pytest modules/P02_python_git/tests/test_textstats.py -q` (de même `test_slug_cases.py`, `test_logs.py`, `test_settings.py`, `test_ci.py`).

### P02.7 — Les fréquences des mots 🔨 ★★ ⏱️ 25 min
*P02 §1 et §6 · `katas/textstats.py`*

Écris `word_frequencies(text, top=None, min_length=1)`, qui compte les mots d'un texte (découpés par la fonction fournie `tokenize`) et renvoie la liste des couples `(mot, nombre)`, du plus fréquent au moins fréquent, les égalités dans l'ordre alphabétique. Les arguments invalides lèvent `ValueError`. `collections.Counter` (workbookIA 0A) fait l'essentiel du comptage ; le tri à deux critères tient en une ligne avec une clé `key=lambda …`.

Un des tests compare ton résultat à un comptage indépendant sur un texte aléatoire.

### P02.8 — La ligne de commande `textstats` 🔨 ★★ ⏱️ 30 min
*P02 §4 · `katas/textstats.py`*

Écris `build_parser()` et `main(argv=None)` : un argument positionnel (le fichier), les options `--top`, `--min-length` et `--json`, une sortie texte (`mot<TAB>nombre`, `<TAB>` étant une tabulation, `\t` en Python) ou JSON, un message sur stderr et le code 1 si le fichier n'existe pas, le code 2 pour des arguments invalides (`--top 0`, `--top abc`, `--min-length 0`), 0 pour `--help`. Le cours §4 montre une fonction de conversion et la capture du `SystemExit` d'argparse. Le contrat détaillé est dans les docstrings.

Pour l'essayer à la main : `python mon_travail/P02_python_git/katas/textstats.py un_fichier.txt --top 5`, puis `echo $?` pour voir le code de sortie (le bloc `if __name__ == "__main__":` en bas du fichier, P02 §4, appelle `main`). Le lab (P02.13) en fera une vraie commande, `textstats`.

### P02.9 — Des cas de test qui attrapent les bugs 🔨 ★★ ⏱️ 25 min
*P02 §6 · `katas/slug_cases.py`*

Cette fois, tu n'écris pas le code : tu écris **les cas de test**. Une fonction `slugify` transforme un titre en identifiant pour une adresse web (`"Été à Noël"` → `"ete-a-noel"`), selon quatre règles décrites dans la docstring. Écris `slugify_cases()`, qui renvoie une liste de couples `(texte, slug attendu)`.

Les tests vérifient que tes cas sont **justes** (une `slugify` correcte les passe tous) et **suffisants** : six versions boguées de `slugify` (des « mutants », P02 §6) sont cachées dans les tests, et chacune doit échouer sur au moins un de tes cas. Le message d'un ❌ décrit le bug que tes cas laissent passer.

### P02.10 — Un logger bien configuré 🔨 ★★ ⏱️ 20 min
*P02 §7 · `katas/logs.py`*

Écris `get_logger(name, level="INFO", stream=None)`, qui renvoie le logger `name` configuré pour écrire des lignes au format `FORMAT` sur `stream` (stderr par défaut), au niveau demandé. L'appeler deux fois ne doit pas dupliquer les messages, et les messages ne doivent pas remonter au logger parent.

### P02.11 — La configuration par l'environnement 🔨 ★★ ⏱️ 25 min
*P02 §7 · `katas/settings.py`*

Écris `parse_bool(value)`, qui lit un booléen écrit en texte (`"yes"`, `"0"`, `"On"`…), et `load_settings(env=None)`, qui construit l'objet `Settings` fourni à partir de quatre variables d'environnement, avec des valeurs par défaut et une validation : toute valeur invalide lève `ValueError`, avec un message qui **nomme la variable** fautive.

Le paramètre `env` permet de tester la fonction avec un simple dictionnaire ; sans lui, elle lit `os.environ`.

### P02.12 — La CI rouge 🐛 ★★ ⏱️ 15 min
*P02 §9 · `katas/ci.yml`*

Le workflow GitHub Actions `ci.yml` ne respecte pas son contrat (les commentaires en tête du fichier). Lis les messages des ❌, puis corrige le fichier. Il y a quatre problèmes, dont un piège du format YAML. Ce fichier corrigé deviendra la CI de ton projet au lab (étape C9).

---

## 🧪 Lab (`03_lab.md`)

### P02.13 — Un projet type, avec une CI verte 🧪 ★★ ⏱️ 2 h 10
*P02 §1 à §6 et §9 · lab, étapes A à C*

Crée le projet `textstats` avec uv (layout `src/`, commande `textstats`), avec tes katas P02.7 et P02.8 comme code, tes propres tests, ruff, mypy, la couverture et pre-commit ; publie-le sur GitHub avec la CI du kata P02.12.

**Livrable** : l'adresse de ton dépôt GitHub, avec un README, une coche verte sur le dernier commit, et dans ta feuille de réponses ton tableau de couverture avec ta réponse à la question 🔮 de l'étape C5.

### P02.14 — L'import qui ne marche qu'à la racine 🐛 ★★ ⏱️ 30 min
*P02 §3 · lab, étape D*

Le projet `stats_report` ne marche que dans un seul cas parmi quatre façons de le lancer. Constate, explique, puis répare-le avec un layout `src/` et un projet installable.

**Livrable** : dans ta feuille de réponses, le tableau des quatre commandes (avant et après), ton hypothèse 🔮 et l'explication de chaque échec avec `sys.path`.

### P02.15 — Une pull request et sa revue 🧪 ★★ ⏱️ 45 min
*P02 §8 · lab, étape E*

Ajoute l'option `--exclude` sur une branche, ouvre une pull request, laisse la CI la valider, relis-la, puis fusionne-la par **Squash and merge**.

**Livrable** : l'adresse de la pull request fusionnée, avec sa description (quoi, et comment c'est testé) et au moins un commentaire de revue.

### P02.16 — Résoudre un conflit 🧪 ★ ⏱️ 30 min
*P02 §8 · lab, étape F*

Provoque le même conflit deux fois, résous-le par merge puis par rebase, et compare les deux historiques.

**Livrable** : ta prédiction 🔮 (étape F1), les deux sorties de `git log --oneline --graph`, et en deux phrases la différence que tu observes.

---

## 💼 Entretien

Réponds **à voix haute**, en 60 secondes, puis compare avec la réponse modèle.

### P02.17 — « Comment organisez-vous un projet Python ? » 💼 ★★ ⏱️ 10 min
*P02 §1 à §3, §5 et §6*

« Vous démarrez un nouveau projet Python qui sera maintenu par une équipe pendant plusieurs années. Comment l'organisez-vous, et avec quels outils ? »

### P02.18 — « Merge ou rebase ? » 💼 ★ ⏱️ 5 min
*P02 §8*

« Quelle est la différence entre `git merge` et `git rebase` ? Lequel utilisez-vous, et quand ? »

### P02.19 — « Tout passe chez moi, mais la CI est rouge » 💼 ★★ ⏱️ 10 min
*P02 §2 et §9*

« Les tests de votre pull request passent sur votre machine, mais la CI est rouge. Comment procédez-vous ? »
