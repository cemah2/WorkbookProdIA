# P02 · Lab — un vrai projet Python, testé, relu et intégré en continu (exercices P02.13 à P02.16)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` (terminal VS Code ou `ssh dev`), et le site GitHub dans ton navigateur |
| **Durée** | 4 h environ, en quatre séances possibles (étapes A à C, D, E, F) |
| **Ce qui change** | dans la VM : une clé SSH pour GitHub, un projet `~/projets/textstats`, trois dossiers d'exercice (`~/projets/stats_report`, `~/conflit-demo`, `~/conflit-demo-rebase`) ; sur GitHub : un nouveau dépôt `textstats` |
| **Prérequis** | les katas P02.7, P02.8 et P02.12 terminés (le lab réutilise leur code) ; un compte GitHub |
| **Snapshot conseillé** | non : rien ne touche au système |

> 🖥️ **Homelab** — Les sorties citées ont été obtenues sur la machine de génération du module, avec uv 0.13.7, Python 3.13.18, git 2.43 et les versions d'outils résolues le 27 novembre 2026 (ruff 0.17.6, mypy 2.4.1, pre-commit 4.7.0, pytest-cov 7.1.0). Sur ta VM, les numéros de version, les chemins et les identifiants de commit seront différents ; le reste doit être identique.

> ⚠️ **Une commande à la fois** — Colle les commandes une par une et lis le résultat de chacune. Si une commande affiche une erreur, arrête-toi et corrige avant de continuer.

---

## Étape A · git et GitHub sur la VM (20 min)

**A0. Récupérer le module.** Mets à jour ta copie du workbook et copie les fichiers de départ du module dans ton espace de travail (P00 §3) :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
python tools/start_module.py P02
```

**Résultat attendu** : la liste des fichiers copiés dans `mon_travail/P02_python_git/` (les katas, ta feuille de réponses et le dossier `lab/`, dont le lab se sert).

**A1. Te présenter à git** (une fois pour toutes ; workbookIA 0A §100.11.1) :

```bash
git config --global user.name "Ton Nom"
git config --global user.email "ton.email@exemple.fr"
git config --global init.defaultBranch main
git config --global core.editor nano
```

La troisième ligne donne le nom `main` à la branche principale des nouveaux dépôts ; la dernière choisit `nano` (P01 §7) comme éditeur, quand git a besoin que tu écrives un message.

**A2. Une clé SSH pour GitHub.** Pour pousser du code vers GitHub depuis la VM, GitHub doit reconnaître la VM. Tu vas créer une paire de clés **dans la VM** (P01 §6 : la clé privée ne quitte jamais la machine où elle a été créée) :

```bash
ssh-keygen -t ed25519 -C "vm-dev-github"
cat ~/.ssh/id_ed25519.pub
```

Accepte l'emplacement proposé (Entrée), choisis une phrase de passe, puis copie la ligne affichée par `cat` (elle commence par `ssh-ed25519`).

> 💡 **La phrase de passe à chaque push** — git te demandera cette phrase de passe à chaque échange avec GitHub. Pour ne la taper qu'une fois par session, confie la clé à l'**agent SSH** (P01 §6) : `eval "$(ssh-agent -s)"` lance l'agent (et règle les variables qui permettent à `ssh` de le trouver), puis `ssh-add` lui confie la clé, après avoir demandé la phrase de passe. À refaire à chaque nouvelle connexion à la VM.

Sur GitHub : ta photo en haut à droite → **Settings** → **SSH and GPG keys** → **New SSH key**. Titre : `vm-dev` ; type : **Authentication Key** ; colle la clé ; **Add SSH key**.

**Vérifier** :

```bash
ssh -T git@github.com
```

La première fois, réponds `yes` à la question sur l'empreinte de `github.com` (P01 §6). **Résultat attendu** : `Hi <ton-identifiant>! You've successfully authenticated, but GitHub does not provide shell access.` (GitHub accepte la clé, mais n'ouvre pas de terminal : c'est normal).

---

## Étape B · Créer le projet avec uv (P02.13, 20 min)

```bash
deactivate                      # quitte l'environnement du workbook, activé à l'étape A0
mkdir -p ~/projets && cd ~/projets
uv init --package --python 3.13 textstats
cd textstats
```

(Ton projet aura son propre environnement. Si celui du workbook restait activé, chaque commande `uv` afficherait un avertissement `VIRTUAL_ENV=… does not match the project environment path .venv and will be ignored` : sans gravité, mais déroutant ; cours §2.)

- `uv init` crée un projet ; `--package` le prépare pour être **installable** (layout `src/`, point d'entrée en ligne de commande, cours §3) ; `--python 3.13` fixe la version de Python, la même que celle du workbook.

> 🕰️ **Mise à jour** — Sans `--python`, uv prendrait le premier Python installé sur la VM, ou téléchargerait Python 3.15 (la version par défaut depuis uv 0.13, octobre 2026) : `--python 3.13` garantit la même version partout (cours §2).

**Résultat attendu** : `Initialized project `textstats` at `/home/ml/projets/textstats``. Regarde ce qui a été créé :

```bash
ls -a
cat pyproject.toml
```

Tu dois voir `.git` (uv a fait `git init` pour toi), `.gitignore`, `.python-version` (qui contient `3.13`), `README.md`, `pyproject.toml` et `src/textstats/__init__.py`. Le fichier `pyproject.toml` contient (sortie réelle, avec ton nom à la place de celui de la machine de génération) :

```toml
[project]
name = "textstats"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
authors = [
    { name = "Ton Nom", email = "ton.email@exemple.fr" }
]
requires-python = ">=3.13"
dependencies = []

[project.scripts]
textstats = "textstats:main"

[build-system]
requires = ["uv_build>=0.13.7,<0.14.0"]
build-backend = "uv_build"
```

uv a repris ton nom et ton e-mail dans la configuration de git (étape A1). La section `[build-system]` dit comment installer le projet (cours §3).

Lance le programme :

```bash
uv run textstats
```

**Résultat attendu** (sortie réelle) :

```text
Using CPython 3.13.18 interpreter at: /home/ml/.local/share/uv/python/cpython-3.13.18-linux-x86_64-gnu/bin/python3.13
Creating virtual environment at: .venv
   Building textstats @ file:///home/ml/projets/textstats
      Built textstats @ file:///home/ml/projets/textstats
Installed 1 package in 1ms
Hello from textstats!
```

`uv run` a trouvé un Python 3.13 (celui que uv a installé pour l'environnement du workbook ; sinon, il le télécharge et affiche `Downloading cpython-3.13…`), créé l'environnement virtuel `.venv/`, y a installé ton projet, puis lancé la commande `textstats`. Tu n'as rien activé à la main (cours §2).

---

## Étape C · Ton code, tes outils, ta CI (P02.13, 1 h 30)

**C1. Ajouter les outils de développement.**

```bash
uv add --dev "pytest==8.4.2" ruff mypy pre-commit pytest-cov
```

`uv add --dev` ajoute des dépendances **de développement** (utiles pour travailler sur le projet, pas pour l'utiliser), les installe dans `.venv/` et écrit les versions exactes dans `uv.lock`. pytest est fixé à la version du workbook (`requirements.txt`), pour que tes tests se comportent comme ceux des katas ; les autres outils prennent leur dernière version. Regarde la fin de `pyproject.toml` :

```toml
[dependency-groups]
dev = [
    "mypy>=2.4.1",
    "pre-commit>=4.7.0",
    "pytest==8.4.2",
    "pytest-cov>=7.1.0",
    "ruff>=0.17.6",
]
```

Ce sont des **bornes** (au moins telle version) ; les versions exactes installées sont dans `uv.lock` (cours §2).

**C2. Y mettre ton code.** Tu vas répartir ton kata `textstats.py` (dans `~/WorkbookProdIA/mon_travail/P02_python_git/katas/`) en deux modules :

| Fichier | Contenu |
|---|---|
| `src/textstats/core.py` | `WORD`, `tokenize` et `word_frequencies` (et les `import` dont ils ont besoin : `re`, `Counter`) |
| `src/textstats/cli.py` | ta fonction de conversion pour `--top` (si tu en as écrit une), `build_parser` et `main` (et leurs imports : `argparse`, `json`, `sys`, `Path`), plus la ligne `from textstats.core import word_frequencies` |
| `src/textstats/__init__.py` | remplace son contenu par les quatre lignes ci-dessous |

```python
"""textstats: the most frequent words of a text file."""

from textstats.cli import main

__all__ = ["main"]
```

`__all__` liste ce que le paquet rend public. Sans cette ligne, ruff signalerait `main` comme un import inutilisé (`F401`) : il ne voit pas qu'on l'importe ici pour l'offrir à `import textstats`.

Ce que tu ne recopies pas : les commentaires `# noqa: F401` (ils évitaient à ruff de signaler des imports pas encore utilisés, cours §5) et le bloc `if __name__ == "__main__":` (la commande `textstats` le remplace). La ligne `from __future__ import annotations`, en tête du kata, permettait d'écrire les annotations récentes sur d'anciennes versions de Python ; en 3.13, elle est inutile, garde-la ou retire-la.

Dans `pyproject.toml`, fais pointer la commande vers ta fonction : remplace `textstats = "textstats:main"` par `textstats = "textstats.cli:main"`, puis :

```bash
uv sync                                   # réinstalle le projet avec le nouveau point d'entrée
printf 'le chat et le chien et le rat\nLe rat dort.\n' > /tmp/texte.txt
uv run textstats /tmp/texte.txt --top 3
uv run textstats /tmp/texte.txt --top 0 ; echo "code=$?"
```

(`printf` écrit un texte, `\n` est un retour à la ligne ; `;` enchaîne deux commandes sans condition ; `$?` est le code de sortie de la commande précédente, P01 §7.)

**Résultat attendu** (sortie réelle ; la dernière ligne de message dépend de ta fonction de conversion, celle-ci vient de la référence) :

```text
le	4
et	2
rat	2
usage: textstats [-h] [--top TOP] [--min-length MIN_LENGTH] [--json] file
textstats: error: argument --top: must be at least 1, got 0
code=2
```

**C3. Des tests.** Crée `tests/test_core.py` et `tests/test_cli.py`. Écris toi-même au moins : un test paramétré de `tokenize` (quatre cas), un test du tri de `word_frequencies`, un test de la `ValueError` ; pour la CLI, un test de la sortie texte, un de la sortie JSON et un du fichier absent, avec les fixtures `tmp_path` et `capsys` (cours §6). Un modèle existe dans `~/WorkbookProdIA/modules/P02_python_git/solutions/lab/textstats/tests/`, mais écris les tiens d'abord.

**C4. Configurer les outils.** Ajoute à la fin de `pyproject.toml` le contenu du fichier fourni `mon_travail/P02_python_git/lab/pyproject-tools.toml` (réglages de ruff, de pytest et de mypy ; cours §5 et §6) :

```bash
cat ~/WorkbookProdIA/mon_travail/P02_python_git/lab/pyproject-tools.toml >> pyproject.toml
```

(`>>` ajoute la sortie d'une commande à la fin d'un fichier ; `>` le remplacerait.)

**C5. Lancer les vérifications.**

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

**Résultats attendus** : la première fois, ruff trouve souvent quelque chose. Sur la machine de génération, il a signalé une ligne trop longue, et `format --check` un fichier à reformater (sorties réelles, en extrait : ruff affiche aussi la ligne fautive) :

```text
E501 Line too long (102 > 100)
  --> src/textstats/core.py:16:101
Found 1 error.

1 file would be reformatted, 5 files already formatted
```

`uv run ruff format .` reformate (ici, il a coupé la signature trop longue sur plusieurs lignes : `1 file reformatted, 5 files left unchanged`), et `uv run ruff check .` répond ensuite `All checks passed!`. mypy, en mode strict, répond `Success: no issues found in 3 source files` (s'il signale `Incompatible return value type (got "str | int | None", expected "int")` dans `main`, revois le cours §4 : le `isinstance` sur `exc.code`). Et pytest, avec la couverture (sortie réelle de la référence ; tes chiffres dépendront de ton code et de tes tests) :

```text
collected 9 items

tests/test_cli.py ...                                                    [ 33%]
tests/test_core.py ......                                                [100%]

Name                        Stmts   Miss  Cover   Missing
---------------------------------------------------------
src/textstats/__init__.py       3      0   100%
src/textstats/cli.py           37      5    86%   17-18, 20, 48-49
src/textstats/core.py          14      1    93%   23
---------------------------------------------------------
TOTAL                          54      6    89%
============================== 9 passed in 0.06s ===============================
```

La colonne `Missing` donne les lignes qu'aucun test n'a exécutées (cours §6). 🔮 Avant de regarder ces lignes dans ton code, devine : lesquelles de tes branches de code n'ont jamais été testées ? Ensuite, ouvre les fichiers aux lignes indiquées et vérifie.

**C6. pre-commit.**

D'abord, un fichier à ne pas versionner : pytest-cov a écrit ses mesures dans `.coverage`, que le `.gitignore` créé par uv ne connaît pas.

```bash
echo ".coverage" >> .gitignore
cp ~/WorkbookProdIA/mon_travail/P02_python_git/lab/pre-commit-config.yaml .pre-commit-config.yaml
git add -A
uv run pre-commit install
uv run pre-commit run --all-files
```

- `git add -A` ajoute **toutes** les modifications au prochain commit, fichiers nouveaux compris (pre-commit ne regarde que les fichiers connus de git).
- `pre-commit install` installe le hook dans `.git/hooks/` : désormais, chaque `git commit` lance les contrôles (cours §5).
- `pre-commit run --all-files` lance les contrôles tout de suite, sur tous les fichiers, sans commiter.

La première fois, pre-commit télécharge ses outils (`[INFO] Installing environment for …`, une à deux minutes). **Résultat attendu** :

```text
trim trailing whitespace.................................................Passed
fix end of files.........................................................Passed
check yaml...............................................................Passed
check for added large files..............................................Passed
ruff check...............................................................Passed
ruff format..............................................................Passed
```

**C7. Le premier commit.** Le `README.md` créé par uv est vide : c'est la première page que verra un visiteur de ton dépôt. Écris-y, en quelques lignes, ce que fait le projet, un exemple d'utilisation, et les commandes pour installer et tester (modèle : `~/WorkbookProdIA/modules/P02_python_git/solutions/lab/textstats/README.md`). Puis :

```bash
git add -A                  # ajoute aussi le README modifié
git status                  # vérifie : ni .venv/, ni __pycache__/, ni .coverage dans la liste
git commit -m "Create textstats: word frequencies and CLI"
```

Les vérifications de pre-commit se lancent avant le commit.

Mets pre-commit à l'épreuve. Dans `src/textstats/core.py`, ajoute juste au-dessus de la ligne `WORD = …` un commentaire **terminé par trois espaces** :

```text
# A word is a run of letters or digits (accents included).   
```

(Les trois espaces, invisibles ici, sont à taper après le point final.)

🔮 Que va-t-il se passer avec `git commit -am "Explain the word pattern"` ? (`-a` ajoute d'abord au commit les fichiers déjà suivis par git qui ont été modifiés.) Écris ta prédiction, puis essaie.

Ensuite seulement, lis la suite. Sortie réelle :

```text
trim trailing whitespace.................................................Failed
- hook id: trailing-whitespace
- exit code: 1
- files were modified by this hook

Fixing src/textstats/core.py

fix end of files.........................................................Passed
```

(suivi des quatre autres contrôles, `Passed` ou `Skipped`). pre-commit a **corrigé** le fichier (il a retiré les espaces), mais le commit n'a **pas** eu lieu. `git diff` montre la modification telle qu'elle sera commitée, le commentaire sans espaces. Refais `git commit -am "Explain the word pattern"` : cette fois, tous les contrôles passent et le commit est créé (`1 file changed, 1 insertion(+)`). Garde ce commit : le commentaire est utile.

**C8. Le dépôt GitHub.** Sur GitHub : **+** en haut à droite → **New repository**. Nom : `textstats` ; **Public** (il fera partie de ton portfolio ; la protection de branche de l'étape E est gratuite pour un dépôt public) ; ne coche **rien** d'autre (pas de README, pas de `.gitignore` : ton dépôt local les a déjà). **Create repository**. Puis, dans la VM :

```bash
git branch                      # doit afficher * main
git remote add origin git@github.com:<ton-identifiant>/textstats.git
git push -u origin main
```

Si `git branch` affiche `* master` (git était déjà configuré avant l'étape A1, sans `init.defaultBranch`), renomme la branche : `git branch -M main`.

- `git remote add origin <adresse>` déclare le dépôt GitHub sous le nom `origin` ; l'adresse `git@github.com:…` utilise SSH, donc ta clé de l'étape A.
- `git push -u origin main` envoie la branche `main` et retient le lien (`-u`) : ensuite, `git push` et `git pull` suffisent.

**Vérifier** : la page du dépôt affiche tes fichiers.

**C9. L'intégration continue.** Copie ton kata corrigé P02.12 à l'endroit où GitHub cherche les workflows :

```bash
mkdir -p .github/workflows
cp ~/WorkbookProdIA/mon_travail/P02_python_git/katas/ci.yml .github/workflows/ci.yml
git add .github/workflows/ci.yml
git commit -m "Add continuous integration"
git push
```

Sur GitHub, onglet **Actions** : le workflow `ci` démarre, avec deux jobs, `test (3.13)` et `test (3.14)` (un par version de la matrice, cours §9). Clique sur l'un pour suivre ses étapes en direct.

**Résultat attendu** : une coche verte ✅ sur les deux jobs en une à deux minutes, et sur la page d'accueil du dépôt, à côté du dernier commit.

> ⚠️ **Si la CI est rouge** — Ouvre l'étape en échec et lis son journal : c'est la même sortie que dans ton terminal. Causes fréquentes : `uv.lock` pas commité (`uv sync --locked` échoue : `git add uv.lock`), une version de la matrice refusée par `requires-python` (cours §9), un fichier mal formaté que pre-commit n'a pas vu parce qu'il n'a pas été ajouté avec `git add`, ou un test qui dépend d'un fichier présent seulement sur ta VM.

---

## Étape D · 🐛 L'import qui ne marche qu'à la racine (P02.14, 30 min)

Le kit `stats_report` est un petit projet « à l'ancienne » : un module `stats_utils.py` à la racine, un script qui l'importe, des tests.

```bash
cp -r ~/WorkbookProdIA/mon_travail/P02_python_git/lab/stats_report ~/projets/
cd ~/projets/stats_report
ls -R                           # liste le dossier et tous ses sous-dossiers
```

**D1. Constater.** Active d'abord l'environnement du workbook, qui contient pytest :

```bash
source ~/WorkbookProdIA/.venv/bin/activate
```

Puis lance ces quatre commandes, et note le résultat de chacune dans ta feuille de réponses :

```bash
python scripts/report.py 3 5 10
pytest -q
python -m pytest -q
cd tests && python -m pytest -q ; cd ..
```

(La dernière ligne entre dans `tests/`, y lance pytest, puis revient à la racine du projet.)

**Résultats attendus** (sorties réelles) : trois échecs et un succès.

```text
$ python scripts/report.py 3 5 10
ModuleNotFoundError: No module named 'stats_utils'
$ pytest -q
E   ModuleNotFoundError: No module named 'stats_utils'
1 error in 0.19s
$ python -m pytest -q
3 passed in 0.00s
$ cd tests && python -m pytest -q
1 error in 0.06s
```

🔮 Sans relire le cours §3 : pourquoi `python -m pytest` réussit-il depuis la racine, alors que `pytest` échoue ? Écris ton hypothèse (P02.3 t'a peut-être déjà mis sur la voie), puis vérifie-la avec le tableau du cours §3.

**D2. Réparer** avec un layout `src/` et un projet installable (cours §3) :

```bash
deactivate                                       # quitte l'environnement du workbook
uv init --lib --name stats-utils --python 3.13 .
mv stats_utils.py src/stats_utils/__init__.py    # remplace le fichier créé par uv
uv add --dev "pytest==8.4.2"
```

- `uv init --lib .` transforme le dossier courant (`.`) en projet de **bibliothèque** (une bibliothèque ne contient pas de commande à lancer) ; `--name stats-utils` donne le nom du projet, dont uv déduit le nom du paquet, `stats_utils`. uv crée `pyproject.toml`, `src/stats_utils/__init__.py` et `py.typed` (cours §3), et un dépôt git (`.git`), puisque le dossier n'en avait pas ; il laisse en place le `README.md` existant.
- `mv` déplace (et renomme) le module dans le paquet.
- `uv add --dev pytest` crée l'environnement, y **installe ton projet** (c'est l'étape qui manquait), et y ajoute pytest.

**Vérifier** : les quatre commandes de D1, lancées avec `uv run`, réussissent toutes (sorties réelles) :

```text
$ uv run python scripts/report.py 3 5 10
mean=6.00 spread=7.00
$ uv run pytest -q
3 passed in 0.01s
$ uv run python -m pytest -q
3 passed in 0.01s
$ cd tests && uv run pytest -q ; cd ..
3 passed in 0.01s
```

Et même depuis un tout autre dossier : `cd / && uv run --project ~/projets/stats_report python ~/projets/stats_report/scripts/report.py 1 2` affiche `mean=1.50 spread=1.00` (`--project` dit à uv où est le projet quand on n'est pas dans son dossier ; `cd ~/projets/stats_report` pour revenir).

La référence est dans `~/WorkbookProdIA/modules/P02_python_git/solutions/lab/stats_report/`.

---

## Étape E · Une branche, une pull request, une revue (P02.15, 45 min)

Tu vas ajouter à `textstats` une option `--exclude MOT [MOT …]`, qui ignore des mots (par exemple les mots trop courants : `le`, `et`), comme on le fait en équipe : sur une branche, avec une **pull request** relue avant la fusion (cours §8).

**E1 (facultatif, dépôt public). Protéger `main`.** Sur GitHub : **Settings** → **Rules** → **Rulesets** → **New ruleset** → **New branch ruleset**. Nom : `main` ; **Enforcement status** : Active ; **Target branches** → **Add target** → **Include default branch** ; coche **Require a pull request before merging** (laisse **Required approvals** à 0 : tu travailles seul, et GitHub ne permet pas d'approuver sa propre pull request) et **Require status checks to pass** (ajoute les deux vérifications de ta CI, `test (3.13)` et `test (3.14)`, qui apparaissent après un premier passage de la CI) ; **Create**. Désormais, personne (pas même toi) ne peut pousser directement sur `main`.

**E2. La branche.**

```bash
cd ~/projets/textstats
git switch -c feature/exclude
```

Modifie le code :
- dans `core.py`, `word_frequencies` reçoit un paramètre `exclude: set[str] | None = None` et ignore ces mots (après la mise en minuscules) ;
- dans `cli.py`, une option `--exclude` qui accepte plusieurs mots (`nargs="+"`, cours §4) ;
- un test pour chacun.

```bash
uv run pytest && uv run ruff check . && uv run mypy src
git add -A
git commit -m "Add --exclude to ignore some words"
git push -u origin feature/exclude
```

**E3. La pull request.** `git push` affiche une adresse `https://github.com/<toi>/textstats/pull/new/feature/exclude` : ouvre-la (ou, sur la page du dépôt, le bandeau **Compare & pull request**). Titre : `Add --exclude option` ; dans la description, dis **ce que** fait la modification et **comment** tu l'as testée ; **Create pull request**.

**Résultat attendu** : la CI se lance sur la pull request (section **Checks** en bas de la page) et passe au vert.

**E4. La revue.** Onglet **Files changed** : relis ta propre modification comme le ferait un collègue (les questions de la revue sont dans le cours §8). Clique sur le **+** bleu qui apparaît au survol d'une ligne pour laisser un commentaire (par exemple une question sur un nom de variable), puis **Start a review** → **Finish your review** → **Comment**. GitHub ne permet pas d'approuver sa propre pull request : en équipe, c'est un collègue qui clique sur **Approve**.

> 💡 **Une revue sans collègue** — Demande à Claude de relire ta pull request (colle le résultat de `git diff main...feature/exclude`, qui montre les modifications de la branche depuis qu'elle a quitté `main`, avec la demande C de `docs/METHODE.md`) : c'est un bon entraînement à recevoir des remarques.

**E5. Fusionner.** Dans le menu déroulant du bouton vert (flèche à droite de **Merge pull request**), choisis **Squash and merge**, puis **Confirm squash and merge** : les commits de la branche deviennent un seul commit sur `main`. Puis **Delete branch**. Dans la VM :

```bash
git switch main
git pull
git branch -D feature/exclude
git log --oneline -3
```

`git branch -D` supprime la branche **locale**, même si git la croit « non fusionnée ». C'est ce qu'il croit après un squash : le commit unique créé sur `main` est nouveau, git n'y reconnaît pas les commits de ta branche (avec `-d`, il refuserait, ou afficherait `not yet merged to HEAD`). Ici, c'est sans risque : GitHub a bien fusionné la pull request.

**Vérifier** : le commit de la pull request apparaît en tête de `git log`, et `uv run textstats /tmp/texte.txt --exclude le et` n'affiche plus ces deux mots.

---

## Étape F · Résoudre un conflit (P02.16, 30 min)

Le script fourni crée un petit dépôt où deux branches ont modifié la même ligne d'un fichier de configuration.

```bash
bash ~/WorkbookProdIA/mon_travail/P02_python_git/lab/conflict_demo.sh
cd ~/conflit-demo
git log --oneline --graph --all
```

**Résultat attendu** (sortie réelle ; tes identifiants de commit diffèrent, et ton terminal affiche en plus le nom des branches entre parenthèses, comme `(HEAD -> main)` et `(lr-tuning)`) :

```text
* 53acfdc Lower the learning rate to 0.003 (best validation loss)
| * d6994ac Use learning rate 0.001 and train for 20 epochs
|/
* ab80e11 Add the training configuration
```

Deux lignes de travail partent du même commit : `main` (learning rate 0,001 et 20 epochs) et `lr-tuning` (learning rate 0,003).

**F1. Le conflit.** 🔮 Avant de lancer la fusion : git saura-t-il garder **à la fois** `epochs: 20` (ajouté par `main`) et le learning rate de `lr-tuning` ? Écris ta prédiction.

```bash
git merge lr-tuning
cat config.yaml
```

**Résultat attendu** (sortie réelle) :

```text
Auto-merging config.yaml
CONFLICT (content): Merge conflict in config.yaml
Automatic merge failed; fix conflicts and then commit the result.
```

```text
model: logistic_regression
<<<<<<< HEAD
learning_rate: 0.001
=======
learning_rate: 0.003
>>>>>>> lr-tuning
batch_size: 32
epochs: 20
```

La ligne `epochs: 20`, modifiée d'un seul côté, a été fusionnée sans problème ; seule la ligne modifiée des deux côtés est en conflit, entre les marqueurs (cours §8).

**F2. Résoudre.** Le message du commit de `lr-tuning` dit que 0,003 donne la meilleure loss de validation : c'est la valeur à garder. Ouvre `config.yaml` (`nano config.yaml`, ou VS Code, qui propose des boutons **Accept Current / Accept Incoming / Accept Both**) et laisse :

```text
model: logistic_regression
learning_rate: 0.003
batch_size: 32
epochs: 20
```

Il ne doit plus rester aucun marqueur `<<<<<<<`, `=======` ou `>>>>>>>`. Puis :

```bash
git add config.yaml           # « ce fichier est résolu »
git commit --no-edit          # termine la fusion avec le message proposé par git
git log --oneline --graph
```

**Résultat attendu** (sortie réelle) :

```text
*   93f4b51 Merge branch 'lr-tuning'
|\
| * 53acfdc Lower the learning rate to 0.003 (best validation loss)
* | d6994ac Use learning rate 0.001 and train for 20 epochs
|/
* ab80e11 Add the training configuration
```

**F3. Le même conflit avec un rebase.** Recrée un dépôt neuf et, cette fois, **rejoue** la branche `lr-tuning` par-dessus `main` :

```bash
bash ~/WorkbookProdIA/mon_travail/P02_python_git/lab/conflict_demo.sh ~/conflit-demo-rebase
cd ~/conflit-demo-rebase
git switch lr-tuning
git rebase main
```

**Résultat attendu** : `error: could not apply … Lower the learning rate to 0.003 (best validation loss)`, avec les indications de git (`hint: Resolve all conflicts manually…`). Ouvre `config.yaml` : ⚠️ cette fois, la valeur 0.001 de `main` est dans le bloc `<<<<<<< HEAD`, et ta valeur 0.003 dans le bloc du bas (cours §8, « pendant un rebase, les côtés sont inversés »). Garde 0.003 comme en F2, puis :

```bash
git add config.yaml
git rebase --continue         # nano s'ouvre sur le message du commit : garde-le, Ctrl+X pour quitter
git log --oneline --graph --all
```

**Résultat attendu** (sortie réelle) : `Successfully rebased and updated refs/heads/lr-tuning.`, puis un historique **linéaire**, sans commit de fusion :

```text
* fb0f38f Lower the learning rate to 0.003 (best validation loss)
* 817d77a Use learning rate 0.001 and train for 20 epochs
* ff6d60f Add the training configuration
```

Compare les deux graphes (F2 et F3) : c'est toute la différence entre merge et rebase (cours §8).

> ⚠️ **Si tu es perdu au milieu d'une fusion ou d'un rebase** — `git merge --abort` ou `git rebase --abort` ramène exactement à l'état d'avant. Tu peux toujours recommencer.

---

## Étape G (facultatif) · Un runner GitHub auto-hébergé

Un **runner** est la machine qui exécute les tâches de la CI. GitHub en prête gratuitement (`ubuntu-latest`), mais une équipe peut brancher ses propres machines, par exemple pour utiliser un GPU ou des données internes.

> ⚠️ **Jamais sur un dépôt public** — Sur un dépôt public, n'importe qui peut proposer une pull request, donc du code que ton runner exécuterait **sur ton homelab**. GitHub le déconseille formellement. Si tu fais cette étape, crée un dépôt **privé** de test.

Sur un dépôt privé : **Settings** → **Actions** → **Runners** → **New self-hosted runner** → Linux x64 : GitHub affiche les commandes à lancer dans la VM (télécharger, `./config.sh` avec un jeton, `./run.sh`). Dans le workflow, remplace `runs-on: ubuntu-latest` par `runs-on: self-hosted`. Arrête le runner (Ctrl+C) et supprime-le de la page **Runners** une fois l'essai fini.

---

## Récapitulatif et nettoyage

À la fin du lab :
- `~/projets/textstats` est un vrai projet : paquet installable, commande `textstats`, tests et couverture, ruff, mypy, pre-commit, CI verte sur GitHub, une pull request fusionnée ;
- tu as réparé un projet aux imports fragiles, et résolu un conflit par merge puis par rebase.

**Nettoyage** : `rm -rf ~/conflit-demo ~/conflit-demo-rebase` (⚠️ supprime ces deux dossiers d'exercice, rien d'autre). Garde `textstats` : tu le feras évoluer, et il ira dans ton portfolio.
