# P02 · Python et git de pro — indices

> Mode d'emploi : bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3. La solution (`05_solutions.md`) seulement après.

### P02.1 — Bornes et verrou
1. P02 §2, « `pyproject.toml` : bornes et verrou » : l'un dit ce que le projet **accepte**, l'autre ce qui a été **installé**.
2. `uv sync` installe ce que dit le verrou, tant qu'il reste compatible avec `pyproject.toml`. Seule une commande qui **recalcule** le verrou va chercher des versions plus récentes.
3. Pour c) : ce qui se reconstruit (environnement, caches, mesures) ou ce qui est secret ne va jamais dans git. Pour e) : que fait `uv sync` tout seul si `uv.lock` ne correspond plus à `pyproject.toml` ?

### P02.2 — Quel environnement, quelle commande ?
1. P02 §2 : la définition d'un environnement virtuel et le tableau des commandes uv.
2. `pip` installe dans le Python **actif** à ce moment-là ; `uv run` utilise toujours le `.venv/` **du projet**. Sont-ce les mêmes ?
3. Pour c) : la variable `sys.prefix`. Pour e) : que contient `.venv/` (des chemins propres à ta machine, des fichiers compilés), et à partir de quoi peut-on le reconstruire ?

### P02.3 — Pourquoi cet import échoue-t-il ?
1. P02 §3, le tableau « Lancement / premier dossier de `sys.path` ».
2. `helpers.py` est dans `proj/`. L'import ne réussit que si `proj/` est dans `sys.path`, ou si le projet est installé.
3. `python scripts/run.py` ajoute `proj/scripts/` ; `python -m …` ajoute le dossier courant ; la commande `pytest` n'ajoute ni l'un ni l'autre. Pour f) : qui, à la fin, utilisera ton paquet, et comment l'aura-t-il obtenu ?

### P02.4 — Lire ruff et mypy
1. P02 §5 : chaque règle de ruff a un code (lettre de la famille, puis numéro) ; `fichier:ligne:colonne` situe le problème.
2. I001 : l'ordre des imports ; F401 : un import inutilisé ; B006 : une valeur par défaut **mutable** (une liste), créée **une seule fois**, à la définition de la fonction.
3. Pour b) : la liste par défaut est partagée par tous les appels qui ne passent pas `items`. Pour d) : soit la fonction refuse la liste vide (exception), soit elle annonce qu'elle peut renvoyer `None` (type `float | None`). Pour e) : pre-commit regarde les fichiers que tu t'apprêtes à commiter.

### P02.5 — Choisir ses cas de test
1. P02 §6, « Choisir ses cas de test » : classes d'équivalence, cas limites, une règle = un cas, les erreurs.
2. Trois classes (en dessous, dedans, au-dessus), deux limites (0 et 100), un cas d'erreur.
3. Pour b) : les cinquante cas sont tous dans la même classe ; quelles lignes de `clip_percent` ne sont jamais exécutées ? Pour e) : la couverture compte les lignes **exécutées**, pas les lignes **vérifiées**.

### P02.6 — Merge, rebase, squash et conflits
1. P02 §8, « Fusion (merge) ou rebase » et « Les conflits ».
2. Un merge **ajoute** un commit à deux parents ; un rebase **recrée** les commits de la branche à partir d'un nouveau point de départ.
3. Pour b) : la règle d'or du rebase. Pour e) : git fusionne seul ce qui touche des lignes différentes. Pour f) : workbookIA 0A §100.11.1, « un secret commité ».

### P02.7 — Les fréquences des mots
1. Trois étapes : découper avec `tokenize`, ne garder que les mots assez longs, compter avec `Counter`.
2. Trier par nombre **décroissant** puis par mot **croissant** : une clé de tri qui renvoie un couple, avec le nombre **opposé** (`-nombre`) pour inverser son ordre.
3. Vérifie les arguments **avant** de compter ; `top=None` veut dire « tout », sinon une tranche `[:top]`.

### P02.8 — La ligne de commande `textstats`
1. P02 §4 : `ArgumentParser(prog="textstats", …)`, un `add_argument` par argument ; `type=Path` pour le fichier, `action="store_true"` pour `--json`.
2. Pour refuser `--top 0`, écris une fonction de conversion sur le modèle de `probability` (cours §4), et passe-la en `type=`. En cas d'erreur (ou de `--help`), argparse lève `SystemExit` : attrape-la dans `main` pour **renvoyer** son code, comme dans l'exemple du cours §4 (mypy, au lab, exigera de vérifier que `exc.code` est bien un entier).
3. Pour le fichier absent : `args.file.is_file()`, puis `print(..., file=sys.stderr)` et `return 1`. Pour le JSON : `json.dumps(liste_de_dictionnaires, ensure_ascii=False)` garde les accents lisibles.

### P02.9 — Des cas de test qui attrapent les bugs
1. Pour chaque règle de la docstring, demande-toi : quel texte donnerait un slug **différent** si cette règle était mal codée ? Le message de chaque ❌ nomme le bug que tes cas laissent passer.
2. Pourquoi `"hello world"` n'attrape-t-il rien ? Parce qu'il ne contient aucun des caractères dont parlent les règles. Relis la règle 3 mot à mot : elle cite plusieurs sortes de caractères, et chacune mérite son cas.
3. Calcule chaque slug attendu **à la main**, règle par règle, dans l'ordre (accents, minuscules, suites de séparateurs, bords). Le test « every case follows the specification » te dit si l'un de tes slugs attendus est faux.

### P02.10 — Un logger bien configuré
1. P02 §7 : un logger (`logging.getLogger(name)`), un handler (`logging.StreamHandler(flux)`), un formatter (`logging.Formatter(FORMAT)`), un niveau (`logger.setLevel`).
2. `getLogger` renvoie **le même objet** à chaque appel avec le même nom : un deuxième appel ajouterait un deuxième handler. Retire d'abord ceux qui existent (`logger.handlers`, `logger.removeHandler`).
3. `logger.propagate = False` empêche la remontée au parent. Pour stderr par défaut : `sys.stderr` lu **pendant l'appel** (pas dans la valeur par défaut du paramètre), sinon la fixture `capsys` ne peut pas le capturer.

### P02.11 — La configuration par l'environnement
1. `env.get("NOM", "défaut")` donne la valeur ou la valeur par défaut ; `.strip()` retire les espaces autour. Si `env` vaut `None`, prends `os.environ` **au moment de l'appel**.
2. `int("abc")` lève `ValueError` : attrape-la pour relancer une `ValueError` dont le message **nomme la variable**. Pense aussi à `"0"` et `"-3"`, qui sont des entiers mais pas des tailles de batch valides.
3. Pour `parse_bool` : deux ensembles de mots (vrai, faux), comparés au texte `strip().lower()`. Pour le niveau de journal : `.upper()`, puis vérifie qu'il est dans `LEVELS`.

### P02.12 — La CI rouge
1. Compare, point par point, le contrat (en tête du fichier) et ce qu'écrit le workflow : événements, versions de Python, étapes et leur ordre.
2. P02 §9, le piège du YAML : que vaut `3.10` écrit sans guillemets ? Et quelles versions le contrat demande-t-il ?
3. Les quatre problèmes : un événement manquant, la matrice (deux défauts), une étape d'installation absente, et une vérification absente (avec un ordre à respecter).

### P02.13 — Un projet type, avec une CI verte
1. Suis le lab, étapes A à C, une commande à la fois ; compare chaque sortie au « Résultat attendu ».
2. Si `uv run textstats` lance encore « Hello from textstats! », le point d'entrée de `pyproject.toml` pointe toujours vers `textstats:main` : corrige-le et relance `uv sync`.
3. CI rouge : ouvre l'étape en échec ; l'encadré « Si la CI est rouge » de l'étape C9 liste les causes fréquentes. Lance en local exactement la commande qui a échoué (pour une autre version de Python : `UV_PYTHON=3.14 uv sync --locked` ; écrite devant une commande, `UV_PYTHON=3.14` définit la variable pour cette commande seulement, et c'est elle que setup-uv règle dans la CI).

### P02.14 — L'import qui ne marche qu'à la racine
1. Pour chaque commande, détermine le premier dossier de `sys.path` (P02 §3, tableau) et regarde s'il contient `stats_utils.py`.
2. La seule commande qui réussit est celle qui met le dossier **courant** dans `sys.path`, lancée depuis le dossier qui contient le module.
3. Après la réparation, plus rien ne dépend du dossier courant : le paquet est **installé** dans l'environnement du projet. Si une commande échoue encore, vérifie que `src/stats_utils/__init__.py` contient bien `mean` et `spread`.

### P02.15 — Une pull request et sa revue
1. Lab, étape E : la branche d'abord (`git switch -c`), le code et les tests ensuite, le push, puis la page de la pull request.
2. Pour `nargs="+"`, `args.exclude` est une **liste** ; `word_frequencies` attend un **ensemble** (`set(...)`). Pense aux majuscules : compare des mots en minuscules.
3. Si GitHub refuse la fusion, regarde la section **Checks** : la CI doit être verte. Si la règle de l'étape E1 demande une approbation, mets **Required approvals** à 0 (**Settings** → **Rules** → **Rulesets** → `main`) : seul, tu ne peux pas approuver ta propre pull request.

### P02.16 — Résoudre un conflit
1. Lab, étape F : lis les messages de git, ils disent quoi faire ensuite.
2. Seule la ligne modifiée **des deux côtés** est en conflit ; le reste est déjà fusionné. Supprime les trois marqueurs.
3. Pour le rebase : `git add config.yaml` puis `git rebase --continue` (pas `git commit`). Perdu ? `git merge --abort` ou `git rebase --abort`.
