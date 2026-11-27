# P00 · Mode d'emploi du workbook — indices

> Mode d'emploi : bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3. La solution (`05_solutions.md`) seulement après.

### P00.1 — Où écrire quoi ?
1. Relis le tableau de P00 §2 : il dit, pour chaque fichier, ce que tu en fais.
2. Tout ce que tu modifies est une **copie** placée dans `mon_travail/<dossier du module>/`, avec le même nom que l'original.
3. Pour e) : relis la définition de `start_module.py` en P00 §3, en particulier la fin de la phrase.

### P00.2 — Lire un bilan de tests
1. Le bilan a une ligne par échec (❌), une ligne « à faire » (⏳) et une ligne de totaux.
2. La ligne ❌ suit le modèle `attendu …, obtenu …` : le premier résultat est le bon, le second est celui de ton code.
3. Pour d) : calcule la moyenne de chaque **ligne** puis de chaque **colonne** de `[[1, 2], [3, 5]]`. Lequel des deux calculs donne `[2.0, 3.5]` ?

### P00.3 — Bloqué : que faire ?
1. Toutes les réponses sont dans P00 §4 (pour c) et P00 §6.
2. Demande-toi, pour chaque phrase : est-ce que ça m'aide à **apprendre**, ou seulement à **finir** ?
3. Deux phrases sont vraies et deux fausses.

### P00.4 — `min_max_scale`
1. Relis la docstring : elle liste les trois cas à traiter (cas général, valeurs toutes égales, liste vide).
2. Calcule `min(values)` et `max(values)` une seule fois, traite les deux cas particuliers d'abord (avec des `if` qui renvoient ou lèvent une erreur), puis le cas général.
3. Squelette :
   ```python
   if not values:
       raise ValueError("...")
   low, high = min(values), max(values)
   if high == low:
       return ...
   return [... for v in values]
   ```

### P00.5 — `accuracy`
1. Commence par les deux vérifications qui lèvent une `ValueError`, puis compte les positions où les deux listes sont égales.
2. `zip(y_true, y_pred)` parcourt les deux listes ensemble, par paires `(t, p)`. En Python, `True` compte pour 1 dans une somme.
3. La ligne clé : `correct = sum(t == p for t, p in zip(y_true, y_pred))`, puis divise par la longueur.

### P00.6 — Le bug de `word_count`
1. Compare les entrées des tests qui échouent : elles ont toutes des espaces multiples, des tabulations, des retours à la ligne ou aucun mot.
2. Dans un terminal, lance `python -c "print('a  b'.split(' '))"` puis `python -c "print('a  b'.split())"` : quelle différence ?
3. `str.split()` **sans argument** découpe sur toute suite de caractères blancs et ignore les blancs en début et en fin de texte.

### P00.7 — Le cycle complet, jusqu'au commit
1. Suis `03_lab.md` étape par étape ; chaque étape dit le résultat attendu.
2. Si les tests affichent 📂, tu n'as pas lancé `start_module.py` depuis la racine du dépôt.
3. Si `git status` montre des fichiers de `modules/`, tu as modifié le dépôt au lieu de ta copie : relis le piège de P00 §3.
