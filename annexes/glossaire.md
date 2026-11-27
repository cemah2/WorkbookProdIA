# Glossaire

> Chaque terme y entre au module qui le définit (BIBLE §6). Format : terme retenu (*autre langue*) — définition courte — module.

| Terme | Autre langue | Définition | Module |
|---|---|---|---|
| assert | — | instruction Python qui vérifie une condition et lève une `AssertionError` si elle est fausse ; c'est l'outil de base d'un test | P00 |
| bilan des tests | *test summary* | résumé affiché à la fin de `pytest` : ✅ réussis, ❌ à corriger, ⏳ pas encore faits, 📂 sans copie | P00 |
| contrat | *contract* | ce qu'une fonction promet : entrées acceptées, sortie, comportement dans les cas particuliers ; ici, écrit dans la docstring | P00 |
| docstring | — | chaîne de documentation placée au début d'une fonction ; dans le workbook, elle donne le contrat du kata | P00 |
| kata | — | fonction à écrire d'après son contrat, vérifiée par des tests automatiques (le mot vient des arts martiaux) | P00 |
| `mon_travail/` | — | le seul dossier où l'apprenant écrit ; Claude n'y écrit jamais | P00 |
| normalisation min-max | *min-max scaling* | transformation linéaire qui ramène des valeurs entre 0 et 1 : $(v - \min) / (\max - \min)$ | P00 |
| oracle | *oracle* | implémentation de confiance (NumPy, scikit-learn, PyTorch…) à laquelle un test compare le résultat d'un code | P00 |
| stub | *stub* | fichier de départ d'un kata : signatures et docstrings, corps remplacé par `raise NotImplementedError` | P00 |
| test | *test* | fonction `test_…` qui appelle un code et vérifie son résultat ; `pytest` les trouve et les lance | P00 |
