# P00 · Mode d'emploi du workbook — solutions

> Lis un corrigé **après** avoir vraiment essayé. Le code de référence des katas est dans `solutions/katas/premiers_pas.py`.

### P00.1 — Où écrire quoi ?

a) `mon_travail/P00_mode_emploi/katas/premiers_pas.py` (ta copie ; jamais `modules/P00_mode_emploi/katas/`).
b) `mon_travail/P00_mode_emploi/06_mes_reponses.md`.
c) `modules/P00_mode_emploi/04_indices.md`, section P00.5, indice 2. On lit les fichiers de `modules/`, on n'y écrit pas.
d) `mon_travail/suivi/journal.md`.
e) **Faux.** `start_module.py` ne remplace jamais un fichier existant : il affiche `🔒 conservé`.

**Erreur fréquente** : écrire le code dans `modules/…/katas/`. Les tests lisent `mon_travail/`, ils affichent donc toujours ⏳, et le prochain `git pull` peut entrer en conflit.

### P00.2 — Lire un bilan de tests

a) **9** tests passent (`✅ 9 réussi(s)`).
b) **P42.6** (`⏳ à faire : P42.6`).
c) Ta fonction renvoie `[2.0, 3.5]` ; elle devrait renvoyer `[1.5, 4.0]`.
d) `[1.5, 4.0]` est la moyenne de chaque **ligne** : (1 + 2) / 2 = 1,5 et (3 + 5) / 2 = 4. `[2.0, 3.5]` est la moyenne de chaque **colonne** : (1 + 3) / 2 = 2 et (2 + 5) / 2 = 3,5. Ton code moyenne donc sur le mauvais axe (avec NumPy : `axis=0` au lieu de `axis=1`).

**À retenir** : la ligne `→` donne presque toujours la piste. Compare `attendu` et `obtenu`, et cherche quel calcul produirait le résultat obtenu.

### P00.3 — Bloqué : que faire ?

a) **Faux.** Cinq minutes, c'est trop tôt : c'est l'effort de chercher qui fait apprendre. La règle est 15 minutes, puis un indice.
b) **Vrai.** C'est la règle des 15 minutes (P00 §6).
c) **Faux.** Les tests sont la référence ; s'ils échouent, c'est le code qu'il faut changer. Si un test te semble vraiment faux, signale-le (`docs/METHODE.md`).
d) **Vrai.** Le mode tuteur pose des questions et donne des pistes, pas la solution.

### P00.4 — `min_max_scale`

```python
def min_max_scale(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("min_max_scale needs at least one value")
    low, high = min(values), max(values)
    if high == low:
        return [0.0] * len(values)
    span = high - low
    return [(v - low) / span for v in values]
```

**Démarche** : traiter d'abord les cas particuliers (liste vide, valeurs toutes égales), puis le cas général. Le calcul `min`/`max` est fait une seule fois, avant la boucle.

**Erreurs fréquentes** :
- oublier le cas `high == low` : `ZeroDivisionError: float division by zero` ;
- compter sur `min([])` pour lever l'erreur : le test passe, mais le message (`min() iterable argument is empty`) ne dit pas à l'utilisateur quelle fonction il a mal appelée ;
- modifier la liste reçue (`values[i] = ...`) au lieu d'en construire une nouvelle : l'appelant perd ses données. La compréhension de liste `[... for v in values]` crée une nouvelle liste.

**Variante** : avec NumPy, `(x - x.min()) / (x.max() - x.min())` fait le même calcul sur un tableau entier. scikit-learn propose `MinMaxScaler`, qui retient le minimum et le maximum du jeu d'entraînement pour les appliquer ensuite aux nouvelles données (workbookIA, ch. 12).

### P00.5 — `accuracy`

```python
def accuracy(y_true: list, y_pred: list) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} labels but y_pred has {len(y_pred)}")
    if not y_true:
        raise ValueError("accuracy needs at least one label")
    correct = sum(t == p for t, p in zip(y_true, y_pred, strict=True))
    return correct / len(y_true)
```

**Démarche** : vérifier les entrées, compter les égalités, diviser. `t == p` vaut `True` ou `False`, et `sum` compte les `True` comme des 1.

**Erreurs fréquentes** :
- vérifier la liste vide **avant** les longueurs : avec `([], [1])`, on lèverait l'erreur « vide » au lieu de l'erreur « longueurs différentes » (les deux sont des `ValueError` et les tests passent, mais le message est trompeur) ;
- `zip` sans `strict=True` s'arrête silencieusement à la plus courte des deux listes ; ici la vérification des longueurs le protège, et `strict=True` (Python 3.10 et plus) ajoute une sécurité.

**Variante** : `sklearn.metrics.accuracy_score(y_true, y_pred)`, l'oracle des tests.

### P00.6 — Le bug de `word_count`

Le bug : `text.split(" ")` découpe à **chaque** espace. Deux espaces de suite produisent un mot vide (`"a  b".split(" ")` donne `['a', '', 'b']`) ; une tabulation ou un retour à la ligne ne sont pas des espaces, donc ne découpent pas ; et `"".split(" ")` donne `['']`, soit un « mot ».

La correction :

```python
def word_count(text: str) -> int:
    return len(text.split())
```

`str.split()` **sans argument** découpe sur toute suite de caractères blancs (espaces, tabulations, retours à la ligne) et ignore les blancs au début et à la fin : `"".split()` donne `[]`.

**À retenir** : les quatre messages `attendu …, obtenu …` avaient un point commun (des blancs inhabituels). Chercher ce point commun mène directement au bug.

### P00.7 — Le cycle complet, jusqu'au commit

Bilans attendus :

| Étape | Bilan |
|---|---|
| 2 · départ | `✅ 0 réussi(s) · ❌ 4 à corriger · ⏳ 10 pas encore fait(s)` |
| 3 · essai incomplet | `✅ 4 réussi(s) · ❌ 5 à corriger · ⏳ 5 pas encore fait(s)` |
| 4 · tout fini | `✅ 14 réussi(s) · ❌ 0 à corriger · ⏳ 0 pas encore fait(s)` |

🔮 de l'étape 3 : **un seul** test de P00.4 échoue (les valeurs toutes égales). Si tu en attendais deux, c'est sans doute à cause de la liste vide : `min([])` lève déjà une `ValueError`, que le test accepte.

Si `git status` montrait des fichiers de `modules/` à l'étape 5, c'est qu'ils ont été modifiés par erreur : `git restore modules/` les remet dans leur état d'origine (après avoir copié ton code dans `mon_travail/` s'il y était).

### P00.8 — Ta reconversion en 60 secondes 💼

Il n'y a pas de réponse unique ; voici un modèle à adapter.

> « J'ai travaillé X ans comme [métier], où je [une réalisation concrète, si possible chiffrée]. En [année], j'ai [déclic concret : un projet, un problème rencontré] et j'ai décidé de me reconvertir vers l'IA. Depuis, je me forme de façon structurée : la théorie du deep learning et ses mathématiques, et la pratique d'ingénieur sur mon propre serveur, où j'entraîne, j'optimise et je déploie des modèles. Mon dernier projet [nom] : [une phrase avec un résultat chiffré]. Je vise un poste de ML engineer, parce que j'aime [construire des systèmes qui marchent en vrai / la rigueur des tests] et que mon expérience de [métier précédent] m'apporte [atout transférable]. »

**Relances probables** : « Qu'est-ce qui a été le plus difficile ? » ; « Montrez-moi un projet » (aie ton dépôt GitHub prêt) ; « Pourquoi pas data scientist ? ».

**Erreurs qui coûtent cher** : réciter son CV dans l'ordre chronologique ; rester vague (« je suis passionné ») sans exemple vérifiable ; s'excuser d'être en reconversion au lieu de montrer ce que l'expérience précédente apporte.
