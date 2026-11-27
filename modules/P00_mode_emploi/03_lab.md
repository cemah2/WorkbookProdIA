# P00 · Lab — le cycle complet, jusqu'au commit (exercice P00.7)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` (ou ton ordinateur), dans le dossier du dépôt, environnement activé |
| **Durée** | 10 min |
| **Ce qui change sur le système** | des fichiers créés dans `mon_travail/`, un commit dans ton dépôt local |
| **Snapshot conseillé** | non |

Note dans ta feuille de réponses (`mon_travail/P00_mode_emploi/06_mes_reponses.md`, section P00.7) la ligne `✅ … · ❌ … · ⏳ …` du bilan à chaque étape marquée 📝.

## Étape 1 · Démarrer le module

```bash
cd ~/WorkbookProdIA                  # adapte le chemin à l'endroit où tu as cloné le dépôt
source .venv/bin/activate
python tools/start_module.py P00
```

**Résultat attendu** : des lignes `✅ créé` pour tes fichiers de suivi, ta copie des katas et ta feuille de réponses (si tu as déjà lancé la commande, `🔒 conservé`).

**Vérifier** : `ls mon_travail/P00_mode_emploi/katas/` affiche `premiers_pas.py`.

## Étape 2 · Le bilan de départ 📝

```bash
python -m pytest modules/P00_mode_emploi -q
```

**Résultat attendu** : `✅ 0 réussi(s) · ❌ 4 à corriger · ⏳ 10 pas encore fait(s)`. Les 4 ❌ viennent de `word_count`, déjà écrite mais boguée (P00.6) ; les 10 ⏳, de `min_max_scale` et `accuracy`, pas encore écrites.

## Étape 3 · Un premier essai, volontairement incomplet 📝

Ouvre ta copie `mon_travail/P00_mode_emploi/katas/premiers_pas.py` (dans VS Code, ou avec `nano`). Dans `min_max_scale`, remplace la ligne `raise NotImplementedError("P00.4")` par une version qui oublie les cas particuliers :

```python
    low, high = min(values), max(values)
    return [(v - low) / (high - low) for v in values]
```

Relance les tests.

> 🔮 Avant de relancer : sur les 5 tests de P00.4, combien vont échouer, d'après toi ? Écris ta prédiction, puis relance et compare.

**Résultat attendu** : `✅ 4 réussi(s) · ❌ 5 à corriger · ⏳ 5 pas encore fait(s)`. Les 5 tests de P00.4 ne sont plus ⏳ : quatre passent, un échoue, avec la ligne `❌ test_min_max_scale_constant_values_give_zeros → ZeroDivisionError: float division by zero` (quand toutes les valeurs sont égales, `high - low` vaut 0).

Le test de la liste vide passe… par chance : `min([])` lève lui-même une `ValueError`. Tape `python -c "min([])"` pour lire son message : `min() iterable argument is empty`. Le contrat est respecté, mais l'utilisateur de ta fonction ne comprendra pas d'où vient l'erreur. À l'étape 4, lève ta propre `ValueError`, avec un message qui parle de `min_max_scale`.

## Étape 4 · Finir les katas 📝

Complète `min_max_scale` (les deux cas particuliers), puis `accuracy` (P00.5), puis corrige `word_count` (P00.6). Relance les tests après chaque fonction.

**Résultat attendu** à la fin : `✅ 14 réussi(s) · ❌ 0 à corriger · ⏳ 0 pas encore fait(s)`.

## Étape 5 · Commiter ton travail

```bash
git status                           # vérifie : seuls des fichiers de mon_travail/ apparaissent
git add mon_travail/
git commit -m "P00 : katas P00.4 à P00.6"
```

**Résultat attendu** : `git log --oneline -1` affiche ton commit.

> 🏭 Si ton dépôt est relié à GitHub avec tes droits d'écriture, termine par `git pull --rebase` puis `git push`. Le module P02 explique en détail ce que font ces commandes et comment résoudre un conflit.

## Nettoyage

Rien à nettoyer : ton travail reste dans `mon_travail/`.
