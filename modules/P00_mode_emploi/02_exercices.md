# P00 · Mode d'emploi du workbook — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P00_mode_emploi/06_mes_reponses.md` (créée par `python tools/start_module.py P00`), et ton code dans `mon_travail/P00_mode_emploi/katas/premiers_pas.py`. Ne modifie pas les fichiers de `modules/` : ils sont mis à jour par `git pull`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P00.1 | Où écrire quoi ? | 🧠 | ★ | 3 min |
| P00.2 | Lire un bilan de tests | 🧠 | ★ | 3 min |
| P00.3 | Bloqué : que faire ? | 🧠 | ★ | 3 min |
| P00.4 | `min_max_scale` | 🔨 | ★ | 8 min |
| P00.5 | `accuracy` | 🔨 | ★ | 8 min |
| P00.6 | Le bug de `word_count` | 🐛 | ★ | 5 min |
| P00.7 | Le cycle complet, jusqu'au commit | 🧪 | ★ | 10 min |
| P00.8 | Ta reconversion en 60 secondes | 💼 | ★ | 5 min |

---

## 🧠 Compréhension

### P00.1 — Où écrire quoi ? 🧠 ★ ⏱️ 3 min
*P00 §2 et §3*

Pour chaque action, donne le chemin du fichier ou du dossier (le module est P00, dossier `P00_mode_emploi`).

a) Tu écris le code de la fonction `min_max_scale`.
b) Tu écris ta réponse à la question b) de cet exercice.
c) Tu veux lire le deuxième indice de l'exercice P00.5.
d) Tu notes ce que tu as fait aujourd'hui et ce qui a coincé.
e) Vrai ou faux : si tu relances `python tools/start_module.py P00` après avoir écrit ton code, ta copie est remplacée par le fichier de départ.

### P00.2 — Lire un bilan de tests 🧠 ★ ⏱️ 3 min
*P00 §4*

Après une séance de travail sur un module imaginaire P42, tu lances ses tests et tu obtiens ce bilan :

```text
------------------------------- Bilan (learner) --------------------------------
❌ test_mean_of_rows → AssertionError: mean_of_rows([[1, 2], [3, 5]]) : attendu [1.5, 4.0], obtenu [2.0, 3.5]
⏳ à faire : P42.6 (3 tests)
✅ 9 réussi(s) · ❌ 1 à corriger · ⏳ 3 pas encore fait(s)
```

a) Combien de tests passent ?
b) Quel exercice n'as-tu pas encore commencé ?
c) Que renvoie actuellement ta fonction `mean_of_rows` pour l'entrée `[[1, 2], [3, 5]]` ? Que devrait-elle renvoyer ?
d) En comparant les deux résultats, quelle erreur soupçonnes-tu dans ton code ?

### P00.3 — Bloqué : que faire ? 🧠 ★ ⏱️ 3 min
*P00 §6*

Vrai ou faux ? Justifie en une phrase.

a) Bloqué depuis 5 minutes sur un kata, j'ouvre directement la solution : c'est plus efficace.
b) Après 15 minutes bloqué, je lis l'indice 1, puis je cherche encore 5 minutes avant l'indice 2.
c) Si un test échoue et que je suis sûr de mon code, je modifie le test.
d) Claude en mode tuteur me guide par des questions, sans me donner la réponse.

---

## 🔨 Katas

Les katas sont dans ta copie `mon_travail/P00_mode_emploi/katas/premiers_pas.py`. Pour chacun : lis la docstring (le contrat), écris le corps de la fonction à la place de `raise NotImplementedError(...)`, puis lance :

```bash
python -m pytest modules/P00_mode_emploi -q
```

### P00.4 — `min_max_scale` 🔨 ★ ⏱️ 8 min
*P00 §4*

Écris `min_max_scale(values)`, qui ramène une liste de nombres entre 0 et 1 : la plus petite valeur devient 0, la plus grande 1, et chaque valeur $v$ devient $\dfrac{v - \min}{\max - \min}$.

Le contrat complet est dans la docstring. Fais attention à trois cas : la liste vide (`ValueError`), toutes les valeurs égales (une liste de `0.0`), et la liste d'entrée, qui ne doit pas être modifiée.

> 🏭 Cette opération s'appelle une **normalisation min-max**. Elle sert à mettre des features d'échelles différentes sur la même échelle avant d'entraîner un modèle (workbookIA, ch. 12).

### P00.5 — `accuracy` 🔨 ★ ⏱️ 8 min
*P00 §4*

Écris `accuracy(y_true, y_pred)`, la proportion de prédictions égales aux vraies étiquettes. Exemple : avec les vraies étiquettes `["cat", "dog", "dog", "cat"]` et les prédictions `["cat", "dog", "cat", "cat"]`, trois prédictions sur quatre sont justes, donc l'accuracy vaut 0,75.

Lève une `ValueError` si les deux listes n'ont pas la même longueur, ou si elles sont vides.

> 🏭 Un des tests compare ton résultat à celui de `accuracy_score` de scikit-learn sur des étiquettes aléatoires. Comparer son code à une bibliothèque de confiance (un **oracle**) est une façon courante de le tester.

### P00.6 — Le bug de `word_count` 🐛 ★ ⏱️ 5 min
*P00 §4*

La fonction `word_count(text)` est déjà écrite, mais elle a un bug : quatre tests échouent. Lis les messages des ❌, trouve ce qui ne va pas, et corrige la fonction (une seule ligne à changer).

---

## 🧪 Lab

### P00.7 — Le cycle complet, jusqu'au commit 🧪 ★ ⏱️ 10 min
*P00 §3, §4 et §7*

Suis `03_lab.md` : tu démarres le module, tu observes le bilan à chaque étape (⏳, puis ❌, puis ✅), et tu termines par un commit de ton travail. Note dans ta feuille de réponses le bilan obtenu à chaque étape.

---

## 💼 Entretien

### P00.8 — Ta reconversion en 60 secondes 💼 ★ ⏱️ 5 min
*P00 §1*

Un recruteur te demande : « Parlez-moi de votre parcours. Pourquoi l'IA ? »

Prépare une réponse de 60 secondes, que tu diras **à voix haute** (chronomètre-toi). Structure conseillée : d'où tu viens (une phrase), ce qui t'a amené à l'IA (une phrase, concrète), ce que tu as appris et construit (deux ou trois phrases, avec des exemples vérifiables), le poste que tu vises et pourquoi (une phrase). Écris les mots-clés dans ta feuille de réponses ; tu la mettras à jour à chaque projet terminé.
