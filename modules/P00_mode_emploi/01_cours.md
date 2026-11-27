# P00 · Mode d'emploi du workbook — fiche de cours

| | |
|---|---|
| **Durée** | 1 h (lecture 25 min, exercices 35 min) |
| **Métiers** | tous |
| **Quand** | après le chapitre 0A de workbookIA, sur la VM `dev` créée au module P01 (la fiche peut se lire avant) |
| **Prérequis** | workbookIA 0A (Python, §100.11.1 git, §100.11.3 pytest) ; le dépôt installé (`00_setup/README.md`) |
| **Matériel** | 🖥️ la VM `dev`, ou n'importe quel ordinateur sous Linux, macOS ou Windows avec WSL |

## Ce que tu sauras faire

1. **Retrouver** dans un module la fiche, les exercices, les indices et les solutions.
2. **Démarrer** un module avec `start_module.py`, et dire pourquoi ton travail va dans `mon_travail/`.
3. **Lancer** les tests d'un module et **lire** leur bilan : ⏳ pas encore fait, ❌ à corriger, ✅ réussi.
4. **Te débloquer** dans le bon ordre : indices, puis solutions, puis Claude en tuteur.
5. **Suivre** ta progression : journal, tableau de bord, flashcards, commits.

## L'essentiel en 10 lignes

1. Ce workbook est la partie **pratique** de ta reconversion ; workbookIA et workbookMaths en sont la théorie. Les trois avancent **en parallèle**.
2. Le tableau de synchronisation (`docs/PLAN.md` §3) dit quel module faire à quel moment de workbookIA.
3. Un module = une fiche (`01_cours.md`), des exercices (`02_exercices.md`), un lab (`03_lab.md`), des indices (`04_indices.md`) et des solutions (`05_solutions.md`).
4. `python tools/start_module.py P07` copie dans `mon_travail/` ce que tu vas modifier. Tu ne travailles **que** là.
5. Un **kata** est une fonction à écrire d'après un contrat (sa docstring) ; des tests vérifient ton code.
6. `python -m pytest modules/P07_… -q` lance ces tests sur ton code ; le bilan affiche ⏳, ❌ et ✅.
7. Un **lab** est une manipulation guidée sur ton homelab ou sur Kaggle (pour le GPU), avec le résultat attendu à chaque étape.
8. 🔮 : écris ta prédiction **avant** d'exécuter. C'est en se trompant qu'on apprend le plus.
9. Bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3 ; la solution seulement après.
10. Note chaque séance dans ton journal et commite ton travail : ton dépôt est ton portfolio.

---

## §1 · Pourquoi ce workbook, et comment il s'articule avec les deux autres

**Pourquoi.** workbookIA t'apprend comment fonctionnent les modèles ; workbookMaths, les mathématiques qui les expliquent. Mais un recruteur demandera aussi : « Sais-tu entraîner un modèle proprement, le mettre en production, le faire tourner vite, reproduire un papier ? ». C'est le rôle de WorkbookProdIA : apprendre les gestes du métier, sur une vraie infrastructure, ton serveur Proxmox.

> 💡 **Intuition** — Pense à une école de cuisine. workbookIA est le cours de chimie des aliments ; workbookMaths, les mathématiques des proportions ; WorkbookProdIA, le service en cuisine, avec de vrais fourneaux et de vrais délais. L'analogie s'arrête là : ici, tu peux tout casser et recommencer, grâce aux snapshots du module P01 (un snapshot est une photo de l'état complet d'une machine virtuelle, qu'on restaure en un clic).

**Les trois métiers visés.** La filière principale est **ML Engineer** (concevoir, entraîner, optimiser et déployer des modèles). La filière secondaire est **AI Research Engineer** (lire des papiers, implémenter des architectures, mener des expériences rigoureuses). La robotique intelligente est une **option** en fin de parcours (phase 6). Le détail est dans `annexes/metiers.md`.

**En parallèle, pas après.** Tu n'attends pas la fin de workbookIA pour commencer ici. Chaque module a un point d'entrée : « après le chapitre 9 », « après B3 »… Le tableau complet est dans `docs/PLAN.md` §3. Un module ne suppose que ce que tu as déjà vu à ce moment-là. Quand il a besoin d'une notion que tu n'as pas encore rencontrée, il t'en donne le minimum dans un encadré 🧩.

> 🏭 **En entreprise** — Un ML engineer passe une petite partie de son temps à choisir un modèle, et la plus grande à tout ce qui l'entoure : les données, les tests, l'infrastructure, le déploiement, la surveillance. Ce workbook suit cette proportion.

*Exercices : P00.1.*

## §2 · L'anatomie d'un module

Chaque module est un dossier de `modules/`, nommé d'après son code et son sujet, par exemple `modules/P07_pytorch_capot/`. Il contient toujours les mêmes fichiers.

| Fichier ou dossier | Ce qu'il contient | Ce que tu en fais |
|---|---|---|
| `01_cours.md` | la fiche de cours | tu la lis en premier, section par section |
| `02_exercices.md` | tous les énoncés, numérotés `P07.1`, `P07.2`… | tu fais les exercices dans l'ordre |
| `03_lab.md` | le lab : une manipulation guidée pas à pas | tu le suis sur ton homelab ou sur Kaggle |
| `04_indices.md` | trois indices par exercice | seulement quand tu es bloqué (§6) |
| `05_solutions.md` | les corrigés commentés | après avoir vraiment essayé |
| `06_mes_reponses.md` | un modèle de feuille de réponses | copié dans `mon_travail/` : tu écris dedans |
| `flashcards.csv` | 10 à 20 cartes de révision | tu les importes dans Anki (§7) |
| `katas/` | le code à compléter | copié dans `mon_travail/` : tu codes dedans |
| `tests/` | les tests de tes katas | tu les lances (§4), tu ne les modifies pas |
| `solutions/` | le code de référence | après avoir vraiment essayé |

**Comment lire une fiche.** Chaque fiche commence par un tableau (durée, métiers, moment, prérequis, matériel), puis « Ce que tu sauras faire » et « L'essentiel en 10 lignes ». Lis ces trois blocs d'abord : en cinq minutes, tu sais où tu vas. Ensuite, chaque section `§1`, `§2`… explique une notion et se termine par la liste des exercices qui la pratiquent. On cite une section ainsi : « P07 §3 ». Le numéro d'un exercice, lui, s'écrit avec un point : « P07.3 ».

**Les encadrés.** Ils reviennent dans tous les modules.

| Encadré | Signification |
|---|---|
| 💡 **Intuition** | une image pour comprendre, avec sa limite |
| 📖 **Définition** | la définition exacte, à retenir |
| ⚠️ **Piège** | une erreur fréquente : son symptôme et son remède |
| 🔗 **Pont** | un renvoi vers workbookIA ou workbookMaths, quand la théorie y est |
| 🧩 **Le minimum à savoir** | une notion que tu n'as pas encore vue, réduite à l'essentiel |
| 🏭 **En entreprise** | comment on fait au travail, ce qu'attend un recruteur |
| 🖥️ **Homelab** | ce qui concerne ton serveur Proxmox |
| 🚀 **GPU** | à faire sur Kaggle (gratuit), avec le résultat de référence si tu ne peux pas ; 🚀⁺ : extension facultative sur Colab Pro ou RunPod (payants) |
| 🕰️ **Mise à jour** | ce qui a changé récemment dans un outil ou une pratique |

*Exercices : P00.1.*

## §3 · Ton espace : `mon_travail/` et `start_module.py`

**Pourquoi.** Le dépôt évolue : de nouveaux modules arrivent, des corrections aussi, et tu les récupères avec `git pull`. Si tu modifiais directement les fichiers du dépôt, chaque mise à jour risquerait d'entrer en conflit avec ton travail (deux versions différentes du même fichier, que git ne sait pas fusionner seul).

> 💡 **Intuition** — Le dossier `modules/` est le manuel de la bibliothèque : tout le monde a le même, il est mis à jour, on n'écrit pas dedans. `mon_travail/` est ton cahier personnel : personne d'autre n'y écrit, et le manuel peut changer sans toucher à tes notes.

> 📖 **Définition** — `mon_travail/` est le seul dossier où tu écris. **Claude n'y écrit jamais** (il peut seulement le lire, si tu lui demandes de corriger ton travail). `tools/start_module.py` y copie, pour un module donné, les fichiers que tu vas modifier, **sans jamais écraser un fichier qui existe déjà**.

**Exemple.** Depuis la racine du dépôt, avec l'environnement activé :

```bash
python tools/start_module.py P00
```

```text
Module P00_mode_emploi : copie dans mon_travail/
  ✅ créé      mon_travail/suivi/journal.md
  ✅ créé      mon_travail/suivi/tableau_de_bord.md
  ✅ créé      mon_travail/P00_mode_emploi/katas/premiers_pas.py
  ✅ créé      mon_travail/P00_mode_emploi/06_mes_reponses.md
```

La commande accepte aussi `p0` ou `0`. Si tu la relances, chaque fichier déjà présent est marqué `🔒 conservé` : ton travail n'est jamais écrasé. `python tools/start_module.py --list` liste les modules publiés.

> ⚠️ **Piège : travailler dans `modules/`** — Si tu complètes `modules/P00_mode_emploi/katas/premiers_pas.py` au lieu de ta copie, les tests ne voient pas ton code (ils lisent `mon_travail/`), et le prochain `git pull` peut entrer en conflit. Remède : `git restore modules/` remet le dépôt dans son état d'origine (⚠️ cela efface tes modifications dans `modules/` : copie d'abord ton code dans `mon_travail/`).

*Exercices : P00.1, P00.7.*

## §4 · Les katas et les tests : ⏳ ❌ ✅

**Pourquoi.** Pour apprendre à coder, il faut savoir tout de suite si ton code est juste, sans regarder la solution. Les tests automatiques le disent.

> 📖 **Définition** — Un **kata** (le mot vient des arts martiaux : un enchaînement qu'on répète pour l'automatiser) est une fonction à écrire d'après son **contrat** : sa docstring dit ce qu'elle reçoit, ce qu'elle renvoie, et ce qu'elle fait dans les cas particuliers. Au départ, son corps ne contient que `raise NotImplementedError("P00.4")`, une instruction qui signifie « pas encore écrit ».

> 🔗 **Pont** — Tu as vu pytest au chapitre 0A de workbookIA (§100.11.3) : un test est une fonction `test_…` qui appelle ton code et vérifie le résultat avec `assert`. Ici, tu n'écris pas les tests, tu les lances.

**Lancer les tests d'un module.**

```bash
python -m pytest modules/P00_mode_emploi -q
```

`-q` (*quiet*) raccourcit l'affichage. Les tests lisent **ta** copie, dans `mon_travail/`. À la fin, un bilan résume l'état de ton travail. Voici le bilan réel juste après `start_module.py`, avant d'avoir écrit une ligne :

```text
------------------------------- Bilan (learner) --------------------------------
❌ test_word_count[empty-text] → AssertionError: word_count('') : attendu 0, obtenu 1
❌ test_word_count[two-spaces-in-a-row] → AssertionError: word_count('deep  learning') : attendu 2, obtenu 3
❌ test_word_count[line-break] → AssertionError: word_count('deep\nlearning') : attendu 2, obtenu 1
❌ test_word_count[tabs-and-trailing-space] → AssertionError: word_count('deep\tlearning  in\n production ') : attendu 4, obtenu 5
⏳ à faire : P00.4 (5 tests), P00.5 (5 tests)
✅ 0 réussi(s) · ❌ 4 à corriger · ⏳ 10 pas encore fait(s)
Lis la première ligne de chaque échec ci-dessus : elle dit ce qui était attendu.
```

Comment le lire :

| Symbole | Sens | Que faire |
|---|---|---|
| ⏳ | la fonction lève encore `NotImplementedError` : tu ne l'as pas écrite | l'écrire |
| ❌ | la fonction existe, mais un test échoue | lire la ligne `→` : elle dit ce qui était attendu et ce que ton code a renvoyé |
| ✅ | tous les tests de la fonction passent | passer à la suite |
| 📂 | ta copie n'existe pas | lancer `start_module.py` |

Ici, `word_count` est déjà écrite, mais avec un bug : c'est l'exercice de débogage P00.6, d'où les ❌ dès le départ.

**Plus de détails.** Au-dessus du bilan, pytest affiche pour chaque échec la ligne du test qui a échoué. Pour ne lancer qu'un test : `python -m pytest modules/P00_mode_emploi -q -k word_count` (`-k` filtre par nom).

> ⚠️ **Piège : modifier les tests pour les faire passer** — Les tests sont la référence. S'ils échouent, c'est ton code qu'il faut changer. (Si tu penses vraiment qu'un test est faux, signale-le : `docs/METHODE.md`.)

> 🏭 **En entreprise** — Le code d'une équipe est couvert de tests, lancés automatiquement à chaque modification (l'intégration continue, module P02). Lire un échec de test et remonter à sa cause est un geste quotidien.

**Pour information** : `--impl=ref` lance les tests sur le code de référence (ils doivent tous passer), et `--impl=stubs` sur les fichiers de départ (ils doivent tous échouer). Ces deux options servent surtout à vérifier le workbook lui-même.

*Exercices : P00.2, P00.4, P00.5, P00.6, P00.7.*

## §5 · Les labs, les prédictions 🔮 et les mesures 📏

**Le lab** (`03_lab.md`) est une manipulation guidée : créer une machine virtuelle, déployer un service, profiler un entraînement… Chaque étape donne la commande, le **résultat attendu** et un moyen de vérifier. Le haut du lab dit sur quelle machine il se fait, combien de temps il prend, et s'il faut prendre un snapshot avant.

**La prédiction 🔮.** Avant certaines exécutions, le lab te demande de prédire le résultat (un nombre, un choix) et de l'écrire dans ta feuille de réponses. Ensuite seulement, tu exécutes et tu compares.

> 💡 **Intuition** — Prédire t'oblige à faire tourner ton modèle mental. Quand la réalité le contredit, tu sais exactement quoi corriger dans ta compréhension. Sans prédiction, tout résultat paraît « logique » après coup.

**La mesure 📏.** Certains labs te font mesurer (une durée, une taille, un débit) et remplir un tableau. La solution donne l'ordre de grandeur mesuré à la génération du module, avec la machine utilisée : tes chiffres seront un peu différents, mais du même ordre.

*Exercices : P00.7.*

## §6 · Te débloquer : indices, solutions, Claude

L'effort de chercher est ce qui fait apprendre. Mais rester bloqué une heure ne sert à rien. La règle :

1. **Bloqué 15 minutes** → lis l'**indice 1** (`04_indices.md`) : il dit où chercher.
2. **Encore 5 minutes** → l'**indice 2** : la méthode.
3. Puis l'**indice 3** : le squelette, ou les deux ou trois lignes clés.
4. **La solution** (`05_solutions.md`, `solutions/`) seulement après, ou pour comparer avec ce que tu as écrit.

Tu peux aussi demander à **Claude en mode tuteur** : il te guide par des questions sans te donner la réponse. Les demandes à copier-coller (tuteur, correction de ton travail, retour sur un module) sont dans `docs/METHODE.md`.

> ⚠️ **Piège : lire la solution « pour voir »** — Une solution lue avant d'avoir cherché donne l'impression d'avoir compris, mais ne s'apprend pas. Si tu l'as lue trop tôt, refais l'exercice le lendemain sans la regarder.

*Exercices : P00.3.*

## §7 · Suivre ta progression

- **Le journal** (`mon_travail/suivi/journal.md`) : à chaque séance, trois lignes : ce que tu as fait, ce qui a coincé, ce que tu feras la prochaine fois.
- **Le tableau de bord** (`mon_travail/suivi/tableau_de_bord.md`) : une case par module et par projet.
- **Les flashcards** : chaque module a son fichier `flashcards.csv`, au même format que ceux de workbookIA ; importe-le dans Anki (pas à pas : l'annexe `anki.md` de workbookIA). Dix minutes de révision par jour valent mieux qu'une heure le dimanche.
- **Les commits** : ton travail dans `mon_travail/` se versionne comme du code. Un commit par séance, avec un message clair (« P00 : katas P00.4 à P00.6 »). Ton historique GitHub montrera ta régularité à un recruteur.

```bash
git add mon_travail/
git commit -m "P00 : katas P00.4 à P00.6"
git pull --rebase          # récupère d'abord les nouveautés du dépôt
git push
```

> ⚠️ **Piège : `git add .`** — Cette commande ajoute aussi les fichiers que tu aurais modifiés par erreur dans `modules/`. Préfère `git add mon_travail/`, et vérifie avec `git status` avant de commiter.

*Exercices : P00.7, P00.8.*

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause | Remède |
|---|---|---|
| Les tests affichent 📂 | ta copie n'existe pas | `python tools/start_module.py P00` |
| Ton code est écrit mais les tests affichent ⏳ | tu as modifié `modules/…/katas/` au lieu de `mon_travail/…/katas/`, ou laissé un `raise NotImplementedError` | coder dans ta copie, supprimer la ligne `raise NotImplementedError` |
| `No module named pytest` ou `sklearn` | l'environnement virtuel n'est pas activé | `source .venv/bin/activate` |
| `git pull` signale un conflit | un fichier de `modules/` a été modifié | sauvegarder ton code dans `mon_travail/`, puis `git restore modules/` |
| Tu ne retiens rien d'une semaine sur l'autre | pas de révision espacée | flashcards chaque jour, journal à chaque séance |

## Auto-évaluation

- [ ] Je sais dans quel fichier écrire mon code, et dans lequel écrire mes réponses.
- [ ] Je sais démarrer un module et lancer ses tests.
- [ ] Je sais lire un bilan : ce que signifient ⏳, ❌, ✅ et 📂.
- [ ] Je sais trouver ce qu'un test attendait quand il échoue.
- [ ] Je connais la règle des 15 minutes.
- [ ] Je sais quel module faire ensuite, d'après le tableau de synchronisation.

## Pour aller plus loin

- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/) (MIT, en anglais) : un cours gratuit sur le terminal, git et les outils du développeur, qui complète les modules P01 et P02.
- [Documentation de pytest](https://docs.pytest.org/) (en anglais) : la référence, quand tu voudras écrire tes propres tests (module P02).
- `docs/METHODE.md` : comment étudier, et comment demander de l'aide à Claude.
