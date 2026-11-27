# MÉTHODE — étudier avec WorkbookProdIA, et piloter Claude

Ce guide est pour toi : comment travailler un module, comment faire avancer le workbook avec Claude, et les demandes à copier-coller.

## 1. Principes

1. **Une spécification, un plan.** `docs/BIBLE.md` fixe les règles (format, niveau d'explication, outillage) ; `docs/PLAN.md` fixe le contenu de chaque module. Chaque session de génération les relit : c'est ce qui garde le module P20 cohérent avec le module P02.
2. **Un module par conversation.** Claude travaille mieux avec un contexte neuf. Le dépôt GitHub sert de mémoire : `suivi/PROGRESS.md` dit où on en est.
3. **Un ou deux modules d'avance.** Tu étudies le module N pendant que N+1 existe déjà. Tes retours sur N (trop long, pas clair, trop facile) améliorent les suivants.
4. **Rien n'est publié sans avoir tourné.** Claude exécute les tests et les labs qu'il peut exécuter ; ce qui demande ton homelab ou un GPU est listé « à valider » dans `suivi/PROGRESS.md`.

## 2. Ta routine pour un module

1. Vérifie dans `docs/PLAN.md` §3 que c'est le bon moment (point de synchronisation avec workbookIA).
2. `python tools/start_module.py P07` : copie tes fichiers de travail dans `mon_travail/`.
3. Lis l'en-tête de la fiche, « Ce que tu sauras faire » et « L'essentiel en 10 lignes » (5 minutes).
4. Lis la fiche section par section ; après chaque section, fais les exercices qu'elle indique.
5. Katas : `python -m pytest modules/P07_… -q` jusqu'à ne plus avoir que des ✅.
6. Lab : suis `03_lab.md` ; écris chaque 🔮 **avant** d'exécuter.
7. Corrige avec `05_solutions.md` ; réponds aux 💼 **à voix haute**.
8. Importe les flashcards ; note ta séance dans ton journal ; coche ton tableau de bord ; commite `mon_travail/`.
9. Envoie ton retour à Claude (demande E ci-dessous) : c'est ce qui calibre la suite.

**Règle des 15 minutes** : bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3 ; la solution seulement après.

## 3. Les demandes à faire à Claude

Copie la demande, remplace ce qui est entre `{{ }}`. Pour que Claude lise ton travail (demandes C et E), pousse d'abord `mon_travail/` sur GitHub.

### G1 · Générer le module suivant

```text
Dépôt de travail : https://github.com/cemah2/WorkbookProdIA
Génère le module {{P01}} en suivant docs/BIBLE.md et docs/PLAN.md.
Lis d'abord CLAUDE.md, docs/BIBLE.md en entier, la section du module dans docs/PLAN.md et suivi/PROGRESS.md.
Vérifie tout ce qui est daté (versions d'outils, état de l'art) par recherche web.
À la fin : python tools/check_repo.py sans problème, PROGRESS.md à jour, commit et push sur main,
puis un rapport : nombre d'exercices par type, durée estimée, ce qui reste à valider sur mon homelab ou sur Kaggle, écarts au plan.
```

### R · Reprendre une session interrompue

```text
Dépôt : https://github.com/cemah2/WorkbookProdIA
La session de génération du module {{P07}} s'est interrompue. Lis CLAUDE.md, docs/BIBLE.md, suivi/PROGRESS.md
et l'état du dossier du module (fichier EN_COURS.md s'il existe), puis reprends exactement où elle s'est arrêtée.
```

### G2 · Correction ciblée

```text
Dépôt : https://github.com/cemah2/WorkbookProdIA
Dans le module {{P03}}, {{décris le problème : énoncé ambigu, test faux, commande qui échoue sur mon homelab avec tel message…}}.
Corrige en respectant docs/BIBLE.md, vérifie avec tools/check_repo.py, note le correctif dans suivi/PROGRESS.md, commit et push.
```

### E · Retour d'étude (calibrage)

```text
Dépôt : https://github.com/cemah2/WorkbookProdIA
J'ai terminé le module {{P02}}. Mon travail est dans mon_travail/{{P02_…}} (poussé sur GitHub).
Temps passé : {{8 h}}. Trop facile / adapté / trop dur : {{…}}. Pas clair : {{…}}. Ce qui m'a plu : {{…}}.
Résultats du lab à valider : {{colle les bilans ou les mesures}}.
Mets à jour suivi/PROGRESS.md (calibrage, validations) et ajuste les modules suivants si besoin.
```

### T · Tuteur

```text
Sois mon tuteur pour l'exercice {{P07.4}} de https://github.com/cemah2/WorkbookProdIA.
Ne me donne pas la solution : pose-moi des questions, donne-moi une piste à la fois, et vérifie que j'ai compris.
Voici où j'en suis : {{ton code ou ton raisonnement, et le message d'erreur}}.
```

### C · Correction de mon travail

```text
Corrige mon travail du module {{P06}} (ou du projet {{PJ1}}) : https://github.com/cemah2/WorkbookProdIA, dossier mon_travail/{{…}}.
Utilise les corrigés du module (ou la GRILLE.md du projet). Pour chaque point : ce qui est juste, ce qui manque,
une piste pour l'améliorer, sans réécrire mon code à ma place. Termine par une note (projets) et trois exercices de remédiation si besoin.
N'écris rien dans mon_travail/.
```

### S · Entretien blanc (module P24)

```text
Fais-moi passer un entretien blanc de {{ML system design / ML coding / discussion de recherche}} pour un poste de {{ML engineer}}, en {{45}} minutes.
Une question à la fois, relances comprises, comme un vrai recruteur. À la fin : note sur 20, points forts, points à travailler, et les réponses modèles.
```

### M · Modifier la bible ou le plan

```text
Dépôt : https://github.com/cemah2/WorkbookProdIA
Modifie {{docs/BIBLE.md ou docs/PLAN.md}} : {{le changement voulu}}.
Note la décision au §20 de la BIBLE, dis-moi quels modules déjà publiés sont concernés, commit et push.
```

## 4. Problèmes fréquents

| Symptôme | Que faire |
|---|---|
| Un module utilise un mot ou une commande jamais expliqués | G2, en citant la règle BIBLE §9 et l'endroit exact |
| Une commande d'un lab échoue sur ton homelab | G2, avec la commande, le message complet et la sortie de `python 00_setup/check_env.py` |
| Un module est trop long ou trop dur | E (retour d'étude) : le calibrage s'applique aux modules suivants |
| Tu veux changer l'ordre, ajouter ou retirer un module | M (modifier le plan) |
| La session de génération s'est arrêtée | R (reprendre) |
