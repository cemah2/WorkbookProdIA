# P05 · Des expériences reproductibles — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P05_experiences/06_mes_reponses.md` (créée par `python tools/start_module.py P05`, étape A du lab), et tes katas dans `mon_travail/P05_experiences/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`.
> **Ordre conseillé** : l'étape A du lab d'abord (elle installe MLflow, Optuna et Hydra) ; les questions P05.1 à P05.6 au fil de la lecture de la fiche ; les katas P05.7 à P05.11 ; la suite du lab (P05.12 à P05.14 ; l'étape D demande les katas P05.7 à P05.9, l'étape E le kata P05.10) ; les entretiens (P05.15 à P05.17) à la fin.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P05.1 | Entrée, sortie, ou rien du tout ? | 🧠 | ★ | 8 min |
| P05.2 | Où se cache le hasard ? | 🧠 | ★★ | 10 min |
| P05.3 | Que vaut la configuration finale ? | 🧠 | ★★ | 12 min |
| P05.4 | Le vocabulaire de MLflow | 🧠 | ★ | 8 min |
| P05.5 | Grille, hasard ou TPE ? | 🧠 | ★★ | 12 min |
| P05.6 | Comparer honnêtement | 🧠 | ★★ | 10 min |
| P05.7 | `seed_everything` | 🔨 | ★ | 15 min |
| P05.8 | Une configuration validée par dataclasses | 🔨 | ★★ | 35 min |
| P05.9 | Enregistrer un run dans MLflow | 🔨 | ★★ | 25 min |
| P05.10 | L'objectif d'une recherche Optuna | 🔨 | ★★ | 20 min |
| P05.11 | Le score qui change à chaque exécution | 🐛 | ★★ | 15 min |
| P05.12 | Ce que vaut la graine, à elle seule | 🔮 📏 | ★ | 15 min |
| P05.13 | Déployer MLflow et y suivre des entraînements | 🧪 | ★★ | 1 h 50 |
| P05.14 | Une recherche Optuna dans MLflow, et un run reproduit | 🧪 | ★★ | 1 h |
| P05.15 | « Un collègue n'arrive pas à reproduire votre résultat » | 💼 | ★★ | 5 min |
| P05.16 | « Comment choisissez-vous vos hyperparamètres ? » | 💼 | ★★ | 5 min |
| P05.17 | « Comment votre équipe suit-elle ses expériences et ses modèles ? » | 💼 | ★★ | 5 min |

---

## 🧠 Compréhension

### P05.1 — Entrée, sortie, ou rien du tout ? 🧠 ★ ⏱️ 8 min
*P05 §1 et §3*

Pour un entraînement de la forêt du lab, classe chaque élément : **entrée** de l'expérience (à enregistrer pour la refaire), **sortie** (métrique ou artefact), ou **ni l'un ni l'autre**. Justifie en quelques mots.

a) le commit git du code ; b) l'accuracy en validation croisée ; c) la graine ; d) le fichier du modèle entraîné ; e) la version de scikit-learn ; f) l'empreinte SHA-256 des données ; g) la couleur du thème de ton éditeur ; h) une image de la matrice de confusion ; i) `n_estimators` ; j) la durée de l'entraînement.

### P05.2 — Où se cache le hasard ? 🧠 ★★ ⏱️ 10 min
*P05 §2*

Vrai ou faux ? Justifie en une phrase.

a) `train_test_split(X, y, test_size=0.25)` donne le même découpage à chaque exécution.
b) `random.seed(0)` au début du script rend reproductible un `RandomForestClassifier()` sans `random_state`.
c) `os.environ["PYTHONHASHSEED"] = "0"` en première ligne d'un script rend reproductible l'ordre des `set` de chaînes **de ce script**.
d) Avec les mêmes graines, deux entraînements sur GPU donnent toujours le même résultat au bit près.
e) `model = RandomForestClassifier(random_state=np.random.RandomState(0))`, puis deux appels à `model.fit(X, y)` : les deux forêts sont identiques.
f) Une fois toutes les graines fixées, le score obtenu est le vrai score du modèle.

### P05.3 — Que vaut la configuration finale ? 🧠 ★★ ⏱️ 12 min
*P05 §4*

Avec la configuration Hydra du lab (`conf/config.yaml` : `defaults: [model: forest, _self_]`, `seed: 0`, `data.test_size: 0.25` ; `conf/model/forest.yaml` : `n_estimators: 100`, `max_depth: null`, `min_samples_leaf: 1` ; `conf/model/forest_fast.yaml` : `n_estimators: 20`, `max_depth: 8`, `min_samples_leaf: 2`), donne `model.n_estimators`, `model.max_depth` et `seed` pour :

a) `python train.py`
b) `python train.py model=forest_fast seed=2`
c) `python train.py model=forest_fast model.n_estimators=50`
d) `python train.py -m seed=0,1,2 model.n_estimators=100,300` : combien d'exécutions, et lesquelles ?
e) `python train.py model.max_depht=5` : que se passe-t-il ?
f) Que renvoie `yaml.safe_load` pour chacune de ces lignes : `lr: 1e-4`, `use_gpu: no`, `version: 2.10`, `max_depth: None` ?

### P05.4 — Le vocabulaire de MLflow 🧠 ★ ⏱️ 8 min
*P05 §5*

Pour chaque information, dis comment l'enregistrer dans MLflow (paramètre, métrique, tag, artefact, version du registre, alias), avec l'appel Python correspondant :

a) le learning rate ; b) la loss à chacune des 50 epochs ; c) une image de la matrice de confusion ; d) le commit git ; e) le modèle entraîné ; f) le nom stable par lequel le service de prédiction charge « le modèle en production ».

g) Sur ton homelab, où MLflow range-t-il les paramètres et les métriques, et où range-t-il le fichier du modèle ?

### P05.5 — Grille, hasard ou TPE ? 🧠 ★★ ⏱️ 12 min
*P05 §6*

a) Une grille de 4 hyperparamètres à 5 valeurs chacun : combien d'entraînements ? Et 5 hyperparamètres à 6 valeurs, chacun évalué en validation croisée à 5 folds ?
b) Deux hyperparamètres, dont un seul compte vraiment ; budget : 9 essais. Combien de valeurs **différentes** de celui qui compte une grille 3 × 3 essaie-t-elle ? Et 9 tirages au hasard ?
c) On cherche un learning rate entre 10⁻⁵ et 10⁻¹. Sur 20 tirages uniformes sur l'échelle **linéaire**, combien tombent en moyenne sous 10⁻³ ? Et sur 20 tirages sur l'échelle **logarithmique** ?
d) On maximise, avec `MedianPruner(n_startup_trials=5, n_warmup_steps=1)` et 12 essais déjà terminés. Un essai rapporte 0,90 au fold 0 (`step=0`), puis une moyenne de 0,91 au fold 1 (`step=1`) ; la médiane des essais terminés au fold 1 est 0,95. L'élagueur l'arrête-t-il ? Et avec `n_warmup_steps=2` ?
e) Pourquoi une recherche TPE lancée sur 4 processus en parallèle ne se refait-elle pas à l'identique, même avec `TPESampler(seed=0)` ?

### P05.6 — Comparer honnêtement 🧠 ★★ ⏱️ 10 min
*P05 §3 et §6*

Pour chaque situation, dis ce qui ne va pas (ou pourquoi tout va bien), et ce que tu ferais.

a) Un collègue lance 100 essais Optuna en notant chacun sur le **test**, et annonce l'accuracy de test du meilleur : 0,985.
b) « Mon nouveau réglage gagne 0,4 point d'accuracy » : un run de chaque, une graine chacun ; sur ce jeu de données, l'écart-type dû à la graine est de 0,45 point.
c) Le nouveau modèle a été réglé par 200 essais Optuna ; la référence garde ses valeurs par défaut.
d) Meilleure accuracy de validation croisée sur 30 essais Optuna : 0,979 ; accuracy de test du modèle final, réentraîné avec ces hyperparamètres : 0,973. Y a-t-il un bug ?
e) Le modèle promu `@champion` vient d'un run dont le tag `git_dirty` vaut `true`.

---

## 🔨 Katas et 🐛 débogage

Les katas sont dans `mon_travail/P05_experiences/katas/`. Le contrat complet est dans la docstring de chaque fonction ou classe. Pour les tester tous :

```bash
python -m pytest modules/P05_experiences -q
```

Pour un seul kata, donne son fichier de tests : `python -m pytest modules/P05_experiences/tests/test_seeds.py -q` (de même `test_config.py`, `test_tracking.py`, `test_search.py`, `test_unstable.py`). Les tests de P05.9 créent une base MLflow locale dans un dossier temporaire : pas besoin du serveur. Le kata 🐛 contient déjà du code : avant correction, ses tests apparaissent en ❌, pas en ⏳.

### P05.7 — `seed_everything` 🔨 ★ ⏱️ 15 min
*P05 §2 · `katas/seeds.py`*

Écris la fonction qui fixe, en un appel, le module `random`, le générateur global de NumPy, `PYTHONHASHSEED` (pour les processus enfants) et PyTorch s'il est installé, et qui renvoie un générateur NumPy. Les tests comparent les tirages à des générateurs neufs créés avec la même graine, lancent deux processus enfants, et remplacent PyTorch (pas encore installé) par un faux module qui note ses appels.

### P05.8 — Une configuration validée par dataclasses 🔨 ★★ ⏱️ 35 min
*P05 §4 · `katas/config.py`*

Les dataclasses `ModelConfig`, `DataConfig` et `TrainConfig` sont déclarées ; écris leur validation (`__post_init__` : types et intervalles, avec des messages qui nomment le champ) et `load_config` : les valeurs par défaut, puis un fichier YAML partiel, puis des surcharges `clé.pointée=valeur` comme celles de Hydra. Les tests essaient onze valeurs invalides, des clés inconnues dans le fichier et dans une surcharge, et vérifient que la configuration est figée.

### P05.9 — Enregistrer un run dans MLflow 🔨 ★★ ⏱️ 25 min
*P05 §5 · `katas/tracking.py`*

Écris `flatten_params` (une configuration imbriquée en clés pointées) et `log_training_run` : expérience, run nommé avec ses tags, paramètres, métriques, `config.yaml` en artefact, modèle scikit-learn. Les tests relisent le run avec `MlflowClient`, rechargent le modèle et comparent ses prédictions, et vérifient qu'une erreur au milieu laisse un run `FAILED`, pas un run ouvert.

### P05.10 — L'objectif d'une recherche Optuna 🔨 ★★ ⏱️ 20 min
*P05 §6 · `katas/search.py`*

Écris `make_objective`, qui renvoie la fonction qu'Optuna maximise : quatre hyperparamètres d'une forêt (noms, intervalles et échelles imposés), une validation croisée stratifiée, un `trial.report` après chaque fold et l'élagage. Les tests comparent la valeur à la validation croisée de scikit-learn (l'oracle), vérifient l'espace de recherche, les valeurs rapportées, et l'arrêt d'un essai élagué.

### P05.11 — Le score qui change à chaque exécution 🐛 ★★ ⏱️ 15 min
*P05 §2 · `katas/unstable.py`*

`train_and_score` entraîne une forêt et renvoie son accuracy de test ; elle devrait ne dépendre que des données et de `seed`. Lancée deux fois, elle donne deux scores ; lancée dans deux processus Python, encore deux autres. Trouve les **trois** sources de hasard et corrige-les. Le dernier test lance la fonction dans deux processus avec des valeurs différentes de `PYTHONHASHSEED`.

---

## 🧪 Lab (`03_lab.md`)

### P05.12 — Ce que vaut la graine, à elle seule 🔮 📏 ★ ⏱️ 15 min
*P05 §2 et §6 · lab, étape C*

Prédis, puis mesure, l'écart d'accuracy entre vingt forêts qui ne diffèrent que par leur graine, puis entre vingt découpages qui ne diffèrent que par la leur.

**Livrable** : ta prédiction 🔮 pour chacune des deux expériences (étape C1 : un intervalle, et laquelle variera le plus), les deux lignes mesurées, et en deux phrases ce que tu en conclus pour comparer deux réglages.

### P05.13 — Déployer MLflow et y suivre des entraînements 🧪 ★★ ⏱️ 1 h 50
*P05 §3 à §5 · lab, étapes A, B et D*

Déploie sur la VM `services` un serveur MLflow 3.18 (PostgreSQL pour les métadonnées, Garage pour les artefacts, réseau Docker partagé, clé à moindre privilège), joint par tunnel SSH depuis `dev` et depuis ton ordinateur. Puis lance des entraînements configurés par Hydra (surcharges, groupe, balayage) et enregistrés par tes katas.

**Livrable** : la sortie de `docker compose ps` sur `services` ; la réponse à la requête avec un faux en-tête `Host` (étape B6) ; une capture de l'interface montrant les runs de `p05-train` ; le tableau de l'étape D5 ; et le message d'erreur de l'étape D4 que tes dataclasses ont produit.

### P05.14 — Une recherche Optuna dans MLflow, et un run reproduit 🧪 ★★ ⏱️ 1 h
*P05 §3, §5 et §6 · lab, étapes E et F*

Lance une recherche de 30 essais (TPE, élagage médian) enregistrée en runs parent et enfants, analyse-la dans l'interface, inscris le modèle final au registre avec l'alias `champion`, puis rejoue un run à partir de ce que MLflow a enregistré.

**Livrable** : la sortie de `sweep.py` ; tes réponses aux deux questions de l'étape E2 ; la sortie de `reproduce.py` ; et ton explication de l'étape F2 (`git_dirty`).

---

## 💼 Entretien

Réponds **à voix haute**, en 60 secondes, puis compare avec la réponse modèle.

### P05.15 — « Un collègue n'arrive pas à reproduire votre résultat » 💼 ★★ ⏱️ 5 min
*P05 §1 à §3*

« Vous annoncez 97,9 % d'accuracy. Votre collègue relance votre code et obtient 97,1 %. Comment trouvez-vous d'où vient l'écart, et comment éviter que cela se reproduise ? »

### P05.16 — « Comment choisissez-vous vos hyperparamètres ? » 💼 ★★ ⏱️ 5 min
*P05 §6*

« Vous devez régler un modèle qui a six hyperparamètres, et chaque entraînement prend dix minutes. Comment procédez-vous, et comment savez-vous que le réglage trouvé est vraiment meilleur ? »

### P05.17 — « Comment votre équipe suit-elle ses expériences et ses modèles ? » 💼 ★★ ⏱️ 5 min
*P05 §3 et §5*

« Décrivez comment, dans votre dernière équipe (ou sur votre homelab), un entraînement est enregistré, et comment un modèle passe de l'expérimentation à la production. »
