# PJ1 · Un modèle tabulaire en production sur ton homelab

| | |
|---|---|
| **Quand** | après P06 (et le checkpoint CP3 de workbookIA, ch. 15) |
| **Durée** | 16 h environ, en six jalons (J1 à J6) de 1 h 30 à 4 h |
| **Machines** | 🖥️ la VM `dev` (tout le projet), la VM `services` (MLflow, registre d'images, déploiement), GitHub (dépôt et CI) |
| **Prérequis** | P02 (uv, ruff, pytest, GitHub Actions), P03 (Dockerfile multi-étapes, registre privé, tunnel `services-registry`, Trivy), P04 (pandera), P05 (empreintes SHA-256, `git_dirty`, serveur MLflow sur `services`, tunnel `services-mlflow`, registre de modèles, alias, comparer honnêtement), P06 (FastAPI, pydantic, lifespan, skops, Compose, locust) |
| **Ce que tu rends** | un **dépôt GitHub public à toi**, `trivision-maintenance`, avec sa CI verte, son README et sa model card ; l'API déployée sur `services` |
| **Kit** | [`depart/`](depart/) : la structure du projet, les parties « tuyauterie » écrites, les fonctions à écrire (avec leur contrat), 15 tests de contrat (21 cas) |
| **Évaluation** | [`GRILLE.md`](GRILLE.md) (sur 20) ; indices gradués dans [`04_indices.md`](04_indices.md) ; solution de référence dans [`solution/`](solution/) |

Ce projet rejoue, **seul et de bout en bout**, tout ce que la phase 2 t'a appris module par module : des données vérifiées, un entraînement suivi, un registre, une API, une image, une CI, un déploiement. C'est ta première pièce de portfolio : un recruteur doit pouvoir, en deux minutes, comprendre le problème, voir des chiffres réels et refaire tourner le projet.

> 💡 **Comment travailler** — Lis tout ce cahier des charges avant de commencer. Avance jalon par jalon : chaque jalon a un critère « fini quand ». Bloqué plus de 20 minutes ? Les indices (`04_indices.md`), un par un. N'ouvre `solution/` qu'à la fin, pour comparer : la recopier ne t'apprendrait rien, et la grille vérifie des choses que la solution ne peut pas faire à ta place (tes mesures, ta VM, ta CI).

---

## 1. Le contexte

TriVision, la PME du fil rouge, possède aussi un atelier d'usinage : des fraiseuses qui façonnent les pièces. Quand une fraiseuse tombe en panne, la ligne s'arrête. Le responsable de l'atelier veut un outil qui dise, à partir des capteurs de chaque machine, **quelles machines envoyer en inspection maintenant**.

> 📖 **Définition** — La **maintenance prédictive** (*predictive maintenance*) intervient sur une machine **avant** la panne, quand ses mesures annoncent une panne probable. Elle s'oppose à la maintenance **corrective** (on répare après la panne) et à la maintenance **préventive** (on inspecte à date fixe, même une machine en parfait état).

Deux erreurs sont possibles, et elles ne coûtent pas la même chose :

- une **panne manquée** (faux négatif) : la ligne s'arrête, les pièces en cours sont perdues ; le responsable l'estime à **10** ;
- une **inspection inutile** (faux positif) : un technicien se déplace pour rien ; coût **1**.

> 📖 **Définition** — Le **coût des décisions** d'un classifieur, sur un jeu de données, est la somme des coûts de ses erreurs : ici $10 \times \text{FN} + 1 \times \text{FP}$ (FN : nombre de faux négatifs ; FP : nombre de faux positifs). C'est la **métrique métier** du projet : celle que le responsable comprend et qu'il veut faire baisser. Les autres métriques (average precision, recall, precision) aident à comprendre le modèle ; c'est le coût qui le juge.

> 🔗 **Pont** — workbookIA ch. 15, §15.14 : le seuil de décision est un **hyperparamètre de décision**, choisi sur une validation (jamais sur le test) d'après une mesure qui reflète le coût réel ; `TunedThresholdClassifierCV` le choisit par validation croisée. L'encadré « ✋ Arrête-toi — le seuil d'après les coûts » du même paragraphe calcule le seuil optimal quand les probabilités sont **calibrées** : avec nos coûts, ce serait $\frac{1}{1 + 10} \approx 0{,}09$. Tu verras au jalon J6 si c'est le cas. Et l'exercice 15.25 (notebook du ch. 15) t'a déjà fait régler un seuil d'après des coûts de 10 et 1 : PJ1 reprend ce geste et le met en production.

## 2. Les données

**AI4I 2020 Predictive Maintenance Dataset** ([fiche UCI](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)), publié par S. Matzka en 2020 avec l'article *Explainable Artificial Intelligence for Predictive Maintenance Applications*. Licence **CC BY 4.0** : tu peux l'utiliser, y compris dans un portfolio, à condition de citer la source (`AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C`). Un **DOI** (*Digital Object Identifier*) est un identifiant permanent d'un document ou d'un jeu de données : l'adresse `https://doi.org/…` mène toujours à sa page, même si le site qui l'héberge se réorganise.

Ce que tu dois savoir avant de l'ouvrir :

- **Des données synthétiques.** Les vraies données de maintenance sont rarement publiables ; l'auteur a donc **simulé** une fraiseuse, en s'inspirant d'une machine réelle. Conséquence : tes résultats montreront que ta chaîne fonctionne, pas ce qu'elle rapporterait dans un vrai atelier. Ton README devra le dire.
- **10 000 lectures**, une par ligne, 14 colonnes : un identifiant (`UDI`), une référence de produit (`Product ID`), le type de produit (`Type` : L, M ou H, pour une qualité basse, moyenne ou haute), cinq capteurs (températures de l'air et du procédé en kelvins, vitesse de rotation en tours par minute, couple en newtons-mètres, usure de l'outil en minutes), la cible `Machine failure` (1 : panne), puis cinq colonnes de **mode de panne**.
- **Classes déséquilibrées** : 3,4 % de pannes seulement. Un modèle qui ne prédit jamais de panne a une accuracy de 96,6 %… et manque toutes les pannes.
- **Une fuite à éviter.** Les cinq modes de panne (`TWF` usure de l'outil, `HDF` dissipation de chaleur, `PWF` puissance, `OSF` surcharge, `RNF` panne aléatoire) sont notés **parce que** la machine est tombée en panne : en production, tu ne les connais pas au moment de décider. Les donner au modèle, c'est une **fuite de données** (*data leakage*) : un score excellent à l'entraînement, inutilisable en vrai.
- **Un piège de lecture.** Le fichier commence par un **BOM** (*byte order mark*, marque d'ordre des octets) : trois octets invisibles (`EF BB BF`) que certains logiciels ajoutent au début d'un fichier UTF-8. Lu sans précaution (avec le module `csv` de Python, ou `open(..., encoding="utf-8")`), le nom de la première colonne devient `\ufeffUDI` (`\ufeff` est la façon dont Python écrit ce caractère invisible). pandas, lui, retire déjà le BOM d'un fichier UTF-8 ; le kit le dit explicitement (`encoding="utf-8-sig"` dans `data.py`), ce qui marche avec tous les outils. Tu le verras toi-même au jalon J1.

> ⚠️ **Piège : croire la documentation sans regarder les données** — La fiche UCI annonce 50 % de produits L, 30 % de M et 20 % de H, et donne le nombre de pannes de chaque mode. Compte-les dans le fichier. Note dans ton README ce que tu trouves : vérifier la documentation contre les données fait partie du travail.

> 📖 **Définition** — Une **model card** (« fiche du modèle », Mitchell et al., 2019) est un document court, versionné avec le modèle, qui dit à quoi il sert et à quoi il ne sert pas, sur quelles données il a été entraîné et évalué, ses performances (globales et par sous-groupe), et ses limites connues. Le kit en donne le plan (`MODEL_CARD.md`).

## 3. Les livrables

Dans **ton** dépôt public `trivision-maintenance` :

1. **Le code** (`src/maintenance/`), complété à partir du kit, avec un petit script qui produit les tableaux de la model card, et **tes tests** (`tests/`) : ceux du kit, plus au moins six de ton cru (deux par jalon, de J1 à J3), sans accès au réseau.
2. **`uv.lock`, `conf/train.yaml`**, et rien de lourd ni de secret dans l'historique git (ni données, ni modèle, ni `.env`).
3. **Un `Dockerfile`** multi-étapes, un **`compose.yaml`** et un **`.env.example`**.
4. **Une CI** (`.github/workflows/ci.yml`) verte sur le dernier commit : tests, ruff, image construite et testée.
5. **`README.md`** (le modèle du kit, rempli) : problème, résultats chiffrés, schéma, démo, comment reproduire, limites, licence des données.
6. **`MODEL_CARD.md`** (le modèle du kit, rempli).

Sur ton homelab : au moins **deux runs** dans l'expérience MLflow `pj1-maintenance` (la baseline et ton modèle), le modèle enregistré `pj1-maintenance` avec les alias `candidate` et `champion`, l'image dans le registre de `services`, et l'API qui tourne sur `services`.

## 4. Les contraintes

Chaque contrainte est **observable** : la grille vérifie exactement ces points.

| Domaine | Contrainte |
|---|---|
| Données | le CSV est téléchargé et son empreinte SHA-256 vérifiée (fourni) ; il est **validé** par un schéma pandera avant tout entraînement ; aucun mode de panne ni identifiant parmi les entrées du modèle ; les données ne sont pas versionnées |
| Modèle | une baseline (régression logistique) **et** un modèle plus fort ; le **pipeline entier** (features, encodage, classifieur) est sauvegardé ; le seuil est choisi par validation croisée **sur l'entraînement**, et le coût en validation croisée est enregistré ; le jeu de test (20 %, stratifié, graine fixe) ne sert qu'à **évaluer** chaque modèle, jamais à les départager (P05 §6) |
| Objectif chiffré | sur le jeu de test : **coût < 200** et **recall ≥ 0,80** (la baseline coûte environ 300) |
| Suivi | chaque run MLflow contient ses paramètres, ses métriques (dont `cv_cost` et les scores du test), le modèle (format skops, types de confiance examinés un par un), le seuil, et les tags `git_commit`, `git_dirty`, `data_sha256`, `python_version`, `sklearn_version` |
| Registre | chaque nouvelle version reçoit l'alias `candidate` ; un script la promeut `champion` **seulement** si elle vient d'un code commité, atteint le recall minimal sur le test (un contrôle d'acceptation), et a un coût **en validation croisée** inférieur à celui du champion en place, sur les mêmes données |
| API | `GET /health` (statut, version du modèle, seuil) et `POST /predict` (1 à 1 000 lectures, validation stricte : nombre réel exigé, bornes physiques, champs inconnus refusés) ; le modèle est chargé **une seule fois**, au démarrage ; mêmes bornes que le schéma pandera, écrites **à un seul endroit** |
| Performance | sur `services`, une requête d'une lecture : **p99 < 50 ms** (300 requêtes successives) ; un test de charge locust documenté (utilisateurs, débit, latence moyenne, p50, p99, erreurs) et **interprété** avec la loi de Little (P06 §5) |
| Image | multi-étapes, utilisateur sans privilèges, modèle **dans** l'image, une étiquette par version du modèle (`v2` pour la version 2), moins de 1 Go, ni secret ni outil de développement ; analysée par Trivy, chaque faille HIGH ou CRITICAL corrigeable expliquée ou corrigée |
| Déploiement | Compose sur `services`, port publié sur la boucle locale seulement, vérification de santé ; un **retour arrière** essayé et chronométré |
| Tests et CI | les tests n'accèdent pas au réseau (données synthétiques, faux client MLflow) ; sur chaque push : `uv sync --locked`, ruff (check et format), pytest ; puis un vrai modèle entraîné sans MLflow, l'image construite, le conteneur démarré et interrogé |
| Documentation | README et model card avec des chiffres **réels** (et la machine qui les a produits), produits par des commandes du dépôt ; l'incertitude du recall (intervalle de Wilson) ; au moins quatre limites honnêtes |

## 5. Démarrer

Sur `dev`, crée ton dépôt à partir du kit, **en dehors** du dossier du workbook :

```bash
cp -r ~/WorkbookProdIA/projets/PJ1_maintenance/depart ~/trivision-maintenance
cd ~/trivision-maintenance
git init -b main
uv sync --locked
uv run pytest
```

`cp -r` copie le dossier avec ses fichiers cachés (`.github/`, `.gitignore`, `.dockerignore`). `git init -b main` crée le dépôt git en nommant sa branche `main` (`-b` : le nom de la première branche ; sans lui, git pourrait l'appeler `master`). `uv sync --locked` crée `.venv/` avec Python 3.13 et les versions exactes de `uv.lock` : les bibliothèques de l'API, celles de l'entraînement (groupe `train` : MLflow et pandera) et les outils (groupe `dev` : pytest, ruff, httpx2). **Résultat attendu** : `10 failed, 5 passed, 6 errors` : les 5 tests de `data.py` (fourni) passent ; les autres s'arrêtent sur `NotImplementedError: PJ1 J…`, et chaque message dit à quel jalon appartient la fonction à écrire (les 6 *errors* sont les tests de l'API, qui ont besoin d'un modèle entraîné, donc du jalon J2).

Puis crée sur GitHub un dépôt **public** vide nommé `trivision-maintenance` (sans README ni licence : tu les as déjà), et relie-le comme en P02 (lab, étape C) :

```bash
git add -A
git commit -m "Start from the PJ1 kit"
git remote add origin git@github.com:<ton-identifiant>/trivision-maintenance.git
git push -u origin main
```

**Ce que contient le kit.**

| Fichier | État |
|---|---|
| `pyproject.toml` (ruff avec les règles de P02 : `E, F, W, I, B, UP`), `uv.lock`, `.python-version`, `.gitignore`, `.dockerignore`, `conf/train.yaml` | fournis |
| `src/maintenance/data.py` (téléchargement, empreinte, lecture, découpage, suppression prudente d'un dossier de modèle), `config.py` (lecture de la configuration), `export.py` (le registre → `model/`, comme en P06), `bench.py` (latence), `check_serving.py` (rejoue le test contre l'API), `locustfile.py` | fournis |
| `schema.py` (bornes, schéma pandera), `features.py`, `model.py` (pipeline, coût, seuil, évaluation, types de confiance), `promote.py` (règles de promotion), `api.py` (modèles pydantic, application) | **à écrire** : chaque fonction a sa signature et son contrat (docstring en anglais) |
| `train.py` | fourni, sauf l'enregistrement dans MLflow (**à écrire**) |
| `tests/` | 15 tests de contrat (21 cas, avec les variantes paramétrées) ; à toi d'en ajouter |
| `Dockerfile`, `compose.yaml`, `.github/workflows/ci.yml` | squelettes commentés, **à compléter** |
| `README.md`, `MODEL_CARD.md` | plans commentés, **à remplir** |

> 💡 **Le dépôt est à toi** — Tu peux tout changer : ajouter des features, essayer un autre modèle, réorganiser le code. Deux règles : les contraintes du §4 restent vraies, et ce que tu changes est expliqué dans ton README.

> ⚠️ **Piège : un fichier oublié rend le dépôt « modifié »** — Pour MLflow, un fichier **non suivi** (jamais ajouté à git) compte comme une modification (P05 §3) : le tag `git_dirty` passe à `true`, et la promotion refuse le modèle. Explore donc dans une session `uv run python`, ou commite ton script d'exploration avant d'entraîner.

## 6. Les jalons

### J1 · Les données (2 h 30)

1. Télécharge et vérifie les données : `uv run python -c "from maintenance.data import download; print(download())"`. Regarde les premiers octets du fichier : `head -c 16 data/ai4i2020.csv | od -A x -t x1z` (`head -c 16` : les 16 premiers octets ; `od` les affiche en hexadécimal, `-t x1z` octet par octet avec les caractères lisibles à droite, `-A x` : la position en hexadécimal). Repère `ef bb bf` avant `55 44 49` (`UDI`). Puis compare deux lectures : `uv run python -c "import csv; print(repr(next(csv.reader(open('data/ai4i2020.csv', encoding='utf-8')))[0]))"` (le module `csv` garde le BOM) et `uv run python -c "import pandas as pd; print(repr(pd.read_csv('data/ai4i2020.csv').columns[0]))"` (pandas le retire).
2. Explore avec pandas (`load_raw`) : taux de pannes, répartition des types et nombre de pannes de chaque mode (comparés à la fiche UCI : le piège du §2), plages de chaque capteur, nombre de pannes **sans** aucun mode, nombre de modes **sans** panne. Note tes chiffres : ils iront dans le README.
3. Complète `schema.py` : les bornes physiques `RANGES` (plus larges que les données : justifie chacune dans un commentaire), puis `dataset_schema()`.
4. Ajoute au moins deux tests à toi (par exemple : une colonne manquante, un identifiant en double).

**Fini quand** : `uv run pytest tests/test_data.py tests/test_schema.py` est vert, le schéma accepte le vrai fichier (`uv run python -c "from maintenance.data import download, load_raw; from maintenance.schema import validate; print(len(validate(load_raw(download()))))"` affiche `10000`), et tu as tes chiffres d'exploration.

### J2 · Le modèle et son suivi (4 h)

1. `features.py` : trois features physiques (le contrat de `add_features`).
2. `model.py` : le pipeline, le coût, le réglage du seuil (qui renvoie aussi le coût en validation croisée), l'évaluation.
3. Sans serveur : `uv run python -m maintenance.train --kind logreg --local /tmp/m1`. **Résultat attendu** : une ligne de résumé (seuil, average precision, recall, precision, coût sur le test, coût en validation croisée), puis une erreur `MlflowException: The saved sklearn model references untrusted types ...` suivie d'une liste : skops refuse d'écrire un fichier qu'il ne saurait pas relire sans types de confiance. C'est normal à ce stade : la liste est le point de départ de l'étape suivante.
4. Les types de confiance : examine chaque type de la liste avec les critères du commentaire de `TRUSTED_TYPES` (`model.py`), note ton verdict, et ajoute ceux que tu acceptes. Relance l'étape 3, puis la même commande sans `--kind` (gradient boosting, qui ajoute un type) et avec `--local /tmp/m2`. Compare coût, recall et precision.
5. `train.py` : l'enregistrement MLflow (le TODO). Vérifie `echo $MLFLOW_TRACKING_URI` (P05) et que le tunnel `services-mlflow` est ouvert, **commite ton code**, puis lance la baseline et ton modèle.
6. `promote.py` : les règles, puis `uv run python -m maintenance.promote` après chaque entraînement. Fais refuser une version (code non commité, ou un modèle moins bon) : garde la sortie, elle ira dans ton README.
7. Ajoute au moins deux tests à toi (par exemple : la baseline s'entraîne aussi ; une version entraînée sur d'autres données n'est pas comparée).

**Fini quand** : les tests de `test_model.py` et `test_promote.py` sont verts ; dans MLflow, deux runs au moins, la version de ton modèle porte `champion` ; coût < 200 et recall ≥ 0,80 sur le test.

### J3 · L'API (2 h 30)

1. `api.py` : les modèles pydantic (les bornes viennent de `schema.RANGES`, les types de produit de `schema.MACHINE_TYPES`), `create_app`, puis décommente `app = create_app()`.
2. `uv run python -m maintenance.export` (le champion → `model/`), puis `MODEL_DIR=model uv run uvicorn maintenance.api:app --port 8000`, et essaie `/health`, `/predict`, une lecture invalide, et la page `/docs` (par un tunnel `ssh -N -L 8000:127.0.0.1:8000 dev` depuis ton ordinateur, comme en P06).
3. `uv run python -m maintenance.bench --url http://127.0.0.1:8000` et `uv run python -m maintenance.check_serving --url http://127.0.0.1:8000` : l'API doit redonner **exactement** les chiffres de l'évaluation.
4. Ajoute au moins deux tests à toi (un champ inconnu, un modèle d'une autre version de scikit-learn…), sans réseau : `TestClient` et un petit modèle entraîné sur des données synthétiques (la fixture `model_dir` de `conftest.py`).

**Fini quand** : `uv run pytest` est entièrement vert, et `check_serving` redonne le coût de l'évaluation.

### J4 · L'image et le déploiement (3 h)

1. Complète le `Dockerfile` ; `docker build -t trivision-maintenance:v<N> .` (N : la version du champion) ; lance-le et interroge-le ; note sa taille (`docker images --tree`).
2. Analyse-le avec Trivy (P03, lab, étape F) ; corrige ou explique chaque faille HIGH ou CRITICAL corrigeable.
3. Pousse l'image dans le registre de `services` (tunnel `services-registry`, P03 et P06).
4. Complète `compose.yaml` et `.env.example`, puis copie-les sur `services` et déploie, comme en P06 (lab, étape F2) : `ssh services mkdir -p trivision-maintenance`, `scp compose.yaml .env.example services:~/trivision-maintenance/`, puis sur `services` : `cd ~/trivision-maintenance && cp .env.example .env` (avec la bonne étiquette dans `API_TAG`) et `docker compose up -d --wait`.
5. Ajoute à `~/.ssh/config` de `dev` un tunnel `services-maint` (`LocalForward 127.0.0.1:8010 127.0.0.1:8010`, sur le modèle de `services-api` en P06) ; depuis `dev` : `bench`, `check_serving` et locust (16 utilisateurs, 30 s) sur `http://127.0.0.1:8010`. Interprète le test de charge avec la loi de Little (P06 §5) : le nombre d'utilisateurs divisé par la latence moyenne est-il proche du débit mesuré ? Qu'en conclus-tu sur la saturation du service ?
6. Le retour arrière : déploie une autre version (par exemple la baseline : `export --version 1 --out model`, puis une image `v1`), puis reviens à la précédente en changeant `API_TAG` ; chronomètre le retour. Puis **réexporte le champion** (`uv run python -m maintenance.export`) : sinon `model/` contient encore la version 1, et ta prochaine image porterait une mauvaise étiquette.

**Fini quand** : l'API répond sur `services`, `check_serving` y redonne tes chiffres, et tu as tes mesures (latence, charge et son interprétation, mémoire avec `docker stats --no-stream`, durée du retour arrière).

### J5 · La CI (1 h 30)

1. Complète `ci.yml` : ruff dans le job `test`, puis le job `image` (le TODO l'explique, avec `needs:`, `curl -sf` et `if: failure()`).
2. Pousse ; ouvre l'onglet *Actions* de ton dépôt ; corrige jusqu'au vert.
3. Vérifie qu'un test qui échoue rend bien la CI rouge : sur une branche, casse un test, pousse la branche et ouvre une **pull request** (comme en P02, lab, étape E) : le workflow ne se déclenche que sur `main` et sur les pull requests. Constate la croix rouge, puis ferme la pull request et supprime la branche.

**Fini quand** : les deux jobs sont verts sur le dernier commit de `main`.

### J6 · Le README et la model card (2 h 30)

1. Écris un petit script (par exemple `src/maintenance/report.py`, lancé par `uv run python -m maintenance.report`) qui recharge le modèle exporté et le jeu de test, et affiche les tableaux de la model card : les résultats **par mode de panne** (parmi les pannes) et **par type**, la calibration des scores (tableau par tranches de score) et l'intervalle de Wilson du recall. Ainsi, chaque chiffre a une source qu'un inconnu peut relancer.
2. Remplis `README.md` : chaque section du plan, avec tes chiffres réels et la machine qui les a produits ; une démo (une vraie session `curl`, ou une capture de `/docs`).
3. Remplis `MODEL_CARD.md` avec les sorties du script ; conclus sur le seuil de 0,09 du §1.
4. Relis-toi comme un recruteur : un inconnu peut-il cloner et reproduire ? Chaque chiffre a-t-il sa source ? Les limites sont-elles honnêtes ?

**Fini quand** : la grille, appliquée par toi, ne laisse aucun point évident de côté.

## 7. La correction

Quand tu as fini (ou à la fin d'un jalon, pour un retour intermédiaire), demande une correction à Claude avec la demande C de `docs/METHODE.md`, en remplaçant le dossier par l'adresse de **ton** dépôt :

```text
Corrige mon projet PJ1 : https://github.com/<ton-identifiant>/trivision-maintenance.
Utilise projets/PJ1_maintenance/GRILLE.md de https://github.com/cemah2/WorkbookProdIA. Pour chaque critère :
ce qui est juste, ce qui manque, une piste pour l'améliorer, sans réécrire mon code à ma place.
Termine par une note sur 20 et trois exercices de remédiation si besoin.
Mes mesures sur le homelab : <colle ici tes sorties de bench, locust, check_serving et du retour arrière>.
```

Les mesures du homelab ne sont pas visibles depuis GitHub : colle-les dans la demande (ou mets-les dans ton README).

## 8. Les ponts

> 🔗 **Pont** — workbookIA ch. 3, §3.10 : la courbe precision-recall et l'**average precision**, qui résume la qualité du classement des scores quel que soit le seuil ; un classifieur au hasard y vaut la prévalence (ici 0,034).

> 🔗 **Pont** — workbookIA ch. 14, §14.8 : le **gradient boosting** et `HistGradientBoostingClassifier`, la méthode de référence sur les données tabulaires.

> 🔗 **Pont** — workbookIA ch. 15, §15.9.5 et §15.13 : le `Pipeline` et le `ColumnTransformer`, qui gardent toute la préparation dans l'objet sauvegardé (pas de fuite, pas de préparation à recopier dans l'API) ; §15.15 : sauvegarder le pipeline entier avec les versions de ses bibliothèques.

> 🔗 **Pont** — WorkbookProdIA : P02 §5 et §9 (ruff, CI), P03 §4, §6 et §7 (image de production, Compose, registre privé), P04 §7 (pandera), P05 §3 à §5 (code, données et environnement figés, configuration, MLflow et son registre), P06 §1 à §5 (skops, pydantic, lifespan, image, latence et workers).
