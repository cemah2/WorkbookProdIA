# PJ3 · TriVision 2 : en production (projet ML Engineer)

| | |
|---|---|
| **Quand** | après P12 et le projet PJ2 (P13 et P14 ne sont pas nécessaires) |
| **Durée** | 30 h environ, en huit jalons (J1 à J8) de 2 h à 4 h 30 |
| **Machines** | 🖥️ la VM `dev` (tout le code, les mesures, `kubectl`), la VM `services` (la surveillance de P12), les VM `worker-1` et `worker-2` (le cluster k3s de P12), GitHub (dépôt, CI, Releases, registre d'images) ; pas de GPU |
| **Prérequis** | P02 (uv, ruff, pytest, CI), P03 (images, multi-étapes), P06 (API, image avec son modèle), P11 (export ONNX, int8, mesure, budget de latence), P12 (métriques, dérive, Prometheus, alertes, promtool, k3s, canary, retour arrière), PJ2 (ton `best.pt`) ; PJ1 conseillé |
| **Ce que tu rends** | un **dépôt GitHub public à toi**, `trivision-serve`, avec sa CI verte, au moins deux versions publiées (GitHub Releases et images dans le registre de GitHub), son README (le **rapport** du projet), sa model card, son runbook et un postmortem |
| **Kit** | [`depart/`](depart/) : le paquet `trivision_serve` (données, export, quantification, mesure, API, outils de trafic), les fonctions à écrire et leur contrat, 75 cas de test, et les squelettes du Dockerfile, des workflows, des manifestes Kubernetes, des règles d'alerte, du runbook et du postmortem |
| **Évaluation** | [`GRILLE.md`](GRILLE.md) (sur 20) ; indices gradués dans [`04_indices.md`](04_indices.md) ; **pas de solution de référence** : le projet est le tien, corrigé par Claude sur demande (§7) |

En PJ2, tu as entraîné le modèle de TriVision. En P11, tu as appris à le rendre rapide sur un processeur ; en P12, à le servir, à le surveiller et à le déployer sur Kubernetes. Ce projet assemble tout cela en **un** service de production, comme le ferait un ingénieur ML (*ML Engineer*) : un modèle qui ne part en production que s'il tient un budget écrit d'avance, une image construite par la CI à partir d'une version identifiée, un déploiement progressif qui sait revenir en arrière seul, une surveillance qui ne réveille quelqu'un que quand les utilisateurs souffrent, et les documents qui permettent à une autre personne d'exploiter le service. C'est le projet de portfolio du métier d'ingénieur ML.

> 💡 **Comment travailler** — Lis tout ce cahier des charges avant de commencer. Avance jalon par jalon : chaque jalon a un critère « fini quand ». Bloqué plus de 20 minutes ? Les indices (`04_indices.md`), un par un. Il n'y a pas de solution à ouvrir à la fin : les sorties de référence de ce document viennent de la machine de génération (2 vCPU partagés d'un Xeon à 2,3 GHz, sans cluster), pour que tu compares la **forme** de tes résultats, jamais pour les recopier.

---

## 1. Le contexte

TriVision veut mettre son modèle sur la ligne de tri. Le PC industriel du tapis n'a **pas de GPU** ; la caméra envoie environ **20 images par seconde** ; le bras doit savoir où pousser chaque objet avant qu'il passe devant lui. Le responsable technique demande :
- un modèle qui ne part en production que s'il respecte un **budget** chiffré (latence, accuracy, fidélité au modèle d'origine, mémoire), mesuré sur la machine cible ;
- un service qui reste rapide même quand les images arrivent trop vite, et qui dit toujours quelle version a répondu ;
- des livraisons sans interruption, et un retour arrière en moins d'une minute ;
- une surveillance qui alerte sur ce que vivent les utilisateurs, pas sur chaque erreur isolée ;
- de quoi laisser le service à une autre personne : un **runbook** et l'analyse d'un incident.

Le homelab joue l'usine : le cluster k3s (`worker-1`, `worker-2`) tient lieu des machines de la ligne, la VM `services` du serveur de supervision, et ta VM `dev` du poste de l'ingénieur.

```mermaid
flowchart LR
  P["best.pt<br>(PJ2)"] --> E["export ONNX<br>quantification"]
  E --> G{"porte de mise<br>en production"}
  G -->|"passe"| R["GitHub Release vN<br>+ releases/vN.json"]
  R --> W["workflow release"] --> I["image<br>ghcr.io/…:vN"]
  I --> K["k3s<br>stable + canary"]
  K --> PC["Prometheus<br>du cluster"] -->|"fédération"| PS["Prometheus<br>de services"]
  PS --> A["alertes → Alertmanager<br>→ alert-log"]
  PS --> D["Grafana"]
```

> 📖 **Définitions**
> - **Version** (*release*) : un état livrable du service, nommé `v1`, `v2`… Le même nom désigne l'étiquette git, la GitHub Release, l'image et le **manifeste** du modèle.
> - **Manifeste** : la carte d'identité d'une version du modèle, un fichier JSON : l'empreinte SHA-256 et la taille de chaque fichier livré, sa lignée (de quel `best.pt`, de quel commit), ses mesures, le budget appliqué et le verdict. Il est versionné dans git (`releases/vN.json`).
> - **Porte de mise en production** (*release gate*) : un contrôle automatique qui laisse passer une version, ou l'arrête, selon des règles écrites d'avance ; ici, `python -m trivision_serve.release check`.
> - **SLI** (*service level indicator*, indicateur de niveau de service) : une mesure de ce que vivent les utilisateurs, sous forme de part de « bonnes » requêtes : la part des requêtes `/predict` sans erreur serveur, la part des requêtes servies en moins de 50 ms.
> - **SLO** (*service level objective*, objectif de niveau de service) : la valeur promise d'un SLI sur une période : « 99,5 % des requêtes sans erreur serveur sur 30 jours glissants ».
> - **Runbook** (manuel d'exploitation) : pour chaque alerte, ce qu'elle signifie, comment confirmer, comment réparer, qui appeler. **Postmortem** (revue après incident) : le récit d'un incident, de sa détection à ses causes et aux actions qui l'empêcheront de revenir, écrit sans chercher de coupable.
> - **Jour de panne** (*game day*) : une séance où l'on provoque exprès des pannes, prévues et réversibles, pour vérifier que les alertes sonnent, que le runbook sert, et mesurer le temps de réaction.
> - **Fédération** (Prometheus) : un serveur Prometheus en lit un autre, par la page `/federate` de celui-ci, et en recopie les séries choisies. Ici, celui de `services` lit celui du cluster (J5).

> 🧩 **Le minimum à savoir : SLO, budget d'erreur et taux de combustion** (le livre *Site Reliability Engineering* de Google et sa suite pratique, *The Site Reliability Workbook*, chapitre « Alerting on SLOs ») —
> 1. Un SLO de 99,5 % sur 30 jours laisse **0,5 %** de requêtes ratées : c'est le **budget d'erreur**. Si toutes les requêtes échouaient, il serait épuisé en 0,5 % de 30 jours, soit 216 minutes. Tant qu'il en reste, on peut livrer, essayer, prendre des risques ; quand il est épuisé, on stabilise.
> 2. Le **taux de combustion** (*burn rate*) dit à quelle vitesse un incident consomme ce budget : un taux d'erreurs de $b \times (1 - \text{SLO})$ le brûle $b$ fois trop vite. À $b = 1$, il dure exactement la période ; à $b = 14{,}4$, une heure en consomme 2 % ($14{,}4 \times 1/720$ ; 720 heures dans 30 jours).
> 3. On n'alerte pas sur chaque pic d'erreurs (trop de fausses alertes), ni sur la moyenne du mois (trop tard). On alerte quand **deux fenêtres** dépassent le même seuil : une longue, qui prouve que l'incident a déjà coûté assez de budget pour compter (2 % en 1 h : on réveille quelqu'un) ; une courte (5 min), qui prouve qu'il dure encore (sinon l'alerte sonnerait une heure après la fin de la panne).
> 4. Le délai de détection se calcule : avec un taux d'erreurs constant $r$ qui commence à $t = 0$, la moyenne sur la fenêtre longue $W$ vaut $r \, t / W$ ; elle franchit le seuil $s$ à $t = W s / r$. Pour 50 % d'erreurs, $W$ = 60 min et $s = 14{,}4 \times 0{,}005 = 0{,}072$ : 8,6 minutes, plus moins d'une minute de lecture et d'évaluation. Une durée `for` ajouterait la sienne : le *SRE Workbook* déconseille d'en mettre à ces alertes, la fenêtre courte filtrant déjà le bruit. Ta fonction `detection_minutes` (J6) fait ce calcul, et le jour de panne (J7) le vérifie.

> 🔗 **Pont** — P11 §1 et §6 (le budget de latence, écrit avant les mesures), P12 §2 à §6 (les métriques, les alertes et leurs tests, la dérive, le canary, k3s, la livraison continue), PJ1 (une API conteneurisée de bout en bout), PJ2 (le modèle, sa lignée dans MLflow).

## 2. Le modèle, les données, les licences

**Le modèle** est le `best.pt` de ton run final de PJ2 (ResNet-18, six classes, 128 × 96). Si tu n'as pas fait PJ2, entraîne le modèle de référence avec la solution du dépôt, comme en P11 (lab, étape A3) : `uv run python -m trivision.train data.root=/data/trivision model.freeze_epochs=0 run.name=r18p-128-nofreeze` dans `projets/PJ2_trivision/solution`, environ 4 min sur 2 vCPU (209 s mesurées à la génération, accuracy de validation 0,892).

**Les données** sont celles de P08 à PJ2 : le cache `uint8` 128 × 96 de `/data/trivision/cache_128x96.pt`. La commande `data` du kit en tire trois fichiers, jamais versionnés : les **378 images de validation**, sur lesquelles la porte mesure l'accuracy et l'accord, et que les outils de trafic envoient comme le ferait la caméra ; **256 images d'entraînement** pour calibrer la quantification ; les caractéristiques des 1 765 images d'entraînement, la référence de la dérive. Les images de **test** ne servent plus : PJ2 les a évaluées une fois, pour le modèle choisi.

**Les licences.** TrashNet est sous licence MIT. Les poids pré-entraînés de ResNet-18 (ImageNet) peuvent hériter des conditions d'ImageNet (recherche non commerciale, PJ2 §2). Or ce projet **distribue** le modèle : les fichiers attachés à une GitHub Release d'un dépôt public sont publics, et une image publique aussi. Pour un portfolio, c'est acceptable ; dis-le dans ta model card, et ne vends pas ce modèle.

> ⚠️ **Piège : la visibilité d'un paquet dans GHCR** — Le registre de GitHub (GHCR, *GitHub Container Registry*, `ghcr.io`) crée chaque nouveau paquet en **privé**, même quand le dépôt est public : le paquet hérite des droits d'accès du dépôt, pas de sa visibilité. Un cluster ne peut alors tirer l'image qu'avec un jeton (un *imagePullSecret*, indice J4-3). Le rendre public se fait dans les réglages du paquet (**Package settings → Danger Zone → Change visibility**), et c'est **irréversible** : un paquet public ne redevient jamais privé. Choisis en connaissance de cause, et écris ton choix dans le README.

## 3. Les livrables

Dans **ton** dépôt public `trivision-serve` :

1. **Le code** (`src/trivision_serve/`), complété à partir du kit, et **tes tests** : ceux du kit, plus au moins six de ton cru (deux par jalon de code : J2, J3, J6), sans réseau ni vraies données.
2. **`uv.lock`, `conf/budget.yaml`** (la section `model` écrite au J1, avant toute mesure ; la section `service` au J6), et rien de lourd ni de secret dans l'historique git.
3. **`releases/v1.json`, `releases/v2.json`** (au moins deux versions publiées), et **`releases/candidates/`**, le manifeste de chaque candidat passé à la porte, dont au moins un **refusé**.
4. **Le `Dockerfile`** et **deux workflows** : `ci.yml` (ruff, pytest, et tes tests d'alertes avec promtool), vert sur le dernier commit ; `release.yml`, qui a construit et poussé tes images (le lien de chaque run et le digest de chaque image dans le README).
5. **`deploy/`** : les manifestes de k3s complétés ; **`monitoring/`** : la fédération, tes règles d'alerte (au moins six) et leurs tests (au moins deux vérifications par alerte).
6. **`docs/RUNBOOK.md`** (une entrée par alerte) et **`docs/POSTMORTEM.md`** (un incident du jour de panne).
7. **`README.md`** : le rapport (le modèle du kit, rempli), avec une capture du tableau de bord (`figures/`) ; **`MODEL_CARD.md`** : la fiche du modèle servi.

Sur GitHub : au moins deux **GitHub Releases** (`v1`, `v2`) avec leurs fichiers, et les images correspondantes dans GHCR. Sur ton homelab : le service sur k3s, surveillé par la pile de `services` ; ses sorties (verdicts, tests de charge, canary, alertes) sont recopiées dans le README, car GitHub ne voit pas ton homelab.

## 4. Les contraintes

Chaque contrainte est **observable** : la grille vérifie exactement ces points.

| Domaine | Contrainte |
|---|---|
| Budget | la section `model` de `conf/budget.yaml` est commitée **avant** la première mesure (le `serve_commit` de chaque manifeste descend du commit du budget, et sa date `created` le suit) ; une version publiée a un manifeste au verdict `pass` ; un candidat refusé n'est jamais « rattrapé » en changeant le budget, mais en changeant le candidat |
| Traçabilité | chaque version publiée a son manifeste dans `releases/`, avec la lignée (SHA-256 de `best.pt`, run de PJ2, commit de `trivision-serve` sans modifications non commitées) ; la même étiquette `vN` désigne le tag git, la Release, l'image et le manifeste |
| Livraison | l'image est construite par la CI à partir d'une GitHub Release, après la vérification des fichiers contre le manifeste versionné ; jamais d'étiquette `latest` ; la première version arrive par `kubectl apply` ; chaque version suivante passe d'abord par un canary, avec une décision chiffrée, puis par `deploy/deploy.sh` (validation par le cluster, mise à jour progressive, test de fumée, retour arrière automatique) |
| Service | l'API refuse de démarrer si ses fichiers ne correspondent pas au manifeste ; la version qu'elle annonce vient du manifeste ; `/predict` est protégé par un délestage dont la limite est **mesurée** ; les sondes et `/metrics` ne sont jamais délestées ; les ressources du pod viennent de tes mesures |
| Sécurité | aucun secret dans le dépôt ; l'image tourne sans privilèges, sans télémétrie ; les workflows n'ont que les droits nécessaires (`contents: read`, plus `packages: write` pour `release.yml`) ; le Prometheus du cluster ne lit que les pods de l'espace de noms `trivision` |
| Surveillance | des SLO écrits ; des alertes sur le taux de combustion (deux fenêtres) pour la disponibilité et la latence, plus les pods, la dérive et la surveillance elle-même ; chaque alerte testée par promtool dans la CI ; un tableau de bord |
| Exploitation | un runbook écrit **avant** le jour de panne ; au moins trois incidents provoqués, chacun avec sa prédiction, sa chronologie mesurée et le geste du runbook ; un postmortem |
| Documentation | README et model card avec des chiffres **réels** et la machine qui les a produits ; au moins quatre limites honnêtes |

## 5. Démarrer

Sur `dev`, crée ton dépôt à partir du kit, **en dehors** du dossier du workbook :

```bash
cp -r ~/WorkbookProdIA/projets/PJ3_production/depart ~/trivision-serve
cd ~/trivision-serve
git init -b main
uv sync --locked
uv run pytest
```

`uv sync --locked` installe Python 3.13, l'API (FastAPI, ONNX Runtime, le client Prometheus), le groupe `export` (PyTorch et torchvision en version CPU, onnx : pour lire le cache de PJ2 et exporter le modèle ; l'image n'en aura pas besoin) et les outils (groupe `dev` : pytest, ruff, et httpx2, le client HTTP des tests et des outils de trafic). **Résultat attendu** : `65 failed, 10 passed`. Les 10 tests qui passent ne dépendent que du code et des fichiers fournis (configuration, mesure, quantification, outils de trafic, et quelques cas de `test_api.py` et `test_deploy.py`) ; les autres s'arrêtent sur `NotImplementedError: PJ3 J…`, qui dit à quel jalon appartient la fonction manquante, ou sur un `TODO` des fichiers de déploiement et des règles d'alerte (J5, J6).

Puis crée sur GitHub un dépôt **public** vide nommé `trivision-serve` (sans README ni licence) et relie-le comme en P02 (lab, étape C) :

```bash
git add -A
git commit -m "Start from the PJ3 kit"
git remote add origin git@github.com:<ton-identifiant>/trivision-serve.git
git push -u origin main
```

**Ce que contient le kit.**

| Fichier | État |
|---|---|
| `pyproject.toml` (ruff avec les règles de P02), `uv.lock`, `.python-version`, `.gitignore`, `.dockerignore` | fournis |
| `data.py` (le cache de PJ2 → `data/`), `export.py` (`best.pt` → un dossier de modèle avec `model.onnx`), `quantize.py` (int8 statique, P11), `bench.py` (la mesure d'un dossier de modèle dans un processus neuf), `config.py` (lecture du budget), `api.py` (l'API de P12, grandie : manifeste, version, délestage), `traffic.py`, `load.py`, `canary.py` (le trafic de la ligne, le test de charge, le canary et le test de fumée) | fournis : lis-les, ils appellent tes fonctions |
| `release.py` (J2 : `sha256_of`, `check_budget`, `build_manifest`, `verify_artifacts` ; la ligne de commande est fournie) ; `limiter.py` (J3) ; `metrics.py` et `drift.py` (J3 : **tes** katas P12.8 et P12.7, à recopier) ; `slo.py` (J6 : quatre fonctions ; la ligne de commande est fournie) | **à écrire** : chaque fonction a sa signature et son contrat (docstring en anglais) |
| `tests/` | 75 cas de test de contrat ; à toi d'en ajouter |
| `conf/budget.yaml` | les valeurs sont à `null` : **à écrire** (J1, puis J6) |
| `Dockerfile`, `.github/workflows/ci.yml` et `release.yml` | squelettes commentés, **à compléter** (J1, J4, J6) |
| `deploy/k8s/trivision.yaml` et `canary.yaml` ; `deploy/k8s/prometheus.yaml` et `deploy/deploy.sh` | squelettes **à compléter** (J5, J6) ; fournis |
| `monitoring/` : `compose.yaml`, `prometheus.yml`, `alertmanager.yml`, `alert_log.py`, Grafana (12 graphiques) ; `alerts.yml` et `alerts_test.yml` | la pile de P12 sans l'API, avec la fédération : fournie ; les règles et leurs tests : des exemples complets, le reste **à écrire** (J6) |
| `docs/RUNBOOK.md` (une entrée d'exemple complète), `docs/POSTMORTEM.md`, `README.md`, `MODEL_CARD.md`, `releases/` | plans commentés, **à remplir** (J2 à J8) |

> 💡 **Le dépôt est à toi** — Tu peux tout changer : une autre API, d'autres outils, une autre organisation. Deux règles : les contraintes du §4 restent vraies, et ce que tu changes est expliqué dans ton README.

## 6. Les jalons

### J1 · Le dépôt, le budget et le modèle exporté (3 h)

1. Vérifie tes entrées : `ls -lh /data/trivision/cache_128x96.pt ~/trivision-train/runs/<ton run final>/best.pt`. Copie `best.pt` à la racine de `~/trivision-serve` (le `.gitignore` du kit exclut `*.pt`, `data/`, `artifacts/` et `model/` : rien de lourd n'entrera dans git).
2. **Écris le budget, avant toute mesure.** Remplis la section `model` de `conf/budget.yaml` (`threads` vaut 2 : un pod de l'API calcule avec deux threads) et, dans ton README, la section « What is promised » : chaque chiffre et sa raison. Pour la latence, pars du tapis : 20 images par seconde, un bras qui doit décider avant que l'objet passe ; P11 proposait 5 ms au 99ᵉ centile pour le modèle seul. Pour l'accuracy, PJ2 visait 0,85. Pour l'accord avec le modèle d'origine, P11 proposait 0,98. Pour la mémoire, ce qu'un pod peut demander sur un worker de 8 Go partagé avec d'autres pods. Puis **commite** : `git commit -m "Write the release budget before any measure"`.
3. Prépare les données, puis exporte :

   ```bash
   uv run python -m trivision_serve.data --cache /data/trivision/cache_128x96.pt --out data
   uv run python -m trivision_serve.export --weights best.pt --out artifacts/fp32
   ```

   **Résultat attendu** (machine de génération, avec le modèle de référence) :

   ```text
   cache /data/trivision/cache_128x96.pt: SHA-256 c3ab8bc85429503b…
   data/val.npz: 378 images, per class {'cardboard': 60, 'glass': 75, 'metal': 61, 'paper': 89, 'plastic': 72, 'trash': 21}
   data/calib.npz: 256 training images (seed 0)
   data/reference.npz: brightness and contrast of 1765 images
   artifacts/fp32/model.onnx: 44.8 MB, exported in 4.5 s (torch 2.11.0+cpu, dynamo exporter)
   parity with PyTorch on 64 validation images: max_abs 3.5e-06, agreement 1.000
   lineage in artifacts/fp32/export.json (weights SHA-256 07120b27531b…)
   ```

   Ouvre `artifacts/fp32/export.json` : c'est la lignée du modèle (l'empreinte de `best.pt`, son epoch, le nom du run de PJ2, l'empreinte du cache, les versions des outils, la parité avec PyTorch). Un **dossier de modèle** comme `artifacts/fp32/` est ce qu'une version livre : `model.onnx` et `reference.npz`, plus, après la porte, `manifest.json`.
4. Complète la CI (le TODO de `ci.yml`) : `ruff check`, puis `ruff format --check`, avant pytest.

**Fini quand** : `data/` et `artifacts/fp32/` existent, le commit du budget précède toute mesure dans `git log`, et la CI de ton push tourne : `ruff` passe, `tests/test_tools.py` aussi. Une CI **rouge** est normale jusqu'au J6 : ce qui compte, c'est que les étapes de ruff soient vertes.

### J2 · La porte de mise en production (4 h)

1. Écris les quatre fonctions de `release.py` : `uv run pytest tests/test_release.py` doit passer.
2. Un premier candidat, la quantification int8 de P11 (poids par canal, activations en `uint8`, 256 images de calibration) :

   ```bash
   uv run python -m trivision_serve.quantize artifacts/fp32 --out artifacts/int8
   ```

3. **🔮 Prédis**, règle par règle de ton budget, le verdict de la version float32 et celui de l'int8 (tes mesures de P11 t'aident). Puis passe-les à la porte :

   ```bash
   uv run python -m trivision_serve.release check artifacts/fp32 --version v1 --reference artifacts/fp32
   uv run python -m trivision_serve.release check artifacts/int8 --version v1 --reference artifacts/fp32
   ```

   La porte mesure la référence une fois et le candidat trois fois, chacun dans un processus neuf (la mémoire de pointe est alors celle du modèle seul), avec les threads du budget ; la **médiane** des trois runs compte. Elle écrit `manifest.json` dans le dossier du candidat, même refusé (son verdict dit `fail`), et sort avec le code 1 si le candidat est refusé. Le numéro de version n'est qu'une étiquette à ce stade : tu repasseras la porte avec le bon numéro juste avant de publier (J4). Lis le manifeste : tout ce que tu viens de voir y est.

   <details>
   <summary>Référence (machine de génération, 2 vCPU partagés, budget de P11 : p99 5 ms, accuracy 0,85 et référence − 0,01, accord 0,98, 300 Mo ; à ouvrir après ta prédiction)</summary>

   ```text
   p99 of the candidate's 3 runs: 4.81, 5.35, 5.30 ms (median 5.30)
   model                p50 ms     p99 ms  b32 img/s   accuracy  agreement     RSS MB         MB     load s
   fp32 (ref)            3.604      4.388      311.0     0.8915        1.0      249.4       44.8      0.135
   fp32                  3.632      5.296      299.1     0.8915        1.0      249.4       44.8      0.105
     FAIL p99 latency 5.30 ms > 5.00 ms

   p99 of the candidate's 3 runs: 1.99, 1.74, 2.24 ms (median 1.99)
   model                p50 ms     p99 ms  b32 img/s   accuracy  agreement     RSS MB         MB     load s
   fp32 (ref)            3.816      5.683      223.4     0.8915        1.0      249.4       44.8      0.107
   int8                  1.472      1.991      979.8     0.8968     0.9762      115.9      11.35      0.037
     FAIL agreement 0.976 < 0.980
   ```

   Sur cette machine, le modèle float32 dépasse le budget de latence, de peu (sa mesure de référence, dans le même passage, donnait 4,39 ms : le bruit, point 5), et l'int8 le budget d'accord : il se trompe moins souvent que le float32 (0,897 contre 0,892), mais pas sur les mêmes images (9 désaccords sur 378). La règle d'accord protège ce que le modèle d'origine faisait bien : une accuracy plus haute de 2 images sur 378 n'est pas une preuve que le nouveau modèle est meilleur.

   </details>

4. **Un candidat refusé ne se rattrape pas en changeant le budget**, mais en changeant le candidat. Pour l'int8, la calibration décide : essaie d'autres réglages (`--method percentile`, `--calib 128`…), chacun dans un **nouveau** dossier, et passe-les à la porte. Garde dans ton README le tableau de tous les candidats et de leur verdict, et versionne le manifeste de chacun : `artifacts/` est ignoré par git, alors copie-le dans `releases/candidates/<nom du dossier>.json` (`mkdir -p releases/candidates` la première fois) et commite. Choisir parmi plusieurs candidats sur la validation est légitime (c'est son rôle), à condition de le dire.

   <details>
   <summary>Référence (machine de génération)</summary>

   | candidat | p99 ms (médiane des 3 runs) | accuracy | accord | verdict |
   |---|---|---|---|---|
   | float32 (la référence) | 5,30 | 0,8915 | 1,0000 | refusé (latence) |
   | int8, minmax, 256 images (défaut) | 1,99 | 0,8968 | 0,9762 | refusé (accord) |
   | int8, entropy, 256 images | 2,11 | 0,8968 | 0,9762 | refusé (accord) |
   | int8, percentile, 256 images | 2,02 | 0,8915 | 0,9841 | accepté |
   | int8, minmax, 128 images | 1,77 | 0,8915 | 0,9947 | accepté |
   | int8, minmax, 64 images | 2,31 | 0,8889 | 0,9815 | accepté |
   | int8, poids par tenseur, activations `int8` | 5,75 | 0,8704 | 0,9524 | refusé (trois règles) |

   </details>

5. **Le bruit de la mesure.** Repasse le même candidat à la porte deux fois, et compare les trois p99 de chaque passage. Sur la machine de génération, la p99 du float32 a varié de 4,4 à 7,7 ms d'une mesure à l'autre, sur le même fichier (sept mesures de la référence pendant le tableau ci-dessus) : une VM partage son processeur. Une version qui ne passe qu'une fois sur deux ne passe pas : si la tienne est à la limite, écris dans le README ce que tu en conclus (plus de marge, un autre candidat), sans toucher au budget.
6. Ajoute deux tests à toi (par exemple : un manifeste vérifié après le renommage d'un fichier ; une mesure exactement à la limite de la mémoire).

**Fini quand** : `tests/test_release.py` est vert, au moins deux candidats ont leur manifeste dans `releases/candidates/`, au moins un passe, et les refusés sont dans ton README avec la ligne de leur refus.

### J3 · Une API qui tient sa promesse (4 h)

1. Recopie tes katas : le corps de `instrument` (P12.8) dans `metrics.py`, `psi` (P12.7) dans `drift.py`, avec les fonctions auxiliaires qu'ils appellent. Écris `limiter.py`. Puis `uv run pytest tests/test_metrics_drift.py tests/test_limiter.py tests/test_api.py`.

   > 🧩 **Le minimum à savoir : le délestage** — Quand les requêtes arrivent plus vite que le modèle ne calcule, elles **attendent**, et chacune attend plus longtemps que la précédente : la file grandit sans limite, toutes les réponses arrivent en retard. **Délester** (*load shedding*), c'est refuser tout de suite (`503`, avec l'en-tête `Retry-After` : « réessaie dans 1 s ») ce qu'on ne pourra pas servir à temps, pour que les requêtes acceptées restent rapides. Combien en garder ? La **loi de Little** de P06 §5 ($L = \lambda W$ : requêtes en cours = débit × durée moyenne de séjour) donne l'ordre de grandeur : une API qui sert 250 requêtes/s et qu'on veut sous 30 ms en moyenne ne doit pas en garder plus de $250 \times 0{,}03 = 7{,}5$ à la fois. La mesure tranche.

   > 🧩 **Le minimum à savoir : les dépendances de FastAPI** (la [documentation de FastAPI](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/)) —
   > - `@app.post("/predict", dependencies=[Depends(f)])` : à chaque requête, FastAPI appelle `f` **avant** l'endpoint. Une **dépendance** sert à ce qui se répète d'un endpoint à l'autre : vérifier un droit, ouvrir une connexion, compter.
   > - Si `f` contient un `yield`, c'est un **générateur** : le code avant le `yield` s'exécute avant l'endpoint, le code après, une fois l'endpoint terminé, comme un bloc `with` autour de lui. Écrit avec `async def`, c'est un **générateur asynchrone**, que FastAPI attend (`await`) sans bloquer les autres requêtes.
   > - Une `HTTPException(503, detail="...", headers={"Retry-After": "1"})` levée dans la dépendance arrête la requête : FastAPI répond avec ce statut, le corps `{"detail": "..."}` et ces en-têtes, et l'endpoint ne s'exécute jamais.
   >
   > ```python
   > async def chronometer():                       # une dépendance qui mesure chaque requête
   >     started = time.perf_counter()
   >     try:
   >         yield                                  # ici, l'endpoint s'exécute
   >     finally:                                   # même s'il a levé une exception
   >         print(f"{(time.perf_counter() - started) * 1000:.1f} ms")
   > ```

2. **Sers une version en local.** Le dossier `model/` (ignoré par git) reçoit les trois fichiers d'un candidat accepté ; puis l'API, sur le port 8080 de `dev` :

   ```bash
   mkdir -p model && cp artifacts/<ton candidat accepté>/{model.onnx,reference.npz,manifest.json} model/
   TRIVISION_MODEL_DIR=model uv run uvicorn trivision_serve.api:create_app_from_env --factory --port 8080
   ```

   `--factory` : uvicorn appelle la fonction `create_app_from_env` pour construire l'application (P06 importait un objet `app` tout fait). Dans un second terminal : `curl -s localhost:8080/health/ready`, `curl -s localhost:8080/version`, puis `uv run python -m trivision_serve.canary --url http://localhost:8080 --n 30 --expect v1` (le test de fumée de P12 : 30 images de validation, et toutes les réponses doivent venir de `v1`, sans erreur).
3. **Un modèle falsifié.** Arrête l'API (Ctrl-C), ajoute un octet au modèle (`printf 'x' >> model/model.onnx`), relance-la. **Résultat attendu** : elle refuse de démarrer.

   ```text
   {"ts": 1796523985.979, "level": "ERROR", "event": "model folder rejected", "problems": ["model.onnx: 11354763 bytes, expected 11354762"]}
   RuntimeError: model does not match its manifest: model.onnx: 11354763 bytes, expected 11354762
   ```

   Sur k3s, ce pod ne deviendra jamais prêt, et la mise à jour s'arrêtera avant d'avoir remplacé un seul pod sain. Recopie le bon fichier.
4. **📏 🔮 Le test de charge en boucle ouverte.** `trivision_serve.load` envoie les requêtes à un rythme fixe, que l'API suive ou non, comme la caméra : la requête $i$ part à $i / \text{rate}$ secondes. Lance l'API **sans** délestage (`TRIVISION_MAX_IN_FLIGHT=0`, la valeur par défaut), puis :

   ```bash
   uv run python -m trivision_serve.load --url http://localhost:8080 --rate 100 --seconds 20
   ```

   Monte le rythme par paliers (100, 150, 200…) jusqu'au **coude**, le rythme au-delà duquel la latence ne cesse de grandir. **Prédis** ce qui arrivera à 1,5 fois ce rythme, avec et sans délestage. Choisis une limite avec la loi de Little, relance l'API avec `TRIVISION_MAX_IN_FLIGHT=<ta limite>`, et remesure au-dessus du coude. Le client tourne sur la même machine que l'API et lui prend une part du processeur : note-le avec tes chiffres.

   <details>
   <summary>Référence (machine de génération, 2 vCPU, client sur la même machine, modèle int8, paliers de 15 s ; à ouvrir après ta prédiction)</summary>

   ```text
   sans délestage
   rate 200/s for 15 s: 3000 requests | 200: 3000 (100.0%)
   latency of the 200 answers: p50 3.9 ms, p99 16.1 ms
   rate 400/s for 15 s: 6000 requests | 200: 6000 (100.0%)
   latency of the 200 answers: p50 7236.7 ms, p99 13216.1 ms
   latency of all answers, by departure: 0-4 s p50 1427 ms | 4-8 s p50 5392 ms | 8-11 s p50 7909 ms | 11-15 s p50 11273 ms
   served: 217 successful answers/s (27.7 s until the last answer)

   avec TRIVISION_MAX_IN_FLIGHT=8
   rate 400/s for 15 s: 6000 requests | 200: 3594 (59.9%), 503: 2406 (40.1%)
   latency of the 200 answers: p50 49.9 ms, p99 99.0 ms
   latency of all answers, by departure: 0-4 s p50 46 ms | 4-8 s p50 45 ms | 8-11 s p50 52 ms | 11-15 s p50 45 ms
   served: 239 successful answers/s (15.0 s until the last answer)
   ```

   Sans délestage, au-dessus du coude (environ 220 réponses/s ici), chaque réponse arrive plus tard que la précédente : 1,4 s au début, 11 s à la fin, et le test finit 12 s après la dernière requête. Avec une limite de 8, les réponses acceptées restent sous 100 ms et ne dérivent pas : 40 % des requêtes reçoivent un 503 immédiat. À 600 requêtes/s, le débit servi tombait à 119/s : refuser coûte aussi quelque chose (lire 50 ko de JSON par requête), surtout quand le client partage les deux processeurs.

   </details>

5. **Pourquoi les sondes ne sont jamais délestées.** uvicorn a une option `--limit-concurrency`, qui renvoie 503 au-delà d'un nombre de connexions : sur **toutes** les routes. Écris dans ton README ce qui arriverait sur k3s, en surcharge, si la sonde de disponibilité recevait des 503 (que fait Kubernetes d'un pod qui n'est plus prêt ? où va son trafic ?).
6. Ajoute deux tests à toi (par exemple : une limite de 1 ; une requête refusée ne compte pas dans `admitted`).

**Fini quand** : tous les tests de J1 à J3 passent, et ton README a le tableau du test de charge, avec et sans délestage, et la limite choisie, justifiée.

### J4 · L'image, la CI et le registre (4 h)

1. **Le Dockerfile.** Complète-le : ses commentaires donnent chaque instruction. Une seule est nouvelle : `LABEL clé=valeur` écrit une **étiquette descriptive** dans l'image (lisible par `docker inspect`) ; les clés `org.opencontainers.image.*` sont celles de la norme des images (OCI), que GHCR lit pour relier le paquet à son dépôt. Construis l'image sur `dev` avec le `model/` de ta version, et vérifie-la :

   ```bash
   docker build --build-arg VERSION=v1 -t trivision-serve:v1 .
   docker run -d --name api -p 127.0.0.1:8090:8080 -e TRIVISION_MAX_IN_FLIGHT=8 trivision-serve:v1
   for i in $(seq 1 30); do curl -sf localhost:8090/health/ready && break; sleep 1; done
   uv run python -m trivision_serve.canary --url http://localhost:8090 --n 30 --expect v1
   docker stats --no-stream api
   docker exec api grep VmHWM /proc/1/status
   docker rm -f api
   ```

   La boucle `for` attend que l'API soit prête (30 s au plus). Note la taille de l'image (`docker images trivision-serve`) et sa mémoire : `docker stats` (colonne `MEM USAGE`, la mémoire du conteneur à l'instant), puis `VmHWM`, le **pic** de mémoire résidente du processus de l'API (le processus 1 du conteneur), lu par le noyau dans `/proc/1/status` ; mesure-les aussi après un test de charge. Ils fixeront les ressources du pod au J5. Référence (génération, int8) : 632 Mo sur le disque, 156 Mo compressés ; 78 Mio au repos, 86 Mio après 1 500 requêtes ; `VmHWM: 128448 kB`.
2. **Le workflow `release.yml`.** Complète-le (ses commentaires donnent les six étapes), commite-le et pousse-le : il ne tourne qu'à la publication d'une Release, à l'étape suivante. Deux nouveautés : `jq`, un outil en ligne de commande qui lit un document JSON (`jq -r .version` affiche la valeur du champ `version`, sans guillemets ; il est installé sur les machines de GitHub) ; `GH_TOKEN: ${{ github.token }}` donne à `gh` le même jeton temporaire que `secrets.GITHUB_TOKEN` (P12 §6), sous le nom que `gh` attend. Un workflow se lit au commit de l'étiquette : celui qui construira `v1` est celui que contient le commit étiqueté `v1`.
3. **Publier la version `v1`.** Repasse la porte sur le candidat choisi **avec le numéro `v1`**, à partir d'un dépôt sans modifications non commitées, avec l'identifiant de ton run de PJ2 dans MLflow (le fichier `mlflow_run_id.txt` que `trivision.tracking` a écrit dans son dossier) ; puis versionne le manifeste et publie :

   ```bash
   uv run python -m trivision_serve.release check artifacts/<candidat> --version v1 \
     --reference artifacts/fp32 --training-run "$(cat ~/trivision-train/runs/<ton run>/mlflow_run_id.txt)"
   cp artifacts/<candidat>/manifest.json releases/v1.json
   git add releases/v1.json && git commit -m "Release v1: <candidat>"
   git tag v1 && git push origin main v1
   gh release create v1 artifacts/<candidat>/model.onnx artifacts/<candidat>/reference.npz \
     --verify-tag --title "v1" --notes "int8, calibration ..., verdict pass (releases/v1.json)"
   ```

   - `serve_commit`, dans le manifeste, est le commit **mesuré** : celui d'avant l'ajout de `releases/v1.json` ; l'étiquette `v1` désigne le commit suivant, qui l'ajoute ;
   - si la porte refuse cette fois le candidat (le bruit de la p99, J2), ne publie pas : remesure quand la machine est calme (`top`) ; s'il échoue encore, publie un candidat qui a plus de marge, et note-le dans le README ;
   - une **étiquette git** (*tag*) nomme un commit : `git tag v1` la crée, `git push origin main v1` envoie la branche et l'étiquette ;
   - une **GitHub Release** est une page attachée à une étiquette, avec des fichiers téléchargeables (ici le modèle) : ils ne sont pas dans git ;
   - `gh` est l'outil en ligne de commande de GitHub. Installe-le une fois sur `dev` (`sudo apt install -y gh`), puis `gh auth login` : choisis GitHub.com, SSH, et l'authentification par le navigateur ; `gh` affiche un code à saisir sur une page de GitHub, depuis ton ordinateur. Son jeton reste dans `~/.config/gh/`, jamais dans un dépôt. Sans `gh`, la page **Releases → Draft a new release** du dépôt fait la même chose (choisis l'étiquette `v1`, dépose les deux fichiers, **Publish release**) ;
   - `--verify-tag` : abandonner si l'étiquette n'existe pas déjà sur GitHub (sans elle, `gh` la créerait sur la dernière version de `main`, peut-être un autre commit).

   La publication déclenche le workflow : suis-le dans l'onglet **Actions**. **Résultat attendu** : un job vert, et dans son résumé `pushed ghcr.io/<login>/trivision-serve@sha256:…`, le **digest** de l'image (P03 : l'empreinte de son contenu ; une étiquette peut être déplacée, un digest jamais). Recopie dans ton README le lien de ce run et le digest : GitHub efface les journaux des workflows au bout de 90 jours. Si le job échoue à cause du workflow, le relancer ne sert à rien (**Re-run jobs** reprend le workflow du commit étiqueté) : corrige-le, commite, puis supprime la Release et l'étiquette (`gh release delete v1 --cleanup-tag --yes`, puis `git tag -d v1`) et refais cette étape.
4. **La visibilité du paquet** (le piège du §2) : décide. S'il reste privé, `dev` doit se connecter au registre pour le lire (et le cluster aussi, indice J4-3) : `read -rs TOKEN` (un jeton classique à la seule portée `read:packages`, indice J4-3), puis `echo "$TOKEN" | docker login ghcr.io -u <login> --password-stdin`. Docker garde ce jeton dans `~/.docker/config.json`, simplement encodé : ne copie jamais ce fichier, et `docker logout ghcr.io` quand tu n'en as plus besoin. Puis vérifie :

   ```bash
   docker pull ghcr.io/<login en minuscules>/trivision-serve:v1
   docker inspect --format '{{index .RepoDigests 0}}' ghcr.io/<login en minuscules>/trivision-serve:v1
   ```

   Le digest doit être celui du résumé du workflow.
5. **Une Release falsifiée ne passe pas.** Sans rien publier : copie un dossier de modèle **dans `artifacts/`** (ignoré par git : ailleurs, la copie rendrait le dépôt « modifié » pour les mesures suivantes), change un octet de son modèle sans changer sa taille, et vérifie la copie contre le manifeste de `v1` :

   ```bash
   cp -r artifacts/<candidat> artifacts/falsified
   python3 -c "p = 'artifacts/falsified/model.onnx'; b = bytearray(open(p, 'rb').read()); b[1000] ^= 0xFF; open(p, 'wb').write(b)"
   uv run python -m trivision_serve.release verify releases/v1.json artifacts/falsified; echo "exit $?"
   ```

   `b[1000] ^= 0xFF` inverse les huit bits de l'octet 1 000 (`^` : le « ou exclusif » bit à bit). C'est la commande que le workflow exécute avant de construire : note sa sortie et son code de sortie.

**Fini quand** : la Release `v1` existe avec ses fichiers, son workflow est vert, l'image tirée sur `dev` a le digest du résumé, et ton README dit ce que vérifie chaque étape de la chaîne.

### J5 · Sur k3s, surveillé (4 h 30)

> ⚠️ **Ce qui reste de P12** — Le cluster de P12 a peut-être encore l'espace de noms `trivision` (l'API, le canary) ; la VM `services` fait tourner la pile `p12-monitoring`. Repars de zéro : `kubectl delete namespace trivision` (tout ce qu'il contient disparaît), et sur `services`, dans le dossier de P12, `docker compose down` (les données de Prometheus de P12 restent dans leur volume ; `docker compose down -v` les effacerait).

1. **Les manifestes.** Complète `deploy/k8s/trivision.yaml` (les TODO ; le canary viendra au J6) : ton image en `v1`, les variables d'environnement, les ressources tirées de tes mesures (J3, J4), l'annotation `prometheus.io/scrape: "true"`. Une **annotation** est une étiquette informative d'un objet Kubernetes, qui ne sert pas à le sélectionner ; le Prometheus du cluster lit celle-ci pour savoir quels pods mesurer. `POD_NAME` vient de l'**API descendante** (*downward API*) : Kubernetes donne au conteneur des informations sur son propre pod, ici son nom, que les journaux de l'API portent. Puis `uv run pytest tests/test_deploy.py -k "stable or service"`, et :

   ```bash
   kubectl create namespace trivision
   kubectl apply --dry-run=server -f deploy/k8s/trivision.yaml
   kubectl apply -f deploy/k8s/trivision.yaml
   kubectl -n trivision get pods -o wide --watch
   ```

   `--dry-run=server` envoie le manifeste au serveur du cluster, qui le valide entièrement (schémas, valeurs) **sans rien changer** ; l'espace de noms doit donc exister avant (`create namespace`), sinon le serveur refuse le Deployment et le Service qui y vivent. `--watch` suit les changements d'état ; Ctrl-C pour en sortir. Les pods tirent l'image depuis GHCR : `kubectl -n trivision describe pod <pod> | grep -E "Pulling|Pulled"` le montre. Si un pod reste en `ImagePullBackOff`, le paquet est privé : rends-le public, ou ajoute un *imagePullSecret* (indice J4-3).
2. **Le Prometheus du cluster.** Sur **chaque** worker, autorise `services` à lire le NodePort 30090, puis applique le manifeste fourni et vérifie ses cibles depuis `services` :

   ```bash
   ssh worker-1 sudo ufw allow from 192.168.1.51 to any port 30090 proto tcp
   ssh worker-2 sudo ufw allow from 192.168.1.51 to any port 30090 proto tcp
   kubectl apply -f deploy/k8s/prometheus.yaml
   kubectl -n trivision rollout status deployment/prometheus
   ssh services curl -s http://192.168.1.52:30090/api/v1/targets | python3 -m json.tool | grep -E '"(pod|health)"'
   ```

   Lis `deploy/k8s/prometheus.yaml` d'abord : il découvre les pods en interrogeant l'API de Kubernetes, sous une identité limitée. Un **ServiceAccount** est l'identité d'un pod auprès de l'API de Kubernetes ; un **Role** liste des droits sur les ressources d'un espace de noms (ici lire les pods, rien d'autre) ; un **RoleBinding** donne ce rôle à cette identité. C'est le **contrôle d'accès par rôles** de Kubernetes (RBAC, *role-based access control*) : le moindre privilège. `python3 -m json.tool` met en forme le JSON de la réponse. La sortie doit montrer trois pods, chacun `"health": "up"`. Puis, depuis `dev` (que tu n'as pas autorisée) : `curl -m 5 http://192.168.1.52:30090/-/ready`. Si la requête aboutit, le NodePort contourne `ufw` (le trafic d'un NodePort est redirigé vers le pod avant les règles d'entrée du pare-feu) : écris-le dans les limites de ton README.
3. **La pile de `services`.** Mets l'adresse de **ton** `worker-1` dans `monitoring/prometheus.yml` (le TODO) et commite. Arrête la pile de P12 (l'encadré ci-dessus), puis copie le dossier sur `services` et démarre la nouvelle :

   ```bash
   scp -r monitoring services:pj3-monitoring        # une seule fois : la copie crée le dossier
   ssh services
   cd pj3-monitoring && cp .env.example .env && nano .env     # le mot de passe de Grafana
   docker compose up -d --wait
   ```

   Plus tard, ne recopie que les fichiers changés (`scp monitoring/alerts.yml services:pj3-monitoring/`) : un second `scp -r` créerait `pj3-monitoring/monitoring`. La **fédération** : le Prometheus de `services` lit `/federate` sur celui du cluster, qui lui renvoie la dernière valeur de chaque série du job `trivision-api`. Le Prometheus de `services` ne peut pas lire les pods lui-même : leurs adresses (`10.42.x.x`) n'existent qu'à l'intérieur du cluster, et à travers le Service, chaque lecture tomberait sur un pod au hasard. Par les tunnels de P12 (`ssh -N -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 -L 9093:127.0.0.1:9093 services`, depuis ton ordinateur), **Status → Targets** doit montrer `federate-k3s` `UP`, et la requête `up{job="trivision-api"}` trois séries, une par pod, avec leurs étiquettes `pod`, `track` et `node`.
4. **Du trafic.** Dans un second terminal sur `dev`, laisse tourner la ligne pour toute la suite (P01 a installé `tmux` : `tmux new -s trafic`, la commande, puis Ctrl-B D pour s'en détacher, `tmux attach -t trafic` pour y revenir) :

   ```bash
   uv run python -m trivision_serve.traffic --url http://192.168.1.52:30080 --rate 20 --minutes 2000
   ```

   Chaque requête ouvre sa propre connexion : le Service choisit un pod par connexion, et les trois pods reçoivent chacun environ un tiers du trafic.
5. **Le tableau de bord.** Dans Grafana (**Dashboards → TriVision → TriVision in production**), les douze graphiques se remplissent ; les six derniers sont ceux de ce projet (disponibilité sur 30 jours, budget restant, taux de combustion, pods mesurés, délestage, SLI de latence). Ceux qui lisent tes règles d'enregistrement resteront vides jusqu'au J6.

**Fini quand** : trois pods `v1`, tirés de GHCR, sont prêts ; `federate-k3s` est `UP` et les séries des trois pods arrivent sur `services` ; le tableau de bord montre le trafic.

### J6 · Des SLO, des alertes, et une seconde version (4 h 30)

1. **Les SLO.** Remplis la section `service` de `conf/budget.yaml` (et la raison de chaque chiffre dans ton README), écris les quatre fonctions de `slo.py` (`tests/test_slo.py`), puis :

   ```bash
   uv run python -m trivision_serve.slo plan
   ```

   **Résultat attendu** (extrait, avec un SLO de 99,5 % de disponibilité ; la commande affiche ensuite le même tableau pour la latence, dont seule la combustion rapide est demandée) :

   ```text
   SLI availability: objective 99.50%, error budget 0.50% of the requests: 216 minutes per period if every request were bad
   alert      | severity | budget spent | long window | short | burn rate | bad ratio above
   fast burn  | page     |           2% |         1 h |    5m |     14.40 | 0.0720
   slow burn  | ticket   |           5% |         6 h |   30m |      6.00 | 0.0300
   ```

2. **Les règles.** Une **règle d'enregistrement** (*recording rule*, `record:`) calcule une requête PromQL toutes les 15 s et range son résultat comme une nouvelle série : les alertes et le tableau de bord la relisent au lieu de la recalculer. Les règles du kit emploient aussi cinq éléments de PromQL que P12 n'a pas montrés : `vector(0.995)` (une série sans étiquette qui vaut 0,995), `scalar(...)` (une série unique transformée en nombre), `a and b` (les séries de `a`, seulement là où `b` a aussi une valeur), `a or b` (les séries de l'une ou de l'autre), `absent(x)` (1 si `x` n'a **aucune** série) ; les commentaires de `monitoring/alerts.yml` disent où chacun sert. Écris tes règles dans `monitoring/alerts.yml` (les TODO listent les règles d'enregistrement et les cinq alertes attendues, en plus de l'exemple) et leurs tests dans `alerts_test.yml` : pour chaque alerte, au moins deux vérifications (deux `eval_time`), une où elle sonne au bon moment, une où elle se tait (trop tôt, ou sous son seuil). Vérifie-les avec promtool (les deux commandes sont en tête de `alerts.yml`), puis `uv run pytest tests/test_deploy.py`, ajoute le job `rules` à la CI (son TODO), et recharge Prometheus sans le redémarrer : `scp monitoring/alerts.yml services:pj3-monitoring/`, puis `ssh services curl -s -X POST localhost:9090/-/reload`. La page **Alerts** de Prometheus doit lister tes règles, toutes `inactive`.

   > ⚠️ **Piège : un fichier monté dans un conteneur et `scp`** — Compose monte `alerts.yml` dans le conteneur de Prometheus. Si l'outil qui le remplace crée un nouveau fichier au lieu de réécrire l'ancien, le conteneur peut garder l'ancien contenu (un montage suit le fichier, pas son nom). Après le rechargement, vérifie sur la page **Rules** que tes nouvelles règles y sont ; sinon, `docker compose restart prometheus`.

3. **La version `v2` en canary.** Publie un second candidat accepté par la porte (une autre calibration, ou le float32 s'il tient le budget sur `dev`) en `v2`, par la chaîne du J4. Écris dans ton README la règle de promotion (celle de P12, ou la tienne) **avant** le canary. Complète `deploy/k8s/canary.yaml` (le canary ne diffère du stable que par sa version : `tests/test_deploy.py` le vérifie), puis :

   ```bash
   kubectl apply --dry-run=server -f deploy/k8s/canary.yaml && kubectl apply -f deploy/k8s/canary.yaml
   uv run python -m trivision_serve.canary --url http://192.168.1.52:30080 --n 400
   ./deploy/deploy.sh v2                   # si la décision est PROMOTE
   kubectl delete -f deploy/k8s/canary.yaml
   kubectl -n trivision rollout history deployment/trivision-api
   ```

   Lis `deploy/deploy.sh` avant de le lancer : ses quatre étapes, et les deux endroits où il revient en arrière (`docker manifest inspect`, à l'étape 2, lit la description de l'image dans le registre sans la télécharger : une étiquette mal tapée s'arrête là). **Résultat attendu** (forme ; non exécuté à la génération, faute de cluster) : la sortie du canary avec environ 25 % des réponses en `v2`, la décision, puis `deployed ghcr.io/<login>/trivision-serve:v2 (ghcr.io/…@sha256:…)`. Enfin, mets `:v2` dans l'image de `deploy/k8s/trivision.yaml` et commite : sinon, le prochain `kubectl apply` de ce fichier (pour changer une ressource, par exemple) ramènerait `v1` sans rien dire.

**Fini quand** : tes alertes sont chargées dans Prometheus, la CI est verte (job `rules` compris), et `v2` a été promue par `deploy.sh` après un canary, sorties à l'appui.

### J7 · Le jour de panne (4 h)

1. **Le runbook d'abord** : une entrée par alerte dans `docs/RUNBOOK.md`, sur le modèle de l'entrée `TriVisionMonitoringBlind`. Commite-le **avant** la première panne : c'est lui que tu testes.
2. **Au moins trois incidents**, dont A et un parmi C ou E. Pour chacun : **🔮 prédis** quelle alerte sonnera, et quand (`uv run python -m trivision_serve.slo detect --error-ratio 0.5`, par exemple) ; note l'heure de l'injection (`date -u`) ; observe (la sortie d'`alert-log` : `ssh services 'cd pj3-monitoring && docker compose logs -f alert-log'`, le tableau de bord) ; applique le runbook, et chronomètre le retour à la normale. `kubectl set env` change une variable d'environnement du modèle de pod : Kubernetes remplace les pods un à un, comme pour une nouvelle image (P12, étape H3).
   - **A. Des erreurs.** Injection : `kubectl -n trivision set env deployment/trivision-api TRIVISION_FAULT_RATE=0.5` (la moitié des prédictions échouent). Retour : `kubectl -n trivision rollout undo deployment/trivision-api`. Fais une capture du tableau de bord pendant l'incident.
   - **B. De la lenteur.** Injection : `kubectl -n trivision set env deployment/trivision-api TRIVISION_EXTRA_LATENCY_MS=80`. Retour : `rollout undo`, comme pour A.
   - **C. Une livraison ratée.** Injection : `kubectl -n trivision set env deployment/trivision-api TRIVISION_MODEL_DIR=/nulle-part` (un réglage faux, qui empêche les nouveaux pods de démarrer). Que voient les utilisateurs pendant ce temps ? Combien de pods sont `1/1`, et de quelle version ? Retour : `rollout undo`. Puis `./deploy/deploy.sh v99` (une version qui n'existe pas) : à quelle étape s'arrête-t-il, et qu'y a-t-il à défaire ?
   - **D. Une dérive.** Arrête le trafic normal (`tmux attach -t trafic`, Ctrl-C) et relance-le avec `--darken 0.6` (une lampe du tapis est tombée en panne) pendant 20 minutes. Retour : le trafic normal ; la jauge de dérive redescend quand chaque pod a renouvelé sa fenêtre de 200 images.
   - **E. La perte d'un nœud.** Injection : dans le Shell du serveur Proxmox, `qm stop 104` (la VM `worker-2`, P10) ; observe `kubectl get nodes`, `kubectl -n trivision get pods -o wide` et les erreurs de `traffic` pendant 10 minutes. Retour : `qm start 104`, puis vérifie que `worker-2` repasse `Ready` (les pods déplacés ne reviennent pas d'eux-mêmes). Arrêter seulement le service de k3s (`systemctl stop k3s-agent`) ne simulerait rien : ses conteneurs continueraient de tourner et de servir.

   > ⚠️ **Piège : la fenêtre longue a besoin d'histoire** — Le calcul de `slo detect` suppose que la fenêtre longue était pleine de trafic sain avant l'incident (1 h pour la combustion rapide, 6 h pour la lente). Si le trafic ne tourne que depuis 2 h, la fenêtre de 6 h ne contient que 2 h de requêtes : le taux d'erreurs y monte plus vite, et l'alerte lente sonne plus tôt que prévu. Note depuis combien de temps le trafic tournait.

   <details>
   <summary>Référence pour A (simulation à la génération : deux conteneurs de l'API, un Prometheus « du cluster », la fédération et les règles d'un Prometheus « de services », 20 requêtes/s pendant 65 minutes avant l'incident ; à ouvrir après ta prédiction)</summary>

   ```text
   incident (FAULT_RATE=0.5 on both pods) from 2026-12-06T03:40:00Z
   FIRING   TriVisionErrorBudgetSlowBurn severity=ticket since=2026-12-06T03:44:31 | the availability budget burns 6 times too fast (5 % in 6 hours)
   FIRING   TriVisionErrorBudgetFastBurn severity=page since=2026-12-06T03:49:01 | the availability budget burns 14.4 times too fast (2 % of 30 days per hour)

   incident 2026-12-06T03:40:00Z -> 2026-12-06T03:50:00Z (10.0 min): 11958 requests
     availability: 5913 bad requests (49.5%), 2.3% of the error budget of 30 days at 20 requests/s
     latency <= 50 ms: 0 bad requests (0.0%), 0.0% of the error budget of 30 days at 20 requests/s
   ```

   La combustion rapide a sonné 9 min 01 s après le début des erreurs : 8,6 minutes prévues, plus les lectures et l'évaluation. La combustion lente a sonné **avant** elle, au bout de 4 min 31 s, et non 21,6 minutes : le trafic ne tournait que depuis 65 minutes, et sa fenêtre de 6 h ne contenait donc qu'une heure de requêtes saines (le piège ci-dessus). Dix minutes à 50 % d'erreurs ont coûté 2,3 % du budget du mois.

   </details>

3. **Le postmortem** de l'incident le plus instructif, dans `docs/POSTMORTEM.md`, avec ce qu'il a coûté. `slo incident` interroge l'**API HTTP** de Prometheus (`/api/v1/query`) : sur `dev`, ouvre d'abord un tunnel vers le port 9090 de `services`, puis ferme-le à la fin :

   ```bash
   ssh -fN -L 9090:127.0.0.1:9090 services
   uv run python -m trivision_serve.slo incident --prometheus http://localhost:9090 \
     --start <début, UTC> --end <fin, UTC> --rate 20
   pkill -f "L 9090:127.0.0.1:9090"
   ```

   `-f` met le tunnel en arrière-plan (P12, étape E4) ; `pkill -f` arrête le processus dont la ligne de commande contient ce texte. `--rate 20` : le trafic normal de la ligne, qui dimensionne le budget de la période (20 requêtes/s pendant 30 jours).
4. Corrige le runbook avec ce que la séance t'a appris (une commande qui manquait, une étape inutile), et commite.

**Fini quand** : trois incidents au moins ont leur prédiction, leur chronologie mesurée et leur geste du runbook dans ton README, le postmortem est écrit, et le runbook corrigé.

### J8 · Le rapport (2 h)

1. Remplis `README.md` et `MODEL_CARD.md` avec tes chiffres réels, chacun avec sa machine et sa source (un manifeste, une sortie de commande, le lien d'un run de workflow).
2. Relis-toi comme un recruteur : un inconnu peut-il cloner, reproduire chaque étape et comprendre chaque choix ? Chaque promesse (budget, SLO) a-t-elle sa preuve ? Les limites sont-elles honnêtes ?
3. Arrête ce qui consomme pour rien : le trafic (`tmux attach -t trafic`, Ctrl-C) ; le service et sa surveillance peuvent rester, ou s'arrêter (`kubectl delete namespace trivision` ; `docker compose down` sur `services`).

**Fini quand** : la grille, appliquée par toi, ne laisse aucun point évident de côté.

## 7. La correction

Quand tu as fini (ou à la fin d'un jalon, pour un retour intermédiaire), demande une correction à Claude avec la demande C de `docs/METHODE.md`, en remplaçant le dossier par l'adresse de **ton** dépôt :

```text
Corrige mon projet PJ3 : https://github.com/<ton-identifiant>/trivision-serve.
Utilise projets/PJ3_production/GRILLE.md de https://github.com/cemah2/WorkbookProdIA. Pour chaque critère :
ce qui est juste, ce qui manque, une piste pour l'améliorer, sans réécrire mon code à ma place.
Termine par une note sur 20 et trois exercices de remédiation si besoin.
```

Ton homelab n'est pas visible depuis GitHub : tout ce que la grille vérifie sur le cluster (verdicts, tests de charge, canary, lignes d'`alert-log`, chronologies) doit être recopié dans ton README.

## 8. Les ponts

> 🔗 **Pont** — workbookIA ch. 29, §29.7 « Le décalage de distribution » : la dérive des entrées que tes alertes surveillent ; et le projet final de workbookIA, PF.11 (une API avec sa latence mesurée) et PF.12 (la model card).

> 🔗 **Pont** — WorkbookProdIA : P11 §1 (latence, centiles, budget), §3 (int8 statique, calibration), §6 (parité, accord) ; P12 §2 (métriques, PromQL, alertes, promtool), §3 (PSI), §4 (canary, retour arrière), §5 (k3s, sondes, ressources), §6 (livraison continue, GHCR) ; P03 (images multi-étapes, utilisateur sans privilèges) ; P06 (le modèle dans l'image, une étiquette par version).
