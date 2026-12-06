# PJ3 · Grille d'évaluation (sur 20)

> Chaque critère est **observable** dans ton dépôt, ses workflows, ses Releases, ses images dans GHCR, ou les sorties que ton README recopie depuis ton homelab (GitHub ne le voit pas). Applique-la toi-même avant de demander une correction (cahier des charges, §7). Un critère rempli en partie reçoit la moitié des points de sa ligne, sauf quand la colonne « Partiel » donne une autre valeur entre parenthèses ; elle dit aussi ce qu'est un critère rempli en partie.

## Code, tests et CI — 4 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Le contrat du kit | 1 | `uv run pytest` entièrement vert : les tests du kit passent tous, sans `skip` ajouté ni test modifié pour passer | un ou deux tests du kit échouent encore |
| Des tests à toi | 1 | **au moins six** tests de ton cru (deux par jalon de code : J2, J3, J6), qui échoueraient si le code était faux ; aucun accès au réseau ni aux vraies données dans les tests | trois à cinq tests à toi |
| Une CI verte | 1 | sur le dernier commit de `main` : le job de tests (`uv sync --locked`, `ruff check`, `ruff format --check`, `pytest`) et le job `rules` (promtool : `check rules`, puis `test rules`) | un seul des deux jobs |
| Un dépôt propre | 1 | ni données, ni `best.pt`, ni fichier ONNX ou `.npz`, ni secret dans **tout** l'historique (`git log --all --stat`) ; `uv.lock` versionné ; des commits aux messages clairs, au fil des jalons | des commits fourre-tout, ou un fichier lourd retiré après coup (il reste dans l'historique) |

## La porte de mise en production — 3,5 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Un budget écrit d'avance | 1 | la section `model` de `conf/budget.yaml` commitée **avant** la première mesure : le `serve_commit` de chaque manifeste descend du commit du budget (`git merge-base --is-ancestor <budget> <serve_commit>`), et sa date `created` suit celle de ce commit ; chaque chiffre du budget et des SLO a sa raison dans le README | budget sans justification ; budget écrit après les mesures (0) |
| Des candidats jugés | 1,5 | au moins deux candidats passés à la porte, leurs manifestes dans `releases/candidates/` ; au moins un **refusé**, cité avec la ligne de son refus ; le tableau de tous les candidats ; le bruit de la p99 discuté (les trois runs, deux passages) | seulement des candidats acceptés (1) ; pas de discussion du bruit (1) |
| Des versions traçables | 1 | `releases/v1.json` et `releases/v2.json` dans git, au verdict `pass`, `serve_dirty` à `false`, avec la lignée (SHA-256 de `best.pt`, run de PJ2 : `pj2_run` et `training_run`, commit) ; la même étiquette pour le tag, la Release, l'image et le manifeste | une seule version publiée ; lignée incomplète ou `serve_dirty` à `true` |

## Servir — 2,5 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Une API qui se vérifie | 1 | le refus de démarrer avec un modèle falsifié, sortie à l'appui ; le README explique pourquoi les sondes ne sont jamais délestées (la cascade de pods « pas prêts ») | une des deux preuves manque |
| Un délestage mesuré | 1,5 | le test en boucle ouverte, sous et au-dessus du coude, avec et sans délestage, chaque tableau avec sa machine ; la prédiction écrite avant ; la limite tirée de la loi de Little, puis vérifiée par la mesure | un seul côté mesuré (0,5) ; pas de prédiction ou limite non justifiée (1) |

## Livrer et déployer — 3,5 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Une image construite par la CI | 1,5 | le workflow `release` vert pour chaque Release : fichiers téléchargés et vérifiés contre `releases/vN.json` **avant** la construction, test de fumée, image poussée avec son étiquette `vN` (jamais `latest`), digest dans le résumé ; le lien de chaque run et le digest de chaque image dans le README ; la falsification à taille égale refusée par `release verify` (sortie et code de sortie) ; un Dockerfile multi-étapes, sans privilèges, sans télémétrie ; des droits minimaux (`contents: read`, `packages: write`) | pas de vérification avant la construction (1) ; image construite et poussée à la main (0,5) |
| Sur k3s | 0,5 | les manifestes complets (`tests/test_deploy.py` vert), l'image tirée de GHCR, les ressources du pod tirées de tes mesures et justifiées ; l'image de `trivision.yaml` à jour après chaque promotion ; le choix de visibilité du paquet expliqué | — |
| Canary et retour arrière | 1,5 | `v2` passée par un canary, avec la règle de promotion écrite avant et la sortie de la décision ; promue par `deploy/deploy.sh` (sa sortie, avec le digest) ; `rollout history` ; un retour arrière chronométré | promotion sans canary (0,5) ; canary sans règle écrite d'avance (1) |

## Surveiller et exploiter — 4,5 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Des SLO et leurs alertes | 1,5 | des SLO de disponibilité et de latence ; des alertes sur le taux de combustion à **deux fenêtres** (rapide et lente pour la disponibilité, rapide pour la latence), plus les pods, la dérive et la surveillance aveugle (six au moins) ; chacune avec sa gravité, son résumé et son lien vers le runbook ; au moins deux vérifications promtool par alerte (elle sonne ; elle se tait) | des alertes à seuil simple, sans taux de combustion (0,5) ; des alertes non testées (0,75) |
| La fédération et le tableau de bord | 0,5 | `federate-k3s` à `UP`, les séries des pods dans le Prometheus de `services` ; une capture du tableau de bord pendant l'incident A du jour de panne | — |
| Un jour de panne | 1,5 | au moins trois incidents provoqués, dont A et un parmi C ou E ; pour chacun : la prédiction, l'heure de l'injection, la ligne d'`alert-log` avec son heure (ou l'absence d'alerte, expliquée), le geste du runbook, le temps de retour à la normale ; le délai de détection mesuré comparé au calcul | deux incidents seulement (0,75) ; pas de prédictions (1) |
| Runbook et postmortem | 1 | une entrée de runbook par alerte, commitée **avant** le jour de panne et corrigée après ; un postmortem complet : impact chiffré (`slo incident`), chronologie, cause, ce qui a bien ou mal marché, actions | l'un des deux seulement (0,5) |

## Le rapport — 2 points

| Critère | Points | Ce qu'on vérifie | Partiel |
|---|---|---|---|
| Un README de portfolio | 1 | ce qui est promis, schéma de l'architecture, porte, charge, livraison, surveillance, jour de panne, chacun avec des chiffres **réels** et leur machine ; des instructions de reproduction qui marchent sur un clone neuf | une section du plan manque ou reste vague (0,5) |
| Une model card et des limites honnêtes | 1 | `MODEL_CARD.md` du modèle **servi** (moteur, précision, calibration, latence et mémoire mesurées sur la cible, accord avec le modèle d'origine, surveillance) ; au moins quatre limites, chacune avec sa conséquence (dont la licence des poids, désormais distribués) | moins de quatre limites, ou sans conséquences |

> ⚠️ **Note plafonnée** — Un secret (mot de passe, jeton) dans l'historique git plafonne la note à 10/20, quel que soit le reste : sur un vrai dépôt public, il faudrait le révoquer immédiatement. De même, une section `model` du budget modifiée **après** avoir vu les mesures pour laisser passer un candidat plafonne la note à 12/20 : la porte ne protège plus rien.
