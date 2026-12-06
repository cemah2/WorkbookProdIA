# trivision-serve

<!-- Modèle de README : remplace chaque commentaire par ton texte, puis supprime-le.
     Anglais ou français : ton choix (l'anglais ouvre plus de portes). Ce README est le RAPPORT
     du projet : un recruteur doit y trouver, en deux minutes, ce qui tourne, ce qui est promis
     (budget, SLO), des chiffres réels avec leur machine, comment tout refaire, et des limites
     honnêtes. -->

<!-- Une phrase : ce que fait le projet, pour qui. Puis le résultat principal en une ligne
     (la version en production, sa p99 mesurée contre le budget, et le SLO tenu). Et une
     capture du tableau de bord de Grafana (figures/dashboard.png) pendant le jour de panne. -->

## What is promised

<!-- Le budget de mise en production (conf/budget.yaml) et les SLO du service, écrits AVANT
     les mesures, avec la raison de chaque chiffre (le tapis, la caméra, P11). -->

## Architecture

<!-- Un schéma Mermaid : best.pt (PJ2) → export → quantification → porte de mise en
     production → GitHub Release + manifeste dans git → workflow → GHCR → k3s (Deployment,
     canary, Service) → Prometheus du cluster → fédération → Prometheus de services → règles →
     Alertmanager → alert-log ; Grafana. Puis 5 à 7 choix de conception, un par puce. -->

## The release gate

<!-- La sortie de `release check` pour chaque version publiée (et au moins un candidat
     refusé), le bruit de la p99 (trois runs), ta décision, et le lien vers releases/vN.json. -->

## Serving under load

<!-- Le test de charge en boucle ouverte, avec et sans délestage (J3) : le tableau, ta
     prédiction, ce que tu en conclus, et la limite choisie (avec la loi de Little). -->

## Delivery

<!-- La chaîne : tag, Release, workflow, image (son digest), déploiement, canary (la sortie
     de la commande canary et ta décision), promotion, retour arrière. -->

## Monitoring and SLOs

<!-- Les SLI, les SLO, les seuils de `slo plan`, les alertes (et leurs tests promtool), le
     tableau de bord. -->

## Game day

<!-- Les incidents injectés (J7) : pour chacun, ta prédiction, l'alerte qui a sonné (ou pas)
     et quand, le geste du runbook, le temps de retour à la normale. Lien vers le postmortem. -->

## Reproduce

<!-- Les commandes exactes, d'un clone neuf jusqu'au service surveillé : uv sync --locked, les
     données, l'export, la quantification, la porte, la publication, le déploiement, la
     surveillance. -->

## Limitations

<!-- Au moins quatre limites, chacune avec sa conséquence : un homelab n'est pas une usine
     (un seul hôte physique), des mesures sur des VM partagées, la fédération comme point
     unique de défaillance, le test en boucle ouverte lancé depuis la même machine, les
     images de validation comme trafic, la licence des poids d'ImageNet… -->
