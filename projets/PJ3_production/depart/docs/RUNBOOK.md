# TriVision runbook

<!-- Le runbook (« manuel d'exploitation ») dit à la personne d'astreinte, réveillée à 3 h du
     matin, quoi faire pour CHAQUE alerte : ce qu'elle signifie, ce que voient les
     utilisateurs, comment confirmer, comment réparer, quand appeler à l'aide. Il s'écrit
     AVANT l'incident (au début du J7), se teste pendant le jour de panne, et se corrige après.
     Une entrée par alerte de monitoring/alerts.yml, avec une ancre qui correspond à son
     annotation `runbook` (#trivisionerrorbudgetfastburn…). L'entrée TriVisionMonitoringBlind
     est un exemple complet ; écris les autres sur son modèle. Anglais ou français : ton choix. -->

## Before anything: where to look

<!-- Les adresses et les commandes de base, une fois pour toutes : les tunnels SSH vers
     Grafana (3000), Prometheus (9090) et Alertmanager (9093) de `services` ; le tableau de
     bord « TriVision in production » ; `kubectl -n trivision get pods -o wide` ;
     `kubectl -n trivision logs <pod>` ; `kubectl -n trivision rollout history
     deployment/trivision-api` ; le Prometheus du cluster (NodePort 30090) ; ta commande de
     trafic. -->

## TriVisionMonitoringBlind

**Meaning.** The Prometheus of `services` has not read the Prometheus of the cluster for 2
minutes (`up{job="federate-k3s"} == 0`). Every other alert is blind: an outage of the API
would go unnoticed.

**Impact on users.** None by itself. The risk is what we no longer see.

**Confirm.**
1. Prometheus of services, *Status → Targets*: the target `federate-k3s` is `DOWN`; its
   *Error* column says why (`connection refused`, `context deadline exceeded`…).
2. From `services`: `curl -s -o /dev/null -w '%{http_code}\n' http://<worker-1>:30090/-/ready`
   (200 expected).
3. From `dev`: `kubectl -n trivision get pods -l app=prometheus -o wide` (is the pod `Running`
   and `1/1`? on which node?) and `kubectl get nodes` (is a node `NotReady`?).

**Fix.**
- Pod not ready or restarting: `kubectl -n trivision logs deploy/prometheus`, then
  `kubectl -n trivision rollout restart deployment/prometheus`.
- Node `NotReady`: the pod moves to the other node after about 5 minutes (the default
  tolerations of Kubernetes); in the meantime, check the API directly:
  `uv run python -m trivision_serve.canary --url http://<the other node>:30080 --n 30`.
- Federation refused by the firewall (curl from services times out): check `sudo ufw status`
  on the workers (the rule for port 30090 from services).

**Escalate.** If the federation is still down after 30 minutes: watch the API by hand (the
canary command every 10 minutes) until it is repaired, and note it in the incident log.

## TriVisionErrorBudgetFastBurn

<!-- À écrire (J7), sur le modèle ci-dessus : Meaning (avec le seuil : quel taux d'erreurs,
     quelle part du budget par heure), Impact on users, Confirm (le tableau de bord, la
     répartition des erreurs par pod et par version, les journaux), Fix (la plus rapide
     d'abord : revenir à la version précédente, couper le canary…), Escalate. -->

## TriVisionErrorBudgetSlowBurn

<!-- À écrire (J7). -->

## TriVisionLatencyBudgetFastBurn

<!-- À écrire (J7). -->

## TriVisionPodsDown

<!-- À écrire (J7). -->

## TriVisionInputDrift

<!-- À écrire (J7) : une dérive n'est pas une panne. Que vérifier sur les images (luminosité,
     contraste, la caméra, l'éclairage du tapis), sur les prédictions (la distribution des
     classes, la confiance), et quelle décision prendre (rien, recalibrer la caméra,
     réentraîner) ; qui décide. -->

## Deploy and roll back

<!-- La procédure de livraison (le script deploy/deploy.sh, le canary, la règle de promotion),
     et le retour arrière manuel, en deux commandes, avec le temps mesuré au jour de panne. -->
