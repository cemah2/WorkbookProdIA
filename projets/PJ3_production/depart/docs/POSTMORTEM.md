# Postmortem: <title of the incident>

<!-- Un postmortem (« revue après incident ») raconte un incident pour qu'il ne se reproduise
     pas. Il est SANS REPROCHE (« blameless ») : il cherche ce qui, dans le système, a permis
     l'erreur, pas qui l'a commise. Écris-en un pour l'incident le plus instructif de ton jour
     de panne (J7). Toutes les heures en UTC, chaque chiffre avec sa source. -->

| | |
|---|---|
| Date | <!-- 2026-12-20 --> |
| Duration | <!-- from the start of the impact to its end --> |
| Severity | <!-- page or ticket, and why --> |
| Author | <!-- you --> |

## Summary

<!-- Trois phrases : ce qui s'est passé, ce que les utilisateurs ont vu, comment c'est fini. -->

## Impact

<!-- Les requêtes en échec ou trop lentes, et la part du budget d'erreur consommée :
     la sortie de `python -m trivision_serve.slo incident ...` pour la fenêtre de l'incident. -->

## Timeline

<!-- Une ligne par événement, heure UTC : le début (l'injection), la première alerte en
     attente (pending), l'alerte déclenchée (la ligne d'alert-log), le diagnostic, la
     réparation, la fin de l'impact, la fin de l'alerte (RESOLVED). Puis le délai de
     détection mesuré, comparé à ta prédiction (`python -m trivision_serve.slo detect`). -->

## Root cause

<!-- Pourquoi c'est arrivé. Et pourquoi rien ne l'a arrêté avant la production. -->

## What went well, what went badly

<!-- Le runbook a-t-il servi ? Qu'y manquait-il ? L'alerte était-elle la bonne ? -->

## Actions

<!-- Des actions concrètes, chacune avec un propriétaire et une date (même fictifs) :
     corriger le runbook, ajouter un test, changer un seuil, automatiser un retour arrière… -->
