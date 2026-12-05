# P12 · Mes réponses

> Ta copie personnelle (`mon_travail/P12_servir_surveiller/06_mes_reponses.md`). Les katas vont dans `katas/`, le kit du lab dans `lab/`. Note chaque 🔮 **avant** la mesure.

## P12.1 — Choisir un mode de service

a)
b)
c)
d)
e)

## P12.2 — Lire une configuration et des métriques de Triton

a) Versions chargées : … ; forme pour 3 images : …
b)
c) Images par exécution : … ; le regroupement fonctionne-t-il ? …
d)
e)

## P12.3 — Métriques et PromQL

a) prédictions : … ; mémoire : … ; durée : … ; requêtes en cours : … ; confiance : …
b)
c) `…`
d) Bornes : … ; estimation : …
e)

## P12.4 — Un PSI à la main, et trois dérives

a) PSI = … ; lecture : …
b)
c) (1) … (2) … (3) …
d)
e)

## P12.5 — Choisir une stratégie de déploiement

a)
b)
c)
d)
e)

## P12.6 — Lire un manifeste et l'état des pods

a) Au plus … pods ; au moins … prêts
b)
c)
d) (1) … (2) … (3) … (4) …
e)

## P12.7 à P12.10 — Katas

Ce qui m'a bloqué, ce que j'ai appris (une ligne par kata) :

- P12.7 :
- P12.8 :
- P12.9 :
- P12.10 :

## P12.11 — Un manifeste qui ne démarre pas

Ce que trouve mon kata P12.10 : … ; ce qu'il ne trouve pas : …
Les trois défauts et leurs symptômes : …

## P12.12 — Des alertes qui ne se déclenchent jamais

Ce que disait promtool : …
Les deux défauts : …

## P12.13 — Triton avec le modèle ONNX

Place libre avant (`df -h`) : … ; taille de l'image (`docker images`) : …
Lignes `READY` du journal : …
`health`, `metadata`, `predict` (accuracy) : …
Ce que Triton a ajouté à ma configuration : …
B5, les deux erreurs et leur cause : …

## P12.14 — Une API observable : Prometheus, Grafana, alertes

D : taille des images v1 et v2 : … ; mémoire sous charge : …
E3 : cibles et règles : …
E4 : capture du tableau de bord (ou description) : …
**E5. 🔮 Prédictions** (avant) : (a) … (b) … (c) …
E5, mesures : PSI de la luminosité … et du contraste … ; en attente après … ; déclenchée après … ; sortie de la page *Alerts* … après le retour d'images normales ; lignes d'`alert-log` : …
**E6. 🔮 Prédictions** (avant) : (a) … (b) …
E6, mesures : part d'erreurs … ; en attente après … ; déclenchée après … ; `RESOLVED` … après la réparation ; avec `status="5xx"` : …
Ce que ces alertes auraient permis d'éviter (trois lignes) : …

## P12.15 — Un cluster k3s : déployer, canary, retour arrière

F4, `kubectl get nodes -o wide` : …
G2 et G3 : répartition des pods, temps d'auto-réparation : …
G4, les trois symptômes et la commande qui a montré chacun : …
**H1. 🔮 Prédictions** (avant) : (a) … (b) … (c) …
H2 (canary sain) : …
H3 (canary défaillant, puis réparé) : …
H4 : `rollout history` : … ; durée du retour arrière : …
**I2. 🔮 Prédiction** (avant) : …
I2, ce que j'ai vu (pods, journal, `canary_check.py`, code de sortie) : …
I3 : …

## P12.16 — Le débit avec et sans regroupement dynamique

**C1. 🔮 Prédictions** (avant) : (a) … (b) … (c) … (d) …

| serveur | clients | req/s | p50 (ms) | p99 (ms) | images par appel |
|---|---|---|---|---|---|
| Triton, sans regroupement | 1 | | | | |
| Triton, sans regroupement | 4 | | | | |
| Triton, sans regroupement | 16 | | | | |
| Triton, regroupement | 1 | | | | |
| Triton, regroupement | 4 | | | | |
| Triton, regroupement | 16 | | | | |
| API, sans regroupement | 1 | | | | |
| API, sans regroupement | 4 | | | | |
| API, sans regroupement | 16 | | | | |
| API, mon kata P12.9 | 1 | | | | |
| API, mon kata P12.9 | 4 | | | | |
| API, mon kata P12.9 | 16 | | | | |

Conclusion (trois lignes) : …

## P12.17 à P12.19 — Entretiens

- P12.17 : ce que j'ai dit, ce que j'ai oublié :
- P12.18 :
- P12.19 :
