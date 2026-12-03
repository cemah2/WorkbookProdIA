# Model card: TriVision material classifier, run <!-- nom du run final -->

<!-- Modèle de model card (Mitchell et al., 2019, comme en PJ1) : remplace chaque commentaire
     par ton texte. Ce modèle est celui que PJ3 mettra en production : écris pour l'équipe
     qui va le servir. -->

## Model details

<!-- L'architecture (et son nombre de paramètres), les poids de départ (ImageNet ou aucun),
     la configuration d'entraînement (conf/train.yaml et overrides), la machine, le nombre de
     processus, la durée ; le run MLflow, le commit, l'empreinte du cache ; le fichier
     (best.pt : un state_dict, lu avec weights_only=True) et la normalisation des entrées. -->

## Intended use

<!-- Pour quoi ce modèle est fait (une photo d'un objet seul, sur un fond clair, en
     <W>x<H>) ; pour quoi il ne l'est PAS (plusieurs objets, autre éclairage, autres
     matériaux, décisions sans contrôle humain…). -->

## Data

<!-- Le jeu, les classes, le découpage, la résolution, l'augmentation. -->

## Metrics

<!-- Sur le test (évalué une fois) : accuracy avec son intervalle de Wilson ; le tableau par
     classe (precision, recall avec intervalle, F1, effectif). Sur la validation : la valeur
     qui a fait choisir ce modèle. -->

## Where it fails

<!-- Les confusions de la matrice, les erreurs typiques (errors.png), et ce qu'on peut en
     conclure, ou pas, avec ces effectifs. -->

## Limitations and recommendations

<!-- Ce qu'il faudrait vérifier avant la production (PJ3) : latence sur le PC du tapis,
     photos réelles du tapis, surveillance de la distribution des classes… -->
