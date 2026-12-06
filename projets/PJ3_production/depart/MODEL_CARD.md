# Model card: TriVision <version in production>

<!-- La fiche du modèle SERVI (P05 §7, PJ2), mise à jour pour la production : ce qui change
     par rapport à PJ2, c'est le moteur, la précision, la latence mesurée sur la cible, et la
     surveillance. Chaque chiffre avec sa machine et sa source (le manifeste). -->

## Model

<!-- Architecture (ResNet-18 de PJ2), entrée (uint8 3 × 96 × 128, normalisation incluse),
     sortie, moteur (ONNX Runtime), précision (float32 ou int8 : laquelle, quelle calibration),
     taille, SHA-256 du fichier (le manifeste), lignée (le run de PJ2, best.pt). -->

## Intended use, and what it must not be used for

## Performance

<!-- Accuracy et accord sur la validation (le manifeste) ; l'accuracy de TEST vient de PJ2 :
     le modèle exporté n'est pas réévalué sur le test (dis pourquoi). Latence p50/p99 au batch
     de 1 avec N threads, mémoire, temps de chargement, la machine. -->

## Monitoring in production

<!-- Les SLO, la dérive surveillée (luminosité, contraste) et ce que l'on fait quand elle
     sonne. -->

## Limitations and risks

<!-- Au moins quatre, avec leur conséquence : les photos de TrashNet sur fond blanc, la classe
     rare (trash), la licence des poids d'ImageNet (recherche non commerciale), ce que la
     dérive surveillée ne voit pas (un nouvel objet, une nouvelle classe)… -->
