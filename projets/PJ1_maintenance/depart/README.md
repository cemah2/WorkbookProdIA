# trivision-maintenance

<!-- Modèle de README : remplace chaque commentaire par ton texte, puis supprime-le.
     Anglais ou français : ton choix (l'anglais ouvre plus de portes). Un recruteur lit ce
     fichier en deux minutes : chiffres réels, phrases courtes, limites honnêtes. -->

<!-- Une phrase : ce que fait le projet, pour qui. -->

## The problem

<!-- Le contexte (TriVision, ses machines), la décision à prendre, les deux erreurs possibles
     et leur coût. Pourquoi l'accuracy ne convient pas (chiffre à l'appui). -->

## The data

<!-- Le jeu de données en deux phrases, puis tes chiffres d'exploration : taux de pannes,
     répartition réelle des types (et l'écart avec la fiche UCI), pannes sans mode et modes
     sans panne, le BOM, les plages des capteurs et tes bornes de validation justifiées. -->

## Results

<!-- Un tableau : modèle « jamais de panne », baseline, ton modèle ; average precision, seuil,
     recall, precision, pannes manquées, inspections inutiles, coût. Sur quel jeu, combien de
     pannes. Puis : latence (p50, p99, comment mesurée, sur quelle machine), débit sous
     charge, mémoire, et la vérification que l'API redonne les chiffres de l'évaluation. -->

## How it works

<!-- Un schéma Mermaid du cycle (données → validation → entraînement → MLflow → promotion →
     export → image → registre → Compose), puis 4 à 6 choix de conception, un par puce.
     Mermaid décrit un schéma en texte ; GitHub le dessine dans un bloc ```mermaid :
       flowchart LR
           D[(données)] -->|SHA-256| V[validation]
           V --> T[entraînement]
     `flowchart LR` : de gauche à droite ; `A[texte]` : une boîte, `A[(texte)]` : un stockage ;
     `-->` : une flèche, `-->|texte|` : une flèche légendée. -->

## Use the API

<!-- Une vraie session : /health, un /predict avec deux lectures, et ce que renvoie une
     lecture invalide. C'est ta démo : copie des sorties réelles. -->

## Reproduce

<!-- Les commandes exactes, de git clone au docker compose up, avec ce que chacune produit.
     Puis : promotion (sortie réelle), retour arrière (comment, combien de temps), CI. -->

## Limits

<!-- Au moins quatre limites réelles, chacune avec sa conséquence. -->

## Data and licence

<!-- Le jeu de données, son auteur, son DOI, sa licence, et le fait qu'il n'est pas versionné. -->
