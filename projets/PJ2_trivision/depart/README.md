# trivision-train

<!-- Modèle de README : remplace chaque commentaire par ton texte, puis supprime-le.
     Anglais ou français : ton choix (l'anglais ouvre plus de portes). Ce README est le RAPPORT
     du projet : un recruteur doit y trouver, en deux minutes, le problème, des chiffres réels
     (avec la machine qui les a produits), la façon de tout refaire, et des limites honnêtes. -->

<!-- Une phrase : ce que fait le projet, pour qui. Puis le résultat principal en une ligne
     (accuracy de test du modèle final, avec son intervalle de Wilson). -->

## The problem

<!-- TriVision : un tapis roulant, une caméra, six matériaux à trier. Ce qu'on attend du
     modèle (accuracy, rapidité d'entraînement, reproductibilité) et ce qui viendra ensuite
     (PJ3 : la production sur CPU). -->

## The data

<!-- TrashNet (licence MIT, révision figée, empreinte SHA-256), les doublons retirés, le
     découpage figé (1 765 / 378 / 378), les effectifs par classe (tes chiffres du jalon J1),
     la taille du cache. Une image de trivision.look (avant / après augmentation), avec une
     phrase sur ce que l'augmentation simule et ce qu'elle ne simule pas. -->

## How it is trained

<!-- Un schéma Mermaid de la chaîne : cache → augmentation → DDP (N processus) → checkpoint
     (last.pt, best.pt) → run folder → MLflow ; puis 5 à 7 choix de conception, un par puce
     (configuration, reprise exacte, learning rate et warmup, transfer learning, tracking
     différé, protocole validation/test). Mermaid décrit un schéma en texte ; GitHub le
     dessine dans un bloc ```mermaid (P02, PJ1). -->

## Results

<!-- Le tableau de `python -m trivision.compare runs/...` (les runs comparés), la figure des
     courbes (`--plot`), puis l'ablation et sa conclusion (avec le bruit). La règle de choix
     du modèle final, écrite AVANT d'évaluer le test. -->

## Test set: what the final model gets right and wrong

<!-- La sortie de `python -m trivision.evaluate runs/<final> --split test` (évalué une fois) :
     accuracy et intervalle, tableau par classe, matrice de confusion, errors.png ; puis ton
     analyse des erreurs : quelles confusions, sur quelles photos, et ce qu'on y ferait. -->

## Speed

<!-- Le profil (trivision.profile) et son interprétation ; le réglage essayé, avant et après ;
     DDP sur le homelab (S, E, explication) ; Kaggle sur 1 puis 2 T4 (S, E, précision mixte).
     Chaque chiffre avec sa machine. -->

## Reproduce

<!-- Les commandes exactes, d'un clone neuf jusqu'au rapport : uv sync --locked, les
     données, chaque run (avec ses overrides), le tracking, l'évaluation. Et la reprise :
     comment arrêter puis reprendre un run, et la preuve que le résultat est identique. -->

## Limitations

<!-- Au moins quatre limites, chacune avec sa conséquence : la taille du test (378 images),
     les photos sur fond blanc (loin d'un tapis réel), la licence des poids d'ImageNet, ce que
     le homelab ne mesure pas, ce que la T4 ne fait pas… -->

## Licenses

<!-- Les données (TrashNet, MIT, Gary Thung), les poids (torchvision, et ce qu'en dit sa
     documentation), ton code (la licence que tu choisis). -->
