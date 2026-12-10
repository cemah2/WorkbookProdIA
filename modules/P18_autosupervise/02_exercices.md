# P18 · Exercices

> Règle d'étude : **bloqué 15 minutes → indice 1 (`04_indices.md`) ; encore 5 minutes → indice 2, puis indice 3.** Les corrigés sont dans `05_solutions.md` : ouvre-les après avoir écrit ta réponse dans ta feuille (`mon_travail/P18_autosupervise/06_mes_reponses.md`).
>
> Comme depuis P15, **un énoncé donne l'objectif et les critères de réussite, pas la méthode** (BIBLE §8).
>
> Les katas (🔨) se font dans `mon_travail/P18_autosupervise/katas/` (copiés par `python tools/start_module.py P18`). Les tests les comparent à une boucle de référence, à PyTorch (`AveragedModel`, `F.cross_entropy`), à scikit-learn (`LogisticRegression`, `KNeighborsClassifier`) et à transformers (`CLIPModel`, `SiglipModel`, `ViTMAEForPreTraining`) :
>
> ```bash
> python -m pytest modules/P18_autosupervise/tests/test_contrastive.py -q   # P18.6
> python -m pytest modules/P18_autosupervise/tests/test_teacher.py -q       # P18.7
> python -m pytest modules/P18_autosupervise/tests/test_masking.py -q       # P18.8
> python -m pytest modules/P18_autosupervise/tests/test_evaluation.py -q    # P18.9
> ```
>
> Tant qu'une fonction lève `NotImplementedError`, ses tests s'affichent ⏳. Les tests qui utilisent transformers sont sautés s'il n'est pas installé (lab, étape A). Le lab utilise tes katas : P18.6 et P18.9 avant l'étape C (SimCLR et son évaluation), P18.7 avant l'étape E (le mini-DINO), P18.8 avant l'étape F (le MAE), P18.6 et P18.9 encore à l'étape G.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P18.1 | InfoNCE à la main : jumelle, négatives et température | 🧠 | ★ | 20 min |
| P18.2 | L'effondrement, et ce qui l'empêche | 🧠 | ★★ | 30 min |
| P18.3 | MAE : patchs, masque et calcul | 🧠 | ★ | 20 min |
| P18.4 | CLIP, SigLIP et le zero-shot à la main | 🧠 | ★★ | 25 min |
| P18.5 | Évaluer une représentation sans se tromper | 🧠 | ★★ | 25 min |
| P18.6 | Les losses contrastives : InfoNCE, CLIP, SigLIP | 🔨 | ★★ | 55 min |
| P18.7 | Le professeur à moyenne mobile et la loss de DINO | 🔨 | ★★ | 55 min |
| P18.8 | Le masquage de MAE, identique à celui de transformers | 🔨 | ★★★ | 1 h 05 |
| P18.9 | Sonde linéaire et k plus proches voisins | 🔨 | ★★ | 1 h 05 |
| P18.10 | SimCLR sur TriVision sans étiquettes, contre l'apprentissage supervisé | 🧪 🔮 | ★★ | 1 h 30 |
| P18.11 | Zero-shot et modèles de fondation sur TriVision | 🧪 🔮 | ★★ | 1 h |
| P18.12 | « 200 000 photos sans étiquettes, 2 000 avec : on pré-entraîne notre modèle ? » | 💼 | ★★ | 5 min |
| P18.13 | « Quel modèle de fondation pour notre produit ? » | 💼 | ★★ | 5 min |
| P18.14 | « Pourquoi DINO ne s'effondre-t-il pas sans paires négatives ? » | 💼 | ★★★ | 5 min |

---

### P18.1 — InfoNCE à la main : jumelle, négatives et température 🧠 ★ ⏱️ 20 min
*P18 §1*

**Objectif** : savoir calculer InfoNCE, prévoir sa valeur au départ, et lire l'effet de la température.

Un batch de $N = 2$ images donne quatre vues : $a_1$ et $a_2$ (image A), $b_1$ et $b_2$ (image B). Les cosinus de $a_1$ avec les autres vues : $\cos(a_1, a_2) = 0{,}8$, $\cos(a_1, b_1) = 0{,}2$, $\cos(a_1, b_2) = 0{,}4$.

1. Calcule la loss $\ell_{a_1}$ de la vue $a_1$ pour $\tau = 0{,}5$, puis pour $\tau = 0{,}1$.
2. Avec un batch de 512 images : combien de négatives pour chaque vue, et quelle loss au tout début, quand le réseau ne distingue encore rien ?
3. Le SimCLR du lab ($N = 256$, $\tau = 0{,}2$) finit à 2,84. Que vaudrait la loss si chaque vue avait un cosinus de 1 avec sa jumelle et de 0 avec toutes les autres ? Que conclus-tu sur la valeur de la loss comme mesure de qualité ?
4. Cite une augmentation de SimCLR qui pourrait **nuire** sur TriVision, et dis pourquoi.

**Critères de réussite** : cinq valeurs numériques justifiées par la formule (à 0,01 près) ; une conclusion sur la loss en une phrase ; un exemple d'augmentation lié à une classe précise de TriVision.

---

### P18.2 — L'effondrement, et ce qui l'empêche 🧠 ★★ ⏱️ 30 min
*P18 §2*

**Objectif** : comprendre pourquoi une méthode sans négatives peut s'effondrer, et ce que font le professeur EMA, le centrage et l'affûtage.

1. Une méthode sans négatives minimise l'écart quadratique entre les projections normalisées des deux vues d'une image. Décris un réseau qui obtient une loss nulle sans rien apprendre, et ce que donnerait sa représentation dans un k plus proches voisins.
2. Un professeur part de 0 ; l'élève vaut 1 à tous les pas. Après $k$ mises à jour EMA de momentum $m$, combien vaut le professeur ? Combien de pas faut-il pour qu'il atteigne 0,5 avec $m = 0{,}996$, puis avec $m = 0{,}99$ ? Le mini-DINO du lab fait 390 pas : quel momentum de départ te semble raisonnable ?
3. Deux images, $K = 2$ prototypes ; sorties du professeur $\mathbf t_1 = (3, 1)$ et $\mathbf t_2 = (3, 2)$. Calcule les distributions $p_t$ avec $\tau_t = 0{,}5$ : sans centrage, puis avec le centre égal à la moyenne du batch, puis avec ce centre et $\tau_t = 5$. Qu'observes-tu dans chaque cas ?
4. En une phrase chacun : vers quoi le **centrage** seul ferait-il s'effondrer le professeur, et vers quoi l'**affûtage** seul ?
5. Dans le lab (étape E), quelle mesure (l'entropie par image ou le nombre de prototypes utilisés) révèle chacun des deux effondrements ?

**Critères de réussite** : un réseau trivial décrit précisément ; la formule du professeur après $k$ pas et deux nombres de pas ; trois paires de distributions (à 0,01 près) interprétées ; deux phrases sur les deux effondrements ; la correspondance entre mesures et effondrements.

---

### P18.3 — MAE : patchs, masque et calcul 🧠 ★ ⏱️ 20 min
*P18 §3*

**Objectif** : compter ce que voit l'encodeur d'un MAE, et comprendre le choix d'un taux de masquage élevé.

1. Pour une image $224 \times 224$ en patchs de 16 : combien de patchs, de valeurs par patch (3 canaux), et de patchs vus par l'encodeur à 75 % ? Même question pour une image de TriVision $48 \times 64$ en patchs de 8.
2. L'attention d'un encodeur coûte en $L^2$, ses MLP en $L$. Combien de fois moins coûte chacun à 75 % de masquage ? Le décodeur, lui, voit les 196 positions : pourquoi n'est-ce pas un problème ?
3. Pourquoi masquer 75 % d'une image, quand BERT ne masque que 15 % des mots ?
4. Avec $L = 14$ et un taux de 0,75, combien de patchs ton kata garde-t-il ? Et avec `round` au lieu de `int` ?
5. Le MAE de l'étape F obtient une loss de 0,021 à 50 %, 0,065 à 75 % et 0,125 à 90 %. Faut-il en conclure que 50 % serait un meilleur taux pour pré-entraîner ?

**Critères de réussite** : les comptes exacts pour les deux images ; deux rapports de coût et une raison pour le décodeur ; une réponse sur la redondance des images ; deux nombres de patchs ; une réponse argumentée à la dernière question (ce que mesure la loss et ce qu'on attend du pré-entraînement).

---

### P18.4 — CLIP, SigLIP et le zero-shot à la main 🧠 ★★ ⏱️ 25 min
*P18 §4*

**Objectif** : calculer les probabilités d'un classifieur zero-shot, et comparer la softmax de CLIP aux sigmoïdes de SigLIP.

1. Une photo a les cosinus 0,28, 0,26 et 0,20 avec « a photo of glass. », « … plastic. » et « … metal. ». Calcule les probabilités de CLIP avec $s = 100$, puis avec $s = 10$.
2. Avec les valeurs de SigLIP 2 base ($t = 112{,}7$, $b = -16{,}8$) : à partir de quel cosinus la sigmoïde dépasse-t-elle 0,5 ? Calcule les sigmoïdes pour des cosinus de 0,20, 0,15 et 0,10.
3. Un batch de 32 768 paires : combien de termes dans la loss de SigLIP ? Pourquoi la loss de CLIP oblige-t-elle à réunir les embeddings de tout le batch au même endroit pour chaque ligne, et pas celle de SigLIP ?
4. Deux gabarits donnent, pour la classe verre, les vecteurs normalisés $(0{,}6 ; 0{,}8)$ et $(0{,}8 ; 0{,}6)$. Quelle est la ligne de la tête zero-shot pour cette classe ?
5. Un dataset de photos de cuisine a quatre classes : « plate », « glass », « fork » et « other » (tout ce qui n'est ni une assiette, ni un verre, ni une fourchette). Pourquoi la classe « other » risque-t-elle d'être mal reconnue en zero-shot ? Propose une description plus utile, et dis comment savoir si elle est meilleure **sans** tricher avec la validation.

**Critères de réussite** : deux triplets de probabilités (à 0,01 près) ; un seuil et trois sigmoïdes ; un nombre de termes et une explication en une phrase ; un vecteur normalisé ; une raison, une description et un protocole qui ne touche pas à la validation.

---

### P18.5 — Évaluer une représentation sans se tromper 🧠 ★★ ⏱️ 25 min
*P18 §5*

**Objectif** : repérer les fuites d'un protocole d'évaluation et lire le bruit d'une mesure.

1. Un collègue évalue un encodeur : il standardise les features avec la moyenne et l'écart-type de **toutes** les images (entraînement et validation), essaie cinq valeurs de `C` pour `LogisticRegression` et garde celle qui donne la meilleure précision de validation, qu'il annonce ; une seule graine. Liste chaque problème et sa correction.
2. Combien de paramètres a une sonde linéaire à 6 classes sur DINOv2-small ($d = 384$), sur SigLIP 2 base ($d = 768$) et sur l'encodeur TriNet du lab ($d = 256$) ? Compare au nombre d'images étiquetées à 10 % (178).
3. Deux backbones obtiennent 84,1 % et 82,5 % de précision de validation sur les 378 images, une graine chacun. Calcule l'intervalle à 95 % de chacun. Peut-on dire que le premier est meilleur ?
4. Quel protocole (sonde, k plus proches voisins, fine-tuning) choisirais-tu pour : (a) comparer trois backbones en dix minutes ; (b) décider du modèle à mettre en production ; (c) ajouter une septième classe la semaine prochaine sans réentraîner ?
5. Dans l'exemple du §5, la sonde fait 85 % et les k plus proches voisins 56 % sur les mêmes données. Explique l'écart.

**Critères de réussite** : au moins trois problèmes et leurs corrections ; trois comptes de paramètres ; deux intervalles et une conclusion prudente ; trois choix justifiés en une phrase ; une explication de l'écart en deux phrases.

---

### P18.6 — Les losses contrastives : InfoNCE, CLIP, SigLIP 🔨 ★★ ⏱️ 55 min
*P18 §1, §4 · fichier `katas/contrastive.py`*

**Objectif** : écrire les losses qui entraînent SimCLR, CLIP et SigLIP, et la tête d'un classifieur zero-shot.

Quatre fonctions, dont les docstrings fixent le contrat :
- `info_nce(z1, z2, temperature)` : la loss NT-Xent de SimCLR sur les $2N$ vues ;
- `clip_loss(image_embeds, text_embeds, logit_scale)` : la loss symétrique de CLIP ;
- `siglip_loss(image_embeds, text_embeds, logit_scale, logit_bias)` : la loss sigmoïde de SigLIP ;
- `prompt_ensemble(text_embeds)` : la tête zero-shot construite à partir de plusieurs gabarits par classe.

**Critères de réussite** : `test_contrastive.py` au vert ; en particulier, InfoNCE égale à une boucle écrite vue par vue en float64, et les deux losses image-texte égales à celles de `CLIPModel` et de `SiglipModel` de transformers.

---

### P18.7 — Le professeur à moyenne mobile et la loss de DINO 🔨 ★★ ⏱️ 55 min
*P18 §2 · fichier `katas/teacher.py`*

**Objectif** : écrire le professeur de BYOL et DINO, et la loss de DINO avec son centrage.

Cinq fonctions : `make_teacher`, `ema_update`, `momentum_schedule`, `dino_loss`, `update_center`.

**Critères de réussite** : `test_teacher.py` au vert ; en particulier, cinq mises à jour identiques à `AveragedModel` de PyTorch, aucun historique d'autograd sur les poids du professeur, et la loss égale à `F.cross_entropy` avec des cibles en probabilités.

---

### P18.8 — Le masquage de MAE, identique à celui de transformers 🔨 ★★★ ⏱️ 1 h 05
*P18 §3 · fichier `katas/masking.py`*

**Objectif** : écrire le découpage en patchs, le masquage aléatoire, la remise en place et la loss de MAE, compatibles avec les poids publiés.

Cinq fonctions : `patchify`, `unpatchify`, `random_masking`, `restore_sequence`, `mae_loss`.

**Critères de réussite** : `test_masking.py` au vert ; en particulier, mêmes patchs, même masque, même `ids_restore` et même loss que `ViTMAEForPreTraining` avec le même bruit, et des images rectangulaires (48 × 64) découpées puis recollées à l'identique.

---

### P18.9 — Sonde linéaire et k plus proches voisins 🔨 ★★ ⏱️ 1 h 05
*P18 §5 · fichier `katas/evaluation.py`*

**Objectif** : écrire les deux outils d'évaluation d'une représentation gelée, sans fuite.

Trois fonctions : `standardize`, `knn_classify` (pondéré, au cosinus), `linear_probe` (régression logistique pénalisée, par L-BFGS).

**Critères de réussite** : `test_evaluation.py` au vert ; en particulier, mêmes prédictions que `KNeighborsClassifier` (cosinus, poids $\exp(s/\tau)$), même solution que `LogisticRegression(C = 1/(N λ))`, et une sonde qui accepte des features calculées sous `torch.inference_mode()`.

---

### P18.10 — SimCLR sur TriVision sans étiquettes, contre l'apprentissage supervisé 🧪 🔮 ★★ ⏱️ 1 h 30
*P18 §1, §5 · lab, étapes B, C et D*

**Objectif** : pré-entraîner SimCLR sur les photos d'entraînement de TriVision **sans leurs étiquettes**, puis mesurer ce qu'il apporte quand on n'a que 10 % des étiquettes.

🔮 **Avant de lancer quoi que ce soit**, écris dans ta feuille, avec un nombre pour chaque ligne :
- la précision de validation d'une **sonde linéaire** sur l'encodeur de SimCLR, avec 10 % des étiquettes (178 images) ;
- celle de **TriNet entraîné de zéro** sur ces mêmes 178 images ;
- celle du **fine-tuning** de l'encodeur de SimCLR sur ces 178 images ;
- et laquelle des trois sera la meilleure, et de combien.

Puis fais les étapes B, C et D du lab.

**Critères de réussite** : les trois prédictions écrites avant ; SimCLR entraîné (100 époques) avec ton kata P18.6 ; le tableau des mesures à 5, 10, 25 et 100 % (sonde, k plus proches voisins, supervisé de zéro, fine-tuning, encodeur aléatoire) dans `RAPPORT.md` ; chaque écart à ta prédiction expliqué, en tenant compte du bruit de mesure (§5) ; une phrase sur ce qui pourrait rendre SimCLR plus utile ici.

---

### P18.11 — Zero-shot et modèles de fondation sur TriVision 🧪 🔮 ★★ ⏱️ 1 h
*P18 §4, §6 · lab, étape G*

**Objectif** : calculer les embeddings de TriVision avec trois modèles de fondation à révision figée, les évaluer avec peu d'étiquettes, et classer sans aucune étiquette.

🔮 **Avant de lancer**, écris dans ta feuille :
- la précision de validation du zero-shot de CLIP ViT-B/32 et de SigLIP 2 base avec le gabarit « a photo of {}. » ;
- la classe que le zero-shot reconnaîtra le plus mal, et pourquoi ;
- la précision d'une sonde linéaire sur DINOv2-small avec 10 % des étiquettes, comparée à tes mesures de P18.10.

Puis fais l'étape G du lab.

**Critères de réussite** : les prédictions écrites avant ; les trois fichiers d'embeddings avec leur révision et leur licence ; les sondes et k plus proches voisins des trois modèles à 5, 10, 25 et 100 % ; les quatre jeux de phrases du zero-shot pour les deux modèles image-texte et la matrice de confusion ; chaque écart à ta prédiction expliqué ; une recommandation argumentée pour TriVision (précision, coût par image, licence) dans `RAPPORT.md`.

---

### P18.12 — « 200 000 photos sans étiquettes, 2 000 avec : on pré-entraîne notre modèle ? » 💼 ★★ ⏱️ 5 min
*P18 §1, §5, §6*

Une entreprise de tri des déchets a 200 000 photos de son tapis, dont 2 000 étiquetées. Le directeur technique te demande s'il faut pré-entraîner son propre modèle auto-supervisé. Réponds en 60 secondes : ce que tu essaierais d'abord, ce que tu mesurerais, et à quelles conditions le pré-entraînement maison deviendrait intéressant. Prépare-toi aux relances.

---

### P18.13 — « Quel modèle de fondation pour notre produit ? » 💼 ★★ ⏱️ 5 min
*P18 §6*

En entretien : « Nous voulons classer et rechercher des photos de produits dans notre application, sur des serveurs sans GPU. Quel modèle de fondation prendrais-tu, et que vérifies-tu avant de t'engager ? » Réponds en 60 secondes, puis prépare-toi aux relances.

---

### P18.14 — « Pourquoi DINO ne s'effondre-t-il pas sans paires négatives ? » 💼 ★★★ ⏱️ 5 min
*P18 §1, §2*

En entretien pour un poste de recherche : « SimCLR a besoin de négatives ; BYOL et DINO s'en passent. Pourquoi ne s'effondrent-ils pas ? » Réponds en 60 secondes, avec ce qui se passe quand on retire chaque ingrédient, puis prépare-toi aux relances.
