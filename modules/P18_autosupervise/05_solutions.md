# P18 · Solutions

> À lire **après** avoir écrit ta réponse. Le code complet des katas est dans `solutions/katas/` ; ici, l'essentiel, la démarche, les erreurs fréquentes et une variante. Les valeurs mesurées viennent de la machine de génération (2 vCPU Xeon à 2,8 GHz, PyTorch 2.11.0 sur CPU, transformers 5.21.0) ; toutes les sorties sont rassemblées dans `solutions/lab/references_generation.txt`.

### P18.1 — InfoNCE à la main : jumelle, négatives et température

1) Avec $\tau = 0{,}5$, les similarités de $a_1$ sont $s(a_1, a_2) = 1{,}6$, $s(a_1, b_1) = 0{,}4$, $s(a_1, b_2) = 0{,}8$ :
$$\ell_{a_1} = -\ln\frac{e^{1{,}6}}{e^{1{,}6} + e^{0{,}4} + e^{0{,}8}} = \ln\big(1 + e^{-1{,}2} + e^{-0{,}8}\big) = \ln(1 + 0{,}301 + 0{,}449) = \ln 1{,}751 \approx 0{,}560 .$$
Avec $\tau = 0{,}1$ : les écarts deviennent $-6$ et $-4$, et $\ell_{a_1} = \ln(1 + e^{-6} + e^{-4}) = \ln 1{,}0208 \approx 0{,}021$. La même géométrie donne une loss presque nulle à basse température : $\tau$ amplifie les écarts de cosinus.

2) 512 images donnent 1 024 vues ; chaque vue a 1 jumelle et $2N - 2 = 1\,022$ négatives. Au départ, toutes les similarités se valent : $\ell = \ln(2N - 1) = \ln 1\,023 \approx 6{,}93$.

3) Cosinus 1 avec la jumelle, 0 avec les 510 autres, $\tau = 0{,}2$ : $\ell = \ln(1 + 510\,e^{-5}) = \ln(1 + 3{,}44) \approx 1{,}49$. Même dans ce cas idéal (des négatives orthogonales), la loss ne descend pas sous 1,49 : son plancher dépend de $N$ et de $\tau$. La valeur de la loss ne se compare donc pas d'une configuration à l'autre, et ne dit pas ce que vaut la représentation : seule une évaluation sur une tâche aval le dit (fiche §5). Le SimCLR du lab, à 2,84, n'a pas atteint ce plancher.

4) Exemples acceptés : la **perturbation des couleurs** et le **passage en niveaux de gris** peuvent effacer ce qui distingue un verre brun d'un plastique transparent, ou un carton brun d'un papier blanc ; SimCLR apprendrait à ignorer la couleur, utile ici. Un **recadrage** très petit (8 % de l'image dans l'article) peut ne garder que le fond blanc : deux vues de fond se ressemblent pour toutes les images, et la paire positive n'apprend rien. Le lab limite le recadrage à 20 % et la perturbation à ± 40 %.

**Erreurs fréquentes** : compter la vue elle-même dans le dénominateur (on trouve $\ln(2N)$ au départ au lieu de $\ln(2N-1)$) ; oublier de diviser par $\tau$ ; croire qu'une loss plus basse avec un autre $\tau$ ou un autre batch veut dire une meilleure représentation.

**Variante** : refais la question 3 avec des négatives à un cosinus de 0,3 (des images qui se ressemblent un peu) : $\ln(1 + 510\,e^{-3{,}5}) \approx 2{,}80$, tout près de la loss finale du lab (2,84). Le plancher monte quand les négatives se ressemblent.

### P18.2 — L'effondrement, et ce qui l'empêche

1) Un réseau qui rend le **même vecteur pour toutes les images** (par exemple, tous les poids de sa dernière couche nuls et un biais constant) : les deux vues ont la même projection, l'écart est nul. Sa représentation ne distingue aucune image : un k plus proches voisins trouve tous les voisins à égalité, et ne fait pas mieux que de prédire la classe la plus fréquente (environ 23,5 % sur la validation de TriVision, la part du papier).

2) Après $k$ pas, le professeur vaut $1 - m^k$ (à chaque pas, il garde la fraction $m$ de son écart à l'élève). $1 - m^k = 0{,}5$ donne $k = \ln 0{,}5 / \ln m$ : 173 pas pour $m = 0{,}996$, 69 pas pour $m = 0{,}99$. Sur 390 pas, un momentum de départ de 0,996 laisse le professeur loin derrière pendant la moitié de l'entraînement (il n'a parcouru que 79 % du chemin vers un élève immobile au bout des 390 pas) ; 0,99 (98 %) est raisonnable, c'est le choix de `minidino.py`. Règle pratique : $1/(1 - m)$ doit rester petit devant le nombre de pas.

3) Sans centrage, $\tau_t = 0{,}5$ : $\mathbf t_1 / 0{,}5 = (6, 2)$ donne $p_t = (0{,}982 ; 0{,}018)$, $\mathbf t_2 / 0{,}5 = (6, 4)$ donne $(0{,}881 ; 0{,}119)$. Les deux images vont au premier prototype : rien ne les distingue.
Avec le centre $\mathbf c = (3 ; 1{,}5)$ : $(\mathbf t_1 - \mathbf c)/0{,}5 = (0, -1)$ donne $(0{,}731 ; 0{,}269)$, et $(\mathbf t_2 - \mathbf c)/0{,}5 = (0, 1)$ donne $(0{,}269 ; 0{,}731)$. Chaque image a maintenant son prototype : le centrage a retiré la composante commune (le 3 du premier prototype).
Avec ce centre et $\tau_t = 5$ : $(0 ; -0{,}1)$ et $(0 ; 0{,}1)$ donnent $(0{,}525 ; 0{,}475)$ et $(0{,}475 ; 0{,}525)$ : presque uniformes. Sans affûtage, les cibles ne disent presque rien.

4) Le **centrage** seul pousse vers des distributions **uniformes** : il retire tout ce que les images ont en commun, jusqu'à ne plus laisser aucun prototype dominer. L'**affûtage** seul pousse vers **un seul prototype** pour toutes les images : il amplifie le plus grand score, et si ce score est le même pour toutes, toutes y vont. Ensemble, ils se compensent.

5) L'effondrement **vers un prototype** se lit dans le **nombre de prototypes utilisés** (proche de 1 : 1,6 dans le lab sans centrage) ; l'entropie par image est alors basse aussi, mais pour une mauvaise raison. L'effondrement **vers l'uniforme** se lit dans l'**entropie par image** (proche de $\ln K = 4{,}85$ : 4,81 dans le lab sans affûtage) ; le nombre de prototypes « utilisés » est alors maximal, à parts égales. Il faut donc les deux mesures.

**Erreurs fréquentes** : écrire le professeur après $k$ pas comme $m^k$ (c'est l'écart restant, pas la valeur) ; centrer les sorties de l'élève au lieu de celles du professeur ; croire qu'une loss qui baisse vers 0 est un succès, alors qu'elle signale souvent l'effondrement.

**Variante** : avec $K$ prototypes et un effondrement vers l'uniforme, la loss vaut exactement $\ln K$ (la cross-entropy de deux distributions uniformes) : 4,85 pour $K = 128$, la valeur où reste bloqué le mini-DINO sans affûtage (4,833).

### P18.3 — MAE : patchs, masque et calcul

1) $224 \times 224$ en patchs de 16 : $14 \times 14 = 196$ patchs de $16 \times 16 \times 3 = 768$ valeurs ; à 75 %, l'encodeur en voit $\lfloor 196 \times 0{,}25 \rfloor = 49$. TriVision $48 \times 64$ en patchs de 8 : $6 \times 8 = 48$ patchs de $8 \times 8 \times 3 = 192$ valeurs ; l'encodeur en voit $\lfloor 48 \times 0{,}25 \rfloor = 12$.

2) L'attention coûte $(196/49)^2 = 16$ fois moins, les MLP $196/49 = 4$ fois moins. Le décodeur voit les 196 positions, mais il est **petit** (dans l'article, 8 blocs de largeur 512, moins de 10 % du calcul de l'encodeur par token) et ne sert qu'au pré-entraînement : on le jette ensuite.

3) Une image est très **redondante** : un patch caché se devine souvent à partir de ses voisins par simple interpolation, sans rien comprendre. Il faut en cacher la plupart pour que la reconstruction demande de comprendre l'objet. Une phrase est dense : chaque mot porte beaucoup d'information, et en cacher 15 % rend déjà la tâche difficile.

4) $L = 14$, $r = 0{,}75$ : $14 \times 0{,}25 = 3{,}5$ ; `int` tronque à **3** patchs gardés, `round(3.5)` donne **4** (Python arrondit les demis vers le nombre pair : `round(2.5)` vaut 2). Le kata suit `int`, comme le code de MAE et de transformers ; le test avec $L = 14$ détecte l'arrondi.

5) Non. La loss mesure la difficulté de la **tâche prétexte**, pas la qualité des features : à 50 %, la tâche est plus facile (on interpole davantage), donc la loss est plus basse, mais le réseau apprend moins. L'article de MAE mesure la qualité **après** pré-entraînement, par fine-tuning et par sonde : elle est meilleure vers 75 % qu'à 50 %.

**Erreurs fréquentes** : compter les patchs avec $H \times W / p$ au lieu de $(H/p) \times (W/p)$ ; oublier les 3 canaux dans les valeurs d'un patch ; croire que le décodeur doit être aussi gros que l'encodeur.

**Variante** : avec des patchs de 14 (DINOv2, CLIP ViT-L/14), une image $224 \times 224$ donne $16 \times 16 = 256$ patchs ; à 75 %, l'encodeur en voit 64, et l'attention coûte encore 16 fois moins : le rapport ne dépend que du taux, $(1/(1-r))^2$.

### P18.4 — CLIP, SigLIP et le zero-shot à la main

1) $s = 100$ : logits 28, 26, 20, écarts au maximum 0, −2, −8 : $p = (1, e^{-2}, e^{-8}) / (1 + e^{-2} + e^{-8}) = (0{,}881 ; 0{,}119 ; 0{,}0003)$. $s = 10$ : logits 2,8, 2,6, 2,0, écarts 0, −0,2, −0,8 : $(0{,}441 ; 0{,}361 ; 0{,}198)$. Sans la grande échelle apprise, la softmax ne tranche presque pas.

2) La sigmoïde dépasse 0,5 quand $t \cos + b > 0$, soit $\cos > -b/t = 16{,}8 / 112{,}7 \approx 0{,}149$. Cosinus 0,20 : $z = 5{,}74$, $\sigma = 0{,}997$ ; 0,15 : $z = 0{,}105$, $\sigma = 0{,}526$ ; 0,10 : $z = -5{,}53$, $\sigma = 0{,}004$.

3) $32\,768^2 \approx 1{,}07$ milliard de termes. Une ligne de la loss de CLIP est une softmax : son dénominateur somme les $N$ similarités de l'image avec **toutes** les légendes du batch, qu'il faut donc réunir (sur plusieurs puces, un échange de tous les embeddings, P10). Un terme de SigLIP ne dépend que d'une paire : chaque puce calcule ses paires et n'échange que des blocs, sans normalisation globale.

4) Moyenne $(0{,}7 ; 0{,}7)$, de norme $0{,}7\sqrt 2 \approx 0{,}99$ ; renormalisée : $(0{,}707 ; 0{,}707)$.

5) « other » ne décrit aucun objet : un modèle image-texte cherche la photo qui ressemble le plus à une légende « other », et rien sur le Web ne ressemble particulièrement à ce mot. Les images de cette classe partiront vers la classe nommée la plus proche, ou attireront des images au hasard. Une description utile nomme ce qu'on y trouve : « a photo of a kitchen object such as a pan, a cup or a knife », ou un **ensemble** d'une phrase par objet fréquent de la classe. Pour savoir si elle est meilleure **sans** tricher : la comparer sur d'autres images étiquetées que la validation, par exemple une partie des images d'entraînement (on a leurs étiquettes, et le zero-shot ne s'en sert pas), puis mesurer une seule fois la phrase choisie sur la validation. Choisir sur la validation et y annoncer la précision serait optimiste (P16).

**Erreurs fréquentes** : appliquer la softmax aux cosinus sans les multiplier par $s$ (presque l'uniforme) ; lire les sigmoïdes de SigLIP comme des probabilités qui somment à 1 ; moyenner des vecteurs de gabarits non normalisés.

**Variante** : avec $s = 100$, quel écart de cosinus faut-il entre les deux premières classes pour que la première ait 99 % ? $1/(1 + e^{-100\,\Delta}) = 0{,}99$ donne $\Delta = \ln 99 / 100 \approx 0{,}046$ : un écart de cosinus de 0,05 suffit à décider.

### P18.5 — Évaluer une représentation sans se tromper

1) Problèmes et corrections :
- **standardisation sur toutes les images** : la validation influence la transformation ; standardiser avec les statistiques de l'entraînement seul (ton `standardize`) ;
- **`C` choisi sur la validation**, puis précision de validation annoncée : réglage et mesure sur les mêmes données, résultat optimiste ; choisir `C` par validation croisée sur l'entraînement (`evaluate.py`), ou garder une partie séparée pour la mesure finale (le test) ;
- **une seule graine** (et un seul tirage des étiquettes) : aucune idée du bruit ; plusieurs graines, un intervalle (fiche §5, P16 §2) ;
- à vérifier aussi : les features extraites en mode `eval()`, et la sonde sur la représentation, pas sur la projection.

2) DINOv2-small : $384 \times 6 + 6 = 2\,310$ paramètres ; SigLIP 2 base : $768 \times 6 + 6 = 4\,614$ ; TriNet : $256 \times 6 + 6 = 1\,542$. C'est 9 à 26 fois plus que les 178 images étiquetées, d'où la **régularisation** $\lambda$, choisie par validation croisée ; mais c'est minuscule devant un réseau entier (390 000 paramètres pour TriNet) : la sonde sur-apprend bien moins qu'un fine-tuning.

3) 84,1 % : erreur type $\sqrt{0{,}841 \times 0{,}159 / 378} \approx 0{,}0188$, intervalle à 95 % $[80{,}4 ; 87{,}8]$ ; 82,5 % : $\approx 0{,}0195$, $[78{,}7 ; 86{,}3]$. Les intervalles se chevauchent largement : on ne peut pas dire que le premier est meilleur. (Les deux modèles étant mesurés sur les **mêmes** images, une comparaison appariée, image par image, serait plus sensible : test de permutation ou bootstrap appariés, P16.)

4) (a) Les **k plus proches voisins** et la **sonde** sur des embeddings calculés une fois : quelques secondes par modèle. (b) Le **fine-tuning** (ou la sonde, si c'est ce qu'on livre), mesuré sur un **test** jamais vu, avec plusieurs graines, et le coût par image sur le matériel de production. (c) Les **k plus proches voisins** : ajouter les exemples de la septième classe à l'index suffit ; le zero-shot aussi, avec une phrase pour la nouvelle classe.

5) Les étiquettes du problème dépendent de quelques directions précises (les lignes de $\mathbf W$) ; les 16 coordonnées comptent toutes dans le cosinus, y compris celles qui ne disent rien de la classe, et les voisins sont choisis sur un mélange de directions utiles et inutiles. La sonde, elle, apprend un poids par coordonnée et ignore les directions inutiles. Sur des embeddings bien appris, les directions qui comptent dominent, et l'écart se resserre (fiche §5, mesures de référence).

**Erreurs fréquentes** : calculer l'erreur type avec $n$ = le nombre d'images d'entraînement au lieu du nombre d'images mesurées ; oublier le biais dans le compte des paramètres ($d \times K$ seulement) ; conclure « pas d'effet » d'un intervalle qui chevauche, au lieu de « pas de preuve d'effet » (P16).

**Variante** : combien d'images de validation faudrait-il pour connaître 84 % à ± 1 point (95 %) ? $n = 1{,}96^2 \times 0{,}84 \times 0{,}16 / 0{,}01^2 \approx 5\,160$ : près de quatorze fois plus que les 378 de TriVision.

### P18.6 — Les losses contrastives : InfoNCE, CLIP, SigLIP

L'essentiel d'InfoNCE (le reste dans `solutions/katas/contrastive.py`) :

```python
z = F.normalize(torch.cat([z1, z2]), dim=1)  # (2N, D), rows of length 1
logits = z @ z.T / temperature  # (2N, 2N) cosine similarities, divided by tau
self_mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
logits = logits.masked_fill(self_mask, float("-inf"))  # a view never picks itself
partner = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
return F.cross_entropy(logits, partner)
```

**Démarche** : écrire la loss comme une **classification** (chaque ligne de la matrice des similarités doit désigner la colonne de sa jumelle), puis laisser `F.cross_entropy` faire la softmax en log, de façon stable. CLIP est la même chose sur une matrice rectangulaire image × texte, dans les deux sens ; SigLIP remplace la softmax de chaque ligne par une sigmoïde de chaque case.

**Erreurs fréquentes** : oublier la diagonale ($-\infty$ : `exp` y vaut 0, la vue ne se choisit jamais) ; ne calculer que les $N$ premières lignes (la loss d'une seule vue) ; multiplier par $\tau$ au lieu de diviser ; oublier de normaliser (la loss dépend alors de la norme des vecteurs) ; pour SigLIP, diviser par $N^2$ au lieu de $N$ ; pour l'ensemble de gabarits, moyenner des vecteurs non normalisés (un gabarit au vecteur plus long pèse davantage).

**Variante** : MoCo remplace les négatives du batch par une **file** de projections des batchs précédents (calculées par un encodeur EMA) ; la loss reste une cross-entropy, sur $1 + Q$ colonnes : la jumelle et les $Q$ projections de la file.

### P18.7 — Le professeur à moyenne mobile et la loss de DINO

```python
@torch.no_grad()
def ema_update(teacher, student, momentum):
    ...  # checks: momentum in [0, 1], same names and shapes
    for name, p_t in params_t.items():
        p_t.lerp_(params_s[name], 1.0 - momentum)  # p_t + (1 - m) (p_s - p_t)
    for name, b_t in buffers_t.items():
        b_t.copy_(buffers_s[name])
```

**Démarche** : comparer les deux réseaux **par noms** (`named_parameters`, `named_buffers`), pas par position, pour refuser deux architectures différentes ; mettre à jour en place, hors de l'autograd. Pour DINO : la cible est une distribution **détachée**, la loss une cross-entropy avec cible en probabilités, comme `F.cross_entropy(student / τ_s, p_t)`.

**Erreurs fréquentes** : `lerp_(p_s, momentum)` au lieu de `1 - momentum` (le professeur suit l'élève presque immédiatement) ; oublier `@torch.no_grad()` (les poids du professeur reçoivent un `grad_fn`, la mémoire grimpe) ; `copy.copy` au lieu de `copy.deepcopy` (le professeur partage les poids de l'élève) ; oublier les tampons ; centrer l'élève au lieu du professeur ; ne pas détacher $p_t$ (le gradient remonte dans le professeur).

**Variante** : `torch.optim.swa_utils.AveragedModel(student, multi_avg_fn=get_ema_multi_avg_fn(m))`, l'oracle des tests, fait la même EMA ; il sert aussi à garder une moyenne des poids pendant un entraînement supervisé ordinaire.

### P18.8 — Le masquage de MAE, identique à celui de transformers

```python
len_keep = int(length * (1 - mask_ratio))
ids_shuffle = torch.argsort(noise, dim=1)  # smallest noise first: those are kept
ids_restore = torch.argsort(ids_shuffle, dim=1)
ids_keep = ids_shuffle[:, :len_keep]
kept = torch.gather(tokens, 1, ids_keep.unsqueeze(-1).expand(-1, -1, dim))
mask = torch.ones(b, length, device=tokens.device)
mask[:, :len_keep] = 0
mask = torch.gather(mask, 1, ids_restore)  # back to the original order of the tokens
```

**Démarche** : tout repose sur une **permutation** et son inverse. `argsort` du bruit donne l'ordre « mélangé » (les gardés d'abord) ; `argsort` de cet ordre donne la permutation inverse, qui remet n'importe quelle séquence mélangée dans l'ordre d'origine. Le masque se construit dans l'ordre mélangé (des 0 puis des 1), puis se démélange ; `restore_sequence` fait de même avec la séquence « tokens gardés, puis mask tokens ». Pour `patchify`, l'ordre de `permute` fixe l'ordre des valeurs d'un patch : (ligne de pixels, colonne de pixels, canal), celui des poids publiés.

**Erreurs fréquentes** : `round` au lieu de `int` ; trier par bruit décroissant ; laisser le masque dans l'ordre mélangé ; confondre `ids_shuffle` et `ids_restore` ; dans `patchify`, mettre le canal en premier (`permute(0, 2, 4, 1, 3, 5)`) : la forme est juste, l'ordre faux, et les tests contre ViTMAE le détectent ; dans `mae_loss`, moyenner sur tous les patchs, ou prendre la variance sans correction de Bessel (`unbiased=False`) alors que MAE prend `var()` par défaut.

**Variante** : SimMIM (2022) garde tous les patchs dans l'encodeur et remplace les cachés par un mask token dès l'entrée ; plus simple, compatible avec les architectures hiérarchiques (Swin), mais sans l'économie de calcul de MAE.

### P18.9 — Sonde linéaire et k plus proches voisins

```python
similarity = F.normalize(query_feats, dim=1) @ F.normalize(train_feats, dim=1).T  # (Q, N)
top_sim, top_idx = similarity.topk(k, dim=1)
weights = (top_sim / temperature).exp()
votes = torch.zeros(len(query_feats), num_classes, dtype=weights.dtype, device=weights.device)
votes.scatter_add_(1, train_labels[top_idx].long(), weights)
return votes.argmax(dim=1)
```

**Démarche** : pour les k plus proches voisins, un produit matriciel donne tous les cosinus d'un coup ; `scatter_add_` additionne les poids dans la colonne de la classe de chaque voisin ; `argmax` rend le premier maximum en cas d'égalité, donc la plus petite classe. Pour la sonde, un problème convexe : L-BFGS sur le lot entier converge en quelques dizaines d'itérations vers **la** solution, celle de scikit-learn avec $C = 1/(N\lambda)$ (scikit-learn somme les cross-entropies et pénalise par $\frac12\lVert\mathbf W\rVert^2$ ; diviser par $N C$ donne ta loss).

**Erreurs fréquentes** : standardiser avec la variance non biaisée (`std()` par défaut) au lieu de celle de la population ; standardiser chaque jeu avec ses propres statistiques ; un vote à la majorité au lieu d'un vote pondéré ; la distance euclidienne sur des vecteurs non normalisés ; pénaliser aussi le biais ; une loss sommée au lieu de moyennée (le $\lambda$ n'a plus le même sens) ; oublier le `.clone()` des features venues de `inference_mode()`.

**Variante** : `sklearn.linear_model.LogisticRegression` et `KNeighborsClassifier(metric="cosine", weights=lambda d: np.exp((1 - d) / tau))` font la même chose sur des tableaux NumPy (les oracles des tests) ; ton kata garde tout en PyTorch, sur GPU si les features y sont.

### P18.10 — SimCLR sur TriVision sans étiquettes, contre l'apprentissage supervisé

Mesures de référence (validation, 378 images, une graine), à 10 % des étiquettes (178 images) : sonde sur SimCLR **55,8 %**, TriNet de zéro **59,8 %**, fine-tuning de SimCLR **63,2 %** ; l'encodeur aléatoire, 47,6 %. Le tableau complet (5, 10, 25 et 100 %), la figure et leur lecture sont dans la fiche (§5, mesures de référence) et dans le lab (étape D).

Ce qu'une bonne réponse dit :
- la sonde sur SimCLR bat l'encodeur aléatoire (+8 points à 10 %) : sans étiquettes, l'encodeur a appris quelque chose ;
- elle reste **sous** l'apprentissage supervisé de zéro, à toutes les fractions : à cette échelle (1 765 images, 600 pas, 0,4 million de paramètres, 48 × 64 pixels), SimCLR n'apprend pas assez ;
- le fine-tuning de SimCLR fait mieux que le supervisé de zéro à 10 % (+3,4 points) et à 25 % (+1,6), plus à 100 % : l'allure attendue, mais ces écarts sont dans l'intervalle de ± 5 points d'une seule mesure ; il faudrait plusieurs graines et plusieurs tirages des étiquettes pour conclure (PJ4) ;
- avec 178 images, le réseau supervisé apprend par cœur (100 % sur l'entraînement, 59,8 % en validation) : c'est la situation où un pré-entraînement doit aider ;
- pour rendre SimCLR plus utile : plus d'images sans étiquettes (toutes celles d'un vrai tapis de tri), plus long, un réseau plus large et des images plus grandes (l'étape H en essaie une partie), ou partir d'un modèle de fondation (§6).

Le moniteur k-NN pendant SimCLR (63 à 65 % avec toutes les étiquettes) annonçait déjà un gain modeste : l'encodeur aléatoire fait 62,2 %.

**Erreurs fréquentes** : comparer la sonde sur SimCLR à une sonde sur un encodeur aléatoire seulement (la référence haute, le supervisé avec les mêmes étiquettes, manque) ; conclure d'un écart de 3 points mesuré une fois ; regarder la loss de SimCLR pour juger de la représentation ; oublier que le supervisé à 10 % a appris ses 178 images par cœur.

**Variante** : relance le tout avec une autre graine pour le tirage des étiquettes (dans `label_subset`, `seed=1`) et compare l'écart entre les deux tirages à l'écart entre les méthodes ; c'est le point de départ du protocole de PJ4.

### P18.11 — Zero-shot et modèles de fondation sur TriVision

Mesures de référence : zero-shot avec « a photo of {}. », **67,7 %** pour CLIP ViT-B/32 et **82,3 %** pour SigLIP 2 base ; la classe la plus mal reconnue est « trash » pour SigLIP 2 (4 sur 21) et le métal pour CLIP (20 sur 61), « trash » venant juste après (9 sur 21) ; sonde sur DINOv2-small à 10 % des étiquettes, **88,6 %**. Le tableau complet, les matrices de confusion et la lecture sont dans la fiche (§5) et dans le lab (étape G).

Ce qu'une bonne réponse dit :
- à 10 % des étiquettes, les modèles de fondation dépassent TriNet entraîné de zéro de 23 (CLIP) à 34 points (SigLIP 2), et la sonde sur SimCLR de 27 à 38 points ; avec 88 images étiquetées, DINOv2-small (87,3 %) dépasse TriNet entraîné sur les 1 765 (78,8 %) ;
- le zero-shot de SigLIP 2, sans aucune étiquette, dépasse lui aussi TriNet entraîné sur tout ; celui de CLIP ViT-B/32 (2021) plafonne vers 70 % ;
- « trash » échoue parce que son nom ne décrit pas son contenu, les déchets non recyclables (toutes les photos montrent des déchets) : SigLIP 2 y envoie même 15 boîtes de conserve ; CLIP confond surtout le métal avec le carton et le plastique ; une description aide SigLIP 2 (90,2 %), pas CLIP (69,8 %) ; le meilleur jeu de phrases dépend du modèle, et le choisir sur la validation serait optimiste ;
- recommandation argumentée, par exemple : **SigLIP 2 base** si la précision prime (93,9 % à 10 %, 97,6 % à 100 %, Apache-2.0, zero-shot en prime), mais 170 ms par image sur 2 vCPU ; **DINOv2-small** si le coût prime (51 ms par image, 22 millions de paramètres, Apache-2.0, 88,6 % à 10 %) ; **pas CLIP ViT-B/32** pour un produit : moins bon, et sa fiche réserve le modèle à la recherche. À confirmer sur le test, avec plusieurs tirages des étiquettes (PJ4).

**Erreurs fréquentes** : choisir le jeu de phrases sur la validation puis annoncer sa précision ; mélanger dans une même figure des embeddings calculés avec un prétraitement différent ; recommander un modèle sur la précision seule, sans son coût par image ni sa licence.

**Variante** : combine les deux : un classifieur qui part du zero-shot de SigLIP 2 et l'ajuste avec 10 % des étiquettes (par exemple, la sonde initialisée avec les vecteurs de texte comme lignes de $\mathbf W$). C'est une piste de PJ4.

### P18.12 — « 200 000 photos sans étiquettes, 2 000 avec : on pré-entraîne notre modèle ? »

**Réponse modèle (60 secondes)** : « Pas tout de suite. D'abord une journée de mesures : les embeddings de deux ou trois modèles de fondation (un DINOv2 ou DINOv3, un SigLIP 2) sur nos photos, une sonde linéaire et des k plus proches voisins avec nos 2 000 étiquettes, réglés par validation croisée et mesurés sur un test séparé. Sur un dataset de déchets voisin, ces modèles dépassent de 23 à 34 points un petit réseau entraîné de zéro, et de bien plus un pré-entraînement maison de dix minutes. Puis le fine-tuning du meilleur. Le pré-entraînement maison ne devient intéressant que si nos images sont loin des photos du Web, que les modèles de fondation plafonnent sous l'objectif, et que nous avons le budget (des centaines d'heures de GPU) ; même alors, je **continuerais** le pré-entraînement d'un modèle de fondation sur nos 200 000 images plutôt que de partir de zéro. Et les 200 000 images servent tout de suite : on étiquette d'abord celles où le modèle hésite. »

**Relances probables** :
- « Combien de temps et d'argent pour ta journée de mesures ? » → quelques heures de CPU ou une heure de GPU : un embedding par image, une fois ; les sondes s'entraînent en secondes.
- « Et si nos images sont vraiment différentes (caméra infrarouge) ? » → mesurer d'abord quand même ; si l'écart reste grand, continuer le pré-entraînement (DINO ou MAE) sur nos images, à partir des poids publiés.
- « Pourquoi pas tout étiqueter ? » → le coût ; et l'étiquetage actif (les images les plus incertaines d'abord) donne plus par image étiquetée.

**Erreurs qui coûtent cher** : promettre un pré-entraînement maison sans mesure de départ ; comparer des méthodes sur la validation qui a servi à les régler ; ignorer la licence des modèles de fondation.

### P18.13 — « Quel modèle de fondation pour notre produit ? »

**Réponse modèle (60 secondes)** : « Pour classer **et** chercher par le texte, il faut un modèle image-texte : je partirais de SigLIP 2, Apache-2.0, dont la version de base tourne sur CPU, avec en comparaison un auto-supervisé comme DINOv2-small, plus rapide, si la recherche par le texte n'est pas indispensable. Avant de m'engager, je vérifie la **licence** des poids (pas de CC BY-NC pour un produit) et la **fiche modèle** (celle du CLIP d'OpenAI exclut le déploiement), les **données d'entraînement**, le **coût par image** sur nos serveurs et la **taille de l'embedding**, puis la **précision sur nos photos**, par sonde et zero-shot, sur un test à nous. Enfin, je fige la **révision** et je stocke les embeddings avec elle : changer de modèle oblige à tout recalculer. »

**Relances probables** :
- « Et la latence ? » → la mesurer sur le matériel de production (images par seconde, P11) ; sur 2 vCPU, DINOv2-small fait environ 51 ms par image et SigLIP 2 base 174 ms ; on peut quantifier ou distiller ensuite.
- « Pourquoi pas le plus gros modèle ? » → coût, latence, mémoire, et un gain souvent faible sur une tâche simple : la mesure tranche.
- « Que se passe-t-il à la sortie d'une nouvelle version ? » → nouvel index complet, comparaison sur le même test, migration planifiée.

**Erreurs qui coûtent cher** : choisir sur un classement public plutôt que sur ses images ; oublier la licence ou la fiche ; mélanger des embeddings de deux versions dans un même index.

### P18.14 — « Pourquoi DINO ne s'effondre-t-il pas sans paires négatives ? »

**Réponse modèle (60 secondes)** : « Sans négatives, une sortie constante satisfait parfaitement la loss : c'est l'effondrement. DINO l'évite par trois ingrédients. Un **professeur**, moyenne mobile exponentielle de l'élève (momentum 0,996) : une cible qui bouge lentement, utile mais insuffisante seule. Le **centrage** : on retire des sorties du professeur leur moyenne sur les batchs, pour qu'aucun prototype ne domine pour toutes les images ; seul, il pousserait vers des distributions uniformes. L'**affûtage** : une température basse du professeur (0,04 contre 0,1) rend ses cibles piquées ; seul, il enverrait toutes les images sur un prototype. Ensemble, ils s'équilibrent. Sur un mini-DINO, sans centrage, un seul prototype sert et la loss tombe presque à 0 ; sans affûtage, les distributions deviennent uniformes et la loss reste à $\ln K$. BYOL, lui, s'appuie sur un **prédicteur** du côté de l'élève, une asymétrie, avec le même professeur. »

**Relances probables** :
- « Comment détectes-tu un effondrement pendant l'entraînement ? » → l'entropie des sorties du professeur par image et le nombre de prototypes utilisés, plus un k-NN de surveillance.
- « Pourquoi un momentum de 0,996, et pas 0,9 ? » → horizon d'environ 250 pas : une cible stable ; trop bas, le professeur suit l'élève et la stabilité disparaît ; trop haut pour un entraînement court, il ne bouge pas.
- « Et MAE, peut-il s'effondrer ? » → non : il reconstruit des pixels, une cible qui ne vient pas du réseau.

**Erreurs qui coûtent cher** : dire que le professeur est entraîné par l'optimiseur ; confondre centrage et normalisation des données ; ne citer qu'un ingrédient.
