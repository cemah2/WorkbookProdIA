# P18 · Indices

> Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3.** Les exercices d'entretien (💼) n'ont pas d'indice : leur réponse modèle est dans `05_solutions.md`.

### P18.1 — InfoNCE à la main : jumelle, négatives et température

1. Fiche §1 : la définition d'InfoNCE et sa valeur de départ. La vue elle-même n'entre pas dans le dénominateur.
2. Divise le numérateur et le dénominateur par $\exp s(a, p)$ : $\ell_a = \ln\big(1 + \sum_{b \neq a, p} \exp(s(a, b) - s(a, p))\big)$. Il ne reste que des écarts de similarités.
3. 3) Chaque vue a une jumelle et $2N - 2$ négatives ; avec un cosinus de 1 pour la jumelle et de 0 pour les autres, tous les écarts valent $-1/\tau$. 4) Regarde les classes de TriVision qui se distinguent surtout par la couleur ou la transparence.

### P18.2 — L'effondrement, et ce qui l'empêche

1. Fiche §2 : « Pourquoi » (la solution triviale) et les définitions (EMA, centrage, affûtage).
2. 2) Écris les trois premières valeurs du professeur ($k = 1, 2, 3$) : une suite géométrique apparaît ; résous $1 - m^k = 0{,}5$ avec un logarithme. 3) Le centre est la moyenne des deux vecteurs ; soustrais-le, divise par $\tau_t$, puis softmax de deux nombres : $1/(1 + e^{-(z_1 - z_2)})$.
3. 4) Le centrage retire ce qui est commun à toutes les images : s'il agissait seul, que resterait-il pour faire pencher une distribution ? L'affûtage amplifie le plus grand score : s'il agissait seul, sur quoi finirait-il ? 5) Une distribution uniforme pour chaque image et une même distribution piquée pour toutes : lequel des deux nombres reste-t-il bas dans chaque cas ?

### P18.3 — MAE : patchs, masque et calcul

1. Fiche §3 : définitions et exemple qui tourne (le même calcul pour 48 × 64 en patchs de 16).
2. 1) Nombre de patchs = (H / p) × (W / p) ; valeurs par patch = p × p × 3 ; patchs gardés = la partie entière de L × (1 − r). 2) Le rapport des coûts est (L / L_gardés)² pour l'attention.
3. 3) Pense à ce qu'on peut deviner d'un patch caché à partir de ses voisins immédiats, dans une image et dans une phrase. 5) Une loss basse veut dire une tâche facile ; qu'apprend-on d'une tâche facile ?

### P18.4 — CLIP, SigLIP et le zero-shot à la main

1. Fiche §4 : la softmax des cosinus multipliés par $s$, et la sigmoïde de $t \cos + b$.
2. 1) Soustrais le plus grand logit avant la softmax : les logits $28, 26, 20$ donnent les écarts $0, -2, -8$. 2) La sigmoïde vaut 0,5 quand son argument est nul.
3. 3) Une ligne de la softmax de CLIP a besoin des $N$ cosinus de l'image avec **toutes** les légendes ; un terme de SigLIP n'a besoin que d'une paire. 5) Lis « other » comme un modèle qui ne connaît que des légendes du Web : que décrit ce mot ? Et la validation sert à mesurer : pour choisir entre deux phrases, il te faut d'autres images étiquetées.

### P18.5 — Évaluer une représentation sans se tromper

1. Fiche §5 : définitions, « Un exemple qui tourne » (le bruit de mesure) et pièges ; P16 §2.
2. 1) Trois choses ont vu la validation avant la mesure, ou n'ont été faites qu'une fois. 2) Une sonde a $d \times K + K$ paramètres. 3) Erreur type $\sqrt{p(1-p)/n}$, intervalle $\pm 1{,}96$ fois l'erreur type.
3. 4) Associe chaque besoin à ce qui ne réentraîne rien, à ce qui coûte quelques secondes, et à ce qui mesure le système livré. 5) Le cosinus compte toutes les coordonnées de la même façon ; la sonde, elle, apprend un poids par coordonnée.

### P18.6 — Les losses contrastives : InfoNCE, CLIP, SigLIP

1. Fiche §1 et §4 (définitions) ; les docstrings du kata. Pour InfoNCE : une matrice $2N \times 2N$, une cross-entropy.
2. `F.normalize(x, dim=1)` normalise chaque ligne ; `masked_fill` avec un masque `torch.eye(…, dtype=torch.bool)` met $-\infty$ sur la diagonale ; la cible de la ligne $i$ est $i + N$ pour la première moitié, $i - N$ pour la seconde.
3. CLIP : `F.cross_entropy(logits, targets)` puis la même chose sur `logits.T`, moyennées. SigLIP : `F.logsigmoid(labels * logits)` avec `labels = 2 * torch.eye(N) - 1`, somme, divisée par $N$. L'ensemble de gabarits : normalise sur la dernière dimension, moyenne sur la dimension 1, renormalise.

### P18.7 — Le professeur à moyenne mobile et la loss de DINO

1. Fiche §2 (définitions et pièges) ; les docstrings ; `copy.deepcopy`.
2. `named_parameters()` et `named_buffers()` donnent des noms à comparer ; `p_t.lerp_(p_s, w)` calcule $p_t + w\,(p_s - p_t)$ en place ; le décorateur `@torch.no_grad()` empêche l'autograd de suivre la mise à jour.
3. Pour DINO : `F.softmax((teacher_out - center) / teacher_temp, dim=-1).detach()` et `F.log_softmax(student_out / student_temp, dim=-1)`, puis la somme sur les prototypes et la moyenne sur le batch. Le centre : une nouvelle moyenne pondérée, sans modifier l'ancien tenseur.

### P18.8 — Le masquage de MAE, identique à celui de transformers

1. Fiche §3 (définitions et exemple) ; les docstrings ; `torch.argsort` et `torch.gather`.
2. `patchify` : `reshape` en (B, C, H/p, p, W/p, p), puis `permute` pour amener (rangée de patchs, colonne de patchs, ligne de pixels, colonne de pixels, canal), puis `reshape`. `unpatchify` fait le chemin inverse.
3. Le masquage : `ids_shuffle = argsort(noise)`, `ids_restore = argsort(ids_shuffle)` ; un masque de 1 dont les `len_keep` premières valeurs valent 0, remis dans l'ordre d'origine par `gather` avec `ids_restore`. La remise en place : concatène les tokens gardés et `L - L_keep` copies du mask token, puis `gather` avec `ids_restore`.

### P18.9 — Sonde linéaire et k plus proches voisins

1. Fiche §5 (définitions) ; B1, §201.3 ; les docstrings.
2. k plus proches voisins : la matrice des cosinus (vecteurs normalisés, un produit matriciel), `topk`, des poids `exp(s / tau)`, puis `scatter_add_` pour sommer les poids par classe, et `argmax`.
3. Sonde : un `nn.Linear` aux poids nuls, `torch.optim.LBFGS(…, line_search_fn="strong_wolfe")` et une `closure` qui calcule la loss pénalisée (sur `weight` seulement) et son gradient ; `optimizer.step(closure)` une fois, sous `torch.enable_grad()`. Travaille sur `train_feats.detach().float().clone()`.

### P18.10 — SimCLR sur TriVision sans étiquettes, contre l'apprentissage supervisé

1. Lab, étapes B à D ; fiche §1 et §5. Écris tes prédictions **avant** l'étape C.
2. Pour comparer deux nombres, calcule d'abord l'intervalle de chacun (fiche §5) : 378 images de validation.
3. Pour expliquer un écart : compare l'échelle du lab (images, pas, taille du réseau) à celle de l'article de SimCLR ; regarde aussi la précision d'entraînement du réseau supervisé avec 178 images.

### P18.11 — Zero-shot et modèles de fondation sur TriVision

1. Lab, étape G ; fiche §4 et §6. Écris tes prédictions **avant** l'étape G.
2. Pour la classe la plus difficile, relis le nom des six classes comme le ferait un modèle qui ne connaît que des légendes du Web.
3. Pour la recommandation : la précision à 10 % des étiquettes, les images par seconde de `embed.py`, la licence notée dans chaque fichier d'embeddings, la taille de l'embedding.
