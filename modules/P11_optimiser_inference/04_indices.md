# P11 · Indices

> Un niveau à la fois : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**. Les entretiens (💼) n'ont pas d'indices : leur réponse modèle est dans `05_solutions.md`.

### P11.1 — Lire un profil de latence

1. Fiche §1 : les définitions (p50, p99, débit), « Un banc de mesure correct » et les pièges.
2. a) Qu'est-ce qui rend lents quelques appels seulement, au début ou par moments ? b) Applique la règle de `best_batch_size` : parmi les lignes dont la p99 tient le budget, le meilleur débit. c) Un batch de 4 n'existe que si 4 pièces attendent ensemble.
3. a) Pense à l'échauffement, et à un autre programme sur les mêmes cœurs. c) La première pièce d'un batch de 4 attend les trois suivantes : 3 × 20 ms, avant même le calcul. d) Que reste-t-il à paralléliser quand les cœurs sont déjà tous occupés ? e) Sur 20 appels, à quoi correspond la p99 ?

### P11.2 — Ce que contient un fichier ONNX

1. Fiche §2 : l'exemple d'export et l'explication de sa description, ligne par ligne.
2. a) Combien d'octets par poids en float32 ? b) En mode évaluation, que calcule une BatchNorm ? c) Relis `Deployable` dans `models.py`. e) Fiche §2, l'intuition et la définition de `torch.export` : que devient un `if` qui dépend des valeurs ?
3. a) 220 254 × 4 octets. b) Une multiplication et une addition par canal, qu'on peut reporter dans les poids et le biais de la convolution précédente. d) Sans dimension libre, la forme affiche le nombre d'images de l'exemple d'export. e) (2) Rappelle-toi `max_abs` de l'étape B ; (3) `torch.export` capture le chemin suivi, ou refuse.

### P11.3 — Échelle et point zéro, à la main

1. Fiche §3 : les définitions de la quantification affine, symétrique et asymétrique, par tenseur et par canal ; P07 §2.
2. a) $s = (x_{\max} - x_{\min}) / 255$ avec la plage élargie à 0 ; $z = 0 - \text{arrondi}(x_{\min}/s)$ ; puis $q$ borné à $[0, 255]$ et $\hat{x} = (q - z)\,s$. b) $s = 0{,}4/127$. c) Combien de pas de taille $s$ tiennent dans $[-0{,}02 ; 0{,}02]$ ?
3. a) $s = 6{,}2/255 \approx 0{,}0243$ et $z = 0$ ; 7,0 et −0,5 sortent de la plage. b) $0{,}25 / s \approx 79{,}4$. c) Avec $s = 2/127$, $0{,}02/s \approx 1{,}3$ : le canal n'a plus que trois valeurs, −1, 0 et 1. d) Un octet par paramètre, plus environ 0,2 Mo : regarde les opérateurs du fichier quantifié (`QuantizeLinear`, `DequantizeLinear`) et pense aux biais. e) Fiche §3, la définition « symétrique et asymétrique ».

### P11.4 — Quantifier, élaguer ou distiller ?

1. Fiche §3 et §4 : ce que chaque technique fait gagner, et à quelles conditions (le tableau de l'élagage, le tableau de la distillation, « Quand l'élagage accélère-t-il ? »).
2. Pour chaque cas, demande-toi : faut-il moins de **calcul**, moins d'**octets**, ou un **modèle plus petit** ? Et le matériel sait-il exploiter des zéros ou des entiers ?
3. a) 45 Mo divisés par 4 ? c) Un calcul dense multiplie les zéros. d) Que permet un million d'images sans étiquette, avec un professeur ? e) Fiche §4, le paragraphe sur la parcimonie 2:4.

### P11.5 — Le bon moteur pour la cible

1. Fiche §5 : les définitions (VNNI, AMX), l'exemple d'OpenVINO, les pièges et la mise à jour sur TensorRT 11 ; fiche §3, la quatrième leçon du tableau int8.
2. a) Quelle instruction multiplie des octets non signés par des octets signés ? Qu'est-ce qu'AMX ajoute sur la machine de génération ? b) À quel type OpenVINO calcule-t-il par défaut sur un processeur qui a bfloat16 ? c) et e) Que sait faire, et que ne sait plus faire, TensorRT 11 ?
3. a) VNNI (`vpdpbusd`) ; la simulation de l'étape E donne une idée de ce que coûte l'absence d'AMX. b) Une comparaison honnête fixe la précision des deux côtés. c) `quantize_onnx.py --tensorrt` : regarde les options `ActivationSymmetric` et `WeightSymmetric`. d) Un moteur dépend du modèle de GPU et de la version de TensorRT. e) La précision vient des types du fichier ONNX.

### P11.6 — Le budget de perte d'accuracy

1. Fiche §6 : « Pourquoi l'accord plutôt que l'accuracy » et « Le tableau de décision » ; PJ2 pour l'intervalle de Wilson.
2. a) Accuracy : 337, plus les erreurs corrigées, moins les erreurs créées, sur 378 ; accord : (378 − bascules) / 378. b) Deux intervalles qui se chevauchent ne départagent rien ; mais les deux versions répondent aux mêmes images. c) 6 bascules sur 61 images de métal.
3. a) Pour la version par canal : $337 + 2 - 1$ images justes ; son accord : $(378 - 3)/378$. Fais de même pour l'autre. b) Pense au test de McNemar : seules comptent les images où les deux versions diffèrent, et dans quel sens. c) Les images de métal qui n'ont pas basculé, divisées par 61 : compare aux 0,958 de l'ensemble ; puis demande-toi ce que pèse une seule bascule sur 21 images. d) Un critère de latence, un d'accuracy, un d'accord ; puis élimine.

### P11.7 — Quantifier et déquantifier

1. Fiche §3 (la définition de la quantification affine, l'exemple du kata) ; P07 §2 ; la docstring de chaque fonction, et ses exemples.
2. `affine_params` : élargis d'abord la plage à 0 ; calcule l'échelle (symétrique ou non) ; remplace aussitôt une échelle nulle par 1, **avant** de calculer le point zéro, qui divise par l'échelle ; enfin le point zéro (0 en symétrique), borné. `quantize` : calcule en float64, `torch.round`, ajoute le point zéro, borne avec `clamp`, convertis en `torch.int32`. Par canal : donne aux échelles la forme `[1, …, -1, …, 1]` (le `-1` à la place de `axis`) pour qu'elles se diffusent (*broadcasting*) le long de l'axe.
3. Les lignes clés :

   ```python
   shape = [1] * x.dim()
   shape[axis] = -1
   s = torch.as_tensor(scale, dtype=torch.float64).reshape(shape)  # same for zero_point
   ```

   Pour `per_channel_params`, `w.movedim(axis, 0).reshape(w.shape[axis], -1)` range un canal par ligne : `min(dim=1)` et `max(dim=1)` donnent les plages ; `round_trip_error` renvoie la **moyenne** de `|dequantize(quantize(w)) - w|`.

### P11.8 — Un banc de latence par taille de batch

1. Fiche §1 (l'exemple et les règles du banc) ; P09.7 (`benchmark`) et P06.9 (`percentile`) ont déjà mesuré une durée et des percentiles.
2. Pour chaque taille : une boucle d'échauffement sans horloge, puis une boucle qui lit l'horloge juste avant et juste après `run(b)` et range la différence ; ensuite `np.percentile` sur les durées converties en millisecondes. Le débit : `b * iters / somme des durées en secondes`.
3. `np.percentile(ms, [50, 95, 99])` donne les trois d'un coup ; convertis chaque valeur en `float`. Pour `best_batch_size` : filtre les tailles dont `p99_ms <= budget`, puis `max(sorted(ok), key=…)` garde, à débit égal, la plus petite taille (la première rencontrée). `budget_report` : trie les tailles, et formate avec `:.2f` et `:.0f`.

### P11.9 — La loss de distillation

1. Fiche §4 (la définition de la loss de distillation) ; workbookIA ch. 6, §6.9 pour la KL.
2. Calcule les probabilités du professeur avec `soft_targets` sur `teacher_logits.detach()`, les **log**-probabilités de l'élève avec `F.log_softmax(student_logits / T, dim=-1)`, puis la KL moyenne sur le batch ; ajoute l'entropie croisée ordinaire à température 1.
3. `F.kl_div(log_q, p, reduction="batchmean")` calcule $\frac{1}{N}\sum p\,(\log p - \log q)$ : attention, son premier argument est la **log**-probabilité de l'élève, le second la probabilité du professeur. Puis `alpha * T**2 * kl + (1 - alpha) * F.cross_entropy(student_logits, labels)`. Vérifie les arguments avant tout calcul.

### P11.10 — La parité entre deux versions d'un modèle

1. Fiche §2 (« Comment vérifier ») et §6 (les définitions) ; la documentation de `np.allclose`.
2. `compare_outputs` : convertis les deux entrées en tableaux NumPy de float64 (un tenseur : `.detach().cpu().numpy()`), vérifie les formes, puis calcule `diff = np.abs(cand - ref)`, l'argmax de chaque ligne, et les indices où ils diffèrent. `ort_run` : une `InferenceSession`, le nom de l'entrée lu sur la session. `check_export` : PyTorch en mode évaluation et sans gradient, puis `compare_outputs`.
3. `allclose` : `bool(np.isfinite(cand).all()) and bool((diff <= atol + rtol * np.abs(ref)).all())`. Les bascules : `[int(i) for i in np.flatnonzero(ref.argmax(1) != cand.argmax(1))]`. Pour ONNX Runtime : `session.get_inputs()[0].name`, puis `session.run(None, {name: inputs})[0]`. N'oublie pas `model.eval()` : le test te donne un modèle laissé en mode entraînement.

### P11.11 — L'élagage par magnitude

1. Fiche §4 (les définitions de l'élagage) ; la documentation de `torch.topk` et de `torch.nn.utils.prune`.
2. `prunable_weights` : parcours `model.named_modules()` et garde les `nn.Conv2d` et `nn.Linear`. `magnitude_masks` : par couche, chaque poids séparément ; global, concatène toutes les valeurs absolues aplaties, choisis les k plus petites, puis redécoupe le masque couche par couche dans le même ordre.
3. `k = round(sparsity * n)`, puis `keep = torch.ones(n, dtype=torch.bool)` et `keep[torch.topk(scores, k, largest=False).indices] = False` (si `k > 0`). Pour redécouper : un compteur `start`, et `keep[start : start + w.numel()].view_as(w)`. `apply_masks` : `weight.mul_(mask)` sous `torch.no_grad()`.

### P11.12 — Un export que le serveur refuse

1. Fiche §2 (l'exemple d'export commenté et les pièges, avec les messages exacts).
2. Compare l'appel de `export_for_serving` à celui de la fiche : quel argument manque ? Quel est le **type** de l'exemple ? Le graphe prend le type et la forme de l'exemple, sauf ce qu'on déclare libre.
3. Deux lignes changent : l'exemple devient `torch.randint(0, 256, (…), dtype=torch.uint8)`, et l'appel reçoit `dynamic_shapes=({0: torch.export.Dim("batch")},)`. Vérifie la sortie de `session.get_inputs()` : `tensor(uint8)` et une première dimension nommée.

### P11.13 — Le modèle TriVision sur ton Xeon

1. `03_lab.md`, étapes A à G ; la fiche, section par section (indiquée en tête du lab).
2. Note chaque prédiction **avant** chaque commande. Pour expliquer un écart avec la référence, sépare ce qui dépend de la machine (durées, gains de l'int8, d'OpenVINO) de ce qui n'en dépend pas (tailles, accord, accuracy de ton modèle).
3. Pour l'étape C : accélération due au moteur = latence PyTorch / latence ORT ; due aux seules optimisations de graphe = latence ORT sans optimisations / ORT. Pour D : la ligne `lscpu` de l'étape A4 explique la plupart de tes différences. Pour F, question (3) : fiche §4, « Quand l'élagage accélère-t-il ? ».

### P11.14 — TensorRT sur une T4

1. `03_lab.md`, étape H ; fiche §5 (TensorRT, la T4, la mise à jour sur TensorRT 11).
2. Si l'installation échoue : vérifie la version de CUDA de `nvidia-smi` et le paquet choisi (`tensorrt-cu12` ou `tensorrt-cu13`). Si un fichier manque : `!ls -R /kaggle/input` et corrige le chemin de `--files`.
3. Pour comparer à ton Xeon, prends les mêmes colonnes (p50 au batch de 1, débit au batch de 32) ; pour la précision de la T4, regarde à la fois la vitesse et l'accord.

### P11.15 — Le tableau latence et accuracy

1. Fiche §6, « Le tableau de décision » ; `03_lab.md`, étape I.
2. Écris le budget **avant** d'ouvrir ton tableau. Puis élimine colonne par colonne : p99, accuracy, accord ; parmi les survivantes, compare la marge de latence, la mémoire, la taille, et ce que demande le service (un seul moteur ? une seule bibliothèque ?).
3. Pour comparer à la machine de génération : calcule pour chaque ligne le rapport de ta latence à celle de la référence. Les lignes dont le rapport s'écarte le plus des autres sont celles qui dépendent des instructions du processeur (int8, OpenVINO).
