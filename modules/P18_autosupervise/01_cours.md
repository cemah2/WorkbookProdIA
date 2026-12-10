# P18 · Apprentissage auto-supervisé et modèles de fondation en vision — fiche de cours

| | |
|---|---|
| **Durée** | 12 h 30 : lecture 2 h 45, questions 2 h, katas 4 h, lab 3 h 30 (dont les deux 🔮 et l'étape Kaggle ; plus environ 45 min de calcul sur 2 vCPU, qui tourne seul), entretiens 15 min |
| **Métiers** | AI Research Engineer, ML Engineer |
| **Quand** | après les chapitres **B1** (transfer learning) et **B3** (Transformers) de workbookIA, et après P17 |
| **Prérequis** | workbookIA B1 (§201.3 : embeddings figés, sonde linéaire (*linear probe*), k plus proches voisins ; §201.8 : DINOv2, CLIP, le zéro-shot ; §201.9 : le coût d'un backbone), B3 (§203.7 : l'objectif masqué de BERT ; §203.10 : le Vision Transformer), ch. 25 (§25.3 : l'autoencodeur ; l'encadré 🕰️ sur l'auto-supervisé), ch. 19 (§19.5.1 : le momentum), ch. 17 (§17.8 : la softmax), ch. 13 (§13.3 : les k plus proches voisins) ; workbookMaths M06 (§2 : l'entropie ; §5 : la cross-entropy), M07 (§4 : la similarité cosinus), M02c (§7 : erreur type et intervalle) ; P08 (le dataset de TriVision), P16 (le protocole, le bruit d'une mesure) |
| **Matériel** | 🖥️ la VM `dev` (CPU) ; 🚀 un notebook Kaggle (GPU T4) pour un pré-entraînement plus long et de plus grands modèles |

## Ce que tu sauras faire

1. **Expliquer** pourquoi on pré-entraîne sans étiquettes, et ce que chaque famille de méthodes demande au réseau : rapprocher deux vues (contrastif), imiter un professeur (BYOL, DINO), reconstruire ce qui est caché (MAE), rapprocher une image de sa légende (CLIP) (§1 à §4).
2. **Implémenter** la loss InfoNCE de SimCLR, la loss de CLIP et celle de SigLIP, et les **prouver** identiques à une boucle de référence et à transformers (§1, §4).
3. **Implémenter** le professeur à moyenne mobile, la loss de DINO avec son centrage, et **montrer** l'effondrement quand on retire une sécurité (§2).
4. **Implémenter** le découpage en patchs et le masquage de MAE, identiques à ceux de transformers, et **faire reconstruire** une photo de TriVision par un MAE pré-entraîné (§3).
5. **Évaluer** une représentation honnêtement : sonde linéaire réglée par validation croisée, k plus proches voisins, fine-tuning, avec peu d'étiquettes et sans toucher à la validation (§5).
6. **Pré-entraîner** SimCLR sur les photos de TriVision sans leurs étiquettes, et **mesurer** ce qu'il apporte face à un apprentissage supervisé (§1, §5).
7. **Choisir** un modèle de fondation en vision en 2026 (méthode, taille, licence, coût sur CPU), **calculer** ses embeddings pour TriVision et **classer** sans aucun exemple (§4, §6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Les étiquettes coûtent cher, les images non étiquetées presque rien : l'apprentissage auto-supervisé fabrique sa supervision à partir des données elles-mêmes, puis on réutilise le réseau (§1).
2. SimCLR montre deux vues augmentées de chaque image ; la loss InfoNCE demande à chaque vue de retrouver sa jumelle parmi les 2N − 1 autres vues du batch. Les augmentations décident de ce que le réseau doit ignorer (§1).
3. Sans paires négatives, un réseau peut tout envoyer sur un même vecteur : l'effondrement. BYOL et DINO l'évitent avec un professeur, moyenne mobile de l'élève, et une asymétrie ; chez DINO, le centrage et l'affûtage des sorties du professeur (§2).
4. MAE cache 75 % des patchs d'une image et reconstruit leurs pixels : l'encodeur ne voit que 25 % des tokens, le pré-entraînement coûte beaucoup moins cher, et ses features se règlent surtout par fine-tuning (§3).
5. CLIP apprend sur des paires (image, légende) avec une InfoNCE symétrique ; SigLIP la remplace par une sigmoïde par paire. Des phrases suffisent ensuite à fabriquer un classifieur sans aucun exemple : le zero-shot (§4).
6. On évalue une représentation **gelée** par une sonde linéaire et par les k plus proches voisins, ou on la fine-tune, avec une fraction des étiquettes ; les réglages se choisissent sur les données d'entraînement, jamais sur la validation (§5).
7. Sur 378 images de validation, une précision de 60 % est connue à environ ± 5 points (95 %), une de 90 % à ± 3 : une différence de 2 points avec une seule graine ne prouve rien (§5, P16).
8. Un pré-entraînement auto-supervisé se juge contre des références : un encodeur aléatoire, un apprentissage supervisé avec les mêmes étiquettes, un modèle de fondation ; la quantité d'images et de calcul compte autant que la méthode (§5, §6).
9. Les modèles de fondation de 2026 : DINOv2 et DINOv3 (auto-supervisés), CLIP, SigLIP 2, Perception Encoder, MetaCLIP 2 (image et texte), et des modèles distillés de plusieurs professeurs (C-RADIOv4) ; on choisit sur la licence, la taille, le coût et une mesure sur ses propres données (§6).
10. En production, on calcule les embeddings une fois, à une révision figée du modèle, et on entraîne au-dessus une tête légère ; changer de modèle change tous les embeddings (§6).

Le chemin de ce module :

```mermaid
flowchart LR
  P["pourquoi<br>sans étiquettes<br>(§1)"] --> C["contrastif<br>SimCLR, InfoNCE<br>(§1)"]
  C --> D["sans négatives<br>BYOL, DINO<br>(§2)"]
  D --> M["images masquées<br>MAE<br>(§3)"]
  M --> T["image et texte<br>CLIP, zero-shot<br>(§4)"]
  T --> E["évaluer<br>sonde, k-NN<br>(§5)"]
  E --> F["modèles de fondation<br>embeddings TriVision<br>(§6)"]
```

> 💡 **Lire les exemples qui tournent** — Chaque « exemple qui tourne » importe un de tes katas : à la première lecture, lis le code et ses sorties (celles de la machine de génération) ; une fois le kata réussi, relance l'exemple dans `python`, depuis le dossier `katas/` de ton espace, et retrouve les mêmes nombres.

---

## §1 · Pourquoi l'auto-supervisé ; l'apprentissage contrastif (SimCLR, InfoNCE)

*Exercices : P18.1, P18.6, P18.10.*

**Pourquoi.** Tout ce que tu as entraîné jusqu'ici apprenait sur des **étiquettes** (*labels*) : pour chaque photo de TriVision, quelqu'un a écrit « verre » ou « carton ». C'est la partie chère d'un projet : TrashNet ne compte que 2 527 photos (2 521 après le retrait des doublons en P08), triées à la main ; étiqueter des radiographies demande des médecins. Les images **sans** étiquettes ne coûtent presque rien : une caméra au-dessus d'un tapis de tri en produit des milliers par heure. L'**apprentissage auto-supervisé** (*self-supervised learning*, SSL) entraîne un réseau sur ces images seules, avec une supervision **fabriquée à partir des données** ; on réutilise ensuite le réseau, avec peu d'étiquettes, pour la tâche qui nous intéresse.

> 🔗 **Pont** — workbookIA ch. 25, §25.3 : l'autoencodeur, qui apprend sans étiquettes en reconstruisant son entrée, et l'encadré 🕰️ « l'apprentissage auto-supervisé » ; B1, §201.3 : un backbone gelé, ses embeddings, la sonde linéaire et les k plus proches voisins ; §201.8 : DINOv2 et CLIP, que ce module ouvre ; B3, §203.7 : BERT apprend en retrouvant des mots masqués, déjà de l'auto-supervision ; workbookMaths M07, §4 : la similarité cosinus.

Quelques mots qui reviendront dans tout le module :
- la **représentation** (ou **embedding**) d'une image : le vecteur que sort l'**encodeur** (le réseau, sans sa tête de classification), comme les 256 valeurs que sort TriNet, le petit réseau convolutif de TriVision (P09, P16), sans sa dernière couche (`models.py` du lab) ;
- une **tâche prétexte** (*pretext task*) : la tâche fabriquée qui sert à apprendre, sans intérêt en elle-même (retrouver l'angle d'une image tournée, reconstruire un morceau caché…) ;
- une **tâche aval** (*downstream task*) : celle qui nous intéresse vraiment, ici trier les déchets de TriVision.

Les premières tâches prétextes (2014 à 2018 : deviner la rotation d'une image, remettre un puzzle dans l'ordre, recolorer une photo) ont laissé la place, depuis 2019, à quatre familles : l'apprentissage **contrastif** (cette section), les méthodes **sans négatives** (§2), les **images masquées** (§3) et l'apprentissage **image-texte** (§4).

### L'idée contrastive : deux vues de la même photo

> 💡 **Intuition** — Prends une photo de bouteille, et fabriques-en deux **vues** différentes : un recadrage serré du goulot, un recadrage large en noir et blanc. Elles ne se ressemblent pas pixel à pixel, mais elles montrent le même objet. Demande au réseau de donner deux vecteurs **proches** pour ces deux vues, et des vecteurs **éloignés** pour les vues d'autres photos du batch. Pour y arriver, il doit oublier ce que les **augmentations** changent (le cadrage, les couleurs) et garder ce qui reste : la forme, la matière, l'objet. L'analogie a sa limite : les « autres photos » du batch peuvent montrer le même genre d'objet (deux bouteilles de verre) ; la loss les éloigne quand même. Ce sont de **faux négatifs**, et le réseau apprend malgré eux parce qu'ils sont rares dans un grand batch varié.

SimCLR (T. Chen, S. Kornblith, M. Norouzi et G. Hinton, Google, 2020) est la version la plus simple de cette idée. À chaque pas :
1. on prend un batch de $N$ images et on tire **deux vues** de chacune ($2N$ vues) ;
2. chaque vue passe par l'encodeur $f$ (la représentation $\mathbf h = f(\mathbf x)$), puis par une petite **tête de projection** $g$, un MLP à deux couches : $\mathbf z = g(\mathbf h)$ ;
3. la loss InfoNCE compare les $2N$ projections $\mathbf z$ entre elles.

Après le pré-entraînement, on **jette** la tête de projection et on garde l'encodeur : c'est $\mathbf h$, pas $\mathbf z$, que l'on évalue (§5). Les auteurs ont mesuré pourquoi : la projection apprend à oublier ce que les augmentations changent, la couleur par exemple, alors que cette information sert parfois à la tâche aval ; la représentation d'avant la projection en garde davantage.

> 📖 **Définitions**
> - **Vue** : une version augmentée d'une image. Les **augmentations** de SimCLR : un **recadrage aléatoire redimensionné** (un rectangle de 8 à 100 % de l'image, ramené à la taille d'origine ; 20 à 100 % dans notre lab, sur des images de 48 × 64), un miroir, une **perturbation des couleurs** (luminosité, contraste, saturation, teinte), un passage en niveaux de gris, un flou (le lab omet la teinte et le flou, peu utiles sur des images de 48 × 64). L'article montre que le recadrage **et** les couleurs, ensemble, comptent le plus.
> - **Paire positive** : les deux vues de la même image. **Paires négatives** : une vue et chacune des $2N - 2$ vues des autres images.
> - **Similarité** : $s(a, b) = \cos(\mathbf z_a, \mathbf z_b) / \tau$, le cosinus divisé par la **température** $\tau > 0$ (0,1 à 0,5 en pratique).
> - **InfoNCE** (A. van den Oord et coll., 2018 ; appelée **NT-Xent** dans SimCLR, *normalized temperature-scaled cross-entropy*) : pour la vue $a$ dont la jumelle est $p$,
> $$\ell_a = -\log \frac{\exp s(a, p)}{\sum_{b \neq a} \exp s(a, b)}, \qquad \mathcal L = \frac{1}{2N} \sum_{a=1}^{2N} \ell_a .$$
> C'est une **cross-entropy** à $2N - 1$ classes : chaque vue doit « classer » sa jumelle parmi toutes les autres vues. La somme du dénominateur exclut la vue elle-même ($b \neq a$) : son cosinus avec elle-même vaut toujours 1 et ne dit rien.
> - **Valeur de départ** : si les projections ne disent encore rien, toutes les similarités se valent, et chaque $\ell_a$ vaut $\ln(2N - 1)$ : 6,24 pour un batch de 256 images (511 candidates).

Le nom vient de *noise-contrastive estimation* (NCE) : distinguer le « signal » (la jumelle) du « bruit » (les autres).

**Un exemple qui tourne.** La loss sur des projections sans rapport, puis sur des projections proches, à plusieurs températures (ton kata P18.6 ; à lancer dans `python` depuis le dossier `katas/` de ton espace, une fois le kata réussi) :

```python
import math

import torch

from contrastive import info_nce  # your kata P18.6

torch.manual_seed(0)
z1 = torch.randn(256, 128)  # projections of the first view of 256 images
z2 = torch.randn(256, 128)  # second view: unrelated to the first one
print(
    f"unrelated views, tau = 0.2: {info_nce(z1, z2, 0.2).item():.3f}  (ln 511 = {math.log(511):.3f})"
)
z2 = z1 + 0.5 * torch.randn(256, 128)  # second view: close to the first one
for tau in (1.0, 0.5, 0.2, 0.1):
    print(f"close views,     tau = {tau}: {info_nce(z1, z2, tau).item():.3f}")
```

**Résultat** (machine de génération) :

```text
unrelated views, tau = 0.2: 6.356  (ln 511 = 6.236)
close views,     tau = 1.0: 5.351
close views,     tau = 0.5: 4.478
close views,     tau = 0.2: 2.017
close views,     tau = 0.1: 0.098
```

Sans rapport entre les vues, la loss reste près de $\ln 511$. Avec des vues proches, tout dépend de $\tau$ : à $\tau = 1$, des cosinus de 0,9 contre 0 ne donnent que $e^{0{,}9} \approx 2{,}5$ fois plus de poids à la jumelle, noyée parmi 510 autres ; à $\tau = 0{,}1$, ils en donnent $e^{9} \approx 8\,100$ fois plus, et la loss tombe presque à 0. Une température basse rend la loss exigeante sur les négatifs **les plus proches** (les plus difficiles) ; trop basse, elle devient instable et punit sévèrement les faux négatifs. SimCLR choisit 0,1 à 0,5 selon la taille du batch ; le lab prend 0,2.

![Une photo de TriVision par ligne : l'originale puis quatre vues tirées par les augmentations de SimCLR (recadrage, miroir, couleurs, niveaux de gris)](figures/views.png)

*À regarder : les quatre vues d'une même ligne ne se ressemblent pas pixel à pixel, mais montrent le même objet. C'est tout ce que SimCLR demande au réseau de reconnaître.*

Dans le lab (étape C), SimCLR apprend 100 époques sur les 1 765 photos d'entraînement de TriVision, **sans leurs étiquettes** : 600 pas de batchs de 256 images, environ 10 minutes sur les 2 vCPU de la machine de génération. La loss part de 5,52 (moyenne de la première époque) et finit à 2,84. Ce que vaut l'encodeur obtenu se mesure au §5, avec la question du 🔮 de P18.10.

> ✅ **Comment vérifier** — La loss contre une boucle écrite vue par vue en float64 (le test de P18.6) ; sa valeur au départ, proche de $\ln(2N - 1)$ ; l'invariance quand on multiplie $\mathbf z$ par une constante (des cosinus) ; un gradient vers les deux vues. Pendant l'entraînement, la loss doit baisser nettement sous $\ln(2N - 1)$ ; un moniteur k-NN (§5) sur la validation, regardé sans rien choisir avec, dit si la représentation devient utile.

> ⚠️ **Pièges**
> - **Oublier d'exclure la vue elle-même** : son cosinus vaut 1, toujours le plus grand ; la loss devient plus haute et moins informative.
> - **Évaluer la projection $\mathbf z$ au lieu de la représentation $\mathbf h$** : quelques points de précision perdus, parfois plus.
> - **La batch norm vue par vue** : si les deux vues passent dans deux appels séparés, chaque batch norm calcule ses statistiques sur une seule vue, et le réseau peut « tricher » en reconnaissant de quel appel vient un vecteur. Le lab passe les $2N$ vues en un seul appel ; sur plusieurs GPU, SimCLR synchronise la batch norm (P10).
> - **Des augmentations qui détruisent l'information utile** : SimCLR apprend à ignorer tout ce qu'elles changent. Si la couleur distingue tes classes (un verre brun et un plastique transparent), une perturbation des couleurs trop forte la fera oublier.
> - **Une petite taille de batch** : moins de négatifs, une tâche plus facile ; l'article de SimCLR entraîne avec des batchs de 4 096 images, et mesure encore un gain à 8 192 pour les entraînements courts. MoCo (K. He et coll., 2019) contourne la limite avec une **file** des projections des batchs précédents, calculées par un encodeur à moyenne mobile (§2).

> 🏭 **En entreprise** — On entraîne rarement SimCLR soi-même pour classer des images : on part d'un modèle de fondation déjà pré-entraîné (§6). Les losses contrastives sont pourtant partout : CLIP (§4), les embeddings de textes de la recherche sémantique (B2, §202.10), la recommandation (un utilisateur et ce qu'il a acheté forment une paire positive). Un pré-entraînement maison se justifie pour des images très loin des photos du Web (médical, satellite, contrôle industriel), quand on en a beaucoup sans étiquettes.

---

## §2 · Sans paires négatives : BYOL et DINO

*Exercices : P18.2, P18.7 ; lab, étape E.*

**Pourquoi.** Les négatifs de SimCLR coûtent cher (de grands batchs, donc beaucoup de mémoire) et sont parfois faux (deux bouteilles éloignées l'une de l'autre). Pourquoi ne pas seulement **rapprocher** les deux vues d'une image ? Parce qu'il existe une solution triviale : un encodeur qui rend **le même vecteur pour toutes les images** rapproche parfaitement les deux vues, et ne sert à rien. C'est l'**effondrement** (*collapse*). Les négatifs l'empêchent dans SimCLR ; BYOL (J.-B. Grill et coll., DeepMind, 2020) puis DINO (M. Caron et coll., Meta, 2021) ont montré qu'on peut s'en passer, avec deux ingrédients : un **professeur** qui bouge lentement, et une **asymétrie** entre le professeur et l'élève.

> 🔗 **Pont** — workbookIA ch. 19, §19.5.1 : le momentum, une moyenne mobile des gradients, et son horizon $1/(1 - \mu)$ ; §19.5.5 : Adam, deux moyennes mobiles ; B1, §201.8 : DINOv2 et son auto-distillation, élève et professeur ; workbookMaths M06, §2 (l'entropie) et §5 (la cross-entropy).

> 💡 **Intuition** — L'élève essaie d'imiter, sur une vue, ce que le professeur répond sur l'autre vue. Le professeur n'est pas entraîné : c'est une **moyenne** des versions récentes de l'élève, qui change très lentement. L'élève vise une cible presque fixe, souvent un peu meilleure que lui (une moyenne de réseaux), puis le professeur s'améliore à son tour. L'analogie a sa limite : rien, à lui seul, n'interdit à l'élève et au professeur de s'accorder sur une réponse constante. Il faut en plus une asymétrie qui rende l'effondrement instable : un **prédicteur** du côté de l'élève dans BYOL, le **centrage** et l'**affûtage** des sorties du professeur dans DINO.

> 📖 **Définitions**
> - **Élève** (*student*) $\theta_s$ : le réseau entraîné par la descente de gradient. **Professeur** (*teacher*) $\theta_t$ : un réseau de même architecture, jamais touché par l'optimiseur.
> - **Moyenne mobile exponentielle** (EMA, *exponential moving average*) : après chaque pas de l'élève, $\theta_t \leftarrow m\,\theta_t + (1 - m)\,\theta_s$, paramètre par paramètre, avec un **momentum** $m$ proche de 1 (0,996 dans BYOL et DINO). Le professeur « se souvient » d'environ $1/(1 - m)$ pas : 250 pas pour 0,996. On fait souvent monter $m$ jusqu'à 1 en fin d'entraînement, le long d'un cosinus : $m_k = 1 - (1 - m_0)\,(\cos(\pi k / K) + 1)/2$.
> - **BYOL** : l'élève a une couche de plus, un **prédicteur** (un MLP) qui doit prédire, à partir de sa vue, la projection du professeur pour l'autre vue ; loss : l'écart quadratique entre les deux vecteurs normalisés.
> - **DINO** (*self-distillation with no labels* : la **distillation**, P11, entraîne un élève à imiter les sorties d'un professeur ; ici, le professeur est fait de l'élève lui-même) : élève et professeur se terminent par une tête dont la dernière couche compare la sortie à $K$ vecteurs appris, les **prototypes** (65 536 dans DINO) ; le score $k$ mesure la ressemblance avec le prototype $k$ (rien à voir avec les prototypes de classe de B1, §201.6, des moyennes d'embeddings). Chacun fait de ses $K$ scores une distribution par une softmax avec sa température. La loss est la **cross-entropy** entre la distribution du professeur sur une vue et celle de l'élève sur l'autre :
> $$\mathcal L = -\sum_{k=1}^K p_t[k] \log p_s[k], \quad p_t = \operatorname{softmax}\Big(\frac{\mathbf y_t - \mathbf c}{\tau_t}\Big), \quad p_s = \operatorname{softmax}\Big(\frac{\mathbf y_s}{\tau_s}\Big),$$
> avec $\mathbf y_t$ et $\mathbf y_s$ les $K$ scores du professeur et de l'élève,
> sans gradient vers le professeur.
> - **Centrage** : $\mathbf c$, une moyenne mobile des sorties du professeur sur les batchs ($\mathbf c \leftarrow 0{,}9\,\mathbf c + 0{,}1 \cdot$ moyenne du batch), est retiré avant la softmax : un prototype qui domine pour **toutes** les images perd son avance. Le centrage pousse vers l'uniforme.
> - **Affûtage** (*sharpening*) : une température du professeur basse ($\tau_t = 0{,}04$, contre $\tau_s = 0{,}1$ pour l'élève) rend sa distribution piquée sur un ou deux prototypes. L'affûtage pousse vers un seul prototype par image. Les deux ensemble s'équilibrent : chaque image a un prototype net, et les prototypes servent tous.
> - **Multi-crop** (DINO) : deux grandes vues (224 × 224) et plusieurs petites (96 × 96) par image ; le professeur ne voit que les grandes, l'élève toutes : il apprend à reconnaître le tout à partir d'un morceau.

**Un exemple qui tourne.** Les cibles du professeur avec et sans centrage, sur deux images et trois prototypes, puis la mise à jour du centre et le planning du momentum (ton kata P18.7) :

```python
import torch

from teacher import dino_loss, momentum_schedule, update_center  # your kata P18.7

torch.set_printoptions(precision=3, sci_mode=False)
teacher_out = torch.tensor([[2.0, 1.0, 0.0], [2.0, 0.0, 1.0]])  # 2 images, K = 3 prototypes
student_out = torch.tensor([[1.0, 0.5, 0.0], [1.0, 0.0, 0.5]])
for name, center in [("without center", torch.zeros(3)), ("with center", teacher_out.mean(dim=0))]:
    p = torch.softmax((teacher_out - center) / 0.04, dim=1)  # the teacher's targets
    loss = dino_loss(student_out, teacher_out, center)
    print(f"{name:14s}: targets {p}, loss {loss.item():.3f}")
print("without sharpening (teacher_temp = 1):", torch.softmax(teacher_out, dim=1))

center = torch.zeros(3)
for _ in range(3):
    center = update_center(center, teacher_out, momentum=0.9)
print("center after 3 updates:", center)
print("momentum:", [round(momentum_schedule(s, 1000), 4) for s in (0, 250, 500, 750, 1000)])
```

**Résultat** (machine de génération) :

```text
without center: targets tensor([[1.000, 0.000, 0.000],
        [1.000, 0.000, 0.000]]), loss 0.007
with center   : targets tensor([[0.000, 1.000, 0.000],
        [0.000, 0.000, 1.000]]), loss 5.007
without sharpening (teacher_temp = 1): tensor([[0.665, 0.245, 0.090],
        [0.665, 0.090, 0.245]])
center after 3 updates: tensor([0.542, 0.135, 0.135])
momentum: [0.996, 0.9966, 0.998, 0.9994, 1.0]
```

Sans centrage, le premier prototype, fort pour les deux images, gagne partout : les deux images reçoivent la même cible, l'élève l'imite sans effort (loss 0,007), et rien ne distingue plus les images. Avec le centrage, ce qui est commun aux deux images est retiré, et chacune garde son prototype propre : la loss, 5,0, oblige l'élève à apprendre ce qui les distingue. Sans affûtage, les cibles restent molles et presque identiques. Le centre se rapproche de la moyenne des sorties (2 ; 0,5 ; 0,5) à 10 % par pas.

**L'effondrement, mesuré.** Le lab (étape E) entraîne un mini-DINO sur TriVision (l'encodeur TriNet, une tête à $K = 128$ prototypes, 390 pas) de trois façons, et regarde le professeur sur 512 images non augmentées : l'**entropie moyenne** de sa distribution par image ($\ln 128 = 4{,}85$ si elle est uniforme), et le **nombre de prototypes utilisés**, $\exp$ de l'entropie de la distribution moyenne (1 si toutes les images vont au même prototype) :

```text
mode full: center True, teacher temperature 0.04, student temperature 0.1; 390 steps; ln K = 4.85
epoch   1: loss 4.204, entropy per image 1.90, prototypes in use    6.7 (8 s)
epoch  30: loss 3.467, entropy per image 2.88, prototypes in use   35.6 (247 s)
k-NN validation accuracy of the student's representation: 64.8%
mode no-center: center False, teacher temperature 0.04, student temperature 0.1; 390 steps; ln K = 4.85
epoch   1: loss 3.195, entropy per image 0.04, prototypes in use    1.0 (9 s)
epoch  30: loss 0.225, entropy per image 0.18, prototypes in use    1.6 (261 s)
k-NN validation accuracy of the student's representation: 58.2%
mode no-sharpen: center True, teacher temperature 0.1, student temperature 0.1; 390 steps; ln K = 4.85
epoch   1: loss 4.817, entropy per image 4.76, prototypes in use  116.5 (9 s)
epoch  30: loss 4.833, entropy per image 4.81, prototypes in use  126.5 (260 s)
k-NN validation accuracy of the student's representation: 61.4%
```

Avec la recette complète, le professeur garde des distributions nettes (entropie 2,88, bien sous 4,85) et répartit les images sur 36 prototypes environ. Sans centrage, un seul prototype prend tout dès la première époque (1,6 prototype utilisé, entropie presque nulle) et la loss tombe à 0,23 : l'élève imite sans effort un professeur qui dit la même chose pour toutes les images. Sans affûtage, les distributions deviennent uniformes (entropie 4,81, presque $\ln 128$ ; 126 prototypes « utilisés » à parts égales), et la loss reste bloquée à $\ln 128$. Les k plus proches voisins de la représentation vont dans le même sens (58,2 % et 61,4 %, contre 64,8 % avec la recette complète), avec des écarts de 3 à 7 points à prendre avec la prudence du §5 (une graine). Sur si peu de données et de pas (390), l'intérêt du mini-DINO est de **voir** l'effondrement, pas de produire un bon encodeur.

> ✅ **Comment vérifier** — L'EMA contre `torch.optim.swa_utils.AveragedModel` avec `get_ema_multi_avg_fn` (l'EMA de PyTorch, le test de P18.7) ; aucun paramètre du professeur dans l'optimiseur, aucun `grad_fn` sur ses poids ; la loss de DINO contre `F.cross_entropy` avec des cibles en probabilités. Pendant l'entraînement : les deux mesures ci-dessus, qui détectent un effondrement bien avant la précision.

> ⚠️ **Pièges**
> - **Le professeur dans l'optimiseur**, ou une mise à jour hors de `torch.no_grad()` : l'autograd garde l'historique des mises à jour, la mémoire grimpe, et le « professeur » devient un second élève.
> - **Un momentum trop haut pour un entraînement court** : avec 0,996, le professeur a environ 250 pas de retard ; sur 400 pas, il n'atteint qu'environ 80 % du chemin vers un élève immobile, et bien moins pendant la première moitié. Le mini-DINO du lab part de 0,99 (environ 100 pas).
> - **Oublier les tampons** (*buffers*) : les statistiques de la batch norm ne sont pas des paramètres ; ton kata les copie de l'élève.
> - **Une loss qui baisse trop bien** : sans négatives, une loss proche de 0 signale souvent un effondrement, pas un succès.

> 🏭 **En entreprise** — DINOv2 (2023) et DINOv3 (2025) sont des DINO à très grande échelle, avec une loss en plus sur des patchs masqués (le §3 appliqué aux features) ; ce sont les backbones auto-supervisés les plus utilisés en 2026 (§6). L'EMA des poids sert aussi hors de l'auto-supervisé : beaucoup d'entraînements livrent une moyenne mobile du modèle, plus stable que les derniers poids.

---

## §3 · Les images masquées : MAE

*Exercices : P18.3, P18.8 ; lab, étape F.*

**Pourquoi.** En langue, BERT apprend en retrouvant 15 % de mots masqués (B3, §203.7). En image, l'idée a longtemps moins bien marché : les pixels voisins se ressemblent tant qu'un trou se bouche en recopiant ses bords, sans rien comprendre. Le **MAE** (*masked autoencoder*, K. He et coll., Meta, 2022) la fait fonctionner avec deux choix : masquer **beaucoup** (75 % de l'image), et ne donner à l'encodeur **que les morceaux visibles**.

> 🔗 **Pont** — workbookIA B3, §203.10 : le Vision Transformer (ViT), qui découpe l'image en patchs carrés, chacun projeté en un token ; §203.7 : BERT et son modèle de langue masqué ; ch. 25, §25.3 et §25.8 : l'autoencodeur, puis le débruitage (reconstruire l'image propre à partir d'une image abîmée), dont le MAE est un cousin.

> 💡 **Intuition** — Un puzzle dont on ne te donne qu'une pièce sur quatre, au hasard : pour dessiner les pièces manquantes, il faut avoir compris ce que représente l'image (une bouteille, son goulot, son étiquette). L'analogie a sa limite : le MAE reconstruit des **pixels**, et une partie de son effort va dans des détails qui ne servent pas à classer (la texture du fond) ; ses features donnent leur meilleur après un fine-tuning plutôt qu'avec une sonde linéaire.

> 📖 **Définitions**
> - **Patch** : un carré de $p \times p$ pixels ($p = 16$ pour un ViT-B/16 : un ViT de taille *Base*, en patchs de 16 pixels ; les tailles se nomment S *small*, B *base*, L *large*, H *huge*, g ou G *giant*, bigG plus grand encore, ou par leur nombre de paramètres, 7B pour 7 milliards) ; une image $224 \times 224$ en compte $14 \times 14 = 196$. **Patchify** : mettre chaque patch à plat en un vecteur de $p \cdot p \cdot C$ valeurs (768 pour $p = 16$ et 3 canaux).
> - **Masquage aléatoire** : on tire un nombre au hasard par patch (le **bruit**), on trie, et on garde les $\lfloor L (1 - r) \rfloor$ patchs de plus petit bruit, avec $r$ le **taux de masquage** (0,75). On retient aussi la permutation inverse (`ids_restore`), pour remettre chaque patch à sa place.
> - **Encodeur** : un ViT qui ne reçoit **que** les patchs visibles (49 sur 196), chacun avec son encodage de position.
> - **Décodeur** : un petit Transformer qui reçoit la séquence complète : les tokens visibles sortis de l'encodeur, remis à leur place, et un **mask token** (un vecteur appris, le même pour tous) à chaque place cachée. Il prédit les pixels de chaque patch. Le décodeur ne sert qu'au pré-entraînement : on le jette ensuite.
> - **Loss** : l'erreur quadratique moyenne entre les pixels prédits et les vrais, **sur les patchs cachés seulement**. Variante (`norm_pix_loss`) : chaque patch cible est d'abord normalisé par sa propre moyenne et sa variance, ce qui améliore les features.

**Un exemple qui tourne.** Le découpage et le masquage sur deux images au format de TriVision, puis ce que le masquage fait gagner à un ViT-B/16 (ton kata P18.8) :

```python
import torch

from masking import patchify, random_masking, restore_sequence, unpatchify  # your kata P18.8

images = torch.rand(2, 3, 48, 64)  # two TriVision-sized images
patches = patchify(images, 16)
print("patches:", tuple(patches.shape))  # (B, L, p * p * C)
kept, mask, ids_restore = random_masking(patches, 0.75, generator=torch.Generator().manual_seed(0))
print("kept:", tuple(kept.shape), "| mask of image 0:", mask[0].int().tolist())
full = restore_sequence(kept, torch.zeros(768), ids_restore)  # hidden patches -> zeros
visible = unpatchify((1 - mask)[..., None].expand(-1, -1, 768), 16, 48, 64) == 1
print(
    "visible pixels unchanged:", torch.equal(unpatchify(full, 16, 48, 64)[visible], images[visible])
)
L = 196  # ViT-B/16 at 224 x 224
keep = int(L * (1 - 0.75))
print(
    f"L = {L}: the encoder sees {keep} tokens; attention {(L / keep) ** 2:.0f}x cheaper, MLP {L / keep:.0f}x"
)
```

**Résultat** (machine de génération) :

```text
patches: (2, 12, 768)
kept: (2, 3, 768) | mask of image 0: [1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
visible pixels unchanged: True
L = 196: the encoder sees 49 tokens; attention 16x cheaper, MLP 4x
```

Une image de 48 × 64 donne $3 \times 4 = 12$ patchs de 768 valeurs ; à 75 %, l'encodeur n'en voit que 3. Pour un ViT-B/16, 49 tokens au lieu de 196 : l'attention, quadratique en nombre de tokens, coûte 16 fois moins, les MLP 4 fois moins. Un MAE se pré-entraîne ainsi environ trois fois plus vite qu'un ViT qui verrait tous les patchs (mesure de l'article).

**Un MAE pré-entraîné, sur des photos qu'il n'a jamais vues.** L'étape F du lab charge le MAE ViT-B/16 publié par Meta (pré-entraîné sur ImageNet **sans étiquettes**, 448 Mo), cache 75 % des patchs de quatre photos de TriVision avec ton `random_masking`, et rebâtit les images avec ton `unpatchify` :

```text
mask ratio 0.75: 147/196 patches hidden; same mask as yours: True; loss of the model 0.0650, your mae_loss 0.0650
mask ratio 0.50: 98/196 patches hidden; same mask as yours: True; loss of the model 0.0208, your mae_loss 0.0208
mask ratio 0.90: 177/196 patches hidden; same mask as yours: True; loss of the model 0.1249, your mae_loss 0.1249
wrote figures/mae.png
```

![Quatre photos de TriVision (carton, verre, métal, plastique) : l'originale, 75 % des patchs cachés en gris, la reconstruction du MAE, puis la reconstruction recollée autour des patchs visibles](figures/mae.png)

*À regarder : la bouteille de verre et la boîte de conserve sont reconstruites dans leur forme, à partir d'un quart des patchs ; les détails fins (le texte des étiquettes) sont flous. Dans la colonne « rebuilt », les patchs visibles sont mal prédits : la loss ne les regarde jamais.*

Ton masque est identique à celui du modèle, et ta `mae_loss` à la sienne : tes katas font exactement ce que fait le code de transformers. Plus on cache, plus l'erreur monte : 0,021 à 50 %, 0,065 à 75 %, 0,125 à 90 %.

> ✅ **Comment vérifier** — `patchify` et `unpatchify` contre ceux de `ViTMAEForPreTraining` (transformers), et `unpatchify(patchify(x)) == x` ; le masque, les tokens gardés et `ids_restore` contre `random_masking` des embeddings de ViTMAE avec le même bruit ; la loss contre celle du modèle complet (les tests de P18.8).

> ⚠️ **Pièges**
> - **La loss sur tous les patchs** : le réseau apprend surtout à recopier les patchs visibles ; il faut moyenner sur les patchs cachés seulement.
> - **Arrondir au lieu de tronquer** : `int(L * (1 - r))` tronque ; `round` donne parfois un patch de plus (14 patchs à 75 % : 3 gardés, pas 4).
> - **L'ordre des valeurs d'un patch** : ligne de pixels, colonne, puis canal chez ViTMAE ; un autre ordre ne lève aucune erreur et rend des poids pré-entraînés inutilisables.
> - **Afficher une reconstruction normalisée** : avec `norm_pix_loss`, le modèle prédit des patchs normalisés ; il faut les dé-normaliser (moyenne et écart-type du patch d'origine) avant de les afficher.
> - **Juger un MAE à la sonde linéaire seule** : l'article mesure 68 % pour le ViT-B/16 sur ImageNet en sonde linéaire, 83,6 % en fine-tuning ; une sonde linéaire sous-estime ce type de modèle.

> 🏭 **En entreprise** — Le masquage sert à pré-entraîner des ViT sur des images d'un domaine (médical, satellite) et sur la vidéo (VideoMAE masque 90 % des patchs ou plus). Une variante prédit les **features** des patchs cachés plutôt que leurs pixels (I-JEPA en 2023, V-JEPA 2 en 2025 pour la vidéo, et une loss de DINOv2 et DINOv3) : le modèle ne se dépense plus sur des détails de pixels.

---

## §4 · Image et texte : CLIP, SigLIP et le zero-shot

*Exercices : P18.4, P18.6, P18.11.*

**Pourquoi.** Des étiquettes, le Web en contient déjà, en vrac : les légendes et les textes alternatifs (*alt text*) qui accompagnent les images. Une photo légendée « bouteille de bière vide sur une table » est une supervision gratuite, plus riche qu'une classe parmi 6. CLIP (A. Radford et coll., OpenAI, 2021) apprend sur 400 millions de paires (image, texte) collectées ainsi, et en tire un pouvoir nouveau : classer des images dans des classes **décrites par des mots**, sans un seul exemple étiqueté. C'est le **zero-shot** (en français, « sans exemple » ; workbookIA écrit « zéro-shot »).

> 🔗 **Pont** — workbookIA B1, §201.8 : CLIP, ses deux encodeurs, l'échelle apprise $s$ (`logit_scale`, 100 pour `clip-vit-base-patch32`), le zéro-shot, les gabarits et l'ensemble de 80 gabarits ; ch. 17, §17.8 : la softmax ; workbookMaths M06, §5 : la cross-entropy.

> 💡 **Intuition** — Deux traducteurs, l'un pour les images, l'autre pour les phrases, apprennent à écrire dans une même langue de vecteurs : une photo et sa légende doivent donner deux vecteurs voisins, une photo et la légende d'une autre photo deux vecteurs éloignés. C'est l'InfoNCE du §1, avec une image et un texte au lieu de deux vues. Une fois la langue commune apprise, la phrase « a photo of glass » donne un vecteur qui sert de **direction** pour la classe verre. L'analogie a sa limite : le modèle n'a appris que ce que le Web décrit. Des classes rares, très fines, ou dont le nom décrit mal le contenu (une classe « divers » ou « autres ») le trompent.

> 📖 **Définitions**
> - **Encodeur d'image** et **encodeur de texte** : deux réseaux (un ViT et un Transformer de texte pour CLIP) suivis chacun d'une projection linéaire vers un espace commun de dimension $D$ (512 pour CLIP ViT-B/32, 768 pour SigLIP 2 base). On compare les vecteurs normalisés par leur cosinus.
> - **Loss de CLIP** : sur un batch de $N$ paires, la matrice $N \times N$ des $s \cdot \cos(\text{image}_i, \text{texte}_j)$ ; une cross-entropy par ligne (chaque image doit trouver son texte) et une par colonne (chaque texte son image), moyennées. L'échelle $s$ (l'inverse d'une température, §1 ; rien à voir avec la similarité $s(a, b)$ du §1) est apprise, stockée par son logarithme et plafonnée à 100.
> - **Loss de SigLIP** (X. Zhai et coll., Google, 2023) : chaque case de la matrice devient une question **oui ou non**, traitée par une sigmoïde, $\sigma(z) = 1/(1 + e^{-z})$ : avec $z_{ij} = t \cos(\text{image}_i, \text{texte}_j) + b$ et $y_{ij} = +1$ sur la diagonale, $-1$ ailleurs,
> $$\mathcal L = -\frac{1}{N} \sum_{i, j} \log \sigma(y_{ij} z_{ij}).$$
> Pas de softmax, donc pas de normalisation sur tout le batch : chaque paire se calcule seule, ce qui simplifie l'entraînement sur des centaines de GPU ou de TPU (les puces de calcul de Google). Le biais $b$ démarre à $-10$, parce que presque toutes les paires sont négatives.
> - **Zero-shot** : pour $C$ classes, une phrase par classe (un **gabarit**, *prompt template*, comme « a photo of {}. »), passée dans l'encodeur de texte : $C$ vecteurs, les lignes d'une tête linéaire **faite de mots**. Une image va à la classe de plus grand cosinus.
> - **Ensemble de gabarits** (*prompt ensembling*) : plusieurs phrases par classe ; on normalise chaque vecteur, on fait la moyenne, on renormalise (ton kata `prompt_ensemble`).

**Un exemple qui tourne.** Les deux losses sur trois paires dont chaque légende ressemble un peu à toutes les images, puis la différence entre softmax et sigmoïdes pour une image qui ne correspond à aucune classe (ton kata P18.6 ; $t = 112{,}7$ et $b = -16{,}8$ sont les valeurs apprises de SigLIP 2 base, lues dans le modèle) :

```python
import torch

from contrastive import clip_loss, siglip_loss  # your kata P18.6

u = torch.eye(3)  # 3 images (already of norm 1)
v = torch.eye(3) + 0.2  # their 3 captions, each a bit similar to every image
print(
    f"CLIP loss, s = 100: {clip_loss(u, v, 100.0).item():.4f} | s = 1: {clip_loss(u, v, 1.0).item():.4f}"
)
print(f"SigLIP loss, t = 112.7, b = -16.8: {siglip_loss(u, v, 112.7, -16.8).item():.4f}")

torch.set_printoptions(precision=3, sci_mode=False)
cases = [("one class matches", [0.17, 0.10, 0.08]), ("none matches     ", [0.09, 0.08, 0.07])]
for name, values in cases:
    cos = torch.tensor(values)
    print(
        name,
        "| softmax:",
        torch.softmax(100 * cos, 0),
        "| sigmoids:",
        torch.sigmoid(112.7 * cos - 16.8),
    )
```

**Résultat** (machine de génération) :

```text
CLIP loss, s = 100: 0.0000 | s = 1: 0.6359
SigLIP loss, t = 112.7, b = -16.8: 3.3740
one class matches | softmax: tensor([0.999, 0.001, 0.000]) | sigmoids: tensor([0.914, 0.004, 0.000])
none matches      | softmax: tensor([0.665, 0.245, 0.090]) | sigmoids: tensor([0.001, 0.000, 0.000])
```

Pour CLIP, ces paires sont parfaites : chaque image est plus proche de sa légende que des autres (loss nulle avec $s = 100$). SigLIP, lui, juge chaque paire **dans l'absolu** : les cosinus hors diagonale (0,16) dépassent son seuil $-b/t \approx 0{,}149$, il les prend pour des « oui » et la loss reste forte. Pour une image d'aucune des classes, la softmax de CLIP donne quand même 0,665 à la première (ses probabilités somment toujours à 1), alors que les sigmoïdes de SigLIP répondent « non » partout : une façon de détecter une image hors catégories.

Dans le lab (étape G), le zero-shot classe les 378 photos de validation de TriVision avec CLIP et SigLIP 2, et quatre jeux de phrases écrits **avant** toute mesure : le nom de la classe seul, « a photo of {}. », un ensemble de huit gabarits, et une description de chaque classe. Le 🔮 de P18.11 te demande d'abord de prédire ce que ça donne.

> ✅ **Comment vérifier** — Ta `clip_loss` contre la loss de `CLIPModel`, ta `siglip_loss` contre celle de `SiglipModel` (de petits modèles aléatoires de transformers, les tests de P18.6) ; en zero-shot, la matrice de confusion (quelle classe est prise pour quelle autre) plutôt que la seule précision.

> ⚠️ **Pièges**
> - **Choisir les phrases sur la validation**, puis annoncer la précision de validation du meilleur jeu : c'est régler un hyperparamètre sur les données de mesure (P16). Les quatre jeux du lab sont écrits d'avance et tous rapportés.
> - **Des vecteurs non normalisés** : le cosinus suppose des vecteurs de norme 1 ; un produit scalaire brut favorise les textes aux vecteurs les plus longs.
> - **SigLIP et le remplissage** : ses textes ont été vus remplis à 64 tokens (`padding="max_length", max_length=64`) ; un autre remplissage dégrade le zero-shot.
> - **Lire les sigmoïdes comme une softmax** : les probabilités de SigLIP ne somment pas à 1 ; pour classer, on prend le plus grand cosinus, pour dire « aucune », un seuil.
> - **Des classes mal nommées** : le nom d'un dossier (« divers », « misc », « autres ») n'est pas une description ; un modèle image-texte lit les mots, pas l'intention.

> 🏭 **En entreprise** — Le zero-shot sert de **premier classifieur** avant d'avoir des étiquettes, de **pré-étiqueteur** (le modèle propose, une personne corrige : l'étiquetage va plus vite) et de **recherche d'images par le texte** (« bouteille cassée sur le tapis »). Deux vérifications avant tout usage : la **fiche du modèle** (*model card*) et les **données d'entraînement**. La fiche de CLIP d'OpenAI réserve le modèle à la recherche ; LAION-5B, 5 milliards de paires collectées sur le Web, a été retiré le 19 décembre 2023 après que l'Observatoire d'Internet de Stanford y a trouvé des liens vers des images d'abus sexuels sur enfants, puis publié nettoyé (Re-LAION-5B, 30 août 2024). Ce module n'utilise aucun modèle entraîné sur LAION.

---

## §5 · Évaluer une représentation : sonde linéaire, k plus proches voisins, fine-tuning

*Exercices : P18.5, P18.9, P18.10, P18.11.*

**Pourquoi.** La loss d'un pré-entraînement auto-supervisé ne dit pas si la représentation est **utile**. On la mesure sur une tâche aval, par des protocoles standards, et avec **peu** d'étiquettes, la situation que l'auto-supervisé veut aider.

> 🔗 **Pont** — workbookIA B1, §201.3 : extraire les embeddings une fois, la sonde linéaire de scikit-learn (`LogisticRegression`) et son nombre de paramètres $d \times K + K$, les k plus proches voisins au cosinus ; ch. 13, §13.3 : les k plus proches voisins ; B1, §201.4 : le fine-tuning et ses learning rates plus faibles ; workbookMaths M02c, §7 : erreur type et intervalle de confiance ; P16 §2 : l'intervalle bootstrap, et ne rien régler sur la validation.

> 💡 **Intuition** — Trois examens pour une même représentation. La **sonde linéaire** demande : les classes sont-elles déjà séparées par des plans dans cet espace ? Les **k plus proches voisins** : des images de même classe sont-elles voisines ? Le **fine-tuning** : ce réseau est-il un bon point de départ si on le laisse bouger ? Les deux premiers laissent l'encodeur **gelé** et mesurent la représentation elle-même ; le troisième, ce qu'on obtiendrait en production. L'analogie a sa limite : un examen dépend de ses réglages (régularisation, $k$, learning rate) ; deux représentations se comparent avec les **mêmes** réglages, choisis sans regarder la validation.

> 📖 **Définitions**
> - **Sonde linéaire** (*linear probe*) : une régression logistique multiclasse sur les représentations gelées, standardisées avec les statistiques des **seules** images d'entraînement. Ton kata minimise $\frac{1}{N} \sum_i \operatorname{CE}(\mathbf W \mathbf h_i + \mathbf b, y_i) + \frac{\lambda}{2} \lVert \mathbf W \rVert^2$ (CE : la cross-entropy de l'image $i$) : c'est le problème de `LogisticRegression(C = 1/(Nλ))` de scikit-learn, convexe, donc avec une seule solution, que L-BFGS (un algorithme d'optimisation qui estime la courbure à partir des derniers gradients) trouve en quelques dizaines d'itérations.
> - **Validation croisée** (*cross-validation*, ch. 8 de workbookIA) : pour choisir $\lambda$ sans toucher à la validation, on coupe les images **étiquetées** en 5 parts, on entraîne sur 4 et on mesure sur la cinquième, 5 fois, et on garde le $\lambda$ de meilleure moyenne.
> - **k plus proches voisins pondérés** (le protocole de DINO) : les $k = 20$ images étiquetées les plus proches au cosinus votent pour leur classe, chacune avec le poids $\exp(\cos/\tau)$, $\tau = 0{,}07$ ; un voisin très proche pèse beaucoup plus qu'un voisin lointain. Rien à entraîner.
> - **Fine-tuning** : on ajoute une tête linéaire et on entraîne **tout** le réseau sur les images étiquetées, avec un learning rate plus faible que depuis zéro.
> - **Fraction d'étiquettes** : on garde les étiquettes d'une fraction des images d'entraînement (1 % et 10 % d'ImageNet dans SimCLR ; 5, 10, 25 et 100 % de TriVision dans le lab), tirée **par classe** (stratifiée), et l'on ignore les autres.
> - **Bruit de mesure** : une précision $p$ mesurée sur $n$ images a une erreur type d'environ $\sqrt{p(1-p)/n}$ ; l'intervalle à 95 % fait à peu près $\pm 1{,}96$ fois cela.

**Un exemple qui tourne.** Ta sonde contre celle de scikit-learn, les k plus proches voisins, et le bruit d'une précision selon le nombre d'images de validation (ton kata P18.9) :

```python
import math

import torch
from sklearn.linear_model import LogisticRegression

from evaluation import knn_classify, linear_probe, standardize  # your kata P18.9

g = torch.Generator().manual_seed(0)
x, w = torch.randn(400, 16, generator=g), torch.randn(4, 16, generator=g)
y = (x @ w.T + 0.5 * torch.randn(400, 4, generator=g)).argmax(dim=1)  # 4 classes, almost linear
x_train, x_val = standardize(x[:300], x[300:])  # the statistics of the 300 training rows only
y_train, y_val = y[:300], y[300:]
probe = linear_probe(x_train, y_train, num_classes=4, weight_decay=1e-2)
oracle = LogisticRegression(C=1 / (300 * 1e-2), max_iter=5000).fit(x_train.numpy(), y_train.numpy())
gap = (probe.weight - torch.from_numpy(oracle.coef_).float()).abs().max().item()
accuracy = (probe(x_val).argmax(dim=1) == y_val).float().mean().item()
print(
    f"probe: {accuracy:.1%} | scikit-learn: {oracle.score(x_val.numpy(), y_val.numpy()):.1%} | max |W - W_sk| = {gap:.1e}"
)
knn = (knn_classify(x_train, y_train, x_val, k=20) == y_val).float().mean().item()
print(f"k-NN (k = 20, tau = 0.07): {knn:.1%}")
for n in (100, 378, 3780):
    half = 1.96 * math.sqrt(0.6 * 0.4 / n)
    print(f"60 % measured on {n:4d} images: 95 % interval about ± {100 * half:.1f} points")
```

**Résultat** (machine de génération) :

```text
probe: 85.0% | scikit-learn: 85.0% | max |W - W_sk| = 9.5e-04
k-NN (k = 20, tau = 0.07): 56.0%
60 % measured on  100 images: 95 % interval about ± 9.6 points
60 % measured on  378 images: 95 % interval about ± 4.9 points
60 % measured on 3780 images: 95 % interval about ± 1.6 points
```

Ta sonde et celle de scikit-learn trouvent les mêmes poids, au millième près. Sur ce problème presque linéaire, les k plus proches voisins font bien moins bien : toutes les coordonnées comptent dans le cosinus, les utiles comme les inutiles. Et la dernière ligne fixe l'échelle de tout ce qui suit : sur les 378 photos de validation de TriVision, une précision de 60 % est connue à ± 5 points près ; une différence de 2 points, avec une seule graine et un seul tirage des étiquettes, ne prouve rien (P16). PJ4 reprendra la question avec plusieurs graines et les images de test.

**Les mesures de TriVision.** Le lab (étapes C, D et G) mesure, sur les mêmes images et avec les mêmes réglages fixés d'avance, un encodeur TriNet aléatoire (ce que « sait » un réseau avant tout apprentissage), l'encodeur de SimCLR, TriNet entraîné de zéro sur les seules images étiquetées, le fine-tuning de l'encodeur de SimCLR, puis trois modèles de fondation (§6), à 5, 10, 25 et 100 % des étiquettes.

<details>
<summary>Les mesures de référence (machine de génération, 2 vCPU) : à ouvrir après P18.10 et P18.11</summary>

| Représentation ou méthode | 5 % (88 images) | 10 % (178) | 25 % (442) | 100 % (1 765) |
|---|---|---|---|---|
| TriNet aléatoire, sonde (k-NN) | 46,8 (38,1) | 47,6 (45,0) | 54,8 (50,0) | 63,8 (62,2) |
| SimCLR, 100 époques, sonde (k-NN) | 50,3 (41,3) | 55,8 (51,3) | 60,8 (55,0) | 70,1 (63,0) |
| TriNet supervisé de zéro | 53,2 | 59,8 | 68,8 | 78,8 |
| SimCLR + fine-tuning | 53,4 | 63,2 | 70,4 | 78,3 |
| DINOv2-small, sonde (k-NN) | 87,3 (80,7) | 88,6 (86,2) | 89,4 (90,7) | 93,7 (93,4) |
| CLIP ViT-B/32, sonde (k-NN) | 83,3 (75,9) | 82,8 (76,7) | 88,6 (83,6) | 92,1 (91,0) |
| SigLIP 2 base, sonde (k-NN) | 92,1 (86,8) | 93,9 (88,9) | 94,7 (91,8) | 97,6 (94,4) |

*Précision de validation en %, 378 images, une graine et un tirage des étiquettes par case.*

Et sans aucune étiquette (zero-shot, précision de validation en %) :

| Modèle | nom de la classe | « a photo of {}. » | 8 gabarits | descriptions |
|---|---|---|---|---|
| CLIP ViT-B/32 | 69,0 | 67,7 | 70,6 | 69,8 |
| SigLIP 2 base | 81,2 | 82,3 | 80,2 | 90,2 |

![Précision de validation de TriVision selon le nombre d'images étiquetées (échelle logarithmique), pour chaque représentation et méthode](figures/labels.png)

*À regarder : l'écart entre le groupe du bas (TriNet, de zéro ou après SimCLR) et celui du haut (les modèles de fondation), bien plus grand que tous les écarts à l'intérieur de chaque groupe.*

Ce qu'on en tire, en bref (la lecture détaillée est dans les solutions de P18.10 et P18.11) :
- **SimCLR, à cette échelle, apprend un peu** : sa sonde bat l'encodeur aléatoire de 3 à 8 points, mais reste sous TriNet entraîné de zéro avec les mêmes étiquettes (55,8 contre 59,8 % à 10 %). Son fine-tuning fait mieux que le zéro à 10 et 25 %, pas à 5 ni à 100 %, avec des écarts dans le bruit (± 5 points) : PJ4 le testera avec plusieurs graines. 1 765 images et 600 pas, contre 1,28 million d'images et des centaines d'époques dans l'article : l'étape H essaie plus long et plus large.
- **Les modèles de fondation changent d'échelle** : à 10 % des étiquettes, ils dépassent TriNet de zéro de 23 (CLIP) à 34 points (SigLIP 2) ; DINOv2-small avec **88** images étiquetées (87,3 %) dépasse TriNet entraîné sur les 1 765 (78,8 %) ; leurs k plus proches voisins suivent presque la sonde.
- **Le zero-shot** de SigLIP 2, sans une seule étiquette (82,3 % avec « a photo of {}. »), dépasse lui aussi TriNet entraîné sur tout ; CLIP fait 67,7 %. Les matrices de confusion (lab, étape G) montrent où ça casse : « trash » pour SigLIP 2 (4 sur 21, et 15 boîtes de conserve classées « trash »), le métal pour CLIP (20 sur 61) ; le nom « trash » ne décrit pas son contenu, les déchets non recyclables. Les descriptions font gagner 8 points à SigLIP 2 et rien à CLIP : le meilleur jeu de phrases dépend du modèle.

</details>

> ✅ **Comment vérifier** — Ta sonde contre `LogisticRegression` de scikit-learn (même problème convexe), tes k plus proches voisins contre `KNeighborsClassifier` avec la métrique cosinus et des poids $\exp(\cos/\tau)$ (les tests de P18.9) ; une représentation aléatoire comme référence basse, un entraînement supervisé comme référence haute ; l'intervalle de chaque précision avant de conclure.

> ⚠️ **Pièges**
> - **Standardiser avec les statistiques de toutes les images** (validation comprise) : une fuite, petite mais réelle (P04).
> - **Choisir $\lambda$, $k$ ou les phrases du zero-shot sur la validation**, puis y lire la précision : optimiste (P16). Le lab choisit $\lambda$ par validation croisée sur les images étiquetées et fixe $k$ et $\tau$ d'avance.
> - **Extraire les features en mode entraînement** : la batch norm normalise alors avec les statistiques du batch, et la représentation d'une image dépend de ses voisines ; toujours `model.eval()` (B1, §201.3).
> - **Des features calculées sous `torch.inference_mode()`** : ce sont des *inference tensors*, que l'autograd refuse de garder pour un calcul de gradient (`RuntimeError: Inference tensors cannot be saved for backward`) ; ton kata en fait une copie (`.clone()`) avant d'entraîner la sonde.
> - **Une seule graine, un seul tirage des 10 %** : à ± 5 points, deux méthodes à 2 points d'écart sont indiscernables.

> 🏭 **En entreprise** — La sonde et les k plus proches voisins sont le **banc d'essai** rapide d'un backbone : quelques minutes pour comparer trois modèles sur ses images, avant un fine-tuning. Un classifieur k-NN est aussi un vrai système de production : un index d'embeddings étiquetés (B4 en construira un), où l'on **ajoute** une classe en ajoutant ses exemples, et où chaque décision s'explique par ses voisins.

---

## §6 · Les modèles de fondation en vision en 2026 ; leurs embeddings pour TriVision

*Exercices : P18.11, P18.12, P18.13 ; lab, étapes G et H.*

**Pourquoi.** Ton SimCLR du lab a vu 1 765 photos pendant 10 minutes. Les méthodes des §1 à §4 donnent leur pleine mesure à l'échelle de centaines de millions d'images et de milliers d'heures de GPU, ce qu'une équipe produit rarement elle-même. Un **modèle de fondation** (*foundation model*, B1, §201.8) est entraîné une fois à cette échelle, sans viser une tâche précise, et publié pour être réutilisé. Le travail de l'ingénieur : **choisir** le bon, vérifier qu'il a le droit de s'en servir, **mesurer** ce qu'il vaut sur ses images.

> 🔗 **Pont** — workbookIA B1, §201.2 : trouver et charger un modèle pré-entraîné, fiches modèles et licences ; §201.8 : DINOv2, CLIP, SigLIP 2, DINOv3 ; §201.9 : taille, latence CPU et choix d'un backbone pour la production ; P11 : mesurer et réduire la latence ; P08 : le Hub de Hugging Face et les révisions figées.

> 💡 **Intuition** — Un modèle de fondation est un dictionnaire déjà écrit : chaque image y a sa « définition », un vecteur. Tu choisis lequel acheter (auto-supervisé ou image-texte, sa taille, sa licence), puis tu entraînes par-dessus une tête minuscule, ou aucune (k plus proches voisins, zero-shot). L'analogie a sa limite : un dictionnaire ne change pas sans prévenir, alors qu'un modèle publié peut être mis à jour ; c'est pourquoi on fige sa **révision** (le hachage du commit sur le Hub), comme dans `embed.py`.

Les deux familles se complètent. Les modèles **auto-supervisés** (DINOv2, DINOv3) décrivent finement la forme et la texture, jusqu'à chaque patch (segmentation, profondeur), mais n'ont pas de texte, donc pas de zero-shot. Les modèles **image-texte** (CLIP, SigLIP 2, Perception Encoder) font du zero-shot et de la recherche par le texte, et servent d'encodeur d'image à la plupart des modèles de langue qui lisent des images. Depuis 2024, des modèles **agglomératifs** sont **distillés** de plusieurs professeurs à la fois (P11), pour cumuler leurs qualités.

> 📖 **Définitions**
> - **Backbone** : l'encodeur réutilisé, sans tête ; **embedding** : son vecteur de sortie pour une image (le token `CLS`, un vecteur de résumé que le ViT ajoute aux patchs, ou la moyenne des patchs, selon le modèle).
> - **Révision** : un commit précis d'un dépôt du Hub ; `snapshot_download(repo, revision=…)` télécharge exactement ces fichiers, même si le dépôt change ensuite.
> - **Modèle à accès contrôlé** (*gated*) : le Hub demande un compte et l'acceptation de la licence avant le téléchargement (DINOv3, par exemple).
> - **Fiche modèle** (*model card*) : le document qui accompagne le modèle : données, usages prévus et exclus, limites, évaluation.
> - **safetensors** : un format de poids qui ne contient que des tableaux de nombres, sans code ; un fichier PyTorch `.bin` est un *pickle*, qui peut exécuter du code au chargement, d'où `torch.load(weights_only=True)`.
> - **`trust_remote_code=True`** : l'option de transformers qui autorise un dépôt à exécuter son propre code Python au chargement, pour une architecture que la bibliothèque ne connaît pas.

Les modèles de fondation en vision les plus utilisés, vérifiés sur leurs publications et sur le Hub le 9 décembre 2026 :

| Modèle (éditeur, date) | Apprentissage | Tailles | Licence des poids | Dans transformers |
|---|---|---|---|---|
| DINOv2 (Meta, avril 2023) | auto-supervisé (DINO + patchs masqués), 142 M d'images | ViT-S/14 (22 M de paramètres) à ViT-g (1,1 G) | Apache-2.0 | oui |
| DINOv3 (Meta, août 2025) | auto-supervisé, 1,7 G d'images ; une loss en plus garde nettes les features de chaque patch | ViT-S/16 (22 M) à ViT-7B, et des ConvNeXt | licence DINOv3 (usage commercial permis), accès contrôlé | oui |
| CLIP (OpenAI, janvier 2021) | image-texte (InfoNCE), 400 M de paires | ViT-B/32 (151 M avec le texte) à ViT-L/14 | MIT (dépôt `openai/CLIP`) ; la fiche réserve le modèle à la recherche | oui |
| SigLIP 2 (Google, février 2025) | image-texte (sigmoïde), plus des losses de légendes et d'auto-distillation ; multilingue | 86 M à 1 G (encodeur d'image, sans sa tête d'agrégation) | Apache-2.0 | oui |
| Perception Encoder (Meta, avril 2025) | image-texte, puis des versions ajustées pour les modèles de langue et pour la géométrie (segmentation, profondeur) | S/16 à G/14 | Apache-2.0 | non (bibliothèque de Meta ; `timm`, une bibliothèque de modèles de vision pour PyTorch, P15) |
| MetaCLIP 2 (Meta, juillet 2025) | image-texte, données du monde entier, plus de 300 langues | ViT-B/32 à ViT-bigG | CC BY-NC 4.0 (pas d'usage commercial) | oui |
| C-RADIOv4 (NVIDIA, janvier 2026) | distillé de SigLIP 2, DINOv3 et SAM 3 (segmentation, sous le tableau) | 412 M et 631 M | NVIDIA Open Model License | code du dépôt (`trust_remote_code`) |
| SigLino (TII, 2026) | distillé de DINOv3 et SigLIP 2 | 30 M à 0,6 G | Apache-2.0 | code du dépôt (`trust_remote_code`) |
| Mistral Multimodal Embed (Mistral AI, 30 novembre 2026) | image, vidéo et texte dans un même espace (contrastif) | 1,24 G | Apache-2.0 | code du dépôt (`trust_remote_code`) |

À côté, des modèles **spécialisés** se servent de ces backbones : SAM 3 (Meta, novembre 2025 ; SAM 3.1 en mars 2026) segmente les objets désignés par un mot, avec l'encodeur de Perception Encoder ; les modèles de langue qui lisent des images (Qwen3-VL, Gemma, Kimi-VL…) prennent souvent un SigLIP ou un SigLIP 2 comme encodeur d'image.

**Un exemple qui tourne.** Le lab (étape G) calcule une fois les embeddings des 2 521 photos de TriVision (les fichiers d'origine, 512 × 384, ramenés à 224 × 224 par le prétraitement de chaque modèle) avec trois modèles du tableau, sur les 2 vCPU de la machine de génération :

```text
dinov2-small: facebook/dinov2-small at revision ed25f3a31f01 (licence Apache-2.0)
22.1 M parameters
2521 images in 129 s (19.6 images/s); one embedding: 384 values
clip-b32: openai/clip-vit-base-patch32 at revision 3d74acf9a28c (licence MIT (openai/CLIP); research use (model card))
151.3 M parameters
2521 images in 94 s (26.9 images/s); one embedding: 512 values
siglip2-base: google/siglip2-base-patch16-224 at revision 75de2d55ec2d (licence Apache-2.0)
375.2 M parameters
2521 images in 438 s (5.8 images/s); one embedding: 768 values
```

Les paramètres ne disent pas tout du coût : CLIP ViT-B/32 a 151 millions de paramètres (dont 63 pour le texte, inutiles ici) et passe pourtant plus vite que DINOv2-small et ses 22 millions. Le coût d'un ViT suit le nombre de **tokens** : des patchs de 32 pixels donnent 49 tokens par image, des patchs de 14 pixels 256. SigLIP 2 base cumule un encodeur d'image de 93 millions de paramètres (tête d'agrégation comprise) et 196 tokens : 174 ms par image sur ce CPU, 3,4 fois plus que DINOv2-small (51 ms) et 4,7 fois plus que CLIP (37 ms). Ce qu'ils valent sur TriVision est dans les mesures de référence du §5, à ouvrir après P18.11.

> 🕰️ **Mise à jour (2026) — les modèles de fondation en vision** — **En 2021 :** CLIP et le premier DINO ouvrent les deux voies ; on pré-entraîne encore surtout de façon supervisée sur ImageNet (B1). · **Aujourd'hui :** DINOv3 (2025) passe à 7 milliards de paramètres et 1,7 milliard d'images sans étiquettes, SigLIP 2 et Perception Encoder dominent l'image-texte, des modèles distillés de plusieurs professeurs les réunissent, et des encodeurs communs à l'image, la vidéo et le texte apparaissent (novembre 2026). · **Faut-il quand même l'apprendre ?** Oui : InfoNCE, le professeur à moyenne mobile et le masquage sont les briques de tous ces modèles, et le §5 sert à choisir entre eux. · *Sources :* [Oquab et coll., DINOv2, arXiv:2304.07193](https://arxiv.org/abs/2304.07193) ; [Siméoni et coll., DINOv3, arXiv:2508.10104](https://arxiv.org/abs/2508.10104) ; [Tschannen et coll., SigLIP 2, arXiv:2502.14786](https://arxiv.org/abs/2502.14786) ; [Bolya et coll., Perception Encoder, arXiv:2504.13181](https://arxiv.org/abs/2504.13181) ; [NVIDIA, C-RADIOv4, arXiv:2601.17237](https://arxiv.org/abs/2601.17237) ; [Mistral Multimodal Embed sur le Hub](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B).

> ✅ **Comment vérifier** — Les labels enregistrés avec les embeddings, dans l'ordre du découpage (`evaluate.py` le vérifie) ; une révision et une licence notées avec chaque fichier d'embeddings ; quelques embeddings recalculés plus tard identiques au millième (même révision, même prétraitement) ; une mesure par sonde et k plus proches voisins sur **tes** images avant tout choix.

> ⚠️ **Pièges**
> - **La licence oubliée** : CC BY-NC interdit l'usage commercial (MetaCLIP 2) ; la licence de DINOv3 et la NVIDIA Open Model License ont leurs propres conditions ; la fiche de CLIP exclut le déploiement. On les lit **avant** de bâtir dessus.
> - **Un prétraitement qui n'est pas celui du modèle** : taille, recadrage central, moyenne et écart-type de normalisation ; on passe par le processeur d'images du modèle (`AutoImageProcessor`). Le recadrage central à 224 × 224 d'une photo 512 × 384 coupe les bords : un objet au bord peut disparaître.
> - **Mélanger les embeddings de deux modèles**, ou de deux révisions d'un même modèle : les espaces ne correspondent pas ; un index d'embeddings se recalcule entièrement quand on change de modèle.
> - **`trust_remote_code=True` sans précaution** : du code inconnu s'exécute sur ta machine ; on ne l'accepte qu'à une révision figée et relue.
> - **Juger sur le classement d'un benchmark** : ImageNet n'est pas TriVision ; une heure de mesure sur ses propres images vaut mieux.

> 🏭 **En entreprise** — Le schéma courant : un modèle de fondation **gelé**, servi une fois par image (P11, P12), dont les embeddings sont **stockés** avec la révision du modèle (P04) ; au-dessus, des têtes légères par tâche (sonde, k plus proches voisins, seuil de zero-shot), réentraînées en secondes. Le choix se fait sur une grille : licence, coût par image en production, précision par sonde sur ses données, taille de l'embedding. Quand la latence compte, on distille le grand modèle en un petit (P11).

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| loss InfoNCE plus haute que prévu, gradient faible | la vue comparée à elle-même | masquer la diagonale (§1) |
| SimCLR apprend, mais la sonde est médiocre | évaluation sur la projection $\mathbf z$ | évaluer la représentation $\mathbf h$, avant la tête (§1) |
| loss SimCLR très basse dès le début | batch norm appelée vue par vue | les $2N$ vues en un seul appel (§1) |
| loss BYOL ou DINO proche de 0, k-NN au hasard | effondrement | professeur EMA, centrage et affûtage ; surveiller l'entropie et les prototypes utilisés (§2) |
| le professeur ne bouge pas | momentum trop proche de 1 pour un entraînement court | $1/(1-m)$ bien plus petit que le nombre de pas (§2) |
| mémoire qui grimpe pendant DINO | EMA hors de `torch.no_grad()` | décorateur `@torch.no_grad()` (§2) |
| poids MAE pré-entraînés inutilisables | ordre des valeurs d'un patch différent | l'ordre de ViTMAE : ligne, colonne, canal (§3) |
| MAE qui recopie les patchs visibles | loss sur tous les patchs | moyenne sur les patchs cachés (§3) |
| zero-shot qui ne prédit jamais une classe | nom de classe ambigu (« divers », « autres ») | description de la classe ; matrice de confusion (§4) |
| zero-shot SigLIP dégradé | remplissage des textes | `padding="max_length", max_length=64` (§4) |
| `RuntimeError: Inference tensors cannot be saved for backward` | features de `inference_mode()` entraînées directement | `.clone()` avant d'entraîner (§5) |
| précision de validation trop belle | réglage ($\lambda$, $k$, phrases) choisi sur la validation | validation croisée sur les images étiquetées (§5) |
| embeddings incohérents d'un jour à l'autre | modèle mis à jour sur le Hub, ou prétraitement différent | révision figée, `AutoImageProcessor` (§6) |

## Auto-évaluation

- [ ] Je sais dire ce qu'est une tâche prétexte, et pourquoi on pré-entraîne sans étiquettes (§1).
- [ ] Je sais écrire InfoNCE, dire sa valeur de départ et l'effet de la température (§1).
- [ ] Je sais expliquer l'effondrement, et ce que font le professeur EMA, le centrage et l'affûtage (§2).
- [ ] Je sais décrire le masquage de MAE, ce qu'il fait gagner, et pourquoi on le fine-tune (§3).
- [ ] Je sais construire un classifieur zero-shot, et dire ce qui distingue la loss de SigLIP de celle de CLIP (§4).
- [ ] Je sais évaluer une représentation sans fuite : sonde par validation croisée, k plus proches voisins, fine-tuning, avec l'intervalle de chaque mesure (§5).
- [ ] Je sais choisir un modèle de fondation : famille, taille, coût, licence, révision figée, mesure sur mes images (§6).

## Pour aller plus loin

- **Contrastif** : [SimCLR, arXiv:2002.05709](https://arxiv.org/abs/2002.05709) ; [InfoNCE (CPC), arXiv:1807.03748](https://arxiv.org/abs/1807.03748) ; [MoCo, arXiv:1911.05722](https://arxiv.org/abs/1911.05722).
- **Sans négatives** : [BYOL, arXiv:2006.07733](https://arxiv.org/abs/2006.07733) ; [DINO, arXiv:2104.14294](https://arxiv.org/abs/2104.14294) ; [DINOv2, arXiv:2304.07193](https://arxiv.org/abs/2304.07193) ; [DINOv3, arXiv:2508.10104](https://arxiv.org/abs/2508.10104).
- **Masqué** : [MAE, arXiv:2111.06377](https://arxiv.org/abs/2111.06377) ; [I-JEPA, arXiv:2301.08243](https://arxiv.org/abs/2301.08243).
- **Image et texte** : [CLIP, arXiv:2103.00020](https://arxiv.org/abs/2103.00020) ; [SigLIP, arXiv:2303.15343](https://arxiv.org/abs/2303.15343) ; [SigLIP 2, arXiv:2502.14786](https://arxiv.org/abs/2502.14786).
- **Une vue d'ensemble** : R. Balestriero et coll., [« A Cookbook of Self-Supervised Learning », arXiv:2304.12210](https://arxiv.org/abs/2304.12210), un guide pratique des méthodes et de leurs réglages.
- **Les données** : [Re-LAION-5B](https://laion.ai/blog/relaion-5b/), l'histoire d'un dataset retiré puis nettoyé.
