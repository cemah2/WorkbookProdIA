# P15 · Du papier au code — fiche de cours

| | |
|---|---|
| **Durée** | 11 h 35 : lecture 2 h 30, questions et lectures de papiers 3 h 10, katas 3 h 40, lab 2 h (sans le calcul de l'étape F, qui tourne seul pendant que tu fais P15.10 à P15.12), entretiens 15 min |
| **Métiers** | AI Research Engineer (le cœur du métier) ; conseillé aux ML Engineers |
| **Quand** | après le **CP6** de workbookIA (la partie VI, ch. 25 à 29, est finie), avant P16 |
| **Prérequis** | workbookIA ch. 6 (§6.8 : la cross-entropy ; §6.9 : la divergence KL), ch. 19 (§19.4.3 : les mini-batches ; §19.8 : warmup et décroissance en cosinus), ch. 20 (§20.4.4 : la batchnorm ; §20.11 : les connexions résiduelles), ch. 23 (§23.11 : la reproductibilité), ch. 24 (§24.4 : les CNN sur CIFAR-10 ; §24.4.6 : l'augmentation de données) ; P05 (§2 : le hasard sous contrôle ; §6 : comparer honnêtement), P07 (§6 : `nn.Module` et `state_dict` de l'intérieur), P08 (§2 et §3 : la boucle d'entraînement, le planning du learning rate, la reprise exacte), PJ2 (la ResNet-18 pré-entraînée de TriVision) |
| **Matériel** | 🖥️ la VM `dev` seule (CPU) ; 🚀 une extension facultative sur Kaggle |

## Ce que tu sauras faire

1. **Trouver** un papier et ses compléments (versions, relectures, code, modèles), puis le **lire** en trois passes (§1).
2. **Traduire** une équation en code : nommer chaque symbole avec sa forme, chercher les détails cachés (notes, annexe, papier cité, code officiel), **tester** contre un cas calculé à la main et contre une implémentation de référence (§2).
3. **Réimplémenter** ResNet-18 depuis le papier et **prouver** qu'elle est identique à celle de torchvision : mêmes clés, même nombre de paramètres, mêmes sorties avec les mêmes poids (§3).
4. **Implémenter** trois astuces d'entraînement d'après leurs papiers — label smoothing, mixup, warmup et cosinus — et les **vérifier** contre PyTorch et torchvision (§4).
5. **Diagnostiquer** une reproduction qui n'atteint pas le chiffre du papier : la liste des écarts typiques et la méthode pour les isoler (§5).
6. **Reproduire** un tableau d'ablation à petite échelle, avec plusieurs graines, et **dire** ce qu'il permet de conclure et ce qu'il ne permet pas (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Un papier se lit en trois passes : 10 minutes pour décider s'il te concerne, une heure pour le comprendre, plusieurs heures pour pouvoir le refaire ; pour un ingénieur de recherche, la troisième passe, c'est du code (§1).
2. On trouve les papiers sur arXiv (les prépublications), OpenReview (les relectures publiques) et Hugging Face Papers (le code et les modèles liés), qui a remplacé Papers with Code en juillet 2025 (§1).
3. Une équation ne dit ni les formes des tenseurs, ni l'axe d'une somme, ni les valeurs par défaut : écris la forme de chaque symbole, cherche le reste dans les notes, l'annexe, le papier cité et le code officiel (§2).
4. Le même nom peut cacher deux formules : le label smoothing de PyTorch répartit ε sur les K classes, celui de *Bag of Tricks* sur les K − 1 autres (§2).
5. Une réimplémentation se prouve : mêmes clés de `state_dict`, même nombre de paramètres, mêmes sorties avec les mêmes poids, en mode `eval` et en mode `train` (§3).
6. Les « FLOPs » de ResNet (1,8 × 10⁹) sont des multiplications-additions ; un compteur moderne en trouve deux fois plus, 3,63 GFLOP (§3).
7. Label smoothing, mixup, warmup et cosinus : quelques lignes chacun, mais des conventions qui diffèrent d'une bibliothèque à l'autre (indice de départ, fin du cosinus, appariement des exemples) (§4).
8. Une reproduction échoue surtout par la recette (données, protocole d'évaluation, planning, valeurs par défaut), rarement par l'architecture ; on isole l'écart en changeant une chose à la fois (§5).
9. À petite échelle, on reproduit le **sens** d'un tableau, pas ses chiffres ; et un écart plus petit que la variation d'une graine à l'autre ne prouve rien (§6).
10. Chaque réimplémentation laisse une trace écrite : la source de chaque ligne (équation, page, note), la liste des écarts au papier, et le test qui prouve l'équivalence (§2, §5).

Le chemin de ce module :

```mermaid
flowchart LR
  A["trouver<br>arXiv, OpenReview,<br>HF Papers"] --> B["lire<br>3 passes"]
  B --> C["traduire<br>équation → code<br>(formes, détails cachés)"]
  C --> D["vérifier<br>oracle : torchvision,<br>PyTorch, calcul à la main"]
  D --> E["reproduire<br>à petite échelle<br>(tableau d'ablation)"]
  E --> F["rapport<br>écarts, bruit,<br>verdict"]
  F -.->|"écart inexpliqué"| C
```

---

## §1 · Trouver et lire un papier

*Exercices : P15.1, P15.2, P15.16.*

**Pourquoi.** Une méthode nouvelle paraît ; ton équipe se demande si elle améliorerait votre modèle. Il faut décider vite si le papier vaut la peine, le comprendre assez pour l'implémenter, puis vérifier qu'on obtient bien ce qu'il annonce. Un ingénieur de recherche passe une bonne partie de son temps à cela : c'est le métier que prépare la phase 5 du workbook.

> 💡 **Intuition** — Lire un papier, c'est visiter une maison à vendre. D'abord le tour depuis la rue (est-ce le bon quartier, la bonne taille ?), puis la visite pièce par pièce, enfin l'expert avec ses outils, qui ouvre les murs. L'analogie s'arrête là : une maison montre tout ce qu'elle a, un papier peut omettre un détail décisif ; l'outil de l'expert, ici, c'est ton code.

> 📖 **Définitions**
> - **Papier** (*paper*) : un article de recherche ; en apprentissage automatique, 8 à 10 pages plus les références et une **annexe** (*appendix*, ou *supplementary material*), où vont les détails : hyperparamètres, preuves, résultats complémentaires.
> - **Relecture par les pairs** (*peer review*) : avant d'être accepté à une conférence, un papier est lu et noté par trois ou quatre chercheurs anonymes. Les grandes **conférences** du domaine : NeurIPS, ICML et ICLR (apprentissage), CVPR, ICCV et ECCV (vision), ACL et EMNLP (langue). En apprentissage automatique, la conférence compte plus que la revue.
> - **Prépublication** (*preprint*) : un papier mis en ligne par ses auteurs, sans relecture. **arXiv** (arxiv.org, prononcé « archive ») est le serveur de prépublications du domaine ; chaque papier y a un **identifiant** `AAMM.NNNNN` (année, mois, numéro : `1512.03385` est ResNet, déposé en décembre 2015) et des **versions** `v1`, `v2`… que les auteurs ajoutent quand ils corrigent leur texte.
> - **OpenReview** (openreview.net) : la plateforme de relecture d'ICLR, de NeurIPS et d'autres conférences. Pour ICLR, les relectures, les réponses des auteurs et la décision y sont **publiques**, même pour les papiers refusés ; NeurIPS ne publie que celles des papiers acceptés.
> - **Hugging Face Papers** (huggingface.co/papers) : une page par papier d'arXiv (`huggingface.co/papers/<identifiant>`) avec les modèles, datasets et démos qui le citent, une discussion, un résumé produit par un modèle de langue ; plus une sélection quotidienne (*Daily Papers*) et une page des papiers en vogue (*Trending Papers*).
> - **Ablation** : une expérience qui retire (ou ajoute) **un** composant à la fois pour mesurer ce qu'il apporte ; un **tableau d'ablation** en présente les résultats ligne par ligne.
> - Les jeux de données et les mesures que citent les papiers de ce module : **ImageNet** (ILSVRC 2012 : 1,28 million d'images d'entraînement, 50 000 de validation, 1 000 classes), la référence de la vision ; **CIFAR-10**, 60 000 petites images 32×32 de 10 classes (sa fiche est au lab, étape C) ; la **précision top-1**, la part d'images dont la classe la plus probable est la bonne (**top-5** : la bonne classe est parmi les cinq premières), et l'**erreur top-1**, 100 % moins la précision.
> - **torchvision** : la bibliothèque de vision de PyTorch (architectures, poids pré-entraînés, transformations d'images), déjà utilisée en P08 et PJ2 ; elle sert ici d'implémentation de référence.

**L'anatomie d'un papier.** Presque tous suivent le même plan, et chaque partie répond à une question :

| partie | ce qu'elle dit | ce que tu y cherches |
|---|---|---|
| titre, résumé (*abstract*) | le problème, l'idée, le chiffre phare | est-ce mon problème ? |
| introduction | le contexte et, à la fin, la **liste des contributions** | ce que le papier prétend apporter, en trois ou quatre points |
| travaux liés (*related work*) | ce qui existait | les papiers à lire avant, ceux qui font pareil |
| méthode | l'idée, les équations, l'architecture | ce qu'il faut coder |
| expériences | données, protocole, résultats, **ablations** | les chiffres à reproduire, et dans quelles conditions |
| conclusion, limites | ce qui reste ouvert | ce que les auteurs avouent ne pas savoir |
| références, annexe | les sources, les détails | les hyperparamètres « cachés » (§2) |

**La lecture en trois passes.** La méthode de S. Keshav (*How to Read a Paper*, 2007), que tout le monde recommande :

1. **Première passe, 5 à 10 minutes** : titre, résumé, introduction, titres des sections, conclusion, coup d'œil aux références. À la fin, tu sais répondre aux « cinq C » : *Category* (quel genre de papier : une méthode, une analyse, un benchmark ?), *Context* (à quels papiers il se rattache), *Correctness* (ses hypothèses semblent-elles valides ?), *Contributions* (ce qu'il apporte), *Clarity* (est-il bien écrit ?). Souvent, la lecture s'arrête là.
2. **Deuxième passe, jusqu'à une heure** : tout le texte, sans les preuves ; regarde chaque figure et chaque tableau (que montrent les axes ? y a-t-il des barres d'erreur ?) ; note les références à lire. À la fin, tu peux résumer le papier à un collègue, preuves à l'appui.
3. **Troisième passe, plusieurs heures** (quatre ou cinq pour un débutant, selon Keshav) : refaire le travail « en pensée », en questionnant chaque hypothèse. Pour toi, elle s'écrit en code : la réimplémentation des §2 et §3.

**Un exemple qui tourne : interroger arXiv et Hugging Face Papers.** Les deux sites ont une API (une adresse qui rend des données au lieu d'une page) :

```bash
curl -s "https://export.arxiv.org/api/query?id_list=1512.03385" | grep -E "<title>|<published>|<id>http|comment"
curl -s "https://huggingface.co/api/papers/1512.03385" | python -m json.tool | grep -E '"(title|publishedAt|upvotes|numTotalModels|ai_summary_model)"'
```

`curl -s` télécharge l'adresse sans afficher de barre de progression ; `grep -E` garde les lignes qui contiennent l'un des motifs séparés par `|` ; `python -m json.tool` met en forme du JSON (une ligne par champ). **Résultat** (9 décembre 2026, machine de génération ; sans les deux premières lignes, qui décrivent la requête elle-même) :

```text
    <id>http://arxiv.org/abs/1512.03385v1</id>
    <title>Deep Residual Learning for Image Recognition</title>
    <published>2015-12-10T19:51:55Z</published>
    <arxiv:comment>Tech report</arxiv:comment>
    "publishedAt": "2015-12-10T19:51:55.000Z",
    "title": "Deep Residual Learning for Image Recognition",
    "upvotes": 18,
    "ai_summary_model": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "numTotalModels": 440,
```

Le papier ResNet n'a qu'une version sur arXiv (`v1`), un « rapport technique » ; il a été publié ensuite à CVPR 2016. Sur Hugging Face, 440 modèles le citent, et son résumé automatique a été écrit par un modèle de langue (Qwen 2.5 Coder) : utile pour trier, jamais pour citer.

> ✅ **Comment vérifier** — Après la première passe, écris les cinq C en cinq lignes ; après la deuxième, un résumé de dix lignes avec les deux ou trois chiffres que tu voudrais reproduire et leurs conditions (données, protocole, nombre d'epochs). Si tu n'y arrives pas, relis la partie qui bloque, ou lis d'abord un papier cité. La feuille `06_mes_reponses.md` donne un modèle de fiche de lecture.

> ⚠️ **Pièges**
> - **Lire la mauvaise version** : la `v1` et la `v2` d'un papier peuvent différer (un tableau corrigé, une annexe ajoutée). Note toujours la version que tu cites (`arXiv:1710.09412v2`) ; la page `abs` d'arXiv donne l'historique (`[v1] Wed, 25 Oct 2017 … [v2] Fri, 27 Apr 2018`) et, souvent, un mot sur ce qui a changé ; pour mixup, le champ *Comments* de la `v2` dit notamment « add ablation studies » : une version qui ajoute des expériences entières.
> - **Prendre une prépublication pour un résultat relu** : arXiv n'est pas relu. Regarde si le papier a été accepté quelque part (la page `abs`, le champ *Comments* ; OpenReview pour ICLR).
> - **Croire le chiffre du résumé sans ses conditions** : un « 79,29 % » dépend des données, de la taille d'image, du protocole d'évaluation (une ou dix vues de chaque image, §5). Le chiffre seul ne se compare à rien.
> - **Confondre popularité et qualité** : *Trending Papers* classe par l'attention reçue, pas par la solidité.

> 🕰️ **Mise à jour (juillet 2025)** — **Papers with Code**, le site qui reliait papiers, code et classements (*leaderboards*), a été fermé par Meta les 24 et 25 juillet 2025 ; son adresse redirige vers *Trending Papers* de Hugging Face (vérifié le 9 décembre 2026 : `paperswithcode.com` répond par une redirection vers `huggingface.co/papers/trending`). Les classements par tâche ont disparu avec lui ; les données historiques restent publiques sur GitHub.

> 🏭 **En entreprise** — Les équipes de recherche tiennent un **club de lecture** (*reading group*) : chaque semaine, quelqu'un présente un papier en 20 minutes, avec les cinq C et un avis : vaut-il une reproduction ? Avant d'investir, on vérifie trois choses : le **code officiel** existe-t-il, et sous quelle licence (le code de mixup est sous CC-BY-NC, une licence qui **interdit l'usage commercial** : on peut s'en inspirer, pas le copier dans un produit) ; les **poids** sont-ils publiés ; les **relectures** (OpenReview) signalent-elles une faiblesse. Un recruteur en R&D te demandera « parle-moi d'un papier que tu as lu récemment » (P15.16).

---

## §2 · Traduire une équation en code

*Exercices : P15.3, P15.7, P15.10.*

**Pourquoi.** Une équation est un code très compact, écrit pour un lecteur humain qui devine le reste. Elle ne dit pas la forme des tenseurs, ni sur quel axe porte une somme, ni si la loss est une somme ou une moyenne, ni la valeur d'un ε de stabilité (un petit nombre, comme 10⁻⁵, ajouté à un dénominateur pour ne jamais diviser par zéro). Une traduction littérale tourne souvent sans erreur… et calcule autre chose.

> 💡 **Intuition** — Une recette écrite par un chef pour d'autres chefs : « une pincée de sel », « cuire jusqu'à coloration ». Un cuisinier débutant doit retrouver ce qui va sans dire, en regardant d'autres recettes du même chef ou en goûtant le plat original. L'analogie s'arrête là : en code, on peut **goûter exactement** : comparer ses sorties à celles d'une implémentation de référence, à 10⁻⁶ près.

> 📖 **Définitions**
> - **Notations** courantes : $x$ (minuscule) un nombre, $\mathbf{x}$ (minuscule grasse) un vecteur, $\mathbf{W}$ (majuscule) une matrice ; $x_i$ l'élément d'indice $i$ ; $\sum_k$ une somme sur l'indice $k$ ; $\odot$ un produit élément par élément ; $\log$ le logarithme **népérien** (base $e$, `torch.log`) ; $\delta_{k,y}$ (delta de Kronecker) vaut 1 si $k = y$ et 0 sinon : c'est le vecteur **one-hot** de la classe $y$.
> - **Logits** : les sorties brutes d'un classifieur, un nombre réel par classe ; la **softmax** les change en probabilités, $p_k = e^{z_k} / \sum_j e^{z_j}$, et le **log-softmax** donne directement $\log p_k$ (workbookIA §6.8).
> - **Forme** (*shape*) d'un tenseur : la liste de ses dimensions, par exemple `(N, K)` pour N exemples et K classes, `(N, C, H, W)` pour N images de C canaux, H lignes et W colonnes (P07 §1).
> - **Implémentation de référence**, ou **oracle** : une implémentation dont on est sûr (celle des auteurs, de PyTorch, de torchvision), à laquelle on compare la sienne, sortie par sortie.

**La méthode en cinq étapes.**

1. **Lister les symboles**, chacun avec sa forme et son type : $\mathbf{z}$ les logits, `(N, K)`, float ; $y$ les classes, `(N,)`, entiers ; $\varepsilon$ un nombre.
2. **Chercher toutes les définitions** : le texte autour de l'équation, puis les **notes de bas de page**, l'**annexe**, le **papier cité** (« as in [13] » renvoie ailleurs la moitié de l'information) et le **code officiel**, s'il existe.
3. **Écrire le code** avec la forme de chaque tenseur en commentaire (`# (N, K)`), et le numéro de l'équation à côté de la ligne qui la calcule.
4. **Tester sur un cas calculé à la main**, assez petit pour le faire sur papier (K = 4, ε = 0,1).
5. **Comparer à un oracle** quand il en existe un, et à l'autograd pour les gradients (P07 §4 : `gradcheck`, qui compare le gradient calculé à une estimation par petites différences).

**Un exemple qui tourne : deux « label smoothing ».** Le label smoothing (§4) remplace la cible one-hot par une cible adoucie. Deux papiers, deux formules :

- Szegedy et coll. 2015, *Rethinking the Inception Architecture for Computer Vision* (`arXiv:1512.00567`, le papier d'**Inception v3**, un réseau de vision de Google), §7, la formule d'origine : $q'_k = (1 - \varepsilon)\,\delta_{k,y} + \varepsilon / K$ : la masse ε est répartie sur **les K classes**, y compris la bonne ;
- T. He et coll. 2019, *Bag of Tricks for Image Classification with Convolutional Neural Networks* (`arXiv:1812.01187`, que le §4 étudie en détail), équation 4 : $q_i = 1 - \varepsilon$ si $i = y$, et $\varepsilon / (K - 1)$ sinon : ε est réparti sur **les K − 1 autres**.

```python
import torch, torch.nn.functional as F

K, eps, y = 10, 0.1, torch.tensor([3])
q_torch = (1 - eps) * F.one_hot(y, K) + eps / K  # Szegedy, (1, K)
q_bag = torch.full((1, K), eps / (K - 1))
q_bag[0, 3] = 1 - eps  # Bag of Tricks (4)
torch.manual_seed(0)
z = torch.randn(1, K)  # logits, (1, K)
ce = lambda q: -(q * F.log_softmax(z, dim=1)).sum().item()  # cross-entropy, -Σ q log p
print(q_torch[0, :5].tolist(), q_bag[0, :5].tolist())
print(ce(q_torch), F.cross_entropy(z, y, label_smoothing=eps).item(), ce(q_bag))
```

**Résultat** (machine de génération, arrondi) :

```text
[0.01, 0.01, 0.01, 0.91, 0.01]  [0.0111, 0.0111, 0.0111, 0.9, 0.0111]
2.068439  2.068439  2.077785
```

La bonne classe vaut 0,91 dans un cas, 0,90 dans l'autre. `F.cross_entropy(..., label_smoothing=0.1)` de PyTorch suit Szegedy (2,068439, au chiffre près) ; la formule de *Bag of Tricks* donne une autre loss (2,077785). L'écart est petit ici, mais c'est un autre hyperparamètre : un ε de 0,1 « à la Bag of Tricks » correspond à un ε de 0,1 × K/(K − 1) ≈ 0,111 « à la PyTorch » pour K = 10. Les deux sont « du label smoothing à 0,1 ».

**Où se cachent les détails.** Quatre endroits, du plus visible au moins visible :

| où | exemple réel |
|---|---|
| une note de bas de page | ResNet, note 5 : avec un learning rate de 0,1, la ResNet-110 sur CIFAR-10 ne commence à converger qu'après plusieurs epochs ; d'où, au §4.2 du papier, un **warmup** (un learning rate réduit au début de l'entraînement, ici 0,01 ; voir le §4 de cette fiche) |
| l'annexe | ConvNeXt (Liu et coll. 2022, *A ConvNet for the 2020s*, `arXiv:2201.03545`, un réseau convolutif modernisé) : le texte cite « Mixup, Cutmix, RandAugment… Label Smoothing » (des augmentations et régularisations, §4 et P15.10) ; les valeurs (0,8, 1,0, 0,1…) ne sont que dans le tableau 5 de l'annexe A.1 (P15.10) |
| le papier cité | ResNet, §3.4 : « We initialize the weights as in [13] » ; [13] décrit deux variantes (la variance calculée sur les entrées ou sur les sorties d'une couche) ; torchvision a choisi la seconde (§3) |
| le code officiel | mixup : le code de la figure 1 du papier mélange deux chargeurs de données différents ; le dépôt officiel mélange chaque batch avec une **permutation de lui-même** ; torchvision, avec le batch **décalé d'un cran** (§4) |

> ✅ **Comment vérifier** — Un test par étape : la forme de chaque sortie (`assert out.shape == (N, K)`), un cas calculé à la main, l'égalité avec l'oracle à 10⁻⁶ près (`torch.allclose`), et les gradients (P15.7 compare aussi les gradients à ceux de PyTorch).

> ⚠️ **Pièges**
> - **Le mauvais axe** : `F.softmax(z, dim=0)` sur des logits `(N, K)` normalise sur les exemples, pas sur les classes ; aucune erreur, des probabilités fausses. Remède : toujours écrire `dim=1` (ou `dim=-1`) et tester que chaque ligne somme à 1.
> - **Somme ou moyenne** : la plupart des papiers écrivent la loss d'**un** exemple ; PyTorch rend la **moyenne** du batch (`reduction="mean"`). Une somme multiplie les gradients par N, et le bon learning rate change d'autant.
> - **Le log naïf** : `torch.log(torch.softmax(z, 1))` donne `-inf`, puis `nan`, dès qu'un logit dépasse quelques centaines ; `F.log_softmax` calcule $z - \log\sum e^{z}$ sans débordement (P15.7 le teste avec des logits de ±1000).
> - **Deux formes qui ne s'additionnent pas** : `x + fx` avec `x` de forme `(1, 64, 56, 56)` et `fx` de forme `(1, 128, 28, 28)` lève `RuntimeError: The size of tensor a (56) must match the size of tensor b (28) at non-singleton dimension 3` : PyTorch compare les dimensions en partant de la dernière. C'est l'erreur typique d'un raccourci résiduel sans projection (§3).
> - **« Batch » n'a pas toujours le même sens** : dans Goyal et coll. 2017 (*Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*, `arXiv:1706.02677`), le batch de 256 est réparti sur 8 GPU, 32 images chacun, et la batchnorm calcule ses statistiques sur 32 images, pas 256.

> 🏭 **En entreprise** — On garde un fichier `NOTES_REPRODUCTION.md` à côté du code : pour chaque choix, la source (« éq. 4, p. 5 », « annexe A.1 », « code officiel, train.py, ligne 132 ») ou la mention « non précisé, choisi : … ». Dans le code, un commentaire `# eq. (1) of arXiv:1812.01187` à côté de la ligne. Quand un collègue demande « pourquoi 0,1 ? », la réponse est écrite.

---

## §3 · Réimplémenter ResNet depuis le papier, et le prouver

*Exercices : P15.2, P15.4, P15.5, P15.6, P15.13 (étape B).*

**Pourquoi.** ResNet (He, Zhang, Ren et Sun, 2015) est le papier idéal pour apprendre le métier : l'architecture tient dans un tableau, elle est partout (la ResNet-18 de TriVision, dans PJ2, en est une), et torchvision en fournit une implémentation de référence avec des poids entraînés. Tu peux donc **prouver** que ta version est la même, au lieu de l'espérer.

> 💡 **Intuition** — Monter une maquette d'après la notice (le tableau 1 du papier), puis la comparer pièce par pièce à la maquette exposée en vitrine (torchvision). L'analogie s'arrête là : la notice ne donne pas le **nom** des pièces ; or, pour échanger des poids avec torchvision, ta maquette doit nommer chaque pièce exactement comme la sienne.

> 🔗 **Pont** — workbookIA ch. 20, §20.11 : le bloc résiduel $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ et ce qu'il fait au gradient ; ch. 24, §24.6.2 : un bloc résiduel écrit avec l'API fonctionnelle (la figure `bloc_residuel.png`), l'exercice 📄 24.10, où tu as déjà lu le papier ResNet, et §24.4 : tes CNN sur CIFAR-10 ; ch. 20, §20.4.4 : la batchnorm, ses deux modes (`train` : statistiques du batch ; `eval` : moyennes mobiles).

> 📖 **Définitions** (papier, §3 et tableau 1)
> - **Bloc résiduel** : $\mathbf{y} = F(\mathbf{x}, \{W_i\}) + \mathbf{x}$ (équation 1), où $F$ est la **branche** (deux convolutions 3×3 dans un **bloc de base**, *BasicBlock*) et $\mathbf{x}$ passe par le **raccourci** (*shortcut*). La ReLU vient **après** l'addition.
> - **Projection** : quand $F(\mathbf{x})$ n'a pas la forme de $\mathbf{x}$ (plus de canaux, image deux fois plus petite), le raccourci devient $W_s \mathbf{x}$ (équation 2). Deux options au §3.3 : **(A)** l'identité, en sous-échantillonnant et en complétant les nouveaux canaux par des zéros (aucun paramètre) ; **(B)** une convolution 1×1 de stride 2 quand la forme change, l'identité sinon. Le §4.1 en ajoute une troisième, **(C)** : des projections partout (tableau 3).
> - **Stride** : le pas d'une convolution ; un stride de 2 divise la hauteur et la largeur par 2. **Padding** : les pixels nuls ajoutés autour de l'image pour garder sa taille.
> - **Étage** (*stage*) : une suite de blocs qui travaillent à la même taille d'image ; ResNet-18 en a quatre (64, 128, 256 et 512 canaux), de deux blocs chacun ; le premier bloc des étages 2 à 4 a un stride de 2.
> - **Initialisation de He** (ou de Kaiming) : des poids tirés d'une loi normale de variance $2/n$, où $n$ est le nombre d'entrées d'un neurone (*fan_in* : canaux d'entrée × 3 × 3) ou de sorties (*fan_out* : canaux de sortie × 3 × 3). Avec *fan_in*, la variance des activations reste constante d'une couche ReLU à l'autre en passe avant ; avec *fan_out*, celle des gradients en passe arrière.

**Du tableau au code.** Le tableau 1 du papier, colonne « 18-layer », se lit de haut en bas. Les premières couches, avant le premier bloc (conv1, sa batchnorm, la ReLU et la max pooling), forment la **tige** (*stem*) : elle réduit l'image de 224×224 à 56×56.

| couche | taille de sortie (entrée 224×224) | ce que dit le tableau | en PyTorch (noms de torchvision) |
|---|---|---|---|
| conv1 | 112×112 | 7×7, 64, stride 2 | `conv1` (padding 3, sans biais), `bn1`, ReLU |
| conv2_x | 56×56 | max pool 3×3, stride 2 ; [3×3, 64 ; 3×3, 64] × 2 | `maxpool` (padding 1), `layer1` : 2 `BasicBlock` |
| conv3_x | 28×28 | [3×3, 128 ; 3×3, 128] × 2 | `layer2` : 2 blocs, le premier de stride 2 |
| conv4_x | 14×14 | [3×3, 256 ; 3×3, 256] × 2 | `layer3` |
| conv5_x | 7×7 | [3×3, 512 ; 3×3, 512] × 2 | `layer4` |
| | 1×1 | average pool, 1000-d fc, softmax | `avgpool`, `fc` (la softmax est dans la loss) |

Ce que le tableau ne dit pas, et où le trouver : la batchnorm **après chaque convolution et avant l'activation**, et l'absence de dropout (§3.4) ; le padding (déduit des tailles : 224 → 112 avec un noyau 7×7 et un stride 2 exige un padding de 3) ; l'option de raccourci (A pour le tableau 2 et la figure 4 ; A, B ou C au tableau 3 ; **torchvision a choisi B**) ; le **biais** des convolutions (inutile : la batchnorm qui suit a son propre décalage) ; les noms des modules (ceux de torchvision, pour échanger les poids).

**Un exemple qui tourne : compter les paramètres à la main.** Une convolution 3×3 de 64 vers 64 canaux, sans biais, a 64 × 64 × 3 × 3 = 36 864 poids ; une batchnorm de 64 canaux a 64 poids (γ) et 64 décalages (β). Un `BasicBlock(64, 64)` : 2 × 36 864 + 2 × 128 = **73 984** paramètres. Le décompte par étage de la ResNet-18 de torchvision (machine de génération) :

```text
conv1         9,408
bn1             128
layer1      147,968        # 2 × 73 984
layer2      525,568        # dont la projection 1×1 : 64 × 128 + 2 × 128
layer3    2,099,712
layer4    8,393,728        # les trois quarts du réseau
fc          513,000        # 512 × 1000 + 1000
total 11,689,512
```

Les « moyennes mobiles » de la batchnorm (`running_mean`, `running_var`) ne sont pas des paramètres (on ne les entraîne pas par le gradient) : ce sont des **buffers**, présents dans le `state_dict` mais pas dans `model.parameters()` (P07 §6).

**Les FLOPs : la même mesure, deux unités.** Un **FLOP** (*floating-point operation*) est une opération sur des nombres à virgule (P09 §6) ; un GFLOP en vaut 10⁹. Attention à l'écriture « GFLOPS » : selon les sources, le S final désigne un pluriel (un nombre d'opérations) ou « par seconde » (un débit). Le tableau 1 annonce « 1.8×10⁹ » FLOPs pour la ResNet-18, et le texte précise (§3.3) que ses FLOPs sont des **multiplications-additions** (*multiply-adds*). Un compteur moderne compte une multiplication **et** une addition : deux opérations. Mesuré dans le lab (étape B) avec `torch.utils.flop_counter.FlopCounterMode` : **3,63 GFLOP** par image 224×224 ; la fiche du modèle de torchvision annonce 1,814 « GFLOPS » (des multiplications-additions, comme le papier). Avant de comparer deux chiffres de FLOPs, demande-toi toujours lequel des deux comptes chaque source utilise.

**La preuve en quatre tests** (P15.4 et P15.5 les automatisent) :

1. **Mêmes clés et mêmes formes** : `model.state_dict()` (le dictionnaire « nom → tenseur » de tous les paramètres et buffers d'un modèle, P07 §6) contient exactement les clés de torchvision (`layer2.0.downsample.0.weight`…), avec les mêmes formes.
2. **Même nombre de paramètres** : 11 689 512 pour 1 000 classes.
3. **Mêmes sorties avec les mêmes poids** : `mine.load_state_dict(tv.state_dict(), strict=True)`, puis la même entrée dans les deux, en mode `eval` **et** en mode `train` (la batchnorm se comporte différemment). Les tests donnent d'abord à chaque batchnorm des statistiques aléatoires : avec les valeurs initiales (moyenne 0, variance 1, γ = 1, β = 0), une batchnorm mal placée en mode `eval` passerait presque inaperçue.
4. **Les vrais poids** : le lab charge les poids ImageNet de torchvision dans ta ResNet-18. Mesuré à la génération : écart maximal des logits entre ta version (la référence) et torchvision : **0** ; même classe prédite pour 16 images sur 16.

> ✅ **Comment vérifier** — `python -m pytest modules/P15_papier_code/tests/test_resnet.py -q`, puis `python check_resnet18.py` dans le lab : `parameters: yours 11,689,512, torchvision 11,689,512` et `max |yours - torchvision| = 0` (ou un nombre de l'ordre de 10⁻⁶ : les mêmes opérations dans un autre ordre arrondissent un peu différemment).

> ⚠️ **Pièges**
> - **Un nom différent** : appeler la projection `shortcut` au lieu de `downsample`. Le chargement échoue, et le message liste ce qui manque et ce qui est en trop : `Error(s) in loading state_dict for ResNet: Missing key(s) in state_dict: "layer2.0.shortcut.0.weight", … Unexpected key(s) in state_dict: "layer2.0.downsample.0.weight", …` (*missing* : ce que ton modèle attend et ne trouve pas ; *unexpected* : ce que le fichier contient en plus). Remède : copier les noms de torchvision, ou écrire une table de correspondance des clés (P13 §5).
> - **`strict=False` pour « faire passer »** : le chargement réussit, les clés qui ne correspondent pas gardent leurs poids aléatoires, et le modèle prédit n'importe quoi. Remède : `strict=True` toujours ; `strict=False` seulement pour remplacer volontairement une tête, en vérifiant la liste renvoyée (`missing_keys`, `unexpected_keys`).
> - **La ReLU avant l'addition** : `relu(bn2(conv2(…))) + x` au lieu de `relu(bn2(conv2(…)) + x)`. Même nombre de paramètres, mêmes clés : seul le test de sortie le voit.
> - **Un biais oublié** : `nn.Conv2d(…)` a un biais par défaut ; avec, la ResNet-18 compte 4 800 paramètres de trop (un par canal de sortie de ses 20 convolutions), et le chargement strict échoue : `Missing key(s) in state_dict: "conv1.bias", "layer1.0.conv1.bias", …` (ton modèle attend des biais que les poids de torchvision n'ont pas).
> - **La ResNet-50 de torchvision n'est pas celle du papier** : son bloc *Bottleneck* (le bloc des ResNet de 50 couches et plus : une convolution 1×1 qui réduit les canaux, une 3×3, une 1×1 qui les rétablit) place le stride 2 sur la convolution 3×3 au lieu de la première 1×1 ; c'est la variante « ResNet V1.5 », un peu plus précise et un peu plus lente (la documentation de torchvision le dit). La ResNet-18 n'est pas concernée : son bloc de base n'a pas de 1×1 dans la branche.

> 🏭 **En entreprise** — Un portage de modèle (d'un framework à un autre, d'un dépôt de recherche à votre code) se livre avec ses **tests de parité** : mêmes sorties que l'original à une tolérance écrite, sur des entrées fixées et versionnées (*golden tests*, P11 §2, P13 §5). Les poids pré-entraînés se chargent avec `torch.load(…, weights_only=True)` (P08 §3 : seuls des tenseurs sont relus, aucun code caché dans le fichier ne s'exécute), depuis un fichier dont on a vérifié l'**empreinte** SHA-256 (P05 §3 : 64 caractères calculés sur le contenu du fichier, qui changent si un seul octet change) : le lab le fait.

---

## §4 · Trois astuces d'entraînement, d'après leurs papiers

*Exercices : P15.3, P15.7, P15.8, P15.9, P15.12, P15.15.*

**Pourquoi.** *Bag of Tricks for Image Classification* (He, Zhang, Zhang, Zhang, Xie et Li, 2019) fait passer une ResNet-50 de 75,3 % à 79,29 % de précision top-1 sur ImageNet, en empilant des astuces d'entraînement et quelques retouches mineures de l'architecture (la ResNet-50-D) ; la dernière ligne ajoute même de la distillation. Trois d'entre elles sont devenues la norme : le label smoothing, mixup, et le couple warmup + cosinus. Chacune tient en quelques lignes ; chacune a ses conventions.

> 🔗 **Pont** — workbookIA ch. 6, §6.8 et §6.9 : la cross-entropy $-\sum_k q_k \log p_k$ et la divergence KL ; ch. 9 (🕰️ « la régularisation des réseaux ») : le label smoothing en une phrase ; ch. 19, §19.8 : warmup et décroissance en cosinus, et ta fonction `cosine_lr` ; ch. 24, §24.4.6 : l'augmentation de données.

### Le label smoothing

**Pourquoi.** Avec une cible one-hot, la cross-entropy n'est nulle que si la probabilité de la bonne classe vaut exactement 1, donc si son logit est **infiniment** plus grand que les autres. Le réseau pousse ses logits sans fin, devient trop sûr de lui, et généralise moins bien.

> 💡 **Intuition** — Dire au modèle « sois sûr à 91 %, pas à 100 % ». L'analogie s'arrête là : ce n'est pas une incertitude sur les étiquettes (elles restent justes), c'est une borne sur la confiance que l'on récompense.

> 📖 **Définition** — Avec K classes et un paramètre ε (souvent 0,1), la cible devient $q_k = (1 - \varepsilon)\,\delta_{k,y} + \varepsilon / K$, et la loss $\ell = -\sum_k q_k \log p_k = (1 - \varepsilon)\,(-\log p_y) + \varepsilon \cdot \frac{1}{K}\sum_k (-\log p_k)$ : un mélange de la cross-entropy habituelle et d'une cross-entropy contre la loi uniforme. Le gradient par rapport au logit $z_k$ est $p_k - q_k$ : il s'annule quand $p = q$, à une confiance finie.

**Exemple** : le §2 l'a calculé (cible 0,91 / 0,01 pour K = 10, ε = 0,1, loss égale à celle de `F.cross_entropy(…, label_smoothing=0.1)`). Le kata P15.7 l'écrit avec `F.log_softmax`, gère `ignore_index` (les exemples à ignorer, comme les pixels non étiquetés quand on classe chaque pixel d'une image, la **segmentation**) et les trois réductions.

> ⚠️ **Pièges** — Deux conventions (§2). Avec `ignore_index`, la moyenne se fait sur les exemples **gardés** (P15.7). Le label smoothing améliore souvent la **calibration** d'un modèle (des probabilités qui correspondent aux fréquences réelles : parmi les prédictions données à 80 %, environ 80 % sont justes), mais un professeur entraîné avec lui transmet moins bien sa connaissance par **distillation** (entraîner un petit modèle, l'élève, à imiter les probabilités d'un grand, le professeur ; P11 §4) : Müller, Kornblith et Hinton, *When Does Label Smoothing Help?* (2019).

### Mixup

**Pourquoi.** Un réseau peut apprendre par cœur ses exemples d'entraînement (il en a la capacité) et se comporter de façon erratique **entre** eux. Mixup (Zhang, Cissé, Dauphin et Lopez-Paz, ICLR 2018) l'entraîne aussi sur des points intermédiaires.

> 💡 **Intuition** — Superposer deux diapositives : 70 % d'un chat, 30 % d'un bateau, et demander « 70 % chat, 30 % bateau ». L'analogie s'arrête là : l'image mélangée ne ressemble à rien de réel ; on n'apprend pas au réseau des images plausibles, on lui apprend à varier **linéairement** entre deux exemples.

> 📖 **Définition** (*Bag of Tricks*, équations 7 et 8) — On tire $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$, un nombre entre 0 et 1, et on forme $\hat{x} = \lambda x_i + (1 - \lambda) x_j$, $\hat{y} = \lambda y_i + (1 - \lambda) y_j$ (les $y$ en one-hot). Avec α petit (0,2), la loi Beta(0,2 ; 0,2) a une forme de U : deux fois sur trois, λ est inférieur à 0,1 ou supérieur à 0,9, et la plupart des images restent presque intactes. Avec α = 1, λ est uniforme.

**Les deux détails qui ne sont pas dans l'équation.** *Qui avec qui ?* Le code officiel mélange chaque batch avec une permutation aléatoire de lui-même (`index = torch.randperm(batch_size)`) ; `torchvision.transforms.v2.MixUp` le mélange avec lui-même **décalé d'un cran** (l'exemple i avec l'exemple i − 1). *Comment calculer la loss ?* Inutile de construire les cibles mélangées : la cross-entropy étant linéaire en la cible, $\ell(\hat{y}) = \lambda\,\ell(y_i) + (1 - \lambda)\,\ell(y_j)$ ; le code officiel calcule ainsi deux cross-entropies et les mélange. Ce que rend torchvision pour 4 images de classes 0, 1, 2, 3 :

```python
import torch
from torchvision.transforms import v2

torch.manual_seed(1)
images, labels = torch.rand(4, 3, 32, 32), torch.arange(4)  # 4 random images, classes 0 to 3
mixed, soft = v2.MixUp(alpha=0.2, num_classes=4)(images, labels)
print(soft)  # (4, 4): one row of mixed targets per image
```

**Résultat** (machine de génération ; avec une autre graine ou une autre taille d'images, λ change) :

```text
tensor([[0.9111, 0.0000, 0.0000, 0.0889],
        [0.0889, 0.9111, 0.0000, 0.0000],
        [0.0000, 0.0889, 0.9111, 0.0000],
        [0.0000, 0.0000, 0.0889, 0.9111]])
```

Un seul λ = 0,9111 pour tout le batch ; l'image 0 reçoit 8,89 % de l'image 3, l'image 1 de l'image 0, etc. Le kata P15.8 sépare le tirage (`sample_mixup`, avec un générateur NumPy, pour qu'une exécution se refasse à l'identique), le mélange (`mix`) et la loss (`mixup_loss`).

> ⚠️ **Pièges**
> - **Il faut entraîner plus longtemps** : *Bag of Tricks* passe de 120 à 200 epochs avec mixup, « parce que les exemples mélangés demandent un entraînement plus long pour converger ». Sur un entraînement court, mixup peut **coûter** de la précision (§6).
> - **α dépend du papier** : 0,2 dans *Bag of Tricks* (ImageNet), 1 dans le papier de mixup pour CIFAR-10, 0,8 dans ConvNeXt. Ce n'est pas le même hyperparamètre d'un dataset à l'autre.
> - **La précision d'entraînement ne veut plus rien dire** : les images mélangées n'ont pas une bonne réponse unique. Mesure la précision sur des images non mélangées.
> - **Mélanger des `uint8`** : `0.7 * x` sur un tenseur d'octets ne lève aucune erreur : PyTorch convertit le résultat en float32, mais les valeurs restent entre 0 et 255 (la division par 255 a été sautée, en silence) ; la version en place, `x.mul_(0.7)`, échoue : `RuntimeError: result type Float can't be cast to the desired output type Byte`. Remède : convertir et normaliser d'abord, puis mélanger (la normalisation par canal étant affine, mélanger avant ou après elle donne le même résultat).

### Warmup et cosinus

**Pourquoi.** Au début de l'entraînement, les poids sont aléatoires et les gradients désordonnés : un grand learning rate peut faire diverger. Goyal et coll. (2017) entraînent une ResNet-50 sur ImageNet en une heure avec des batchs de 8 192 images, grâce à deux règles : le learning rate proportionnel au batch (0,1 × b/256) et un **warmup** progressif. *Bag of Tricks* y ajoute une décroissance en **cosinus**, d'après SGDR (Loshchilov et Hutter, *Stochastic Gradient Descent with Warm Restarts*, 2017), qui fait redescendre le learning rate en demi-arche de cosinus, puis le fait remonter d'un coup pour recommencer (les *warm restarts*) ; *Bag of Tricks* n'en garde qu'une demi-arche.

> 📖 **Définition** (*Bag of Tricks*, §3.1 pour le warmup ; §5.1, équation 1, pour le cosinus) — Pendant les m premiers batchs, au batch i (de 1 à m), le learning rate vaut $i\eta/m$. Ensuite, avec T le nombre de batchs **hors warmup**, au batch t du cosinus : $\eta_t = \frac{1}{2}\left(1 + \cos\frac{t\pi}{T}\right)\eta$. On ajoute souvent un plancher : $\eta_{\min} + (\eta - \eta_{\min}) \cdot \frac{1}{2}(1 + \cos\frac{t\pi}{T})$.

**Trois conventions pour la même idée.** Pic 1, 2 batchs de warmup, 6 batchs en tout (machine de génération) :

```text
HF / workbookIA  [0.0, 0.5, 1.0, 0.854, 0.5, 0.146]     # cosine_lr de workbookIA §19.8
PJ2 lr_factor    [0.5, 1.0, 1.0, 0.75, 0.25, 0.0]       # le planning de PJ2
P15 / paper      [0.5, 1.0, 1.0, 0.854, 0.5, 0.146]     # ton kata P15.9
```

Hugging Face (`get_cosine_schedule_with_warmup` de la bibliothèque `transformers`, et ta `cosine_lr` de workbookIA) commence à 0 : le premier batch n'apprend rien. Le papier commence à η/m (« batch i, 1 ≤ i ≤ m »). PJ2 finit le cosinus exactement au dernier batch ; le papier et PyTorch le finissent juste **après** (le dernier batch a encore un petit learning rate). Aucune n'est fausse ; une reproduction doit choisir celle du papier, et l'écrire.

**Un planning PyTorch sur mesure.** Le kata P15.9 hérite de `torch.optim.lr_scheduler.LRScheduler` (la classe de base de tous les plannings de PyTorch) et ne redéfinit que `get_lr()`, qui rend le learning rate de chaque **groupe de paramètres** (un optimiseur peut traiter plusieurs listes de paramètres avec des réglages différents : `optimizer.param_groups`, chacune avec son `lr`) pour le batch `self.last_epoch` (le nom dit « epoch », mais il compte les appels à `step()` : ici, des batchs). En échange, il hérite de `get_last_lr()`, `state_dict()` et `load_state_dict()` : un entraînement repris depuis un checkpoint continue la même courbe (P08 §3). L'oracle des tests est la combinaison de deux plannings de PyTorch :

```python
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

warmup = LinearLR(opt, start_factor=1 / m, end_factor=1.0, total_iters=m - 1)
cosine = CosineAnnealingLR(opt, T_max=total - m, eta_min=eta_min)
scheduler = SequentialLR(opt, [warmup, cosine], milestones=[m])
```

`LinearLR` multiplie le learning rate de départ par un facteur qui va linéairement de `start_factor` à `end_factor` en `total_iters` pas : avec `start_factor=1/m` et `total_iters=m - 1`, le batch 0 reçoit η/m et le batch m − 1 reçoit η, soit le « iη/m » du papier avec i = numéro du batch + 1 (avec `total_iters=m`, le pic arriverait un batch trop tard). `CosineAnnealingLR` suit le cosinus de η à `eta_min` en `T_max` pas. `SequentialLR` passe de l'un à l'autre au pas indiqué par `milestones` (ici m), où le cosinus commence son compte à 0.

> ⚠️ **Pièges**
> - **Les attributs après `super().__init__`** : le constructeur de `LRScheduler` appelle tout de suite `step()`, donc `get_lr()` ; si `self.warmup_steps` n'existe pas encore : `AttributeError: 'WarmupCosineLR' object has no attribute 'warmup_steps'`. Remède : les affecter **avant** `super().__init__(optimizer, last_epoch)`.
> - **Un `step()` par epoch au lieu d'un par batch** : le warmup dure m epochs au lieu de m batchs, et le cosinus n'a pas le temps de descendre. Remède : décider l'unité (le batch, ici) et compter `total_steps` dans cette unité.
> - **`CosineAnnealingLR` remonte** : c'est un cosinus **périodique**. Mesuré, lr 0,1 et `T_max=10` : `[0.1, 0.0976, …, 0.0024, 0.0, 0.0024, 0.0095, 0.0206]` : après 10 pas, il repart vers le haut. Si l'entraînement dure plus longtemps que prévu, le learning rate remonte en silence. Ton kata reste au plancher.

> 🏭 **En entreprise** — Ces trois astuces sont dans toutes les recettes modernes de vision (torchvision ; timm, la bibliothèque de modèles de vision de R. Wightman, très utilisée en recherche ; ConvNeXt) : `CrossEntropyLoss(label_smoothing=0.1)`, `v2.MixUp` ou `v2.CutMix` (une variante qui colle un rectangle d'une image dans une autre) dans le chargeur de données, et un planning warmup + cosinus. Les écrire soi-même sert à **comprendre** et à **vérifier** une recette ; en production, on prend celles de la bibliothèque, testées par des milliers d'utilisateurs, et on écrit dans le compte rendu laquelle et avec quels réglages.

---

## §5 · Pourquoi une reproduction échoue

*Exercices : P15.10, P15.11, P15.14.*

**Pourquoi.** Tout est codé, tous les tests passent, et ton modèle fait 2 points de moins que le papier. C'est la situation normale d'une reproduction, pas l'exception. Il faut savoir où chercher, et dans quel ordre, au lieu de changer dix choses au hasard.

> 💡 **Intuition** — Refaire une recette de pâtisserie dans une autre cuisine : le four ne chauffe pas pareil, la farine n'est pas la même, on est en altitude. La recette est juste, le gâteau est raté. L'analogie s'arrête là : en apprentissage automatique, on peut souvent **emprunter la cuisine** du chef (son code, son environnement) et changer un seul ingrédient à la fois.

> 📖 **Définitions** — **Reproduire** un résultat : retrouver le chiffre annoncé avec le code et les données des auteurs. **Répliquer** : le retrouver avec sa propre implémentation, écrite d'après le texte. (Les deux mots sont employés de façon variable selon les communautés ; dis toujours lequel tu fais.) Un **écart** est la différence entre ton chiffre et celui du papier ; il n'a de sens que comparé à la **variation d'une graine à l'autre** (§6).

**Les écarts typiques, du plus fréquent au plus rare.** Chaque ligne est un exemple réel, vérifiable :

| famille | exemple réel | comment le repérer |
|---|---|---|
| **le protocole d'évaluation** | ResNet-18 : 27,88 % d'erreur top-1 au tableau 2 du papier, soit 72,12 % de précision, en **10 vues** par image (*10-crop* : quatre coins, le centre, et leurs miroirs) ; torchvision annonce 69,758 % pour ses poids, en **une** vue centrale de 224×224 | lire le protocole (taille d'image, nombre de vues, jeu de validation ou de test) avant de comparer |
| **la recette** | la même ResNet-50 : 76,13 % avec les premiers poids de torchvision, 80,858 % avec les seconds, entraînés en 2021 par une recette moderne (plus d'epochs, mixup, cutmix, label smoothing, moyenne des poids…) ; *ResNet strikes back* (Wightman, Touvron et Jégou, 2021) atteint 80,4 % | lister chaque élément de la recette du papier et du tien, ligne à ligne |
| **les données** | ResNet sur CIFAR-10 : le planning est « déterminé sur une séparation 45k/5k » (§4.2) : le modèle final s'entraîne-t-il sur 45 000 ou 50 000 images ? Le papier soustrait la moyenne **de chaque pixel** ; beaucoup de reproductions normalisent **par canal** | comparer la taille du jeu d'entraînement, le prétraitement, la séparation, l'interpolation du redimensionnement |
| **les valeurs par défaut** | la batchnorm : momentum 0,1 en PyTorch, 0,99 en Keras (deux conventions opposées pour la même moyenne mobile) ; ε de 10⁻⁵ contre 10⁻³ (P13 §5) ; le weight decay appliqué ou non aux batchnorms et aux biais (*Bag of Tricks* : « no bias decay ») ; l'initialisation (*fan_in* ou *fan_out*, §3) | écrire chaque valeur explicitement dans le code, même quand c'est celle par défaut |
| **le planning** | un `scheduler.step()` par epoch au lieu d'un par batch ; un cosinus qui remonte (§4) ; un warmup qui commence à 0 ou à η/m | tracer le learning rate de chaque pas et le comparer à la formule du papier |
| **le matériel et l'échelle** | Goyal et coll. 2017 : 8 GPU de 32 images ; la batchnorm voit 32 images, pas 256 ; la précision mixte (P09 §3) change les arrondis | à petite échelle, garder la taille de batch **par appareil** et le ratio learning rate / batch |
| **le hasard** | ResNet-110 sur CIFAR-10, tableau 6 : « 6,43 (6,61 ± 0,16) », le **meilleur** de 5 entraînements et leur moyenne ± écart-type ; la différence entre meilleur et moyenne (0,18 point) est du même ordre que bien des « améliorations » | entraîner plusieurs graines, comparer les **moyennes**, et savoir si le papier donne un meilleur ou une moyenne |
| **une erreur** | dans ton code (les tests la cherchent), dans le papier (un errata, une `v2`), ou dans la conclusion du papier : Musgrave, Belongie et Lim (*A Metric Learning Reality Check*, 2020) montrent que quatre ans de progrès annoncés en *metric learning* (apprendre des représentations où des images semblables sont proches) fondent sous une comparaison équitable | si rien n'explique l'écart, peut-être que le papier ne se réplique pas : c'est un résultat aussi |

**La méthode : réduire l'écart une chose à la fois.**

1. **Le code officiel d'abord**, s'il existe : retrouve leur chiffre avec leur code, dans un environnement figé (P05 §3). Si tu n'y arrives pas, le problème n'est pas ton implémentation.
2. **Puis passe de leur code au tien un élément à la fois** (les données, puis le modèle, puis la loss, puis l'optimiseur, puis le planning), en mesurant à chaque pas : c'est une ablation à l'envers, ou une recherche par dichotomie.
3. **Compare des valeurs intermédiaires**, pas seulement le chiffre final : la même entrée doit donner les mêmes activations couche par couche (des *hooks*, P07 §5), la même loss au pas 0, le même learning rate à chaque pas, les mêmes dix premières losses avec la même graine et le même ordre des données.
4. **Compare tes courbes à celles du papier** : la figure 4 de ResNet (erreur d'entraînement et de validation au fil des itérations) dit à quoi ressemble un entraînement normal.
5. **Écris un rapport de reproduction** : l'affirmation du papier, ton chiffre (moyenne ± écart-type sur plusieurs graines), la liste de tes écarts au papier, et un verdict : reproduit, partiellement, ou non.

> ✅ **Comment vérifier** — Ton rapport permet à quelqu'un d'autre de refaire ton chiffre : version du code (commit git), environnement, données (empreinte), commande, graines. C'est le minimum de P05, appliqué à un papier.

> ⚠️ **Pièges**
> - **Changer dix choses à la fois** : le chiffre remonte, et tu ne sais pas pourquoi ; ou il ne bouge pas, et tu ne sais pas lesquelles s'annulent.
> - **Choisir la meilleure epoch sur le jeu de test** : la précision maximale sur le test, parmi toutes les epochs, est biaisée vers le haut. Fixe le nombre d'epochs à l'avance (comme le papier) ou choisis sur une validation.
> - **Conclure sur une seule graine** : un écart de 0,3 point entre deux runs peut n'être que du bruit (§6, et P16 pour les tests statistiques).

> 🏭 **En entreprise** — Le *ML Reproducibility Challenge* (reproml.org) organise chaque année des reproductions de papiers récents, publiées avec leurs rapports ; les grandes conférences demandent aux auteurs une **liste de vérification de reproductibilité** (code, hyperparamètres, graines, matériel). En entreprise, une méthode n'entre dans le produit qu'après une réplication interne sur vos données, avec un rapport court : c'est ce que fera PJ4.

---

## §6 · Reproduire un tableau à petite échelle

*Exercices : P15.13, P15.15.*

**Pourquoi.** Le tableau 6 de *Bag of Tricks* a coûté des centaines d'heures de GPU : 120 à 200 epochs d'ImageNet par ligne, sur 8 GPU. Ta VM `dev` n'a pas de GPU. Pourtant, avant d'investir dans une astuce, une équipe veut savoir si elle **va dans le bon sens** sur son problème. On réduit donc l'échelle, en gardant la question.

> 💡 **Intuition** — Une maquette de pont en soufflerie : elle ne dit pas combien de voitures le vrai pont portera, mais elle montre si une forme de tablier résiste mieux au vent qu'une autre. L'analogie s'arrête là : en apprentissage, certains effets **changent de signe** avec l'échelle (une astuce qui aide en 200 epochs peut nuire en 15), ce qu'une maquette de pont ne fait pas.

> 📖 **Définitions**
> - **Réduction d'échelle** : moins de données, moins d'epochs, un modèle plus petit, des images plus petites, en gardant la **structure** de l'expérience (les mêmes lignes, empilées dans le même ordre, avec la même recette de base).
> - **Variation entre graines** : l'écart de résultat entre deux entraînements identiques, sauf la graine (l'initialisation, l'ordre des exemples, l'augmentation, les tirages de mixup). On la résume par l'**écart-type** des résultats d'une même ligne sur plusieurs graines.
> - **Gain** d'une ligne : la différence entre sa moyenne et celle de la ligne précédente.

**Notre expérience** (lab, étapes E et F). Le tableau 6 de *Bag of Tricks*, transposé :

| | *Bag of Tricks*, tableau 6 | notre version |
|---|---|---|
| données | ImageNet, 1,28 million d'images, 1 000 classes, 224×224 | CIFAR-10, **10 000** images (1 000 par classe), 10 classes, 32×32 |
| modèle | ResNet-50-D (25 M de paramètres) | ResNet-20 du papier ResNet (0,27 M), option A |
| durée | 120 epochs (200 avec mixup), 8 GPU | **15 epochs** (1 170 batchs de 128), CPU |
| ligne de base | leur recette « efficace » (§3 : batch 1 024, warmup, zero γ, pas de weight decay sur les biais, fp16) | la recette CIFAR du papier ResNet (SGD 0,1, paliers à 50 % et 75 %) |
| lignes | + cosinus, + label smoothing, (+ distillation), + mixup | + warmup d'une epoch et cosinus, + label smoothing 0,1, + mixup α = 0,2 |
| graines | une (aucun écart-type publié) | **trois** par ligne |
| évaluation | validation d'ImageNet, une vue 224×224 | les 10 000 images de test, une vue |

**Les résultats** (machine de génération, 2 vCPU partagés : de 290 à 900 s par entraînement selon la charge) :

```text
row        seeds test top-1 (%) per seed        mean   std   gain   paper gain (ImageNet)
baseline       3 66.49 67.98 66.19             66.89  0.96
cosine         3 71.18 72.43 70.21             71.27  1.11  +4.39   +0.75
smoothing      3 70.63 72.13 70.51             71.09  0.90  -0.18   +0.40
mixup          3 68.54 70.19 68.85             69.19  0.88  -1.90   +0.84
```

**Comment le lire.** Ligne par ligne, on compare le **gain** à la **variation entre graines**, qui vaut ici environ un point (la colonne `std`). Le warmup et le cosinus gagnent 4,4 points, quatre fois plus : l'effet est réel à cette échelle, et bien plus grand que dans le papier (un entraînement court laisse peu d'epochs au palier final de la ligne de base, et notre base n'a pas de warmup, contrairement à celle du papier). Le label smoothing perd 0,18 point : c'est du bruit, ni gain ni perte démontrés. Mixup perd 1,9 point, presque deux écarts-types : en 15 epochs, il coûte, comme *Bag of Tricks* le laissait prévoir en allongeant son entraînement de 120 à 200 epochs pour lui.

Un détail qui renforce ces conclusions : la graine 1 est la meilleure dans **chaque** ligne. Une même graine fixe la même initialisation et le même ordre des batchs dans les quatre lignes ; les différences prises graine par graine varient donc bien moins que les lignes : +4,69, +4,45, +4,02 pour le cosinus ; −0,55, −0,30, +0,30 pour le label smoothing (des signes opposés : du bruit) ; −2,09, −1,94, −1,66 pour mixup (toujours négatif). P16 en fera un test statistique, le test **apparié**.

Le papier dit que mixup demande plus d'epochs : l'étape H du lab l'a vérifié. Sur 30 epochs au lieu de 15 (deux graines), mixup passe de −1,90 à **+0,25** point par rapport au label smoothing (+0,83 et −0,33 selon la graine), et les deux lignes gagnent 6 à 7 points (77,45 % et 77,70 %). Le coût de mixup était donc un effet de l'entraînement trop court ; un gain, lui, n'est pas démontré avec deux graines aux écarts de signes opposés. Une astuce peut **changer de signe** avec la durée : c'est pourquoi une petite échelle teste un sens, jamais une valeur.

Sur 15 epochs, le sens du tableau du papier n'est donc reproduit que pour sa première ligne ; sur 30, mixup ne coûte plus rien, et le label smoothing reste à démontrer. Ce n'est pas un échec : c'est une information sur **notre** régime (peu de données, peu d'epochs, un petit modèle), qui est souvent celui d'une PME comme TriVision. Ce qui ne serait pas honnête, c'est d'écrire « mixup ne marche pas » sans ces conditions.

> ✅ **Comment vérifier** — Une conclusion d'ablation se vérifie par trois questions : le gain dépasse-t-il nettement l'écart-type des deux lignes comparées ? Le résultat tient-il quand on change de graine, de sous-ensemble de données ou de durée ? Les conditions de l'expérience sont-elles écrites à côté du chiffre ? P16 remplacera le « nettement » par un test statistique (workbookMaths M08 : le test par permutation, les intervalles de confiance).

> ⚠️ **Pièges**
> - **Conclure sur une graine** : avec la seule graine 0, le label smoothing perd 0,55 point ; avec la graine 2, il en gagne 0,30. Une graine peut te faire écrire l'une ou l'autre conclusion ; trois graines montrent que l'effet est dans le bruit.
> - **Comparer les chiffres absolus au papier** : notre ligne de base (66,89 %) n'a rien à voir avec les 91,25 % de la ResNet-20 du papier, qui s'entraîne sur 45 000 ou 50 000 images pendant environ 180 epochs. Seuls les **écarts entre lignes** se comparent, et encore : en sens, pas en taille.
> - **Changer la ligne de base en cours de route** : chaque ligne s'empile sur la précédente ; si tu modifies la recette de base, refais tout le tableau.
> - **Oublier de fixer le sous-ensemble** : les 10 000 images sont tirées une fois (graine 0) et partagées par tous les entraînements ; sinon, la variation des données s'ajoute à celle des graines.

> 🏭 **En entreprise** — Une équipe de recherche appelle cela un *sanity check* ou une étude pilote : quelques heures de calcul avant d'en engager cent. On y fixe à l'avance la question, les lignes, le nombre de graines et le critère de décision (« on adopte si le gain dépasse deux écarts-types sur trois graines »), pour ne pas être tenté de chercher, après coup, le réglage qui donne le résultat espéré. Le rapport final donne toujours les conditions : un « +0,8 point » sans durée d'entraînement ni dataset ne se compare à rien.

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| ton chiffre est 2 à 3 points sous le papier | protocole d'évaluation différent (10 vues contre une, taille d'image, test contre validation) | lire le protocole, comparer à protocole égal (§5) |
| le même nom d'astuce, une autre loss | deux conventions (label smoothing : ε/K ou ε/(K − 1)) | lire l'équation du papier qu'on reproduit, tester contre un cas calculé à la main (§2) |
| `RuntimeError: The size of tensor a (56) must match the size of tensor b (28) at non-singleton dimension 3` | raccourci résiduel sans projection quand la forme change | une projection 1×1 de stride 2 (option B) ou l'option A (§3) |
| `Missing key(s) in state_dict … Unexpected key(s) …` | un module nommé autrement que dans le modèle de référence | copier les noms, ou une table de correspondance ; jamais `strict=False` pour faire taire l'erreur (§3) |
| poids chargés, prédictions absurdes | `strict=False` a laissé des couches aléatoires | `strict=True`, ou lire `missing_keys` et `unexpected_keys` (§3) |
| deux comptes de FLOPs qui diffèrent d'un facteur 2 | multiplications-additions contre FLOPs | dire l'unité de chaque source (§3) |
| `nan` dans la loss avec de grands logits | `log(softmax(z))` au lieu de `log_softmax(z)` | `F.log_softmax` (§2) |
| `AttributeError: '…' object has no attribute 'warmup_steps'` | attributs affectés après `super().__init__` dans un `LRScheduler` | les affecter avant (§4) |
| le learning rate ne baisse jamais, ou remonte en fin d'entraînement | `step()` par epoch avec des jalons en batchs ; `CosineAnnealingLR` périodique | une unité claire (le batch) ; un planning qui reste au plancher (§4) |
| mixup fait baisser la précision | entraînement trop court pour lui | comparer avec plus d'epochs et plusieurs graines (§4, §6) |
| un gain de 0,3 point « prouvé » | une seule graine, un écart-type du même ordre | plusieurs graines, comparer le gain à l'écart-type (§6, P16) |

## Auto-évaluation

- [ ] Je sais trouver un papier, ses versions, ses relectures, son code et ses modèles, et faire une première passe de 10 minutes qui répond aux cinq C (§1).
- [ ] Je sais traduire une équation en code en écrivant la forme de chaque tenseur, et dire où chercher ce que l'équation ne dit pas (§2).
- [ ] Je sais réimplémenter ResNet-18 d'après le tableau 1 et prouver, par quatre tests, qu'elle égale celle de torchvision (§3).
- [ ] Je sais recalculer à la main les paramètres et les multiplications-additions d'un réseau convolutif, et ne pas confondre les deux unités de FLOPs (§3).
- [ ] Je sais implémenter le label smoothing, mixup et un planning warmup + cosinus, et les vérifier contre PyTorch et torchvision (§4).
- [ ] Je sais citer cinq causes typiques d'un écart de reproduction, chacune avec un exemple réel, et la méthode pour isoler la bonne (§5).
- [ ] Je sais concevoir une ablation à petite échelle, la lancer sur plusieurs graines, et dire ce qu'elle permet de conclure (§6).

## Pour aller plus loin

- **Lire** : S. Keshav, [« How to Read a Paper »](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf) (trois pages) ; les relectures publiques d'un papier que tu connais sur [OpenReview](https://openreview.net/) (par exemple [celles de mixup](https://openreview.net/forum?id=r1Ddp1-Rb), ICLR 2018).
- **Les papiers du module** : [ResNet](https://arxiv.org/abs/1512.03385), [*Bag of Tricks*](https://arxiv.org/abs/1812.01187), [mixup](https://arxiv.org/abs/1710.09412), [Inception v3](https://arxiv.org/abs/1512.00567) (§7, le label smoothing), [Goyal et coll.](https://arxiv.org/abs/1706.02677) (warmup et grands batchs), [ConvNeXt](https://arxiv.org/abs/2201.03545) (une recette moderne complète, annexe A).
- **Les recettes d'aujourd'hui** : [« ResNet strikes back »](https://arxiv.org/abs/2110.00476) (une ResNet-50 à 80,4 % sans changer l'architecture) et le billet de PyTorch [« How to Train State-Of-The-Art Models Using TorchVision's Latest Primitives »](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/) (la recette des seconds poids de la ResNet-50 de torchvision).
- **Pourquoi le label smoothing marche (et quand il nuit)** : R. Müller, S. Kornblith, G. Hinton, [« When Does Label Smoothing Help? »](https://arxiv.org/abs/1906.02629), NeurIPS 2019.
- **Des reproductions publiées** : le [ML Reproducibility Challenge](https://reproml.org/), et K. Musgrave, S. Belongie, S.-N. Lim, [« A Metric Learning Reality Check »](https://arxiv.org/abs/2003.08505), ECCV 2020, un exemple d'étude qui remet des gains publiés à leur juste taille.
