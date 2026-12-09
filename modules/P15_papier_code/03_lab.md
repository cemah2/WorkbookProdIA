# P15 · Lab — Du papier au tableau : ResNet vérifiée, puis une ablation sur CIFAR-10 (exercice P15.13)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` seule ; pas de GPU (une extension 🚀 facultative sur Kaggle) |
| **Durée** | 2 h de travail, plus le calcul de l'étape F, qui tourne seul : environ 2 h sur les 2 vCPU de la machine de génération pour le mode complet (12 entraînements d'une dizaine de minutes), sans doute 30 à 45 min sur les 12 vCPU de ta VM `dev` (estimation, à mesurer à l'étape E). Lance-le, puis fais les exercices P15.10 à P15.12 pendant ce temps |
| **Ce qui change** | le dossier `mon_travail/P15_papier_code/lab/` : `data/` (les Parquet de CIFAR-10, 144 Mo, et le cache NumPy, 185 Mo), `models/` (les poids ImageNet de la ResNet-18, 47 Mo), `results/` (quelques Ko). Aucun paquet nouveau : tout est dans `requirements.txt` depuis P08 |
| **Prérequis** | la fiche ; les katas **réussis** avant les étapes qui les importent : P15.5 avant B, P15.7, P15.8 et P15.9 avant E |
| **Snapshot conseillé** | non : rien n'est installé, tout tient dans un dossier |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération : **2 vCPU** (Xeon à 2,8 GHz), sans GPU. Ta VM `dev` en a 12 : tes durées seront plus courtes (combien, c'est une question de l'étape E). Les nombres de paramètres et les empreintes doivent être identiques ; les précisions, seulement proches, même avec la même graine : le calcul en parallèle sur plus de cœurs arrondit un peu différemment, et ces écarts minuscules grandissent au fil de l'entraînement, jusqu'à la taille de la variation d'une graine à l'autre (étape F).

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille (`06_mes_reponses.md`) **avant** de lancer la commande. Les références sont repliées : ouvre-les après ta mesure.

```mermaid
flowchart LR
  K["tes katas<br>resnet.py · tricks.py · schedule.py"] --> B["B. check_resnet18.py<br>poids ImageNet, FLOPs"]
  C["C. cifar10.py<br>Parquet → cache .npz"] --> B
  C --> E["E, F. ablation.py<br>4 lignes × 3 graines"]
  D["D. cifar_resnet.py<br>la ResNet-20 du papier"] --> E
  K --> E
  E --> R["results/runs.jsonl"]
  R --> G["G. ablation.py --report<br>le tableau, ta conclusion"]
```

---

## Étape A · Préparer (10 min)

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
python tools/start_module.py P15
python -m pytest modules/P15_papier_code -q
cd mon_travail/P15_papier_code/lab
```

`start_module.py` copie les trois katas, ta feuille de réponses et le kit du lab (`cifar10.py`, `cifar_resnet.py`, `check_resnet18.py`, `ablation.py`) dans `mon_travail/P15_papier_code/`. **Résultat attendu** : une ligne `✅ créé` par fichier copié ; puis, si tes katas sont finis, le bilan `✅ 68 réussi(s)`. Les scripts du lab importent **tes** katas (`sys.path.insert(0, … / "katas")` en tête de chaque script) : s'ils ne passent pas leurs tests, le lab échouera ou mesurera n'importe quoi.

---

## Étape B · 🔮 Ta ResNet-18 avec les poids ImageNet de torchvision (15 min, P15.5)

Le test P15.5 a comparé ta ResNet-18 à celle de torchvision avec des poids aléatoires. Ici, les vrais poids, entraînés sur ImageNet par l'équipe de torchvision (`ResNet18_Weights.IMAGENET1K_V1`, fichier `resnet18-f37072fd.pth`, code sous licence BSD-3-Clause ; les poids ont été appris sur ImageNet, dont les conditions d'utilisation sont réservées à la recherche non commerciale).

**B1. 🔮 Prédis** : (a) le nombre de FLOPs que `FlopCounterMode` va compter pour une image 224×224 : environ 1,8 G, 3,6 G ou 7,2 G ? (b) Si ta ResNet-18 est juste, combien d'images sur 16 auront la même classe prédite par les deux modèles ?

**B2. La vérification.** Le script télécharge les poids une fois (47 Mo), vérifie leur empreinte SHA-256, les charge dans ta ResNet-18 et dans celle de torchvision (`strict=True`), classe 16 images de CIFAR-10 agrandies à 224×224, puis compte les opérations. Il a besoin de CIFAR-10 : s'il ne trouve pas le cache, il le construit d'abord (le téléchargement de l'étape C, 144 Mo, et 20 s de décodage) ; l'étape C1 n'affichera alors plus les lignes `downloading`.

```bash
python check_resnet18.py
```

`torch.load(…, weights_only=True)` ne relit que des tenseurs, sans exécuter de code Python caché dans le fichier (P08 §3). `F.interpolate` agrandit les images de 32×32 à 224×224 par interpolation bilinéaire ; elles sont ensuite normalisées avec la moyenne et l'écart-type d'ImageNet, ceux avec lesquels les poids ont été entraînés.

<details>
<summary>Référence (machine de génération, avec la référence des katas)</summary>

```text
downloading https://download.pytorch.org/models/resnet18-f37072fd.pth
resnet18-f37072fd.pth: 46,830,571 bytes, SHA-256 OK
parameters: yours 11,689,512, torchvision 11,689,512
logits (16, 1000): max |yours - torchvision| = 0
same ImageNet class predicted for 16/16 images
  CIFAR-10 'cat' → ImageNet 'sweatshirt'
  CIFAR-10 'ship' → ImageNet 'speedboat'
  CIFAR-10 'ship' → ImageNet 'amphibian'
  CIFAR-10 'airplane' → ImageNet 'safety pin'
FlopCounterMode, one 224×224 image: 3.63 GFLOP
```

(a) 3,6 G : le papier compte 1,8 × 10⁹ multiplications-additions ; `FlopCounterMode` compte deux opérations par multiplication-addition (fiche §3). (b) 16 sur 16, avec un écart maximal de 0 : les deux modèles font exactement les mêmes opérations dans le même ordre. Si ton écart vaut quelques 10⁻⁶, ce n'est pas une erreur : une opération écrite autrement (une addition en place, par exemple) peut arrondir différemment. Les classes ImageNet prédites sont fantaisistes (un chat devient un « sweatshirt ») : des images 32×32 agrandies sont floues, et ImageNet n'a pas les mêmes classes que CIFAR-10. Ce n'est pas ce qu'on teste ici : on teste que **ton** modèle et **celui de torchvision** se trompent de la même façon.

</details>

---

## Étape C · CIFAR-10, téléchargé et vérifié (10 min)

**C1. Le téléchargement et le cache.**

```bash
python cifar10.py
```

Le script télécharge les deux fichiers Parquet (un format de tableau en colonnes, P04) du dataset `uoft-cs/cifar10` de Hugging Face, à une **révision figée** (l'identifiant d'un commit du dépôt du dataset), vérifie leur empreinte SHA-256, décode les 60 000 images PNG et écrit un cache NumPy. **Résultat attendu** (identique sur ta machine, sauf la durée : 20 s sur 2 vCPU, une fois les fichiers téléchargés) :

```text
downloading https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet
cifar10-train.parquet: 119,705,255 bytes, SHA-256 OK
downloading https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet
cifar10-test.parquet: 23,940,850 bytes, SHA-256 OK
cache written: data/cifar10_uint8.npz (185 MB)
x_train: (50000, 32, 32, 3) uint8
y_train: (50000,) int64
x_test: (10000, 32, 32, 3) uint8
y_test: (10000,) int64
train images per class: {'airplane': 5000, 'automobile': 5000, 'bird': 5000, 'cat': 5000, 'deer': 5000, 'dog': 5000, 'frog': 5000, 'horse': 5000, 'ship': 5000, 'truck': 5000}
channel mean [0.4914, 0.4822, 0.4465], std [0.247, 0.2435, 0.2616]
```

> 📖 **La fiche du dataset** — **CIFAR-10** (A. Krizhevsky, 2009, *Learning Multiple Layers of Features from Tiny Images*, rapport technique de l'université de Toronto) : 60 000 images couleur de 32×32 pixels, 10 classes équilibrées, 50 000 pour l'entraînement et 10 000 pour le test. Les images ont été tirées d'une collection plus grande, *80 Million Tiny Images*, que ses auteurs ont retirée en 2020 parce qu'elle contenait des étiquettes offensantes ; CIFAR-10, étiqueté à la main, n'est pas concerné. Le dataset n'a pas de licence formelle : l'usage est de citer le rapport technique. **Provenance vérifiée à la génération** : les 10 000 images de test des fichiers Parquet sont identiques, une à une, à celles de l'archive officielle de Toronto (`cifar-10-python.tar.gz`) ; les 50 000 images d'entraînement sont les mêmes, dans un autre ordre. On évite l'archive officielle parce qu'elle est au format `pickle`, qui peut exécuter du code au chargement (P06 §1).

**C2. Regarde les chiffres** : la moyenne par canal (0,4914 ; 0,4822 ; 0,4465) et l'écart-type sont ceux que tu trouveras dans d'innombrables dépôts. Le papier ResNet, lui, soustrait la moyenne **de chaque pixel** (une image moyenne de 32×32×3) : premier écart entre notre expérience et la sienne, à noter dans ta feuille (étape G).

---

## Étape D · 🔮 La ResNet-20 du papier (10 min, P15.6)

**D1. Lis `cifar_resnet.py`** avec le §4.2 du papier à côté : chaque phrase du papier y est recopiée en tête, avec la ligne de code qui la traduit. Repère l'option A (`ShortcutA`) : un raccourci sans paramètre, qui sous-échantillonne (`x[:, :, ::2, ::2]` garde une ligne et une colonne sur deux) et complète les canaux par des zéros (`F.pad` sur la dimension des canaux).

**D2. 🔮 Prédis** le nombre de paramètres de la ResNet-20, à 1 000 près (P15.6 b), puis vérifie :

```bash
python cifar_resnet.py
```

<details>
<summary>Référence</summary>

```text
ResNet-20: 269,722 parameters, output (2, 10)
ResNet-32: 464,154 parameters, output (2, 10)
ResNet-44: 658,586 parameters, output (2, 10)
ResNet-56: 853,018 parameters, output (2, 10)
ResNet-110: 1,727,962 parameters, output (2, 10)
```

Le tableau 6 du papier annonce 0,27 M, 0,46 M, 0,66 M, 0,85 M et 1,7 M : tout concorde. Avec l'option B, la ResNet-20 aurait 272 474 paramètres (P15.6 c).

</details>

---

## Étape E · 📏 🔮 Un entraînement, et sa durée (20 min)

Le script `ablation.py` entraîne la ResNet-20 sur un **sous-ensemble** de CIFAR-10 : 1 000 images par classe (10 000 en tout, toujours les mêmes, tirées une fois pour toutes avec la graine 0), pendant 15 epochs, et la teste sur les **10 000** images de test, une vue par image (comme le §4.2 du papier). La recette de base est celle du papier : SGD, learning rate 0,1, momentum 0,9, weight decay 10⁻⁴, batch de 128, learning rate divisé par 10 à 50 % puis à 75 % de l'entraînement (le papier : à 32 000 et 48 000 itérations sur 64 000), recadrage aléatoire après un remplissage de 4 pixels et retournement horizontal.

**E1. 🔮 Prédis** : (a) la précision de test de cette ligne de base, dans l'une de ces tranches : moins de 60 %, 60 à 70 %, 70 à 80 %, 80 à 90 %, plus de 90 % (le papier : 91,25 % pour la ResNet-20, avec 45 000 ou 50 000 images et environ 180 epochs) ; (b) sa durée sur ta machine.

**E2. Un seul entraînement :**

```bash
python ablation.py --rows baseline --seeds 0
```

`--rows` choisit les lignes du tableau, `--seeds` les graines. Le script affiche la loss moyenne et le prochain learning rate toutes les 5 epochs, puis la précision de test ; il ajoute le résultat à `results/runs.jsonl` (une ligne JSON par entraînement) et l'ignorera si tu le relances avec les mêmes réglages.

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
training on 10,000 images, testing on 10,000; 2 threads, device cpu
  baseline  seed 0 epoch   5/15  loss 1.321  next lr 0.1000     236 s
  baseline  seed 0 epoch  10/15  loss 0.897  next lr 0.0100     434 s
  baseline  seed 0 epoch  15/15  loss 0.839  next lr 0.0010     626 s
baseline seed 0: test top-1 66.49 %, 638 s

Settings: {'per_class': 1000, 'epochs': 15, 'batch_size': 128, 'lr': 0.1, 'warmup_epochs': 1.0, 'epsilon': 0.1, 'mixup_alpha': 0.2}; test set: 10,000 images
row        seeds test top-1 (%) per seed        mean   std   gain   paper gain (ImageNet)
baseline       1 66.49                         66.49   nan
mean time per run (training + test): 638 s on cpu, 2 threads
```

(a) Entre 60 et 70 % : **66,49 %**, loin des 91,25 % de la ResNet-20 du papier, entraînée sur 4,5 à 5 fois plus d'images et environ 12 fois plus d'epochs. Ce n'est pas un échec de reproduction : à cette échelle, seuls les **écarts entre lignes** nous intéressent (fiche §6). (b) 638 s sur 2 vCPU. La machine de génération étant partagée, le même entraînement y a pris de 290 à 900 s selon sa charge (300 s environ quand rien d'autre ne tournait) : mesure toujours plusieurs fois avant de conclure sur une durée. Le `next lr` affiché est celui du pas suivant : 0,1 jusqu'à la moitié de l'entraînement (l'epoch 7,5), puis 0,01, puis 0,001 après les trois quarts. Le `std` vaut `nan` : un écart-type demande au moins deux valeurs.

</details>

---

## Étape F · 📏 🔮 Le tableau d'ablation (10 min, plus le calcul : 1 à 2 h sur 2 vCPU, sans doute 30 à 45 min sur 12)

Les quatre lignes **s'empilent**, comme dans le tableau 6 de *Bag of Tricks* :

| ligne | ce qui change par rapport à la ligne précédente | ton kata |
|---|---|---|
| `baseline` | la recette du papier ResNet (étape E) | — |
| `cosine` | warmup linéaire d'une epoch, puis cosinus jusqu'à 0, un pas par batch | P15.9 |
| `smoothing` | + label smoothing, ε = 0,1 | P15.7 |
| `mixup` | + mixup, α = 0,2 (la valeur de *Bag of Tricks*) | P15.8 |

**F1. 🔮 Prédis**, pour chacune des trois dernières lignes, le gain par rapport à la ligne précédente : plus de +0,5 point, entre −0,5 et +0,5, ou moins de −0,5 ? Et l'écart-type d'une ligne sur 3 graines : moins de 0,5 point, ou plus ? Pour mémoire, le tableau 6 de *Bag of Tricks* (ResNet-50-D, ImageNet, 120 epochs, 200 avec mixup) : +0,75 pour le cosinus, +0,40 pour le label smoothing, +0,84 pour mixup.

**F2. Lance le mode complet**, en arrière-plan :

```bash
nohup python ablation.py --seeds 0 1 2 > ablation.log 2>&1 &
tail -f ablation.log
```

`nohup` laisse le programme tourner si tu fermes ta session SSH ; `> ablation.log 2>&1` envoie sa sortie (et ses erreurs) dans un fichier ; le `&` final rend la main tout de suite. `tail -f` affiche le fichier au fur et à mesure (Ctrl+C arrête l'affichage, pas l'entraînement). L'entraînement de l'étape E est déjà dans `results/runs.jsonl` : le script le saute. Si tu dois l'interrompre (`kill %1`, ou `pkill -f ablation.py`), relance la même commande : il reprendra au premier entraînement manquant.

Sans plusieurs graines, pas de conclusion possible ; si ta machine est lente, `python ablation.py` (le mode rapide, une seule graine) donne un premier tableau en un tiers du temps.

**F3. 📏 Le tableau.** Quand le journal se termine par le tableau (ou à tout moment) :

```bash
python ablation.py --report
```

Recopie-le dans ta feuille, avec ta machine et la durée moyenne d'un entraînement (le champ `seconds` compte l'entraînement **et** l'évaluation sur les 10 000 images de test). `--report` ne montre que les entraînements faits avec les mêmes options (`--per-class`, `--epochs`…) que la commande : si tu as changé une option à l'étape F, répète-la.

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
Settings: {'per_class': 1000, 'epochs': 15, 'batch_size': 128, 'lr': 0.1, 'warmup_epochs': 1.0, 'epsilon': 0.1, 'mixup_alpha': 0.2}; test set: 10,000 images
row        seeds test top-1 (%) per seed        mean   std   gain   paper gain (ImageNet)
baseline       3 66.49 67.98 66.19             66.89  0.96
cosine         3 71.18 72.43 70.21             71.27  1.11  +4.39   +0.75
smoothing      3 70.63 72.13 70.51             71.09  0.90  -0.18   +0.40
mixup          3 68.54 70.19 68.85             69.19  0.88  -1.90   +0.84
mean time per run (training + test): 420 s on cpu, 2 threads
```

Les 🔮 : le cosinus (avec son warmup) gagne **+4,39** points, bien plus que +0,5 ; le label smoothing **−0,18**, entre −0,5 et +0,5 ; mixup **−1,90**, moins de −0,5 ; l'écart-type d'une ligne, **0,9 à 1,1** point, plus que 0,5. La durée moyenne (420 s) mélange des entraînements faits pendant que la machine partagée était chargée (jusqu'à 900 s) et d'autres faits au calme (environ 300 s).

Une observation qui servira en P16 : la graine 1 donne le meilleur résultat de **chaque** ligne. Une même graine fixe la même initialisation et le même ordre des batchs dans les quatre lignes ; les différences **graine par graine** sont donc bien plus stables que les lignes elles-mêmes. Cosinus moins base : +4,69, +4,45, +4,02 ; label smoothing moins cosinus : −0,55, −0,30, +0,30 ; mixup moins label smoothing : −2,09, −1,94, −1,66. Comparer des paires, et non des moyennes, est l'idée du test apparié.

</details>

---

## Étape G · Conclure (15 min)

Écris dans ta feuille, en cinq phrases au plus :

1. pour chaque astuce, si son gain dépasse la variation d'une graine à l'autre (compare le gain à l'écart-type des deux lignes concernées) ;
2. si le **sens** du tableau 6 de *Bag of Tricks* est reproduit, ligne par ligne ;
3. au moins deux écarts entre ton expérience et celle du papier, et l'effet que chacun peut avoir.

<details>
<summary>Référence</summary>

Une conclusion possible :

1. Le warmup et le cosinus gagnent nettement (+4,4 points, quatre fois l'écart-type d'une ligne, et +4,0 à +4,7 graine par graine) ; le label smoothing ne fait rien de mesurable ici (−0,2, dans le bruit, des écarts par graine de signes opposés) ; mixup coûte nettement (−1,9 point, du même signe pour les trois graines).
2. Le sens du tableau 6 n'est reproduit que pour la première astuce : le papier gagne aussi avec le label smoothing (+0,40) et mixup (+0,84) ; et notre gain du cosinus est bien plus grand que le sien (+0,75).
3. Les écarts qui peuvent l'expliquer : 15 epochs au lieu de 120 (et 200 avec mixup, que le papier dit plus lent à converger) ; 10 000 images de CIFAR-10 au lieu de 1,28 million d'ImageNet, un modèle 100 fois plus petit (moins de risque de sur-confiance, donc moins à gagner du label smoothing) ; une ligne de base sans warmup (celle du papier en a déjà un, et elle a d'autres astuces) : notre ligne « cosine » mesure donc le warmup **et** le cosinus, qu'il faudrait séparer par une ligne de plus ; et une normalisation par canal au lieu de la moyenne par pixel.

L'étape H teste la première hypothèse sur mixup : que devient son gain quand l'entraînement double ?

</details>

---

## Étape H · 🔮 📏 Mixup a-t-il besoin de temps ? (facultatif : 10 min de travail, 40 min de calcul sur 2 vCPU)

*Bag of Tricks* allonge l'entraînement de 120 à 200 epochs quand il ajoute mixup. Teste cette hypothèse à ton échelle : les lignes `smoothing` et `mixup` seulement, sur **30** epochs au lieu de 15, avec deux graines.

**H1. 🔮 Prédis** le gain de mixup (par rapport à `smoothing`) sur 30 epochs : plus négatif que les −1,9 points de l'étape F, entre −1,9 et 0, ou positif ?

**H2. Lance**, puis affiche le tableau de ces seuls entraînements (`--report` filtre sur les options, dont `--epochs`) :

```bash
nohup python ablation.py --rows smoothing mixup --epochs 30 --seeds 0 1 --print-every 10 > ablation30.log 2>&1 &
python ablation.py --report --epochs 30        # quand ablation30.log se termine par le tableau
```

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
smoothing seed 0: test top-1 76.98 %, 587 s
mixup seed 0: test top-1 77.81 %, 579 s
smoothing seed 1: test top-1 77.92 %, 571 s
mixup seed 1: test top-1 77.59 %, 593 s

Settings: {'per_class': 1000, 'epochs': 30, 'batch_size': 128, 'lr': 0.1, 'warmup_epochs': 1.0, 'epsilon': 0.1, 'mixup_alpha': 0.2}; test set: 10,000 images
row        seeds test top-1 (%) per seed        mean   std   gain   paper gain (ImageNet)
smoothing      2 76.98 77.92                   77.45  0.66          +0.40
mixup          2 77.81 77.59                   77.70  0.16  +0.25   +0.84
mean time per run (training + test): 583 s on cpu, 2 threads
```

Entre −1,9 et 0… ou au-delà : sur 30 epochs, mixup passe de **−1,90** à **+0,25** point (+0,83 avec la graine 0, −0,33 avec la graine 1). Son coût disparaît quand l'entraînement s'allonge, comme *Bag of Tricks* le laissait prévoir ; avec deux graines aux écarts de signes opposés, un **gain** n'est pas démontré pour autant. Les deux lignes gagnent 6 à 7 points en doublant les epochs (71,09 → 77,45 pour `smoothing`) : à cette échelle, la durée compte bien plus que les astuces. (La colonne « paper gain » de la ligne `smoothing` est celle de son tableau d'origine : ici, la ligne précédente n'est pas dans le tableau.)

</details>

---

## Étape I · 🚀 Extension facultative : l'échelle complète sur Kaggle

Le même script tourne sur GPU, avec les 50 000 images d'entraînement et un entraînement plus long. Dans un notebook Kaggle (réglage *Accelerator* : « GPU T4 x2 » ; le script n'en utilise qu'une), copie les fichiers du kit et tes trois katas dans le même dossier, active Internet (réglage *Internet on*, pour télécharger CIFAR-10), puis :

```bash
python ablation.py --per-class 5000 --epochs 60 --seeds 0 1 2 --device cuda --data /kaggle/working/data
```

Tes katas sont importés depuis `../katas` : sur Kaggle, mets-les dans un dossier `katas` à côté du dossier du kit, ou dans le même dossier que `ablation.py` (le script cherche aussi là). Durée et résultats : **à valider sur Kaggle** (aucune référence mesurée à la génération). La question à te poser : les gains de mixup et du label smoothing changent-ils de signe quand l'entraînement s'allonge ?

---

## Étape J · Nettoyage (2 min)

> ⚠️ **Suppression sans retour** — `rm -rf` supprime les dossiers et leur contenu, sans confirmation ni corbeille : vérifie d'abord que tu es bien dans `mon_travail/P15_papier_code/lab` (`pwd`).

```bash
pwd
rm -rf models __pycache__
du -sh data results
```

`models/` contient les poids ImageNet (47 Mo), retéléchargeables. **Garde `results/`** : quelques Ko, tes mesures, que tu pourras analyser en P16 avec les outils statistiques qu'il apporte (intervalles de confiance, tests). `data/` (330 Mo environ, `du -sh` affiche la taille d'un dossier) peut être supprimé si la place manque : `cifar10.py` le reconstruit à l'identique (mêmes fichiers, mêmes empreintes).
