# P08 · Lab — entraîner comme un professionnel, puis mener l'enquête (exercices P08.17 et P08.18)

| | |
|---|---|
| **Machines** | 🖥️ la VM `dev` (CPU seulement) ; la VM `services` pour MLflow (P05), jointe par le tunnel `services-mlflow` |
| **Durée** | 3 h environ, en deux séances possibles : A à F (1 h 45, exercice P08.17), puis G et H (1 h 15, exercice P08.18) |
| **Ce qui change** | torchvision 0.26.0 dans l'environnement `.venv` du workbook (2 Mo) ; `/data/fashion-mnist` (82 Mo) ; `/data/trivision/` : l'archive, les images et le cache (environ 115 Mo) ; une dizaine de runs dans l'expérience MLflow `P08-fashion-mnist` ; le dossier `mon_travail/P08_boucle_entrainement/` (avec `lab/ckpt/`, environ 15 Mo) |
| **Prérequis** | la fiche (§1 à §4 pour A à F, §6 pour G, §4 pour H) ; les katas P08.8 à P08.11 réussis avant les étapes C à F ; P08.9 et P08.10 avant l'étape H ; le serveur MLflow de P05 en marche |
| **Snapshot conseillé** | aucun : rien ne touche au système |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération du module : 2 vCPU d'un Xeon récent, 8 Gio de mémoire, Python 3.13, PyTorch 2.11.0, torchvision 0.26.0, MLflow 3.18.0 (un serveur local, avec SQLite, à la place de celui de `services`). Ta VM `dev` a 12 vCPU : les **durées** seront plus courtes, mais les losses et les accuracies doivent se retrouver **à l'identique** ou presque. Un calcul réparti sur plus de threads additionne dans un autre ordre (P05 §2) : les derniers chiffres peuvent changer ; les conclusions, non.

> ⚠️ **Une commande à la fois** — Colle les commandes une par une et lis le résultat de chacune. Si une commande affiche une erreur, arrête-toi et corrige avant de continuer.

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille de réponses (`06_mes_reponses.md`) **avant** de lancer la commande. Les résultats attendus d'une étape à prédiction sont repliés : ouvre-les **après** ta mesure. Une prédiction fausse n'est pas une faute : c'est elle qui fixe ce que tu as appris.

---

## Étape A · Préparer (15 min)

**A1. Démarrer le module.** Dans la VM `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
python tools/start_module.py P08
```

**Résultat attendu** (extrait) : une ligne `✅ créé` par fichier copié dans `mon_travail/P08_boucle_entrainement/` (dix katas, ta feuille de réponses, et les onze fichiers du kit du lab dans `lab/`).

**A2. torchvision, version CPU.** torchvision est la bibliothèque de PyTorch pour la vision : des datasets prêts à télécharger (dont Fashion-MNIST), des transformations d'images, des modèles. Comme PyTorch (P07, étape A), on installe sa version CPU **d'abord**, depuis le dépôt de PyTorch, puis le reste :

```bash
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
```

**Résultat attendu** : la première commande ajoute `+ torchvision==0.26.0+cpu` (torch est déjà là depuis P07) ; la deuxième ne change rien ; la troisième affiche `2.11.0+cpu 0.26.0+cpu`.

**A3. Fashion-MNIST.** Le dataset du ch. 23, rangé sur le disque de données de la VM (`/data`, le SSD, P01) :

```bash
cd mon_travail/P08_boucle_entrainement/lab
python -c "
from torchvision import datasets
for train in (True, False):
    datasets.FashionMNIST('/data/fashion-mnist', train=train, download=True)
"
du -sh /data/fashion-mnist
```

torchvision télécharge les quatre fichiers d'origine (60 000 images d'entraînement, 10 000 de test, et leurs labels), vérifie l'empreinte MD5 de chacun (une empreinte calculée par l'algorithme MD5, P04 ; fiche §6), puis les décompresse. **Résultat attendu** : quatre barres de progression, puis `82M	/data/fashion-mnist`. Une seconde exécution ne télécharge plus rien.

**A4. MLflow.** Le serveur de P05 tourne sur `services` ; on le joint par le tunnel :

```bash
ssh -fN services-mlflow
echo $MLFLOW_TRACKING_URI
curl -s $MLFLOW_TRACKING_URI/health; echo
```

**Résultat attendu** : `http://127.0.0.1:5001`, puis `OK`. Si `curl` ne répond rien, vérifie que la pile MLflow tourne sur `services` (P05, étape B : `docker compose ps`). Sur ton ordinateur, ouvre aussi le tunnel (P05, étape B) et l'adresse **http://127.0.0.1:5001** : tu y suivras tes runs.

---

## Étape B · Regarder les données (10 min)

**B1.** Lis `fmnist.py` (le dataset, les loaders, le modèle, les deux boucles), puis :

```bash
python look.py
```

**Résultat attendu** (sortie réelle) :

```text
inputs (128, 1, 28, 28) torch.float32, mean 0.045, std 1.025, min -0.810, max 2.023
labels (128,) torch.int64, counts per class in this batch: [10, 14, 14, 15, 18, 11, 16, 7, 12, 11]
figure: batch.png
```

**B2. Regarder vraiment.** Ouvre `batch.png` (dans VS Code connecté à la VM, ou copie-le sur ton ordinateur avec `scp dev:WorkbookProdIA/mon_travail/P08_boucle_entrainement/lab/batch.png .`). Ce sont les 32 premières images du **premier batch**, telles que le modèle les reçoit (normalisation défaite pour l'affichage), avec leur label. Note dans ta feuille : (a) chaque label correspond-il à l'image ? (b) la moyenne et l'écart-type des entrées sont-ils ceux d'entrées normalisées ? (c) les classes sont-elles mélangées dans ce batch ? C'est le contrôle 1 du §4 : il ne coûte rien, et il attrape les bugs de données les plus graves.

---

## Étape C · 🔮 Les contrôles d'avant entraînement (15 min)

**C1. 🔮 Deux prédictions.** `sanity.py` mesure la loss initiale du CNN de `fmnist.py` sur les 10 000 images de validation (ton kata P08.9), puis essaie de surapprendre 32 images d'entraînement (ton kata P08.10 : Adam, learning rate 0,01, au plus 300 pas, seuil 0,05). **Avant de lancer**, note : (1) la loss initiale attendue, à deux décimales ; (2) le nombre de pas pour passer sous 0,05 : moins de 50, entre 50 et 300, ou jamais ? (Le petit MLP de la fiche, §4, y arrivait en 25 pas sur 32 exemples **aléatoires** ; ici, le modèle a 106 000 paramètres, et les 32 images sont de vraies images, à reconnaître.)

```bash
python sanity.py
```

<details>
<summary>Résultat attendu (à ouvrir après avoir noté tes prédictions et lancé le script)</summary>

```text
1. initial loss: expected 2.3026 (ln 10), measured 2.3087 on the 10000 validation images
2. overfit one batch of 32 images: OK after 20 steps (0.2 s), loss 2.355 -> 0.0301
   step   0: loss 2.3553
   step  10: loss 0.4009
```

</details>

**C2. Les tests du modèle.** `test_fmnist.py` (fiche §5) contient six tests sur des tenseurs aléatoires, dont deux appellent tes katas P08.8 et P08.10 :

```bash
python -m pytest test_fmnist.py -q
```

**Résultat attendu** : `6 passed` en 2 à 4 secondes.

**C3. Casser exprès.** Un test qui ne peut pas échouer ne protège de rien (fiche §5, « Comment vérifier »). Dans **ta** copie de `fmnist.py`, ajoute une ligne `nn.Softmax(dim=1),` juste après la dernière `nn.Linear` de `build_model`, puis relance `python sanity.py` et `python -m pytest test_fmnist.py -q`. Note : quel contrôle voit le bug, lequel ne le voit pas, et pourquoi (fiche §4, le tableau des modèles cassés ; sur de vraies images, la loss reste **au-dessus** du plancher $\ln(1 + 9/e) \approx 1{,}461$, sans forcément l'atteindre). **Retire la ligne** ensuite, et vérifie que les six tests repassent.

---

## Étape D · 🔮 📏 Le learning rate (20 min)

**D1. 🔮 Ta prédiction.** `lr_find.py` lance ton range test (kata P08.11) sur le CNN : AdamW, batches de 128, de $10^{-6}$ à 10 en 200 pas au plus. **Avant de lancer** : dans quelle décennie tombera la suggestion (de $10^{-5}$ à $10^{-4}$, de $10^{-4}$ à $10^{-3}$, de $10^{-3}$ à $10^{-2}$, de $10^{-2}$ à $10^{-1}$) ?

```bash
python lr_find.py
```

**Résultat attendu** : une dizaine de secondes, une dizaine de lignes `lr …: smoothed loss …`, la suggestion, et la figure `lr_find.png` (ouvre-la). Les valeurs de la machine de génération sont dans le corrigé (P08.17) : compare **après** avoir écrit ta prédiction.

**D2. 📏 🔮 Trois learning rates.** Le range test donne un ordre de grandeur ; la validation tranche. Trois entraînements courts (3 epochs, 20 000 images d'entraînement), avec ta suggestion $s$, $s/10$ et $10\,s$. **Avant de lancer**, prédis lequel aura la meilleure `val_acc` à l'epoch 3. Remplace `S`, `S_DIV_10` et `S_MUL_10` par tes valeurs (par exemple, si ta suggestion était `5e-4` : `5e-5`, `5e-4` et `5e-3`) :

```bash
for lr in S_DIV_10 S S_MUL_10; do
  python train.py --run-name lr-$lr --lr $lr --epochs 3 --train-size 20000
done
```

`for … do … done` est une boucle du shell : elle lance la commande trois fois, avec `$lr` remplacé par chaque valeur. Remplis ce tableau :

| Learning rate | `train_loss` de l'epoch **1** | `val_acc` de l'epoch **3** | Durée d'une epoch |
|---|---|---|---|
| $s/10$ | | | |
| $s$ | | | |
| $10\,s$ | | | |

<details>
<summary>Références (génération, 2 vCPU ; à ouvrir après ta mesure)</summary>

| Learning rate | `train_loss` de l'epoch 1 | `val_acc` de l'epoch 3 | Durée d'une epoch |
|---|---|---|---|
| 1,6e-3 ($s/10$) | 0,5646 | 0,8852 | 5,2 s |
| 1,6e-2 ($s$) | 0,9676 | 0,8839 | 5,1 s |
| 1,6e-1 ($10\,s$) | 4,6647 | 0,6990 | 4,8 s |

</details>

Dans MLflow, coche les trois runs `lr-…` de l'expérience `P08-fashion-mnist`, puis **Compare** : superpose les courbes de `val_acc` et de `train_loss`. Écris ta conclusion : quel learning rate garderais-tu pour un entraînement de 6 epochs sur toutes les données, et pourquoi ? (`train.py` prend `2e-3` par défaut.)

---

## Étape E · 📏 Un entraînement suivi (15 min)

**E1.** L'entraînement complet, avec les réglages par défaut de `train.py` (dont le learning rate `2e-3`, quelle que soit ta conclusion de D2 : l'étape F compare d'autres runs à celui-ci, et ils doivent avoir **exactement** les mêmes options) : 6 epochs sur 50 000 images, puis une **seule** évaluation sur le test (`--test`) :

```bash
python train.py --run-name baseline --test
```

**Résultat attendu** (sortie réelle, 76 s sur la machine de génération ; les lignes `🏃 View run …` de MLflow donnent le lien du run) :

```text
epoch 1/6  train_loss 0.4452  val_loss 0.3238  val_acc 0.8816  lr 2.00e-03  grad_norm 2.14  11.5 s
epoch 2/6  train_loss 0.3128  val_loss 0.3168  val_acc 0.8822  lr 1.87e-03  grad_norm 1.70  11.5 s
epoch 3/6  train_loss 0.2741  val_loss 0.2685  val_acc 0.9013  lr 1.50e-03  grad_norm 1.56  11.8 s
epoch 4/6  train_loss 0.2414  val_loss 0.2410  val_acc 0.9088  lr 1.00e-03  grad_norm 1.50  11.4 s
epoch 5/6  train_loss 0.2191  val_loss 0.2328  val_acc 0.9145  lr 5.00e-04  grad_norm 1.50  12.0 s
epoch 6/6  train_loss 0.2029  val_loss 0.2278  val_acc 0.9164  lr 1.34e-04  grad_norm 1.39  11.9 s
best epoch 6 (val_loss 0.2278), weights in ckpt/baseline/best.pt
test_loss 0.2417  test_acc 0.9123
```

**E2. 📏 Tes mesures.**

| Mesure | Ta valeur | Référence (génération, 2 vCPU) |
|---|---|---|
| durée d'une epoch | | 11,4 à 12,0 s |
| `val_acc` de l'epoch 6 | | 0,9164 |
| `test_acc` | | 0,9123 |

**E3. Dans MLflow.** Ouvre le run `baseline` : ses **paramètres** (tous les arguments, la version de PyTorch, le nombre de threads), ses **métriques** (clique sur `val_acc` : une courbe par epoch), son **artefact** `best.pt`, son statut `FINISHED`. Note le nombre de threads (`threads`) : 2 sur la machine de génération ; combien chez toi ? Le learning rate (`lr`) suit-il bien un cosinus, de 2e-3 vers 0 ?

---

## Étape F · 🔮 Interrompre et reprendre (20 min)

**F1. 🔮 Deux prédictions.** Tu vas relancer le même entraînement sous le nom `resumed`, le « planter » après l'epoch 3, et le reprendre avec ton kata P08.8. Puis tu feras la même reprise **sans** restaurer les générateurs aléatoires (`--forget-rng` : ce que donnerait un checkpoint incomplet). Les commandes de F2 et F3 n'ont pas d'option `--lr` : elles gardent les réglages de `baseline` (si tu avais changé un réglage en E1, ajoute-le ici aussi). **Avant de lancer** : (1) les poids finaux de `resumed` seront-ils identiques au bit à ceux de `baseline` (oui ou non) ? (2) Ceux de la reprise sans les générateurs : (a) identiques au bit, (b) quelques tenseurs différents, avec des écarts de moins de 0,01, ou (c) presque tous les tenseurs différents, avec des écarts de l'ordre de 0,1 ? Et sa `val_acc` finale : plus haute, égale à 0,005 près, ou plus basse de plus de 0,02 que celle de `baseline` ?

**F2. Le plantage.**

```bash
python train.py --run-name resumed --stop-after 3
echo "exit status: $?"
ls -l ckpt/resumed
```

**Résultat attendu** : les trois premières lignes de l'étape E, identiques, puis :

```text
simulated crash after epoch 3: resume with --resume
exit status: 1
-rw-r--r-- 1 … 429413 … best.pt
-rw-r--r-- 1 … 1302203 … last.pt
```

`$?` est le code de sortie de la dernière commande : 0 pour un succès, autre chose pour un échec, comme après un vrai plantage. Dans MLflow, le run `resumed` est marqué `FAILED`. `last.pt` est trois fois plus gros que `best.pt` : il contient aussi les deux moments d'AdamW pour chaque paramètre, et le reste du §3.

**F3. Deux reprises.** On copie le checkpoint pour la reprise « oublieuse », puis on reprend les deux :

```bash
cp -r ckpt/resumed ckpt/forgetful
python train.py --run-name resumed --resume
python train.py --run-name forgetful --resume --forget-rng
```

Chaque reprise commence par une ligne `resumed from ckpt/…/last.pt: epoch 3 done, best val_loss 0.2685 (epoch 3)`, puis affiche les epochs 4 à 6 ; note leurs `val_acc`.

<details>
<summary>Résultat attendu de la première reprise (à ouvrir après F4)</summary>

```text
resumed from ckpt/resumed/last.pt: epoch 3 done, best val_loss 0.2685 (epoch 3)
epoch 4/6  train_loss 0.2414  val_loss 0.2410  val_acc 0.9088  lr 1.00e-03  grad_norm 1.50  11.2 s
epoch 5/6  train_loss 0.2191  val_loss 0.2328  val_acc 0.9145  lr 5.00e-04  grad_norm 1.50  11.5 s
epoch 6/6  train_loss 0.2029  val_loss 0.2278  val_acc 0.9164  lr 1.34e-04  grad_norm 1.39  11.3 s
best epoch 6 (val_loss 0.2278), weights in ckpt/resumed/best.pt
```

</details>

**F4. Le verdict.** `same_weights.py` compare deux fichiers de poids, tenseur par tenseur, avec `torch.equal` :

```bash
python same_weights.py ckpt/baseline/final_weights.pt ckpt/resumed/final_weights.pt
python same_weights.py ckpt/baseline/final_weights.pt ckpt/forgetful/final_weights.pt
```

Note les deux sorties, et compare-les à tes prédictions. Dans MLflow : le run `resumed` est-il maintenant `FINISHED`, et sa courbe `val_acc` continue-t-elle sans trou de l'epoch 1 à l'epoch 6 ? (`train.py` a rouvert le même run grâce à l'identifiant gardé dans le checkpoint.) Le run `forgetful` est un run **neuf**, qui commence à l'epoch 4.

---

## Étape G · 🔮 📏 Les données de TriVision (25 min)

> 🔗 La fiche §6 explique le choix de TrashNet, sa licence et ses limites. Ici, tu le télécharges, tu le vérifies, et tu écris sa fiche des données.

**G1. Télécharger et vérifier.** Lis le début de `trivision.py` (la révision figée, l'empreinte), puis :

```bash
python trivision.py download --dest /data/trivision
sha256sum /data/trivision/trashnet-resized.zip
```

**Résultat attendu** (sortie réelle) :

```text
downloading https://huggingface.co/datasets/garythung/trashnet/resolve/94cd17ebfd6702bf62281d3c89f22ff649815b46/dataset-resized.zip
trashnet-resized.zip: 42834870 bytes, SHA-256 OK
extracted 2527 images into /data/trivision/images
c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c  /data/trivision/trashnet-resized.zip
```

**G2. Les défauts.**

```bash
python trivision.py check --dest /data/trivision
```

**Résultat attendu** : la sortie du §6 de la fiche (2 527 images, toutes en 512 × 384 et en RGB, trois conflits d'étiquettes). Ouvre les six images en conflit (`/data/trivision/images/glass/glass115.jpg`…) : à ton avis, quelle étiquette est la bonne pour chacune ? Note ton avis ; la décision du workbook reste de les exclure toutes les six (fiche §6).

**G3. Le découpage figé.**

```bash
python trivision.py split --dest /data/trivision
```

**Résultat attendu** (sortie réelle) :

```text
train:  1765  cardboard 283  glass 348  metal 287  paper 416  plastic 336  trash 95
val  :   378  cardboard 60  glass 75  metal 61  paper 89  plastic 72  trash 21
test :   378  cardboard 60  glass 75  metal 61  paper 89  plastic 72  trash 21
identical to the official split trivision_split.csv: True
```

Ton découpage (`my_split.csv`) est identique, octet pour octet, au découpage officiel du kit : même code, mêmes images, même graine.

**G4. Regarder.**

```bash
python trivision.py look --dest /data/trivision
python trivision.py look --dest /data/trivision --scramble
```

Ouvre `look.png` (24 images de l'entraînement, réduites à 128 × 96) et `look_scrambled.png` : les **mêmes** images, passées par un `reshape` au lieu d'un `permute` (le bug de P08.15). Note ce qui permettrait de reconnaître ce bug d'un coup d'œil.

**G5. Le cache.** Décoder un JPEG de 512 × 384 et le réduire coûte du temps à chaque epoch ; `cache` le fait **une fois**, et range toutes les images réduites à 64 × 48 dans un seul fichier de tenseurs `uint8` :

```bash
python trivision.py cache --dest /data/trivision
```

**Résultat attendu** (sortie réelle) :

```text
/data/trivision/cache_64x48.pt: 23.3 MB in 4.4 s; shapes: train (1765, 3, 48, 64), val (378, 3, 48, 64), test (378, 3, 48, 64)
train mean per channel (R, G, B): [0.6718, 0.6391, 0.6049]; std: [0.2004, 0.2006, 0.2237]
```

La moyenne et l'écart-type de chaque canal, calculés sur l'entraînement **seulement**, servent à normaliser toutes les parties (ch. 23, §23.5.6).

**G6. 📏 🔮 Décoder ou lire le cache ?** `bench_loading.py` mesure **une epoch de chargement seul** (aucun entraînement) des 1 765 images d'entraînement, de deux façons (en décodant les JPEG ; en lisant le cache), avec 0, 2, 4 et 8 workers. **Avant de lancer** : (1) combien de fois le cache sera-t-il plus rapide que les JPEG, sans worker : 2, 10, 50 fois ? (2) Les workers accélèrent-ils les JPEG ? Le cache ?

```bash
python bench_loading.py /data/trivision 0 2 4 8
```

| Données | `num_workers` | Ta durée |
|---|---|---|
| JPEG | 0 | |
| JPEG | 2 | |
| JPEG | 4 | |
| JPEG | 8 | |
| cache | 0 | |
| cache | 2 | |
| cache | 4 | |
| cache | 8 | |

<details>
<summary>Références (génération, 2 vCPU ; à ouvrir après ta mesure)</summary>

| Données | 0 worker | 2 workers | 4 workers | 8 workers |
|---|---|---|---|---|
| JPEG | 2,95 s | 1,72 s | 1,70 s | 2,26 s |
| cache | 0,05 s | 0,15 s | 0,17 s | 0,23 s |

Avec 4 et 8 workers, PyTorch avertit qu'il y a plus de workers que de cœurs (fiche §1).

</details>

Ta VM a 12 vCPU, la machine de génération 2 : le nombre de workers utiles n'est pas le même. Écris ta conclusion : quand des workers sont-ils utiles, et quand coûtent-ils ?

**G7. La fiche des données.** Dans ta feuille (P08.18), écris la fiche des données de TriVision avec le modèle de la fiche §6 (encadré 🧩) : **Provenance**, **Contenu**, **Défauts connus**, **Usage** (licence et attribution comprises), **Découpage**, **Reproduire** (commandes et empreinte). Appuie-toi sur la fiche §6 et sur **tes** sorties. Elle servira au projet PJ2.

---

## Étape H · L'enquête : la loss ne baisse pas (35 min)

> 🔗 La méthode est celle du §4 de la fiche. **Un seul changement à la fois**, et un journal : pour chaque contrôle, le symptôme, l'hypothèse, le contrôle et son résultat, la conclusion.

**H1. Le signalement.** Un collègue a écrit `mystery_train.py`, un premier classifieur TriVision (un petit CNN sur le cache de G5), avant de partir en vacances : « ça tourne, mais ça n'apprend pas ». Lis le script, puis lance-le :

```bash
python mystery_train.py
```

**Résultat attendu** (sortie réelle, extrait ; 30 s pour 15 epochs sur la machine de génération) :

```text
epoch  1  train_loss 2.0738  val_loss 2.0043  val_acc 0.159  1.8 s
epoch  2  train_loss 1.9651  val_loss 1.9970  val_acc 0.159  1.9 s
epoch  3  train_loss 1.9650  val_loss 1.9970  val_acc 0.159  1.7 s
…
epoch 15  train_loss 1.9650  val_loss 1.9970  val_acc 0.159  1.7 s
```

Commence ton journal : le symptôme, chiffré. Compare la loss à $\ln 6$, et l'accuracy à la part de chaque classe dans la validation (G3).

**H2. Les contrôles, dans l'ordre du §4.** Le script est découpé en morceaux que tu peux appeler un par un dans Python (`python`, depuis le dossier `lab/`). Pour commencer :

```python
import sys

import torch

sys.path.insert(0, "../katas")  # to import your katas too: from initial_loss import ...
from mystery_train import Config, build_loaders, build_model, build_optimizer, train_one_epoch

config = Config(cache="/data/trivision/cache_64x48.pt")
torch.manual_seed(config.seed)
train_loader, val_loader = build_loaders(config)
images, labels = next(iter(train_loader))
print(images.shape, images.mean().item(), images.std().item())
print(labels)
```

Puis, à toi : regarder les données (contrôle 1), calculer une baseline (2), mesurer la loss initiale avec ton kata P08.9 (3), surapprendre un batch **mélangé** avec ton kata P08.10 (4), regarder les sorties du modèle (leurs valeurs, leur plus petite et leur plus grande valeur), et suivre le learning rate pendant une epoch (`build_optimizer` rend l'optimiseur et le planning ; `scheduler.get_last_lr()` donne le learning rate courant). Les indices de P08.18 disent comment faire chaque contrôle, sans dire ce qu'il trouve.

**H3. Corriger, un bug à la fois.** Pour chaque bug trouvé : corrige-le dans **ta** copie de `mystery_train.py`, relance `python mystery_train.py --epochs 3`, et note dans ton journal ce qui a changé. Un bug peut en cacher un autre : après la première correction, le symptôme change, et c'est une nouvelle enquête. Ajoute aussi à l'affichage de chaque epoch le learning rate : un script de production le journalise toujours (fiche §2).

**H4. Le critère de fin.** Quand tu penses avoir tout trouvé :

```bash
python mystery_train.py
```

Le lab est réussi si les **trois** conditions sont remplies :
1. la loss d'entraînement baisse d'epoch en epoch et passe **sous 0,75** à l'epoch 15 ;
2. la `val_acc` atteint **au moins 0,60** à l'epoch 15 ;
3. ton kata P08.10 réussit à surapprendre un batch mélangé de 32 images avec `build_model()` (moins de 300 pas).

Il y a **trois** bugs ; ces conditions ne sont toutes remplies que lorsqu'ils sont tous corrigés. Compare ton journal au corrigé (P08.18) seulement à la fin.

---

## Nettoyage

- **Garde** `/data/fashion-mnist` et `/data/trivision` (avec `trashnet-resized.zip`, `images/` et le cache) : le module P09 et le projet PJ2 s'en servent.
- Supprime les checkpoints du lab quand tu as fini (environ 15 Mo) : `rm -r ckpt/` dans `lab/`.
- Dans MLflow, tu peux supprimer les runs `lr-…`, `forgetful` et `resumed` (coche-les, puis **Delete**) ; garde `baseline`, ta référence pour P09.
- Ferme le tunnel si tu n'en as plus besoin : `pkill -f "ssh -fN services-mlflow"`.

## Ce que tu as maintenant

- un CNN Fashion-MNIST entraîné par un script de production, suivi dans MLflow, repris au bit près après un plantage ;
- tes contrôles d'avant entraînement (loss initiale, surapprentissage d'un batch, range test) et des tests du modèle ;
- le dataset de TriVision téléchargé, vérifié, découpé et mis en cache, et sa fiche des données ;
- un journal d'enquête sur un entraînement cassé, à raconter en entretien (P08.19).
