# P18 · Lab — Apprendre sans étiquettes, puis réutiliser les modèles de fondation sur TriVision (exercices P18.10 et P18.11)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` (étapes A à G, I) ; 🚀 un notebook Kaggle « GPU T4 x2 » (étape H) |
| **Durée** | 3 h 30 de travail (avec l'étape H), plus le calcul, qui tourne seul : sur les 2 vCPU de la machine de génération, 10 min pour l'étape C, 10 min pour l'étape D, 13 min pour l'étape E, 15 s pour l'étape F, 11 min pour l'étape G ; sans doute deux à quatre fois moins sur les 12 vCPU de ta VM |
| **Ce qui change** | le dossier `mon_travail/P18_autosupervise/lab/` : `runs/` (les encodeurs entraînés, quelques Mo), `embeddings/` (environ 25 Mo), `figures/` ; le cache de Hugging Face (`~/.cache/huggingface`, environ 2,7 Go pour les quatre modèles des étapes F et G ; à vider à l'étape I si tu manques de place) |
| **Prérequis** | la fiche ; le dataset de TriVision téléchargé en P08 (lab, étape G : `/data/trivision/images` et `/data/trivision/cache_64x48.pt`) ; les katas **réussis** avant les étapes qui les importent : P18.6 et P18.9 avant C, P18.7 avant E, P18.8 avant F |
| **Snapshot conseillé** | non : rien n'est installé hors de ton environnement Python |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération : **2 vCPU** (Xeon à 2,8 GHz), sans GPU. Sur ta VM `dev`, les durées seront plus courtes, et les nombres **très proches** sans être identiques au chiffre près : les sommes se font dans un autre ordre avec plus de fils de calcul, et un entraînement amplifie ces écarts minuscules. Ce sont les écarts entre méthodes qui comptent, pas la troisième décimale. Si une durée est dix fois celle de la référence, une autre charge occupe sans doute le CPU (une autre VM, un autre calcul) : les bibliothèques lancent un fil de calcul par cœur et se gênent ; attends la fin de l'autre calcul, ou limite les fils avec `OMP_NUM_THREADS=2 python …`.

Le chemin du lab :

```mermaid
flowchart LR
  A["A · préparer"] --> B["B · les vues<br>de SimCLR"]
  B --> C["C · 🔮 SimCLR<br>sans étiquettes<br>(P18.10)"]
  C --> D["D · sonde, k-NN,<br>supervisé, fine-tuning<br>(P18.10)"]
  A --> E["E · mini-DINO<br>et effondrement"]
  A --> F["F · un MAE<br>pré-entraîné"]
  A --> G["G · 🔮 modèles<br>de fondation,<br>zero-shot (P18.11)"]
  D --> H["H · 🚀 Kaggle"]
  G --> H
  H --> I["I · le rapport"]
```

---

## Étape A · Préparer (15 min)

**A1. Le kit.** Depuis la racine du dépôt, sur `dev`, avec ton environnement activé :

```bash
python tools/start_module.py P18                 # katas, feuille de réponses et kit du lab
python -c "import transformers, sklearn; print(transformers.__version__, sklearn.__version__)"
```

Aucun paquet nouveau : transformers (installé en P17) charge les modèles de fondation et sert d'oracle à plusieurs tests ; scikit-learn est l'oracle de ta sonde et de tes k plus proches voisins.

```text
5.21.0 1.6.1
```

**A2. Tes katas.** Le kit les importe ; leurs tests doivent passer :

```bash
python -m pytest modules/P18_autosupervise/tests -q
```

Résultat attendu, une fois les quatre katas faits : `72 passed`. Tant qu'il reste des ⏳, fais au moins P18.6 et P18.9 avant l'étape C.

**A3. Le dossier du lab et les données.** Toutes les commandes suivantes se lancent depuis `mon_travail/P18_autosupervise/lab/` :

```bash
cd mon_travail/P18_autosupervise/lab
ls
python trivision_data.py
python models.py
```

`trivision_data.py` relit le cache de P08 et le découpage officiel (`trivision_split.csv`, le même qu'en P08), et montre combien d'images garde chaque fraction d'étiquettes ; `models.py` compte les paramètres de l'encodeur (TriNet sans sa tête, la représentation : 256 valeurs) et de la tête de projection de SimCLR.

<details>
<summary>Référence (machine de génération)</summary>

```text
RAPPORT.md  evaluate.py  models.py       supervised.py        zero_shot.py
augment.py  mae_demo.py  plot_labels.py  trivision_data.py
embed.py    minidino.py  simclr.py       trivision_split.csv
train: (1765, 3, 48, 64), per class {'cardboard': 283, 'glass': 348, 'metal': 287, 'paper': 416, 'plastic': 336, 'trash': 95}
val  : (378, 3, 48, 64), per class {'cardboard': 60, 'glass': 75, 'metal': 61, 'paper': 89, 'plastic': 72, 'trash': 21}
test : (378, 3, 48, 64), per class {'cardboard': 60, 'glass': 75, 'metal': 61, 'paper': 89, 'plastic': 72, 'trash': 21}
fraction 0.05: 88 labeled training images
fraction 0.10: 178 labeled training images
fraction 0.25: 442 labeled training images
fraction 1.00: 1765 labeled training images
encoder: 388,896 parameters, output (2, 256)
projector: 98,944 parameters, output (2, 128)
classifier: 390,438 parameters
```

</details>

Si `/data/trivision/cache_64x48.pt` manque, refais l'étape G du lab de P08 (`python trivision.py download`, puis `cache`, avec `--dest /data/trivision`). Les images de **test** ne servent nulle part dans ce lab : elles sont gardées pour l'étude rigoureuse de PJ4.

---

## Étape B · Les vues de SimCLR (10 min)

```bash
python augment.py
```

Ouvre `figures/views.png` : la première photo d'entraînement de chaque classe (son nom à gauche), suivie de quatre vues tirées par les augmentations de SimCLR (fiche §1). Réponds dans ta feuille (P18.10) : pour quelle classe une augmentation te paraît-elle risquée, et pourquoi ?

**Comment vérifier** : presque chaque vue montre encore un morceau de l'objet ; une vue qui ne montre que le fond (le plus petit recadrage, 20 % de l'image, tombé à côté de l'objet) reste possible mais rare, et rend sa paire positive inutile.

---

## Étape C · 🔮 SimCLR sans étiquettes (15 min, plus 10 min de calcul ; P18.10)

🔮 **Avant de lancer**, écris tes trois prédictions de P18.10 dans ta feuille.

```bash
python simclr.py --out runs/simclr.pt
```

Le script entraîne l'encodeur et la tête de projection 100 époques sur les 1 765 photos d'entraînement, **sans leurs étiquettes**, avec **ton** `info_nce` (recette fixée d'avance, décrite en tête du fichier : batchs de 256, $\tau = 0{,}2$, AdamW, warmup puis cosinus). Toutes les 10 époques, un k plus proches voisins (ton `knn_classify`) mesure la validation **pour surveiller seulement** : rien n'est choisi avec.

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
encoder 388,896 + projector 98,944 parameters; 1765 images; cpu
epoch   1: loss 5.522 (6 s)
epoch   2: loss 5.111 (12 s)
epoch  10: loss 3.948, k-NN val 61.9% (59 s)
epoch  20: loss 3.523, k-NN val 61.4% (125 s)
epoch  30: loss 3.223, k-NN val 62.4% (189 s)
epoch  40: loss 3.142, k-NN val 63.2% (249 s)
epoch  50: loss 3.058, k-NN val 63.8% (308 s)
epoch  60: loss 2.964, k-NN val 64.3% (370 s)
epoch  70: loss 2.905, k-NN val 64.0% (430 s)
epoch  80: loss 2.879, k-NN val 64.8% (490 s)
epoch  90: loss 2.833, k-NN val 63.5% (550 s)
epoch 100: loss 2.838, k-NN val 63.0% (607 s)
wrote runs/simclr.pt (608 s in all)
```

La loss part sous $\ln 511 = 6{,}24$ (les deux vues d'une photo se ressemblent déjà un peu pour un réseau aléatoire) et descend à 2,84. Le moniteur k-NN, lui, bouge à peine : 61,9 % après 10 époques, 63 à 65 % ensuite. Une loss qui baisse ne garantit pas une représentation utile (fiche §5).

</details>

Une ligne `epoch` par époque s'affiche (la référence n'en montre qu'une partie).

**Comment vérifier** : `runs/simclr.pt` et `runs/simclr.json` (la configuration et l'historique) existent ; la loss de la dernière époque est nettement sous 5,5.

---

## Étape D · Sonde, k plus proches voisins, supervisé et fine-tuning (20 min, plus 10 min de calcul ; P18.10)

Cinq façons d'obtenir un classifieur de TriVision, à 5, 10, 25 et 100 % des étiquettes, toutes mesurées sur les 378 images de validation et ajoutées à `runs/results.jsonl` :

```bash
python evaluate.py --random --fractions 0.05 0.1 0.25 1.0                       # TriNet aléatoire
python evaluate.py --encoder runs/simclr.pt --fractions 0.05 0.1 0.25 1.0       # SimCLR gelé
for f in 0.05 0.1 0.25 1.0; do python supervised.py --fraction $f; done          # de zéro
for f in 0.05 0.1 0.25 1.0; do python supervised.py --fraction $f --init runs/simclr.pt; done  # fine-tuning
```

`evaluate.py` utilise **tes** `standardize`, `linear_probe` et `knn_classify` (P18.9) : pour chaque fraction, la régularisation de la sonde est choisie par validation croisée sur les seules images étiquetées, $k = 20$ et $\tau = 0{,}07$ sont fixés d'avance. `supervised.py` entraîne tout le réseau (800 pas, la recette de P16) de zéro, ou à partir de l'encodeur de SimCLR (`--init`, learning rate trois fois plus faible). La boucle `for f in …; do …; done` du shell lance la même commande pour chaque fraction.

<details>
<summary>Référence (machine de génération, 2 vCPU) : à ouvrir après avoir comparé à tes prédictions</summary>

```text
random TriNet             5% labels (  88 images): linear probe  46.8% (weight decay 0.01), k-NN  38.1%  [2 s]
random TriNet            10% labels ( 178 images): linear probe  47.6% (weight decay 0.0001), k-NN  45.0%  [2 s]
random TriNet            25% labels ( 442 images): linear probe  54.8% (weight decay 0.1), k-NN  50.0%  [3 s]
random TriNet           100% labels (1765 images): linear probe  63.8% (weight decay 0.01), k-NN  62.2%  [5 s]
simclr                    5% labels (  88 images): linear probe  50.3% (weight decay 0.01), k-NN  41.3%  [2 s]
simclr                   10% labels ( 178 images): linear probe  55.8% (weight decay 0.0001), k-NN  51.3%  [1 s]
simclr                   25% labels ( 442 images): linear probe  60.8% (weight decay 0.1), k-NN  55.0%  [1 s]
simclr                  100% labels (1765 images): linear probe  70.1% (weight decay 0.01), k-NN  63.0%  [3 s]
supervised TriNet         5% labels (  88 images), scratch: train 100.0%, validation  53.2%  [43 s]
supervised TriNet        10% labels ( 178 images), scratch: train 100.0%, validation  59.8%  [43 s]
supervised TriNet        25% labels ( 442 images), scratch: train  99.1%, validation  68.8%  [50 s]
supervised TriNet       100% labels (1765 images), scratch: train  91.4%, validation  78.8%  [86 s]
simclr + fine-tuning      5% labels (  88 images), fine-tuning: train 100.0%, validation  53.4%  [42 s]
simclr + fine-tuning     10% labels ( 178 images), fine-tuning: train 100.0%, validation  63.2%  [43 s]
simclr + fine-tuning     25% labels ( 442 images), fine-tuning: train  99.5%, validation  70.4%  [43 s]
simclr + fine-tuning    100% labels (1765 images), fine-tuning: train  92.4%, validation  78.3%  [81 s]
```

La lecture de ces nombres est dans la fiche (§5, mesures de référence). Avec 178 images étiquetées, le réseau supervisé atteint 100 % sur ses images d'entraînement et 59,8 % en validation : il les a apprises par cœur.

</details>

**Comment vérifier** : `runs/results.jsonl` a au moins 16 lignes (le fichier se complète à chaque commande ; si une mesure figure deux fois, `plot_labels.py` garde la dernière) ; la régularisation choisie (`weight decay`) varie selon la fraction : elle vient de la validation croisée, pas de toi.

---

## Étape E · Le mini-DINO et l'effondrement (10 min, plus 13 min de calcul ; fiche §2)

Trois entraînements de 30 époques (390 pas) avec **tes** fonctions de P18.7 : la recette complète, puis sans centrage, puis sans affûtage (température du professeur égale à celle de l'élève) :

```bash
python minidino.py
python minidino.py --mode no-center
python minidino.py --mode no-sharpen
```

Regarde, époque par époque, l'entropie par image et le nombre de prototypes utilisés (définis en tête de `minidino.py` et dans la fiche §2), puis la précision k-NN finale. Note les trois lignes finales dans `RAPPORT.md`.

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
mode full: center True, teacher temperature 0.04, student temperature 0.1; 390 steps; ln K = 4.85
epoch   1: loss 4.204, entropy per image 1.90, prototypes in use    6.7 (8 s)
epoch  30: loss 3.467, entropy per image 2.88, prototypes in use   35.6 (247 s)
k-NN validation accuracy of the student's representation: 64.8%
wrote runs/minidino_full.json
mode no-center: center False, teacher temperature 0.04, student temperature 0.1; 390 steps; ln K = 4.85
epoch   1: loss 3.195, entropy per image 0.04, prototypes in use    1.0 (9 s)
epoch  30: loss 0.225, entropy per image 0.18, prototypes in use    1.6 (261 s)
k-NN validation accuracy of the student's representation: 58.2%
wrote runs/minidino_no-center.json
mode no-sharpen: center True, teacher temperature 0.1, student temperature 0.1; 390 steps; ln K = 4.85
epoch   1: loss 4.817, entropy per image 4.76, prototypes in use  116.5 (9 s)
epoch  30: loss 4.833, entropy per image 4.81, prototypes in use  126.5 (260 s)
k-NN validation accuracy of the student's representation: 61.4%
wrote runs/minidino_no-sharpen.json
```

Les époques 2 à 29 sont omises ici (elles sont dans `solutions/lab/references_generation.txt`).

</details>

**Comment vérifier** : sans centrage, le nombre de prototypes utilisés reste près de 1 ; sans affûtage, l'entropie par image reste près de $\ln 128 = 4{,}85$. Si ta recette complète s'effondre aussi, vérifie ton `update_center` et ton `ema_update` (les tests de P18.7 passent-ils ?).

---

## Étape F · Un MAE pré-entraîné sur des photos de TriVision (10 min ; fiche §3)

```bash
python mae_demo.py
```

Le script télécharge une fois le MAE ViT-B/16 de Meta (`facebook/vit-mae-base`, Apache-2.0, 448 Mo, révision figée), cache 50, 75 puis 90 % des patchs de quatre photos de validation, vérifie que **ton** `random_masking` donne le même masque que le modèle et que **ta** `mae_loss` donne la même loss, et dessine `figures/mae.png` avec **ton** `unpatchify`.

<details>
<summary>Référence (machine de génération, 2 vCPU, 15 s après le téléchargement)</summary>

```text
mask ratio 0.75: 147/196 patches hidden; same mask as yours: True; loss of the model 0.0650, your mae_loss 0.0650
mask ratio 0.50: 98/196 patches hidden; same mask as yours: True; loss of the model 0.0208, your mae_loss 0.0208
mask ratio 0.90: 177/196 patches hidden; same mask as yours: True; loss of the model 0.1249, your mae_loss 0.1249
wrote figures/mae.png
```

</details>

**Comment vérifier** : `True` sur les trois lignes, et les deux losses égales ; dans la figure, la reconstruction recollée autour des patchs visibles montre la forme de chaque objet.

Le Hub peut afficher un avertissement sur les téléchargements sans compte (*unauthenticated requests*) : sans gravité, les modèles de ce lab sont publics.

---

## Étape G · 🔮 Les modèles de fondation et le zero-shot (25 min, plus 11 min de calcul ; P18.11)

🔮 **Avant de lancer**, écris tes trois prédictions de P18.11 dans ta feuille.

**G1. Les embeddings.** Trois modèles, chacun téléchargé une fois à une révision figée (fiche §6) :

```bash
python embed.py --model dinov2-small        # auto-supervisé, 88 Mo
python embed.py --model clip-b32            # image-texte, le CLIP de workbookIA B1, 605 Mo
python embed.py --model siglip2-base        # image-texte, 1,5 Go (le plus long)
```

<details>
<summary>Référence (machine de génération, 2 vCPU ; sans les lignes de progression ni les barres « Loading weights » de transformers)</summary>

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

SigLIP 2 affiche aussi deux avertissements de transformers sur `bos_token_id` et `eos_token_id` (des identifiants copiés de CLIP dans sa configuration) : sans effet ici, le texte de SigLIP n'utilise pas ces tokens.

</details>

**G2. Les évaluer avec peu d'étiquettes** (les mêmes protocoles qu'à l'étape D) :

```bash
for m in dinov2-small clip-b32 siglip2-base; do
  python evaluate.py --features embeddings/$m.pt --fractions 0.05 0.1 0.25 1.0
done
```

**G3. Le zero-shot**, sans aucune étiquette, avec **ton** `prompt_ensemble` (P18.6) et les quatre jeux de phrases de `zero_shot.py` :

```bash
python zero_shot.py --model clip-b32
python zero_shot.py --model siglip2-base
```

**G4. La figure** de toutes tes mesures (`figures/labels.png`), avec en pointillé le zero-shot de SigLIP 2 et « a photo of {}. » : remplace `TA_MESURE` par **ta** précision, en fraction (0.75 pour 75 %) :

```bash
python plot_labels.py --zero-shot TA_MESURE --zero-shot-name 'zero-shot SigLIP 2, "a photo of {}."' \
  --only "supervised TriNet" "simclr (linear probe)" "simclr + fine-tuning" \
         "dinov2-small (linear probe)" "clip-b32 (linear probe)" "siglip2-base (linear probe)"
```

<details>
<summary>Référence (machine de génération) : à ouvrir après avoir comparé à tes prédictions</summary>

```text
dinov2-small              5% labels (  88 images): linear probe  87.3% (weight decay 0.1), k-NN  80.7%  [1 s]
dinov2-small             10% labels ( 178 images): linear probe  88.6% (weight decay 0.01), k-NN  86.2%  [1 s]
dinov2-small             25% labels ( 442 images): linear probe  89.4% (weight decay 0.001), k-NN  90.7%  [1 s]
dinov2-small            100% labels (1765 images): linear probe  93.7% (weight decay 0.001), k-NN  93.4%  [2 s]
clip-b32                  5% labels (  88 images): linear probe  83.3% (weight decay 0.1), k-NN  75.9%  [1 s]
clip-b32                 10% labels ( 178 images): linear probe  82.8% (weight decay 0.1), k-NN  76.7%  [1 s]
clip-b32                 25% labels ( 442 images): linear probe  88.6% (weight decay 0.01), k-NN  83.6%  [1 s]
clip-b32                100% labels (1765 images): linear probe  92.1% (weight decay 0.01), k-NN  91.0%  [3 s]
siglip2-base              5% labels (  88 images): linear probe  92.1% (weight decay 0.001), k-NN  86.8%  [1 s]
siglip2-base             10% labels ( 178 images): linear probe  93.9% (weight decay 0.0001), k-NN  88.9%  [1 s]
siglip2-base             25% labels ( 442 images): linear probe  94.7% (weight decay 0.1), k-NN  91.8%  [1 s]
siglip2-base            100% labels (1765 images): linear probe  97.6% (weight decay 0.1), k-NN  94.4%  [3 s]
```

```text
class name only         : zero-shot validation accuracy  69.0%
a photo of {}.          : zero-shot validation accuracy  67.7%
8 templates (ensemble)  : zero-shot validation accuracy  70.6%
descriptions            : zero-shot validation accuracy  69.8%

confusion matrix of 'a photo of {}.' (rows: true class, columns: predicted class)
            cardbo   glass   metal   paper  plasti   trash
cardboard       55       0       0       3       1       1
glass            3      51       1       0      20       0
metal           11       6      20       3      13       8
paper           17       1       1      67       1       2
plastic          1      12       1       3      54       1
trash            3       2       1       2       4       9
```

```text
class name only         : zero-shot validation accuracy  81.2%
a photo of {}.          : zero-shot validation accuracy  82.3%
8 templates (ensemble)  : zero-shot validation accuracy  80.2%
descriptions            : zero-shot validation accuracy  90.2%

confusion matrix of 'a photo of {}.' (rows: true class, columns: predicted class)
            cardbo   glass   metal   paper  plasti   trash
cardboard       58       0       1       1       0       0
glass            0      72       0       0       2       1
metal            2       2      39       0       3      15
paper           11       1       1      70       2       4
plastic          0       2       1       0      68       1
trash            3       1       3       3       7       4
```

Le premier bloc de zero-shot est celui de CLIP, le second celui de SigLIP 2 ; les matrices de confusion sont celles de « a photo of {}. », le jeu choisi d'avance. Pour CLIP, le métal est la classe la plus mal reconnue (20 sur 61, pris pour du carton, du plastique ou « trash »), puis « trash » (9 sur 21) ; pour SigLIP 2, « trash » (4 sur 21), et 15 boîtes de conserve classées « trash ». La lecture complète est dans la fiche (§5, mesures de référence), avec `figures/labels.png`.

</details>

**Comment vérifier** : trois fichiers dans `embeddings/` ; `evaluate.py` s'arrête avec un message si les étiquettes d'un fichier ne suivent pas l'ordre du découpage ; la matrice de confusion somme à 378.

---

## Étape H · 🚀 Plus long, plus large, sur une T4 de Kaggle (1 h, dont 35 à 45 min de calcul)

> 🚀 **GPU** — Un notebook Kaggle, réglage *Accelerator* : « GPU T4 x2 » (les scripts n'en utilisent qu'une), *Internet* : activé (pour TrashNet et les modèles). Quota : environ 30 h de GPU par semaine. Le GPU et Internet demandent un compte vérifié par téléphone (réglages du compte, *Phone verification*). Rien ici n'exige bfloat16 ou FlashAttention : la T4 suffit.

Deux questions que le CPU ne permet pas de trancher : **SimCLR fait-il mieux avec un encodeur quatre fois plus large et trois fois plus d'époques ?** Et **un modèle de fondation plus grand (DINOv2-base, DINOv2-large) aide-t-il sur TriVision ?**

Dans une cellule (`!` lance une commande du système dans un notebook ; `%cd` change de dossier) :

```text
!git clone --depth 1 https://github.com/cemah2/WorkbookProdIA.git
%cd WorkbookProdIA/modules/P18_autosupervise/lab/depart
!python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
!python ../../../P08_boucle_entrainement/lab/depart/trivision.py download --dest /kaggle/working/data
!python ../../../P08_boucle_entrainement/lab/depart/trivision.py cache --dest /kaggle/working/data
```

Puis mets **tes** katas `contrastive.py` et `evaluation.py` dans ce dossier, à côté du kit, qui les y cherche : une cellule par fichier, qui commence par `%%writefile contrastive.py` (la commande magique qui écrit la suite de la cellule dans un fichier), suivie du contenu de ton fichier collé. Ensuite :

```text
!python simclr.py --data /kaggle/working/data --width 64 --epochs 300 --batch-size 512 --monitor 50 --out runs/simclr_big.pt
!python evaluate.py --data /kaggle/working/data --encoder runs/simclr_big.pt --fractions 0.05 0.1 0.25 1.0
!python supervised.py --data /kaggle/working/data --init runs/simclr_big.pt --fraction 0.1
!python embed.py --data /kaggle/working/data --model dinov2-base
!python embed.py --data /kaggle/working/data --model dinov2-large    # optional: 1.2 GB
!python evaluate.py --data /kaggle/working/data --features embeddings/dinov2-base.pt --fractions 0.05 0.1 0.25 1.0
!python evaluate.py --data /kaggle/working/data --features embeddings/dinov2-large.pt --fractions 0.05 0.1 0.25 1.0  # optional
!zip -r p18_kaggle.zip runs embeddings
```

L'encodeur large a 1,55 million de paramètres (contre 0,39), et voit 300 époques en batchs de 512 (1 022 négatives par vue). Le transformers préinstallé de Kaggle peut être plus ancien que celui du workbook : le kit fonctionne avec les deux (il affiche les versions en premier ; note-les). Le dossier de travail se vide à la fin de la session : télécharge `p18_kaggle.zip` depuis le panneau de droite (*Output*).

Les durées sur T4, la précision de ce SimCLR plus long et les mesures de DINOv2-base et DINOv2-large sont **à valider sur Kaggle** (aucune référence de GPU à la génération). Note-les dans `RAPPORT.md`, avec la version de PyTorch et de transformers de la session.

---

## Étape I · Le rapport, puis le nettoyage (20 min)

Remplis `RAPPORT.md` (modèle fourni) : tes prédictions et tes mesures, le mini-DINO, et ta recommandation pour TriVision. C'est la base de PJ4.

```bash
du -sh runs embeddings ~/.cache/huggingface
```

Garde `runs/` et `embeddings/` (quelques dizaines de Mo) pour PJ4. Si tu manques de place, le cache de Hugging Face peut se vider, modèle par modèle : les modèles se retéléchargeraient à la même révision.

```bash
hf cache ls                                                        # the cached models and their size
hf cache rm model/google/siglip2-base-patch16-224 --dry-run        # what would be deleted (1.5 GB)
hf cache rm model/google/siglip2-base-patch16-224                  # asks for confirmation
```

> ⚠️ **Suppression définitive** — `hf cache rm` efface les fichiers du modèle (après confirmation ; `--dry-run` montre d'abord ce qui partirait). Ne vise que les modèles de ce lab.
