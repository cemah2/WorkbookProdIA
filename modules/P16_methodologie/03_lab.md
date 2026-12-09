# P16 · Lab — Une ablation honnête sur TriVision, de son protocole à son rapport (exercices P16.10 et P16.11)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` seule ; pas de GPU |
| **Durée** | 3 h de travail (P16.10 et P16.11, lecture comprise), plus le calcul, qui tourne seul : sur les 2 vCPU de la machine de génération, 6 min pour l'étape C, 5 min pour l'étape E, 15 min pour l'étape F, 3 min pour l'étape G ; sans doute trois à quatre fois moins sur les 12 vCPU de ta VM `dev` (estimation, à mesurer) |
| **Ce qui change** | le dossier `mon_travail/P16_methodologie/lab/` : `results/` (quelques Ko de résultats et deux figures), `curves/` (environ 300 Ko de courbes) ; rien d'installé |
| **Prérequis** | la fiche ; les katas **réussis** avant les étapes qui les importent : P16.7, P16.3 et P16.4 avant C (les entraînements et leur analyse), P16.9 avant E (Lion) ; le cache `/data/trivision/cache_64x48.pt` de P08 (étape G de P08) |
| **Snapshot conseillé** | non : rien n'est installé, tout tient dans un dossier |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération : **2 vCPU** (Xeon à 2,8 GHz), sans GPU. Sur ta VM `dev`, les durées seront plus courtes, et les précisions **proches mais pas identiques** : avec 12 fils au lieu de 2, les sommes se font dans un autre ordre, et ces écarts d'arrondi grandissent au fil de l'entraînement. Ce sont donc tes propres chiffres qui comptent pour ton rapport ; les références donnent l'ordre de grandeur et le sens des effets.

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille (`06_mes_reponses.md`) **avant** de lancer la commande. Les références sont repliées : ouvre-les après ta mesure.

```mermaid
flowchart LR
  K["tes katas<br>stability · lion · stats"] --> T["train.py<br>un entraînement"]
  T --> X["experiment.py<br>un protocole JSON<br>→ results/*.jsonl"]
  X --> A["analyze.py<br>tableau, tests,<br>figure"]
  X --> C["curves.py<br>loss, norme,<br>pics"]
  A --> F["final_test.py<br>le test, une fois"]
  A --> R["RAPPORT.md"]
  F --> R
```

---

## Étape A · Préparer (10 min)

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
python tools/start_module.py P16
python -m pytest modules/P16_methodologie -q
cd mon_travail/P16_methodologie/lab
ls -la /data/trivision/cache_64x48.pt
python models.py
```

`start_module.py` copie tes quatre katas, ta feuille de réponses et le kit du lab : `trivision_data.py` (les images du cache de P08), `models.py` (TriNet), `train.py` (un entraînement), `experiment.py` (un protocole entier), `analyze.py` (les statistiques), `curves.py` (les courbes), `final_test.py` (le test, une fois), trois protocoles (`protocol_*.json`) et le modèle de rapport `RAPPORT.md`. **Résultat attendu** : une ligne `✅ créé` par fichier ; `✅ 54 réussi(s)` si tes katas sont finis ; le cache de 23,3 Mo ; puis :

```text
trinet(norm='bn'): 220,254 parameters, output (2, 6)
trinet(norm='ln'): 220,254 parameters, output (2, 6)
trinet(norm='none'): 219,894 parameters, output (2, 6)
```

La version sans normalisation a 360 paramètres de moins : 2 × (24 + 48 + 96 + 192) = 720 paramètres γ et β de normalisation en moins, 360 biais de convolution en plus. Si le cache manque : `ls: cannot access '/data/trivision/cache_64x48.pt': No such file or directory` ; refais l'étape G du lab de P08.

---

## Étape B · Les protocoles, écrits avant (20 min)

**B1. Lis les trois protocoles** : `protocol_warmup.json` (étape C, exploratoire), `protocol_lr_sweep.json` (étape E, le réglage à budget égal), `protocol_ablation.json` (étape F, l'étude confirmatoire). Pour chacun : la question, la métrique, les graines, ce que change chaque configuration, la règle de décision. `experiment.py` refuse un protocole sans `question`, `metric`, `baseline`, `seeds`, `common`, `configs` ou `decision_rule`.

**B2. Liste les entraînements sans les lancer**, et fige le protocole d'ablation par son empreinte :

```bash
python experiment.py protocol_ablation.json --dry-run | head -3
sha256sum protocol_*.json
```

`sha256sum` calcule l'empreinte SHA-256 d'un fichier (P05 §3) : si le fichier change d'un seul caractère, l'empreinte change. Note celle de `protocol_ablation.json` en tête de ton rapport, **maintenant**. **Résultat attendu** (identique, tant que tu n'as pas modifié les fichiers) :

```text
protocol 'ablation': 5 configurations × 5 seeds, 25 runs to do → results/ablation.jsonl
  base seed 1: {'optimizer': 'adamw', 'lr': 0.003, 'weight_decay': 0.05, 'warmup_epochs': 2.0, 'epochs': 20, 'batch_size': 64, 'clip': 1.0, 'norm': 'bn', 'augment': True, 'seed': 1}
  no_warmup seed 1: {'optimizer': 'adamw', 'lr': 0.003, 'weight_decay': 0.05, 'warmup_epochs': 0.0, 'epochs': 20, 'batch_size': 64, 'clip': 1.0, 'norm': 'bn', 'augment': True, 'seed': 1}
67547fa43acc1de57c9d58caa5a9f4afa1d16ea9d4136f3cebf5291655662616  protocol_ablation.json
08322b70238393baf3533f4159044eb42b9a6ba17df20bf4e59dfeb4c6328fa0  protocol_lr_sweep.json
3a455adf081ad071b427a897f256a91e919323efcdf28f8de0cbebf9a125071f  protocol_warmup.json
```

**B3. Tes hypothèses.** Pour chacune des quatre configurations de l'ablation (`no_warmup`, `no_clip`, `layernorm`, `lion`), écris dans ta feuille ce que tu attends (meilleure, pire, pareille que `base`, de combien), **avant** l'étape F.

---

## Étape C · 🔮 Le retrait du warmup, dans deux régimes (15 min, P16.10)

Le protocole `warmup` entraîne TriNet 15 epochs à learning rate élevé (0,01), sans écrêtage, avec et sans batch norm, avec et sans warmup, trois graines (0, 1, 2), et garde les courbes de chaque pas.

**C1. 🔮 Prédis** (P16.10) : (a) avec batch norm, le retrait du warmup change la précision moyenne de plus de 3 points, de 1 à 3 points, ou de moins de 1 point ? (b) sans normalisation, même question, et combien de graines sur trois finissent avec un réseau « mort » (23,5 %, la classe la plus fréquente) ?

**C2. Lance, puis analyse :**

```bash
python experiment.py protocol_warmup.json
python analyze.py protocol_warmup.json
```

<details>
<summary>Référence (machine de génération, 2 vCPU ; 22 à 30 s par entraînement)</summary>

```text
Protocol 'warmup': Que change le retrait du warmup, avec et sans batch norm, à learning rate élevé (0,01) et sans écrêtage ?
Metric: val_acc; seeds: [0, 1, 2]; primary test: permutation, Holm correction, alpha = 0.05

config          n    mean   std   values by seed
bn_warmup       3   72.66  0.15    72.75  72.75  72.49
bn_no_warmup    3   70.72  1.07    71.69  70.90  69.58
none_warmup     3   64.37  2.52    61.90  66.93  64.29
none_no_warmup  3   36.42 11.31    41.01  23.54  44.71

Compared with 'bn_warmup' (difference = config - bn_warmup, in points of val_acc):
config           diff  bootstrap 95 % CI Student 95 % CI     p perm p paired  p Welch   p Holm  decision
bn_no_warmup    -1.94  [ -2.91,  -1.06]  [ -4.25,  +0.37]    0.1000   0.2500   0.0848   0.3000  no proof
none_warmup     -8.29  [-10.85,  -5.82]  [-14.54,  -2.04]    0.1000   0.2500   0.0290   0.3000  no proof
none_no_warmup -36.24  [-49.21, -27.78]  [-64.57,  -7.92]    0.1000   0.2500   0.0309   0.3000  no proof

Paired differences by seed (config - bn_warmup), seeds [0, 1, 2]:
bn_no_warmup    -1.06  -1.85  -2.91
none_warmup    -10.85  -5.82  -8.20
none_no_warmup -31.74 -49.21 -27.78

Decision rule (written before the runs): Exploratoire (trois graines) : on décrit les courbes et les écarts, on ne conclut pas à un effet sans le confirmer par une expérience dédiée.
```

(a) **De 1 à 3 points** : −1,94 en moyenne avec batch norm, perdus par chacune des trois graines. (b) **Plus de 3 points**, et de loin : −28 points sans normalisation (de 64,37 à 36,42 %) ; la graine 1 meurt (23,54 %), les deux autres survivent mal (41 et 45 %). La batch norm remet chaque couche à l'échelle à chaque pas : un premier pas trop grand ne la fait pas exploser. Sans elle, le warmup est ce qui empêche le premier pas de tout casser.

Regarde aussi la colonne de décision : **« no proof » partout**, même pour −36 points. Avec trois graines par groupe, le test de permutation exact a 20 répartitions, et sa plus petite p-valeur vaut 2/20 = 0,1 (apparié : 2/8 = 0,25) ; après Holm, 0,3. Ce protocole était **exploratoire** (sa règle le dit) : il montre des pistes, il ne prouve rien. Le test de Welch, qui suppose des moyennes normales, donne déjà 0,03 ; mais avec trois valeurs, cette hypothèse ne se vérifie pas. Compare enfin les deux intervalles : avec trois valeurs, l'intervalle bootstrap ne peut pas sortir de la plus petite et de la plus grande différence ([−2,91 ; −1,06] avec batch norm : exactement les deux extrêmes), alors que celui de Student, [−4,25 ; +0,37], dit honnêtement qu'on ne sait presque rien (fiche §2, « Un intervalle trop étroit avec peu de valeurs »).

</details>

---

## Étape D · Les courbes et les pics (15 min, P16.8)

```bash
python curves.py curves/warmup/*_seed1.csv --out curves_warmup_seed1.png
head -4 curves/warmup/none_no_warmup_seed1.csv
```

`curves.py` dessine, pour chaque entraînement, la loss et la norme du gradient avant écrêtage (toutes deux en échelle logarithmique : un facteur 10 y prend la même hauteur partout) et le learning rate, pas par pas, et marque d'une croix les pics trouvés par **ton** `find_spikes`. Ouvre l'image (sur ta machine : `scp dev:~/WorkbookProdIA/mon_travail/P16_methodologie/lab/curves_warmup_seed1.png .`, ou l'extension Remote de VS Code).

<details>
<summary>Référence (machine de génération)</summary>

```text
bn_no_warmup_seed1: 405 steps, last loss 0.603, max grad norm 4.7, loss spikes at [], grad-norm spikes at []
bn_warmup_seed1: 405 steps, last loss 0.460, max grad norm 4.7, loss spikes at [], grad-norm spikes at []
none_no_warmup_seed1: 405 steps, last loss 1.708, max grad norm 30.6, loss spikes at [], grad-norm spikes at [136]
none_warmup_seed1: 405 steps, last loss 0.804, max grad norm 7.0, loss spikes at [], grad-norm spikes at [59, 252]
figure: curves_warmup_seed1.png
step,epoch,lr,loss,grad_norm
0,0,0.01,1.7988626956939697,0.32270488142967224
1,0,0.009999849572398838,6.737370014190674,30.624475479125977
2,0,0.009999398298646737,1.649859070777893,0.608195424079895
```

![Les courbes de la graine 1 : la loss et la norme du gradient (échelles logarithmiques ; les croix sont les pics trouvés par find_spikes) et le learning rate des quatre configurations](figures/curves_warmup_seed1.png)

Le réseau sans normalisation ni warmup (en vert) meurt au **deuxième pas** : la loss bondit à 6,74, la norme du gradient à 30,6 ; ensuite la loss reste à 1,7, l'entropie des classes de TriVision (1,72), et la norme du gradient tombe sous 1 : plus rien n'apprend. `find_spikes` ne voit pas ce pic : au pas 1, il n'y a pas 50 pas d'historique. Il signale en revanche un pic tardif (pas 136) dans une courbe morte, où une petite fluctuation dépasse trois fois une médiane minuscule : un détecteur se lit avec les courbes, pas seul. Avec warmup (en rouge), le learning rate monte en 54 pas et le même réseau apprend ; sa norme de gradient a deux pics, au pas 59 (juste après la fin du warmup, quand le learning rate atteint son maximum) et au pas 252, résorbés aussitôt. Avec batch norm (en bleu et orange), aucun pic : la norme du gradient reste entre 0,6 et 5 environ du début à la fin. Dans le panneau du bas, on ne voit que deux courbes : les configurations sans warmup ont le même learning rate (en vert, le bleu est dessous), celles avec warmup aussi (en rouge, l'orange est dessous).

</details>

---

## Étape E · Le réglage à budget égal (15 min, plus 5 min de calcul)

Avant de comparer AdamW et Lion, chacun reçoit le même budget de réglage : quatre learning rates sur une graine (la graine 0), en gardant le produit learning rate × weight decay de la base pour Lion (fiche §5).

```bash
python experiment.py protocol_lr_sweep.json
python analyze.py protocol_lr_sweep.json
```

<details>
<summary>Référence (machine de génération)</summary>

```text
Protocol 'lr_sweep': À budget égal (quatre learning rates chacun, une graine), quel learning rate retenir pour AdamW, et lequel pour Lion ?
Metric: val_acc; seeds: [0]; primary test: permutation, Holm correction, alpha = 0.05

config          n    mean   std   values by seed
adamw_1e-3      1   74.60   nan    74.60
adamw_3e-3      1   76.46   nan    76.46
adamw_1e-2      1   74.34   nan    74.34
adamw_3e-2      1   74.60   nan    74.60
lion_1e-4       1   67.46   nan    67.46
lion_3e-4       1   73.02   nan    73.02
lion_1e-3       1   75.40   nan    75.40
lion_3e-3       1   75.13   nan    75.13

no comparison: it needs at least 2 seeds per configuration (the same seeds as the baseline)
```

Le meilleur learning rate d'AdamW est 3e-3, celui de Lion 1e-3 : trois fois plus petit, comme le papier l'annonce. Aucun des deux n'est au bord de sa grille : pas besoin de l'élargir. Sur **une** graine, les écarts entre 1e-3, 1e-2 et 3e-2 pour AdamW (74,3 à 74,6 %) sont sous la variation entre graines : on choisit le meilleur, sans prétendre qu'il est démontré meilleur. `protocol_ablation.json` utilise ces deux valeurs : si les tiennes diffèrent, modifie la configuration `lion` **avant** l'étape F, et note-le (c'est le seul changement permis, prévu par la règle du protocole de réglage).

</details>

---

## Étape F · 📏 L'ablation : cinq configurations, cinq graines (20 min, plus 15 min de calcul)

**F1.** Relis tes hypothèses de B3. Lance l'ablation en arrière-plan, puis analyse :

```bash
nohup python experiment.py protocol_ablation.json > ablation.log 2>&1 &
tail -f ablation.log                       # Ctrl+C arrête l'affichage, pas le calcul
python analyze.py protocol_ablation.json --figure
```

`nohup … &` laisse le calcul tourner si tu fermes ta session (P15, étape F) ; un entraînement déjà fait est sauté si tu relances. `--figure` dessine `results/ablation.png`.

**F2. 📏 Le tableau.** Recopie dans ta feuille la sortie d'`analyze.py` (moyennes, écarts-types, valeurs par graine ; différences, les deux intervalles, p-valeurs, décisions), avec la durée moyenne d'un entraînement sur ta machine.

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
Protocol 'ablation': Lesquels des éléments de la recette de base de TriNet (warmup, écrêtage, batch norm, AdamW) comptent vraiment pour la précision de validation, après 20 epochs ?
Metric: val_acc; seeds: [1, 2, 3, 4, 5]; primary test: permutation, Holm correction, alpha = 0.05

config          n    mean   std   values by seed
base            5   76.19  0.62    75.93  76.72  75.66  75.66  76.98
no_warmup       5   75.03  0.61    75.93  74.34  75.13  75.13  74.60
no_clip         5   76.03  0.69    76.72  76.72  75.66  75.13  75.93
layernorm       5   68.20  1.07    68.25  66.93  68.25  67.72  69.84
lion            5   75.03  0.52    74.87  74.87  75.93  74.60  74.87

Compared with 'base' (difference = config - base, in points of val_acc):
config           diff  bootstrap 95 % CI Student 95 % CI     p perm p paired  p Welch   p Holm  decision
no_warmup       -1.16  [ -2.01,  -0.32]  [ -2.57,  +0.24]    0.0317   0.1250   0.0173   0.0952  no proof
no_clip         -0.16  [ -0.68,  +0.37]  [ -1.01,  +0.69]    0.8095   0.7500   0.7134   0.8095  no proof
layernorm       -7.99  [ -8.94,  -7.36]  [ -9.29,  -6.69]    0.0079   0.0625  3.8e-06   0.0317  effect
lion            -1.16  [ -1.80,  -0.42]  [ -2.31,  -0.01]    0.0317   0.1250   0.0128   0.0952  no proof

Paired differences by seed (config - base), seeds [1, 2, 3, 4, 5]:
no_warmup       +0.00  -2.38  -0.53  -0.53  -2.38
no_clip         +0.79  +0.00  +0.00  -0.53  -1.05
layernorm       -7.68  -9.79  -7.41  -7.94  -7.14
lion            -1.06  -1.85  +0.27  -1.06  -2.11

Decision rule (written before the runs): Pour chaque configuration comparée à base : test de permutation exact sur les deux groupes de cinq graines, bilatéral, p corrigées par la méthode de Holm sur les quatre comparaisons ; « effet » si la p corrigée est sous 0,05, et l'on donne alors la différence moyenne appariée et son intervalle bootstrap à 95 % ; sinon « pas de preuve d'effet », jamais « pas d'effet ». Les graines 1 à 5 évitent la graine 0, qui a servi à choisir les learning rates.
figure: results/ablation.png
```

![Les 25 entraînements (à gauche, un point par graine et la moyenne ; l'axe ne part pas de 0) et les différences appariées avec la base (à droite, un point par graine ; la moyenne avec l'intervalle bootstrap à 95 % en noir et celui de Student en gris)](figures/ablation.png)

Ce que dit la règle du protocole : **une seule** configuration a un effet démontré, la layer norm : −7,99 points, intervalle bootstrap [−8,94 ; −7,36] (Student : [−9,29 ; −6,69]), p corrigée 0,032. Ses entraînements sont aussi les moins stables : 4 à 12 pics de la norme du gradient chacun (0 à 2 pour la base), une norme maximale de 14 à 27 (6 à 11 pour la base), et une loss d'entraînement finale deux fois plus haute (0,63 contre 0,32). Remarque son test apparié : 0,0625, la plus petite valeur possible avec cinq paires, alors que la layer norm perd avec chaque graine.

Le warmup et Lion perdent chacun 1,16 point. Leurs intervalles bootstrap excluent 0 ([−2,01 ; −0,32] et [−1,80 ; −0,42]), mais avec cinq valeurs le bootstrap est trop étroit (fiche §2 : environ 84 % au lieu de 95 %) ; ceux de Student, plus honnêtes ici si les différences sont à peu près normales, vont de −2,57 à +0,24 pour le warmup (il contient 0) et de −2,31 à −0,01 pour Lion (il exclut 0 de justesse). Leurs p de permutation, 0,032, deviennent 0,095 après la correction de Holm pour quatre comparaisons : « pas de preuve d'effet » selon la règle écrite d'avance. Le rapport le dit tel quel, et ajoute que c'est un **indice** d'une perte d'environ un point, un peu plus net pour Lion que pour le warmup, à confirmer avec une quinzaine de graines (fiche §2, « Combien de graines ? »). Le protocole ne parlait que de l'intervalle bootstrap : celui de Student est une analyse **ajoutée** après coup, et le rapport le signale comme telle (§6 de la fiche). L'écrêtage : −0,16 point, intervalle [−0,68 ; +0,37] : rien de mesurable, alors qu'il agit à **chaque** pas de la base (norme médiane du gradient 2,6 pour un seuil de 1, mesurée sur la graine 1) : avec AdamW, un facteur commun à tous les gradients d'un pas s'efface en grande partie (fiche §4).

Compare maintenant tes hypothèses de B3, ligne par ligne, et note celles qui se sont révélées fausses : c'est à cela que sert de les avoir écrites avant. Durée : 32 à 43 s par entraînement (38,6 s en moyenne), 2 vCPU.

</details>

---

## Étape G · Le test, une fois (5 min, plus 3 min de calcul)

La recette retenue est la base (`base`) : aucune modification n'a montré de gain, et la seule différence démontrée (la layer norm) est une perte. `final_test.py` la réentraîne pour chaque graine du protocole, en mesurant cette fois aussi la précision de **test**, et vérifie au passage que la précision de validation est la même qu'à l'étape F (même graine, même machine, même nombre de fils : même entraînement).

```bash
python final_test.py protocol_ablation.json base
```

<details>
<summary>Référence (machine de génération)</summary>

```text
base seed 1: val 75.93 % (same as before), test 75.93 %
base seed 2: val 76.72 % (same as before), test 79.63 %
base seed 3: val 75.66 % (same as before), test 77.25 %
base seed 4: val 75.66 % (same as before), test 77.51 %
base seed 5: val 76.98 % (same as before), test 79.37 %
test accuracy of 'base': 77.94 ± 1.55 % (mean ± standard deviation, 5 seeds)
```

Les cinq précisions de validation sont **identiques** à celles de l'étape F : même graine, même machine, même nombre de fils, même entraînement, au centième près. La précision de test (77,94 ± 1,55 %) est plus haute que celle de validation (76,19 ± 0,62 %), et plus dispersée : rien d'inquiétant. Avec 378 images, la précision mesurée d'**un** modèle a elle-même une erreur type d'environ 2 points ($\sqrt{0{,}77 \times 0{,}23 / 378} \approx 0{,}022$) : le jeu d'évaluation est une autre source de hasard, qui s'ajoute à celle des graines. C'est ce chiffre de test, avec son écart-type et le nombre de graines, que le rapport donne comme résultat final, et l'on ne revient plus sur les choix.

</details>

---

## Étape H · Le rapport (55 min)

Copie le modèle et remplis-le : `cp RAPPORT.md rapport_ablation.md`. Une à deux pages, la structure de la fiche §6 : résumé chiffré, question et hypothèses (recopiées de B3, même si elles se sont révélées fausses), dispositif, résultats (le tableau de F2, la figure `results/ablation.png`), analyse, **au moins trois limites**, conclusion, commandes pour reproduire, précision de test de l'étape G.

<details>
<summary>Un exemple de rapport (référence, à lire après avoir écrit le tien)</summary>

Le rapport de référence est dans `modules/P16_methodologie/solutions/lab/rapport_reference.md`.

</details>

---

## Étape I · Nettoyage (2 min)

Rien de lourd n'a été créé : garde `results/`, `curves/` et ton rapport (quelques centaines de Ko), ils servent de pièce de portfolio et de point de départ pour PJ4. Si tu veux faire de la place quand même :

> ⚠️ **Suppression sans retour** — `rm -rf` supprime sans confirmation : vérifie d'abord que tu es bien dans `mon_travail/P16_methodologie/lab` (`pwd`).

```bash
pwd
rm -rf curves __pycache__
```
