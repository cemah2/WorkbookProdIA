# P11 · Optimiser l'inférence — fiche de cours

| | |
|---|---|
| **Durée** | 12 h 50 : lecture 2 h 30, questions 1 h 45, katas 3 h 40, lab 4 h 40 (dont 1 h sur Kaggle), entretiens 15 min |
| **Métiers** | ML Engineer |
| **Quand** | pendant la partie VI de workbookIA (chapitres 25 à 29), après le projet PJ2 |
| **Prérequis** | workbookIA ch. 6 (§6.9 : la divergence KL), ch. 17 (la softmax et sa température), ch. 21 (la convolution), ch. 24 (§24.7, « Mesurer honnêtement ») ; P06 (§5 : latence, percentiles p50 et p99), P07 (§2 : les types numériques, l'échelle et le point zéro de l'int8 ; §4 : l'estimateur *straight-through*), P09 (§1 : mesurer ; §6 : calcul ou bande passante), PJ2 (ton modèle `best.pt`) |
| **Matériel** | 🖥️ la VM `dev` (12 vCPU) ; 🚀 un notebook Kaggle avec « GPU T4 x2 » (environ 30 min de quota) |

## Ce que tu sauras faire

1. **Mesurer** un modèle servi : latence (p50, p95, p99), débit, mémoire, taille, temps de chargement, et **choisir** une taille de batch sous un budget de latence (§1).
2. **Exporter** un modèle PyTorch en ONNX avec une dimension de batch libre, le **servir** avec ONNX Runtime et **lire** son graphe (§2).
3. **Quantifier** un modèle en int8 : calculer une échelle et un point zéro, choisir entre quantification dynamique et statique, par tenseur ou par canal, et **calibrer** (§3).
4. **Élaguer** un modèle par magnitude et **distiller** un grand modèle dans un petit, en sachant ce que chacun fait gagner, ou pas (§4).
5. **Choisir** le moteur d'inférence selon le matériel : ONNX Runtime et OpenVINO sur le CPU du homelab, TensorRT sur un GPU NVIDIA (§5).
6. **Vérifier** qu'une version optimisée n'a rien cassé : parité des sorties, accord des prédictions, budget de perte d'accuracy (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. On optimise ce qu'on a **mesuré** : la latence d'un appel (sa médiane et sa **queue**, p99), le débit, la mémoire et la taille, dans un banc qui chauffe, fixe les threads et répète assez (§1).
2. Un batch plus grand augmente le débit **et** la latence de chaque appel ; le budget de latence fixe le plus grand batch permis (§1).
3. **Exporter** en ONNX fige le modèle en un graphe d'opérateurs standard, qu'un autre moteur exécute sans Python ni PyTorch ; la dimension du batch doit être déclarée libre (§2).
4. **ONNX Runtime** réécrit ce graphe (fusions, disposition mémoire) : sur notre modèle, 3,7 ms au lieu de 9,2 ms en PyTorch, sans rien changer aux poids (§2).
5. **Quantifier**, c'est ranger chaque réel dans un entier de 8 bits : $q = \text{arrondi}(x/s) + z$ ; l'échelle $s$ et le point zéro $z$ viennent de la plage à représenter (§3).
6. Les **poids** se quantifient **par canal** ; les **activations** se calibrent sur quelques centaines d'images d'entraînement (statique) ou à chaque appel (dynamique, à réserver aux couches linéaires) (§3).
7. Le gain de l'int8 dépend des **instructions** du processeur : ici, uint8 × int8 est 2 fois plus rapide que float32, int8 × int8 ne l'est pas (§3, §5).
8. L'**élagage** non structuré met des poids à zéro sans accélérer un calcul dense ; la **distillation** entraîne un petit modèle sur les probabilités adoucies d'un grand (§4).
9. **OpenVINO** (Intel) et **TensorRT** (NVIDIA) compilent le graphe pour leur matériel ; TensorRT ne connaît que l'int8 symétrique (§5).
10. Une optimisation se juge sur des **paires** : le nombre d'images dont la prédiction change, et la perte d'accuracy, sous un budget fixé d'avance (§6).

---

## §1 · Mesurer l'inférence

*Exercices : P11.1, P11.8, P11.13, P11.15.*

**Pourquoi.** Sur le tapis de TriVision, une caméra photographie chaque objet, et le bras doit savoir où le pousser avant qu'il passe devant lui. Le cahier des charges fixe donc un **budget de latence** : par exemple, 99 réponses sur 100 en moins de 5 ms sur le PC industriel. En PJ2, tu as entraîné le modèle ; tu ne sais pas encore s'il tient ce budget, ni ce qu'il coûte en mémoire. Optimiser sans mesurer, c'est deviner : ce module mesure tout, avant et après chaque changement.

> 💡 **Intuition** — Une caisse de supermarché. La **latence**, c'est le temps qu'attend un client entre son arrivée et sa sortie ; le **débit**, le nombre de clients servis par heure. Si la caissière attend d'avoir cinq clients pour scanner leurs articles d'un coup (un **batch**), elle sert plus de monde par heure, mais le premier arrivé attend les quatre autres. L'analogie s'arrête là : un processeur traite un batch de 32 images bien plus vite que 32 images une à une, alors qu'une caissière ne scanne pas plus vite cinq paniers à la fois.

> 📖 **Définitions**
> - **Latence** (*latency*) : la durée d'un appel au modèle, de l'entrée à la sortie, en millisecondes (ms).
> - **Percentiles** (P06 §5) : la **p50** (la médiane) est la latence en dessous de laquelle tombent la moitié des appels ; la **p95** et la **p99**, celles en dessous desquelles tombent 95 % et 99 % des appels. La p99 mesure la **queue** de la distribution : les appels lents, ceux qui font rater le bras.
> - **Débit** (*throughput*) : le nombre d'images traitées par seconde (images/s).
> - **Taille de batch** : le nombre d'images d'un appel. Le débit d'une suite d'appels de $b$ images vaut $b \times$ (nombre d'appels) / (temps total).
> - **Taille du modèle** : la place de son fichier sur le disque (Mo), qui compte pour le téléchargement et le démarrage.
> - **Mémoire de pointe** : le plus grand espace de mémoire vive occupé par le processus (le RSS, *resident set size* : les pages réellement en mémoire), lu sous Linux par `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`, en **kilooctets** (divise par 1 024 pour des Mo).
> - **Temps de chargement** (*cold start*, démarrage à froid) : le temps entre le lancement du service et sa première réponse possible.

**Un exemple qui tourne.** Ton kata P11.8, `latency_profile`, appelle une fonction `run(b)` pour plusieurs tailles de batch : quelques appels d'échauffement non mesurés, puis `iters` appels chronométrés, dont il calcule les percentiles et le débit. Sur le modèle de PJ2 (ResNet-18, 11,2 millions de paramètres, images de 128 × 96), dans un fichier Python lancé depuis le dossier du lab, une fois l'étape A faite (ton `best.pt` y est copié) :

```python
# run from mon_travail/P11_optimiser_inference/lab, after step A of the lab
import sys

import torch

sys.path.insert(0, "../katas")  # where your katas are
import models  # the lab's kit
from bench import latency_profile  # your kata P11.8

torch.set_num_threads(2)
model = models.teacher("best.pt")  # ResNet-18 of PJ2, eval mode
images = models.val_set("/data/trivision/cache_128x96.pt")[0]  # the cache of P09
inputs = {b: images[:b] for b in (1, 8, 32)}
with torch.inference_mode():
    profile = latency_profile(lambda b: model(inputs[b]), [1, 8, 32], warmup=5, iters=100)
for b, row in profile.items():
    print(b, {k: round(v, 1) for k, v in row.items()})
```

**Résultat** (machine de génération, 2 vCPU d'un Xeon récent ; la sortie, mise en tableau) :

| batch | p50 (ms) | p95 (ms) | p99 (ms) | moyenne (ms) | débit (images/s) |
|---|---|---|---|---|---|
| 1 | 7,4 | 9,4 | 11,5 | 7,9 | 126 |
| 8 | 36,8 | 44,6 | 55,1 | 37,5 | 213 |
| 32 | 126,9 | 148,2 | 167,5 | 129,7 | 247 |

Au batch de 1, le débit est l'inverse de la latence moyenne : 1 000 / 7,9 ≈ 126 images/s. Passer à 32 images par appel double le débit (247 images/s), mais chaque appel dure 17 fois plus longtemps. Sur le tapis, les objets arrivent **un par un** : c'est la ligne du batch 1 qui compte. Un serveur qui reçoit des milliers d'images par minute regarderait plutôt la dernière. La fonction `best_batch_size` du kata choisit, parmi les tailles qui tiennent le budget de p99, celle qui donne le meilleur débit.

La suite de la fiche cite le tableau complet du lab (`bench_cpu.py`, étape I), mesuré à un autre moment dans un autre processus : 9,16 ms de p50 au batch de 1, au lieu de 7,4 ici. Même modèle, même machine, 20 % d'écart : c'est le bruit d'une VM partagée, et la raison des règles qui suivent.

**Un banc de mesure correct.** Ce sont les règles de P09 §1, plus celles du service :
- **Chauffer** : les premiers appels paient des coûts uniques (allocation de mémoire, préparation des poids). Les appels d'échauffement ne sont pas chronométrés.
- **Préparer les entrées avant** : on mesure le modèle, pas la lecture du disque ni la conversion des images.
- **Fixer le nombre de threads** (`torch.set_num_threads` ; pour les deux moteurs présentés aux §2 et §5, l'option `intra_op_num_threads` d'ONNX Runtime et `INFERENCE_NUM_THREADS` d'OpenVINO) : deux moteurs comparés avec des threads différents ne disent rien.
- **Répéter assez** : sur 100 appels, la p99 se lit entre la 99ᵉ et la 100ᵉ valeur triée ; sur 20 appels, `np.percentile` la place aux quatre cinquièmes du chemin entre la 19ᵉ et la 20ᵉ valeur : elle n'est presque que le maximum. Une queue se mesure sur des centaines d'appels.
- **Un processus par variante** : chaque moteur charge ses propres bibliothèques ; mesurées dans le même processus, leurs mémoires s'additionnent.
- **Mesurer deux fois**, et noter la machine. Sur une VM de 2 vCPU partagée avec d'autres, deux exécutions du même banc ont donné 18,6 puis 27,8 ms pour la même variante.
- Sur un GPU, **synchroniser** avant de lire l'horloge (P09 §1).

> ✅ **Comment vérifier** — Deux variantes qui ont la même architecture et le même moteur doivent avoir la même latence : leur écart mesure le bruit de ta machine. Dans le tableau de référence (étapes G et I du lab), les deux petits CNN de 220 254 paramètres ont donné 1,22 et 0,87 ms : sur cette VM, un écart de 30 % ne prouve rien.

> ⚠️ **Pièges**
> - **Chronométrer le premier appel** : il peut durer 10 fois plus que les suivants. Symptôme : une p99 énorme et une p50 normale. Remède : l'échauffement.
> - **Une p99 sur 20 appels** : c'est presque le maximum, un seul appel lent la fait. Remède : 100 appels au moins, plusieurs centaines pour une décision.
> - **Comparer des moteurs avec des threads différents** : ONNX Runtime prend par défaut tous les cœurs physiques, PyTorch aussi, OpenVINO décide selon son **indice de performance** (*performance hint*, un réglage qui dit au moteur ce qu'on veut : `LATENCY`, chaque appel le plus vite possible, ou `THROUGHPUT`, le plus d'images par seconde en servant plusieurs appels à la fois). Remède : fixer le même nombre partout.
> - **Mesurer la mémoire d'un enfant lancé par un gros processus** : sous Linux, un processus créé par copie (*fork*) d'un autre hérite de son pic de mémoire. Lancés par un parent qui avait chargé PyTorch et le cache des images (330 Mo), tous les enfants ONNX Runtime affichaient 330 Mo, quelle que soit la taille de leur modèle. Remède : `bench_cpu.py` lance les enfants **avant** de charger quoi que ce soit.
> - **Laisser tourner autre chose** pendant la mesure (un entraînement, JupyterLab) : les cœurs sont partagés.

> 🏭 **En entreprise** — Un service se promet par un **SLO** (*service level objective*, objectif de niveau de service) écrit en percentiles : « p99 < 50 ms pour 200 requêtes/s ». La p50 sert aux tableaux de bord, la p99 aux alertes. On compare aussi le **coût par million d'images** : prix horaire de la machine × 10⁶ / (débit en images/s × 3 600) ; à 0,50 € de l'heure et 250 images/s, environ 0,56 €. Un recruteur attend que tu parles de queue de latence, pas de moyenne.

---

## §2 · Exporter : ONNX et ONNX Runtime

*Exercices : P11.2, P11.10, P11.12, P11.13.*

**Pourquoi.** PyTorch est fait pour entraîner : chaque opération passe par Python, qui choisit à chaque appel la fonction à exécuter (le mode *eager*, « immédiat »). En production, on veut un modèle qui démarre vite, tienne peu de mémoire, tourne sans Python s'il le faut (un service en C++, en Java, en C#) et profite du moteur le plus rapide du matériel. Mesuré sur la machine de génération : un processus Python qui importe PyTorch occupe déjà 214 Mo, contre 50 Mo pour ONNX Runtime ; le service complet monte à 482 Mo avec PyTorch, 282 Mo avec ONNX Runtime, pour le même modèle et les mêmes réponses.

> 💡 **Intuition** — Un musicien qui improvise et une partition. PyTorch en mode eager improvise : il décide de chaque note au moment de la jouer, en relisant tout le code Python. Exporter, c'est écrire la partition une fois pour toutes ; n'importe quel orchestre (un moteur d'inférence) peut alors la jouer, et un bon chef peut la réarranger (regrouper des notes, changer l'ordre des pupitres) sans changer la musique. L'analogie s'arrête là : une partition peut laisser au musicien le choix d'une reprise ; un graphe exporté, non. Un `if` sur une valeur connue d'avance (une option, une forme) est figé dans la branche suivie par l'exemple ; un `if` qui dépend des **valeurs** des données fait échouer l'export (voir les pièges).

> 📖 **Définitions**
> - **`torch.export`** : la capture d'un modèle PyTorch en un **graphe** d'opérations élémentaires (un `ExportedProgram`), en exécutant `forward` sur un exemple avec des tailles **symboliques** : une dimension déclarée libre y est un nom (`batch`) et non un nombre, et chaque opération est notée pour n'importe quelle valeur de ce nom. Ce qui ne peut pas être capturé (du code Python qui dépend des valeurs) provoque une erreur, au lieu d'être oublié en silence.
> - **ONNX** (*Open Neural Network Exchange*) : un format ouvert de fichier pour les modèles : un graphe d'**opérateurs** standard (`Conv`, `Relu`, `Gemm`…), versionnés par un **opset** (la version de la liste des opérateurs), plus les poids (les *initializers*). Le fichier est écrit au format **protobuf** (*Protocol Buffers*, un format binaire de Google pour enregistrer des données structurées), qui limite un fichier à 2 Go ; au-delà, les poids vont dans un fichier `.data` à côté.
> - **`torch.onnx.export(..., dynamo=True)`** : l'exportateur actuel de PyTorch, qui passe par `torch.export`, puis traduit chaque opération en opérateurs ONNX. C'est le choix par défaut depuis PyTorch 2.9 ; il demande les paquets `onnx` et `onnxscript`.
> - **Forme dynamique** : une dimension laissée libre dans le graphe (`dynamic_shapes`), le plus souvent celle du batch. Sans elle, le graphe n'accepte que la taille de l'exemple d'export.
> - **ONNX Runtime** (ORT, Microsoft) : un moteur d'inférence pour les fichiers ONNX. Une `InferenceSession` charge le modèle, **optimise son graphe**, puis l'exécute par un **fournisseur d'exécution** (*execution provider*) : le CPU par défaut, CUDA ou TensorRT pour les GPU NVIDIA, OpenVINO pour le matériel Intel…

Le chemin du modèle, de l'entraînement aux moteurs d'inférence de ce module :

```mermaid
flowchart LR
  P["PyTorch : Deployable<br>ResNet-18 de PJ2"] -->|"torch.export<br>capture du graphe"| E["ExportedProgram"]
  E -->|"torch.onnx.export<br>opérateurs ONNX"| O[("teacher.onnx<br>44,8 Mo, float32")]
  O -->|"quantize_onnx.py<br>calibration"| Q[("teacher_u8_channel.onnx<br>11,4 Mo, int8 QDQ")]
  O --> ORT["ONNX Runtime<br>CPU (§2, §3)"]
  Q --> ORT
  O --> OV["OpenVINO<br>CPU Intel (§5)"]
  Q --> OV
  O -->|"float16 ou int8<br>symétrique"| TRT["TensorRT<br>un GPU NVIDIA (§5)"]
```

**Un exemple qui tourne.** Le kit du lab enveloppe le modèle de PJ2 dans `Deployable` : la conversion des pixels et la normalisation deviennent les **premières opérations du graphe**. Le fichier exporté reçoit les images telles que la caméra les envoie (`uint8`, de 0 à 255), et personne ne peut plus le nourrir avec la mauvaise normalisation (la model card de PJ2 le redoutait). L'essentiel d'`export.py` :

```python
example = torch.randint(0, 256, (2, 3, 96, 128)).to(torch.uint8)  # uint8, like the camera
torch.onnx.export(
    model.eval(),
    (example,),
    "models/teacher.onnx",
    input_names=["images"],
    output_names=["logits"],
    dynamic_shapes=({0: torch.export.Dim("batch")},),  # dimension 0 of the 1st input: free
    dynamo=True,
    external_data=False,  # one single file (< 2 GB)
)
```

- `(example,)` : les entrées de `forward`, en tuple ; leur **type** devient celui du graphe ; un batch de 2 et non de 1, par prudence : `torch.export` traite les tailles 0 et 1 comme des cas particuliers, qu'il peut figer (*spécialiser*) ; avec PyTorch 2.11, un exemple d'une image marche aussi sur ce modèle, mais 2 évite la question ;
- `dynamic_shapes` : une entrée par argument de `forward` ; `{0: Dim("batch")}` libère la dimension 0 et la nomme `batch` ;
- `external_data=False` : un seul fichier ; avec la valeur par défaut, les poids partaient dans un second fichier `teacher.onnx.data`, qu'il aurait fallu copier avec.

**Résultat** (étape B du lab) :

```text
exported in 2.2 s (torch 2.11.0+cpu, dynamo exporter)
models/teacher.onnx: 44.8 MB, 53 nodes
  images: UINT8 ['batch', 3, 96, 128]
  logits: FLOAT ['batch', 6]
  operators: Conv 20, Relu 17, Add 8, Div 2, Cast 1, Sub 1, MaxPool 1, ReduceMean 1, Reshape 1, Gemm 1
parity on 64 validation images: max_abs 3.55e-06, max_rel 7.76e-07, allclose True, agreement 1.000
```

Lis-le ligne à ligne : 44,8 Mo, ce sont les 11,2 millions de poids × 4 octets ; la dimension 0 de l'entrée s'appelle `batch` (elle est libre). Les opérateurs, dans l'ordre où l'image les traverse :
- `Cast`, `Div` et `Sub` : la conversion et la normalisation de `Deployable` (`Cast` passe de uint8 à float32 ; les deux `Div` sont la division par 255 puis par l'écart type ; `Sub` retire la moyenne) ;
- 20 `Conv` : la première convolution (7 × 7), les 16 des 8 blocs résiduels (2 par bloc), et 3 convolutions 1 × 1 qui adaptent le raccourci quand un bloc change de taille (les *downsample* de `layer2`, `layer3` et `layer4`) ; il n'y a **plus aucune BatchNorm** : l'exportateur l'a fondue dans la convolution qui la précède (en évaluation, une BatchNorm n'est qu'une multiplication et une addition par canal, qu'on peut reporter dans les poids et le biais de la convolution) ;
- 17 `Relu` (1 après la première convolution, 2 par bloc) et 8 `Add` (la connexion résiduelle de chaque bloc : sa sortie plus son entrée) ; un `MaxPool` après la première convolution ;
- `ReduceMean`, `Reshape` et `Gemm` : la tête du réseau ; `ReduceMean` fait la moyenne de chaque canal sur l'image (le *global average pooling*), `Reshape` aplatit le résultat en un vecteur de 512 valeurs, et `Gemm` (*general matrix multiplication*, $Y = XW^\top + b$) est la couche linéaire `fc` qui donne les 6 logits.

Enfin, ton kata P11.10 a comparé PyTorch et ONNX Runtime : les logits diffèrent de 3,6 × 10⁻⁶ au plus, l'ordre des additions ayant changé (P05 §2), et les 64 prédictions sont identiques.

**ONNX Runtime réécrit le graphe.** À l'ouverture d'une session, ORT applique des **optimisations de graphe** : calcul d'avance de ce qui ne dépend que des constantes (*constant folding*), **fusions** (une `Conv` suivie d'une addition et d'une `Relu` devient un seul noyau de calcul, qui lit et écrit la mémoire une fois au lieu de trois), et une disposition des données adaptée aux instructions vectorielles du CPU. Mesuré à l'étape C (batch de 1, 2 threads) :

| variante | p50 (ms) | p99 (ms) | débit batch 32 (images/s) |
|---|---|---|---|
| PyTorch, float32, eager | 9,16 | 12,28 | 230 |
| ONNX Runtime, optimisations coupées (`ORT_DISABLE_ALL`) | 6,23 | 8,18 | 180 |
| ONNX Runtime, optimisations par défaut (`ORT_ENABLE_ALL`) | 3,74 | 4,66 | 291 |

Mêmes poids, mêmes calculs, mêmes réponses : 2,4 fois moins de latence, seulement en changeant de moteur. Le gain est le plus grand pour les petits batches, où le coût de Python et des appels séparés pèse le plus.

> ✅ **Comment vérifier** — Trois contrôles après chaque export : l'entrée et la sortie (nom, type, dimension libre) ; la parité avec PyTorch sur des images réelles (kata P11.10) ; un appel avec un batch d'une autre taille que l'exemple. Pour **voir** le graphe, [Netron](https://netron.app) l'affiche dans le navigateur, nœud par nœud.

> ⚠️ **Pièges** (les messages exacts, reproduits dans le kata P11.12)
> - **Le batch figé** : sans `dynamic_shapes`, toutes les dimensions sont celles de l'exemple. Symptôme, avec un batch de 8 : `[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: images for the following indices index: 0 Got: 8 Expected: 1`.
> - **Le mauvais type d'entrée** : un exemple en float32 donne un graphe qui attend du float32. Symptôme, avec les images de la caméra : `Unexpected input data type. Actual: (tensor(uint8)) , expected: (tensor(float))`.
> - **Les clés de `dynamic_shapes`** : sous forme de dictionnaire, ses clés sont les **noms des arguments** de `forward`. Pour un `nn.Sequential` (dont l'argument s'appelle `input`), `{"x": …}` donne `UserError: When dynamic_shapes is specified as a dict, its top-level keys must be the arg names ['input'] of inputs, but here they are ['x']`. Le tuple `({0: …},)`, dans l'ordre des arguments, évite la question.
> - **Le fichier `.data` oublié** : un modèle exporté avec les poids à part ne s'ouvre pas sans eux.
> - **Le mode du modèle** : l'export se fait en mode évaluation (un modèle laissé en entraînement a donné les mêmes sorties, à 3 × 10⁻⁸ près) ; mais le côté PyTorch de la comparaison, lui, doit être mis en `eval()` par toi.
> - **Du code qui dépend des valeurs** (un `if x.sum() > 0`) : `torch.export` refuse, avec un message qui cite la ligne. On réécrit avec `torch.where` ou on sort la décision du modèle.

> 🏭 **En entreprise** — Le fichier ONNX est souvent le **contrat** entre l'équipe qui entraîne et celle qui sert : nom et type des entrées, prétraitement compris, opset, et un jeu d'**images de référence** (*golden set*) avec leurs logits attendus, rejoué par la CI à chaque nouvelle version (P02 §9). Un recruteur peut te demander la différence entre exporter et compiler : l'export fige le graphe dans un format portable ; la compilation (TensorRT, OpenVINO, `torch.compile`) le transforme en code pour une machine précise.

> 🕰️ **Mise à jour (2026)** — L'ancien exportateur, qui passait par TorchScript (une autre façon de capturer les modèles, en fin de vie), était le défaut jusqu'à PyTorch 2.8 ; depuis PyTorch 2.9, `dynamo=True` est le défaut, et l'option `dynamic_axes` de l'ancien exportateur laisse la place à `dynamic_shapes`. De même, les outils de quantification `torch.ao.quantization` sont dépréciés au profit de la bibliothèque **torchao**. Ce module quantifie donc avec ONNX Runtime, sur le fichier exporté.

---

## §3 · Quantifier en int8

*Exercices : P11.3, P11.7, P11.13, P11.15.*

**Pourquoi.** Un poids en float32 occupe 4 octets ; en int8, un seul. Le modèle passe de 44,8 Mo à 11,4 Mo, et il lit 4 fois moins de mémoire à chaque appel (P09 §6 : beaucoup de couches attendent la mémoire plus qu'elles ne calculent). Surtout, les processeurs récents ont des **instructions de produits d'entiers** qui font, en un cycle, 4 fois plus de multiplications sur des int8 que sur des float32. La question n'est pas « est-ce plus rapide ? », mais « combien, sur **ce** processeur, et pour quelle perte d'accuracy ? ».

> 🔗 **Pont** — P07 §2 a posé la formule : on choisit une **échelle** $s$, on calcule $q = \text{arrondi}(x/s)$, borné à $[-128, 127]$, et on relit $\hat{x} = q \times s$ ; pour des valeurs qui ne sont pas centrées sur 0, on ajoute un **point zéro** $z$, l'entier qui représente le réel 0. P07 §4 a construit l'estimateur *straight-through*, qui laisse passer le gradient à travers l'arrondi : c'est lui qui permettra d'entraîner un modèle quantifié.

> 💡 **Intuition** — Une règle graduée. Un réel float32 est une règle presque infiniment fine ; int8 n'a que 256 graduations. L'**échelle** est l'écart entre deux graduations, le **point zéro** la graduation posée sur 0. Si la règle doit couvrir de −1 à +1, les graduations sont serrées ; si elle doit couvrir aussi une valeur aberrante à 30, elles s'écartent, et toutes les petites valeurs tombent sur les mêmes graduations. L'analogie s'arrête là : une règle ne se recalibre pas, alors qu'on peut choisir une règle par canal, ou recalculer la plage à chaque batch.

> 📖 **Définitions**
> - **Quantification affine** : $q = \text{borne}\big(\text{arrondi}(x/s) + z,\ q_{\min},\ q_{\max}\big)$ et $\hat{x} = (q - z)\,s$, avec $s = (x_{\max} - x_{\min}) / (q_{\max} - q_{\min})$. L'erreur d'un réel dans la plage est d'au plus $s/2$.
> - **Symétrique** : $z = 0$ et $s = \max(|x_{\min}|, |x_{\max}|) / 127$ ; le réel 0 tombe sur l'entier 0. **Asymétrique** : $z$ quelconque, pour une plage décalée (les sorties d'une ReLU, toutes positives). Avant tout calcul, la plage est élargie jusqu'à contenir 0, pour que le réel 0 (un remplissage, une ReLU éteinte) soit représenté exactement.
> - **Par tenseur** (*per-tensor*) : une échelle pour tout le tenseur. **Par canal** (*per-channel*) : une échelle par canal de sortie d'un poids de convolution (la dimension 0 de `(C_out, C_in, kH, kW)`).
> - **Quantification après entraînement** (PTQ, *post-training quantization*) : on quantifie un modèle déjà entraîné. **Dynamique** : les poids sont quantifiés une fois ; la plage des **activations** (les sorties des couches) est mesurée à chaque appel, sur le batch reçu. **Statique** : la plage des activations est mesurée une fois pour toutes, par une **calibration** sur quelques centaines d'images, puis figée dans le modèle.
> - **Entraînement conscient de la quantification** (QAT, *quantization-aware training*) : on réentraîne quelques epochs en simulant l'arrondi dans le `forward` (une « fausse quantification »), le gradient passant par l'estimateur *straight-through* ; le réseau apprend à vivre avec ses graduations.
> - **Format QDQ** : la façon de noter la quantification dans un graphe ONNX : une paire `QuantizeLinear` → `DequantizeLinear` devant chaque tenseur quantifié ; le moteur reconnaît le motif `DequantizeLinear → Conv → QuantizeLinear` et le remplace par une convolution entière.
> - **S8S8 et U8S8** : les noms des deux formats d'ONNX Runtime, le type des activations d'abord, celui des poids ensuite. **S8S8** : activations et poids en int8 (*signed 8 bits*, de −128 à 127). **U8S8** : activations en uint8 (*unsigned*, de 0 à 255), poids en int8. Les poids restent signés (ils sont centrés sur 0) ; le choix ne porte que sur les activations.

Dans un graphe QDQ, chaque convolution quantifiée est encadrée ainsi ; le moteur reconnaît le motif et calcule la convolution en entiers, sans jamais repasser par les réels entre `QuantizeLinear` et la convolution :

```mermaid
flowchart LR
  A["activation float32"] --> Q1["QuantizeLinear<br>s, z calibrés"] --> D1["DequantizeLinear"] --> C["Conv"]
  W[("poids int8<br>une échelle par canal")] --> D2["DequantizeLinear"] --> C
  C --> Q2["QuantizeLinear<br>de la couche suivante"]
```

**Un exemple qui tourne : la plage et les canaux.** Avec ton kata P11.7, quantifions `[-1.0, -0.37, 0.0, 0.5, 0.92, 3.0]` pour une plage $[-1, 1]$ :

```text
asym u8 : scale 0.00784313725490196, zero point 128, q = [0, 81, 128, 192, 245, 255],
          x̂ = [-1.0039, -0.3686, 0.0, 0.5020, 0.9176, 0.9961]
sym s8  : scale 0.007874015748031496, zero point 0, q = [-127, -47, 0, 64, 117, 127],
          x̂ = [-1.0, -0.3701, 0.0, 0.5039, 0.9213, 1.0]
```

Les valeurs de la plage reviennent à $s/2 \approx 0{,}004$ près ; 3,0, hors de la plage, est **saturé** : il revient à 1,0. Choisir la plage, c'est arbitrer entre les deux erreurs : arrondir finement ce qui est fréquent, ou ne pas écraser ce qui est rare.

Sur les vrais poids du modèle de PJ2, les fonctions de ton kata mesurent le **rapport signal sur bruit de quantification** (SQNR, *signal-to-quantization-noise ratio* : $10 \log_{10}$ de l'énergie des poids, la somme de leurs carrés, divisée par celle de l'erreur, en décibels ; +10 dB = 10 fois moins de bruit). Quantifier puis déquantifier, une fois avec une seule échelle, une fois avec une échelle par canal, toujours en symétrique :

```python
# run from mon_travail/P11_optimiser_inference/lab, after step A of the lab
import sys

import torch

sys.path.insert(0, "../katas")  # where your katas are
import models  # the lab's kit
from quantize import affine_params, dequantize, per_channel_params, quantize  # your kata P11.7


def sqnr_db(w: torch.Tensor, w_hat: torch.Tensor) -> float:
    """10 log10(energy of the weights / energy of the quantization error), in decibels."""
    return 10 * torch.log10(w.pow(2).sum() / (w - w_hat).pow(2).sum()).item()


weights = dict(models.teacher("best.pt").net.named_parameters())
for name in ("conv1.weight", "layer1.0.conv1.weight", "layer4.1.conv2.weight", "fc.weight"):
    w = weights[name].detach()
    s, z = affine_params(w.min().item(), w.max().item(), symmetric=True)  # one scale
    per_tensor = dequantize(quantize(w, s, z), s, z)
    scales, zps = per_channel_params(w, axis=0)  # one scale per output channel
    per_channel = dequantize(quantize(w, scales, zps, axis=0), scales, zps, axis=0)
    print(
        f"{name:22} per tensor {sqnr_db(w, per_tensor):.1f} dB, "
        f"per channel {sqnr_db(w, per_channel):.1f} dB"
    )
```

**Résultat** (mis en tableau) :

| poids | forme | SQNR par tenseur | SQNR par canal |
|---|---|---|---|
| `conv1` | (64, 3, 7, 7) | 35,6 dB | 41,3 dB |
| `layer1.0.conv1` | (64, 64, 3, 3) | 29,9 dB | 36,2 dB |
| `layer4.1.conv2` | (512, 512, 3, 3) | 26,6 dB | 37,0 dB |
| `fc` | (6, 512) | 44,9 dB | 45,9 dB |

Les canaux d'une convolution n'ont pas la même plage : dans `layer4.1.conv2`, les échelles par canal vont de 0,00038 à 0,00213. Une seule échelle pour tout le tenseur, réglée sur le canal le plus large, écrase les autres. Par canal, le bruit baisse de 10 dB, sans rien coûter à l'exécution. C'est pourquoi les poids se quantifient toujours par canal.

**Un exemple qui tourne : le modèle entier.** `quantize_onnx.py` (étape D) produit, à partir de `teacher.onnx`, une version dynamique et trois statiques, calibrées sur 200 images **d'entraînement** tirées au hasard (méthode *MinMax* : la plage observée de chaque activation) ; il commence par `quant_pre_process`, qui infère les formes de tous les tenseurs et simplifie le graphe. Puis `bench_cpu.py` les mesure (batch de 1, 2 threads ; accuracy sur les 378 images de validation ; accord = part des images dont la classe prédite est celle de PyTorch en float32) :

| variante | p50 (ms) | p99 (ms) | débit batch 32 | accuracy | accord | Mo | mémoire (Mo) |
|---|---|---|---|---|---|---|---|
| ORT float32 (référence du moteur) | 3,74 | 4,66 | 291 | 0,892 | 1,000 | 44,8 | 282 |
| int8 dynamique | 27,80 | 35,87 | 46 | 0,870 | 0,963 | 11,3 | 194 |
| int8 statique par tenseur (S8S8) | 7,01 | 8,95 | 264 | 0,868 | 0,958 | 11,3 | 220 |
| int8 statique par canal (S8S8) | 6,33 | 12,04 | 254 | 0,889 | 0,992 | 11,4 | 220 |
| int8 statique par canal (U8S8) | **1,76** | **3,31** | **836** | **0,894** | **0,992** | 11,4 | **129** |

Quatre leçons, toutes mesurées :
- **La dynamique ne convient pas aux convolutions** : mesurer la plage de chaque activation à chaque appel, puis passer par l'opérateur `ConvInteger`, rend le modèle 5 à 7 fois **plus lent** (deux mesures : 18,6 et 27,8 ms). La documentation d'ONNX Runtime la recommande pour les couches linéaires des réseaux récurrents et des Transformers, et la statique pour les CNN.
- **Par canal plutôt que par tenseur** : 0,889 contre 0,868 d'accuracy, et 3 images changées au lieu de 16.
- **Le type des activations décide de la vitesse** : S8S8 (activations et poids en int8) n'est pas plus rapide que float32 ; U8S8 (activations en uint8, poids en int8) l'est 2,1 fois en latence et 2,9 fois en débit. L'instruction VNNI des Xeon (`vpdpbusd`) multiplie justement des octets **non signés** par des octets **signés** : avec des activations int8, le moteur doit d'abord les convertir. La documentation d'ONNX Runtime conseille S8S8 par défaut ; sur ce processeur, la mesure dit le contraire. **On mesure sur le matériel cible.**
- **La mémoire suit** : 129 Mo au lieu de 282 Mo.

> ✅ **Comment vérifier** — Compter les opérateurs du graphe quantifié (`QuantizeLinear` 32, `DequantizeLinear` 74 : chaque convolution est encadrée) ; mesurer l'accord et l'accuracy sur la **validation** ; vérifier que la calibration n'a vu ni la validation ni le test.

> ⚠️ **Pièges**
> - **Calibrer sur la validation ou le test** : la plage est alors réglée sur les images qui servent à juger ; une fuite (P04). Remède : des images d'entraînement.
> - **Trop peu d'images de calibration**, ou des images d'une seule classe : les plages manquent des valeurs rares. 100 à 500 images variées suffisent d'habitude ; on vérifie en changeant le nombre (exercice P11.13).
> - **Une valeur aberrante dans une activation** : avec *MinMax*, elle étire la plage. Les méthodes *Percentile* (ignorer les 0,001 % extrêmes) ou *Entropy* (la plage qui perd le moins d'information) s'en protègent.
> - **Choisir S8S8 ou U8S8 sans mesurer** : selon le processeur, l'un des deux est 3 fois plus lent. Sur les processeurs sans VNNI (AVX2 seul), ONNX Runtime signale aussi un risque de **saturation** en U8S8 (des sommes intermédiaires qui débordent leur entier de 16 bits), corrigé par l'option `reduce_range`, qui quantifie les poids sur 7 bits au lieu de 8 (de −64 à 63).
> - **Quantifier sans `quant_pre_process`** : les formes inconnues empêchent certaines quantifications, sans erreur visible.

> 🏭 **En entreprise** — L'int8 statique par canal est le réglage standard des CNN servis sur CPU. Quand la PTQ perd trop (petits modèles très optimisés, comme les MobileNet, des CNN conçus pour les téléphones, aux convolutions très légères ; surtout quantifiés par tenseur), on passe à la QAT : quelques epochs de réentraînement avec fausse quantification (`torch.fake_quantize_per_channel_affine`, ou les outils de torchao), puis export. Ici, la PTQ par canal perd 0,3 point d'accuracy pour 3 images changées sur 378 : la QAT ne rapporterait presque rien. Les grands modèles de langage vont plus loin, avec des poids en 4 bits (P20).

---

## §4 · Élaguer et distiller

*Exercices : P11.4, P11.9, P11.11, P11.15.*

### L'élagage

**Pourquoi.** Beaucoup de poids d'un réseau entraîné sont proches de 0 : les retirer change peu les sorties. Si un modèle avait 70 % de poids nuls, ne pourrait-on pas sauter 70 % des multiplications ?

> 💡 **Intuition** — Tailler un arbre. On coupe les petites branches, l'arbre garde sa forme, et après une saison (un peu de réentraînement), il a comblé les trous. Mais un arbre taillé branche par branche n'est pas plus facile à transporter : il garde son encombrement. L'analogie s'arrête là : un arbre repousse seul, un réseau élagué ne retrouve son accuracy que si on le réentraîne.

> 📖 **Définitions**
> - **Élagage** (*pruning*) : mettre des poids à zéro, et les y laisser.
> - **Par magnitude** : on retire les poids de plus petite valeur absolue $|w|$. **Global** : un seul classement pour tout le modèle (une couche aux petits poids peut être vidée) ; **par couche** : la même proportion retirée dans chaque couche.
> - **Non structuré** : des poids isolés, n'importe où. **Structuré** : des canaux ou des filtres entiers ; le modèle devient réellement plus petit (une convolution de 64 canaux devient une convolution de 48).
> - **Parcimonie** (*sparsity*) : la part des poids nuls.

**Un exemple qui tourne.** `prune_teacher.py` (étape F du lab) élague le modèle de PJ2 avec ton kata P11.11 (les poids compressés : le fichier des poids passé à gzip ; la latence : PyTorch, batch de 1, élagage global) :

| parcimonie | global : accuracy | global : accord | par couche : accuracy | poids compressés (gzip) | latence |
|---|---|---|---|---|---|
| 0 % | 0,892 | 1,000 | 0,892 | 41,5 Mo | 8,0 ms |
| 30 % | 0,878 | 0,984 | 0,889 | 32,1 Mo | 8,1 ms |
| 50 % | 0,876 | 0,947 | 0,847 | 24,6 Mo | 8,1 ms |
| 70 % | 0,733 | 0,765 | 0,384 | 16,6 Mo | 7,2 ms |
| 90 % | 0,246 | 0,249 | 0,095 | 7,7 Mo | 8,1 ms |

Trois constats. Le **global** résiste mieux que le **par couche** : il prend les poids là où ils sont petits (à 90 %, il vide surtout les dernières couches, les plus grosses : 98 % de zéros dans `layer4.1.conv2`), alors que le par couche ampute autant la première convolution, qui n'a que 9 408 poids. La **latence ne bouge pas** (les écarts entre 7,2 et 8,1 ms sont du bruit ; une autre exécution a donné 7,3 à 10,8 ms, sans ordre) : une convolution dense multiplie un zéro aussi vite qu'un autre nombre, et le fichier ONNX du modèle élagué pèse toujours 44,8 Mo. Seule la **compression** voit les zéros (16,6 Mo à 70 %). Enfin, au-delà de 50 %, il faut **réentraîner** : élagué à 70 % puis réentraîné 2 epochs (en remettant les poids retirés à zéro après chaque pas), le modèle remonte de 0,733 à 0,881.

**Quand l'élagage accélère-t-il ?** Quand le matériel ou le moteur sait sauter les zéros : l'élagage **structuré** (des canaux entiers retirés : le calcul diminue vraiment, mais l'accuracy aussi, et il faut reconstruire les couches voisines), ou la parcimonie **2:4** des GPU NVIDIA depuis l'architecture Ampere (2020) : dans chaque groupe de 4 poids, 2 sont nuls, et des cœurs de calcul spécialisés doublent le débit. La T4 de Kaggle (Turing, 2018) ne l'a pas.

### La distillation

**Pourquoi.** Le plus sûr moyen d'aller vite est un modèle plus petit. Mais un petit CNN entraîné seul (PJ2 : 0,735) est bien moins bon que ResNet-18 (0,892). La distillation (Hinton, Vinyals et Dean, 2015) entraîne le petit modèle, l'**élève**, à imiter les sorties du grand, le **professeur**.

> 🔗 **Pont** — workbookIA ch. 6, §6.9 : la divergence de Kullback-Leibler $\mathrm{KL}(p \parallel q) = \sum_i p_i \log (p_i / q_i)$ mesure ce que coûte en plus le code $q$ pour des données qui suivent $p$ ; elle est nulle si $q = p$, et pas symétrique. Ch. 17 et ch. 22 : diviser les logits par une **température** $T$ avant la softmax aplatit les probabilités ($T > 1$) ou les accentue ($T < 1$).

> 💡 **Intuition** — Un professeur qui corrige une copie ne dit pas seulement « c'est du verre ». Il dit « c'est du verre, et je comprends qu'on hésite avec le plastique ; ce n'est pas du carton ». Ces nuances (la probabilité donnée à chaque mauvaise classe) sont ce que l'étiquette ne dit pas. L'analogie s'arrête là : un élève humain peut dépasser son professeur sur des questions nouvelles ; l'élève distillé, lui, apprend surtout les erreurs et les hésitations de son professeur.

> 📖 **Définitions**
> - **Cibles adoucies** (*soft targets*) : $p^{(T)} = \text{softmax}(\mathbf{z}/T)$, avec $T$ entre 2 et 10 d'habitude.
> - **Loss de distillation** : $L = \alpha\,T^2\,\mathrm{KL}\big(p^{(T)}_{\text{prof}} \parallel p^{(T)}_{\text{élève}}\big) + (1 - \alpha)\,\mathrm{CE}(\mathbf{z}_{\text{élève}}, y)$. Le facteur $T^2$ compense les gradients du premier terme, qui rétrécissent comme $1/T^2$ ; $\alpha$ dose la part du professeur.
> - Le professeur est en mode **évaluation** et ne reçoit aucun gradient ; il voit **le même batch augmenté** que l'élève.

**Un exemple qui tourne.** `train_student.py` (étape G du lab) entraîne le CNN de P09 (220 254 paramètres, 0,9 Mo, 50 fois plus petit que le professeur), 15 epochs, avec la même recette ; seule la loss change :

| modèle | accuracy de validation (dernière epoch) |
|---|---|
| élève seul (entropie croisée) | 0,738 |
| élève distillé, $T = 4$, $\alpha = 0{,}5$ | 0,741 |
| élève distillé, $T = 4$, $\alpha = 0{,}9$ | 0,749 |
| (le professeur, ResNet-18) | 0,892 |

Servi par ONNX Runtime au batch de 1, l'élève répond en 0,9 à 1,2 ms selon la mesure (les deux élèves ont la même architecture : l'écart est le bruit de la machine), le professeur en 3,7 ms.

La distillation n'a presque rien apporté : 1 point au mieux, alors qu'avec 378 images de validation l'intervalle de Wilson (PJ2) d'une accuracy de 0,74 fait ± 4,4 points. Elle n'est pas un tour de magie : elle aide surtout quand l'élève a assez de capacité pour imiter son professeur (ici, 50 fois moins de paramètres, un écart de 15 points), quand il y a beaucoup de données sans étiquette (le professeur en fournit), et sur de longs entraînements. Et l'élève, 3 à 4 fois plus rapide que le professeur en float32, perd 15 points ; sur ce problème, la quantification (§3) rend le professeur 2 fois plus rapide (1,76 ms) sans rien perdre : l'élève reste un peu plus rapide, mais il n'est pas assez bon.

> ✅ **Comment vérifier** — Pour l'élagage : `sparsity_report` doit donner la parcimonie demandée, avant **et** après le réentraînement (sinon, les poids retirés ont repoussé). Pour la distillation : avec $\alpha = 0$, la loss doit égaler l'entropie croisée ; avec un élève identique au professeur et $\alpha = 1$, elle doit valoir 0 (tests du kata P11.9).

> ⚠️ **Pièges**
> - **Attendre une accélération d'un élagage non structuré** : il faut un moteur parcimonieux ou de la parcimonie structurée.
> - **Réentraîner sans remettre les masques** : les poids retirés repoussent, la parcimonie s'évapore.
> - **Élaguer par couche à forte parcimonie** : les petites couches (la première convolution) s'effondrent.
> - **Un professeur en mode entraînement** : sa BatchNorm suit le batch, ses sorties changent à chaque appel. Remède : `teacher.eval()` et `torch.inference_mode()`.
> - **Oublier $T^2$** : à $T = 4$, le terme du professeur pèse 16 fois moins que prévu.
> - **`log(softmax(...))`** au lieu de `log_softmax` : `-inf` dès qu'une probabilité vaut 0 en float32.

> 🏭 **En entreprise** — La distillation a donné des modèles très utilisés : DistilBERT (Sanh et coll., 2019) garde 97 % des performances de BERT pour 40 % de paramètres en moins (BERT, Google, 2018 : un grand modèle qui lit du texte, de la famille des *Transformers*, l'architecture de P17). Les équipes combinent souvent les trois : un élève distillé, élagué de façon structurée, puis quantifié. Un recruteur attend que tu saches dire ce que chacune fait gagner (vitesse, taille, mémoire), ce qu'elle coûte (accuracy, réentraînement), et sur quel matériel.

---

## §5 · Le matériel décide : le CPU du homelab, OpenVINO, TensorRT

*Exercices : P11.5, P11.13, P11.14.*

**Pourquoi.** Le même fichier ONNX peut tourner 4 fois plus ou moins vite selon le processeur et le moteur. Le PC industriel de TriVision est joué par ton homelab : il faut savoir ce que son Xeon sait faire, et quel moteur en tire le plus.

> 🔗 **Pont** — P07 §2 : un type court n'est rapide que si le processeur a des instructions pour lui. Le Xeon E-2378G du homelab (génération Rocket Lake, 2021) a l'AVX-512 et VNNI (*Vector Neural Network Instructions* : des produits d'octets cumulés dans des entiers de 32 bits, pour l'int8), mais ni bfloat16 ni AMX.

> 📖 **Définitions**
> - **Jeu d'instructions** (ISA, *instruction set architecture*) : ce que le processeur sait faire. Pour l'inférence : AVX2 (vecteurs de 256 bits), AVX-512 (512 bits), **VNNI** (produits int8), **AMX** (*Advanced Matrix Extensions* : des unités de calcul de matrices, en int8 et bfloat16, sur les Xeon depuis Sapphire Rapids, 2023). `lscpu | grep -o -w -E "avx512_vnni|amx_int8|avx512_bf16"` les liste.
> - **OpenVINO** (Intel, licence Apache 2.0) : un moteur d'inférence pour le matériel Intel (CPU, GPU intégrés, NPU). Il lit directement un fichier ONNX, le **compile** pour le processeur présent (`core.compile_model(model, "CPU", config)`), et s'appuie sur la bibliothèque oneDNN.
> - **TensorRT** (NVIDIA) : un compilateur pour les GPU NVIDIA. Il construit un **moteur** (*engine*) pour un modèle, un GPU et une version de TensorRT précis : il fusionne les couches et choisit, en les chronométrant, les noyaux les plus rapides (quelques dizaines de secondes de construction).

**Un exemple qui tourne : ce que fait OpenVINO de ton processeur.** Sur la machine de génération (un Xeon avec AMX et bfloat16), une première mesure rapide d'OpenVINO (20 appels) donnait 1,30 ms par image ; le même essai, une fois le calcul forcé en float32, 4,15 ms. Trop beau pour être vrai : l'état du modèle compilé (`compiled.get_runtime_model()`) montrait la plupart des convolutions calculées en **bfloat16**. Sur un processeur qui a bfloat16, OpenVINO l'utilise **par défaut**, avec une petite perte de précision. Pour comparer à type égal, le banc fixe `INFERENCE_PRECISION_HINT` à `f32` ; ton Xeon, lui, n'a pas bfloat16, et OpenVINO y calcule en float32 de toute façon. Les mesures du lab (`bench_cpu.py`, 100 appels, dans un autre processus et à un autre moment : 5,52 ms en float32 au lieu de 4,15, le bruit de la VM), 2 threads, batch de 1 :

| variante | p50 (ms) | p99 (ms) | débit batch 32 | accuracy | accord |
|---|---|---|---|---|---|
| OpenVINO float32 | 5,52 | 8,03 | 232 | 0,892 | 1,000 |
| OpenVINO int8 (U8S8, le fichier d'ORT) | 1,12 | 2,14 | 1 752 | 0,892 | 0,989 |
| OpenVINO int8, **simulation du homelab** (sans AMX) | 1,72 | 2,12 | 1 126 | 0,892 | 0,989 |

OpenVINO exécute directement le modèle QDQ produit par ONNX Runtime, en convolutions uint8 × int8. La dernière ligne interdit à oneDNN les instructions au-delà d'AVX-512 et VNNI (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI`) : c'est la meilleure prévision du homelab, à vérifier (le débit en batch de 32 baisse d'un tiers sans AMX). ONNX Runtime n'a pas d'équivalent : ses lignes int8 restent celles d'un processeur avec AMX. Le modèle int8 S8S8, lui, tourne en convolutions int8 × int8, sans gain (4,7 ms), et sans l'indication `f32`, OpenVINO refuse même de le compiler (`No suitable implementations`).

**TensorRT sur une T4.** La T4 (architecture Turing) calcule en float16 et en int8 avec ses cœurs tensoriels (les *Tensor Cores* de P07 §2) ; elle n'a ni bfloat16 natif, ni FlashAttention 2, ni fp8 (BIBLE §4.2). TensorRT 11 (la version actuelle, 2026) ne construit plus que des réseaux **fortement typés** : c'est le type des tenseurs du fichier ONNX qui fixe la précision. Pour le float16, on lui donne donc un fichier converti en float16 (le kit utilise le convertisseur d'ONNX Runtime) ; pour l'int8, un fichier QDQ, dont les points zéro doivent tous valoir 0 : TensorRT ne connaît que la quantification **symétrique** (`quantize_onnx.py --tensorrt`, activations comprises). Ce modèle symétrique, contrôlé sur CPU, donne 0,881 d'accuracy et 97,4 % d'accord : la symétrie des activations coûte un peu plus que l'U8S8. L'étape H du lab mesure les trois moteurs sur Kaggle ; elle n'a pas pu être exécutée à la génération (pas de GPU) : à titre d'ordre de grandeur, NVIDIA publie, pour ResNet-50 en 224 × 224 sur une T4 (2 fois plus de calcul par pixel que ResNet-18, et 4 fois plus de pixels que nos images de 128 × 96), 428 images/s en float32 et 1 198 en précision mixte (chiffres repris de P09).

> ✅ **Comment vérifier** — Pour OpenVINO, le type d'exécution réel de chaque couche (`runtimePrecision` dans `get_runtime_model()`) ; pour TensorRT, le journal de construction et la taille du moteur ; dans les deux cas, l'accord avec la référence (§6).

> ⚠️ **Pièges**
> - **Un gain qui vient d'un autre type** : OpenVINO en bfloat16 par défaut sur un processeur qui l'a. Remède : fixer la précision, ou noter le type dans le tableau.
> - **Transposer des mesures d'une machine à l'autre** : les gains de l'int8 dépendent de VNNI et d'AMX. Remède : mesurer sur la machine cible (étape C du lab, sur ta VM).
> - **Un moteur TensorRT copié sur un autre GPU** : il refuse de se charger, ou se recompile ; il dépend du modèle de GPU et de la version de TensorRT.
> - **Un QDQ asymétrique donné à TensorRT** : `TRT only supports symmetric quantization - zeroPt must be all zeros`.
> - **Les drapeaux `BuilderFlag.FP16` et `INT8`** des tutoriels anciens : retirés dans TensorRT 11.

> 🏭 **En entreprise** — Le moteur se choisit selon la cible : sur un serveur ou un PC Intel, OpenVINO ou ONNX Runtime (qui peut aussi déléguer à OpenVINO, par son fournisseur d'exécution) ; sur un GPU NVIDIA, TensorRT, souvent derrière **Triton Inference Server**, le serveur de modèles de NVIDIA (P12 ; sans rapport avec le langage de kernels Triton cité en P09) ; sur un téléphone, LiteRT, Core ML ou ExecuTorch (P13). On garde un seul fichier ONNX comme source, et un banc par cible.

> 🕰️ **Mise à jour (2026)** — TensorRT 11 a retiré le « typage faible » : les drapeaux `BuilderFlag.FP16` et `INT8`, et la calibration int8 par TensorRT lui-même (`IInt8Calibrator`). La précision se décide désormais dans le fichier ONNX : conversion en float16 (l'outil AutoCast de ModelOpt, la bibliothèque de NVIDIA qui prépare les modèles pour TensorRT, ou un autre convertisseur), quantification explicite par nœuds QDQ.

---

## §6 · Vérifier qu'on n'a rien cassé

*Exercices : P11.6, P11.10, P11.15.*

**Pourquoi.** Un modèle plus rapide qui se trompe plus est une régression, pas une optimisation. Et les erreurs d'une optimisation sont silencieuses : un modèle int8 mal calibré répond toujours, avec assurance.

> 📖 **Définitions**
> - **Parité numérique** : l'écart entre les sorties (les logits) de la version optimisée et de la référence, sur les mêmes entrées : l'erreur absolue maximale, et `allclose` (tous les écarts sous $\text{atol} + \text{rtol}\,|\text{référence}|$).
> - **Accord** (*agreement*) : la part des images dont la classe prédite est la même ; les images qui changent de classe sont les **bascules** (*flips*).
> - **Budget de perte d'accuracy** : la perte maximale acceptée, fixée **avant** de mesurer (par exemple, 1 point).

**Des tolérances qui dépendent du changement.** Mesurées sur le modèle de PJ2 (écart maximal sur les logits) :

| changement | écart maximal | accord |
|---|---|---|
| export ONNX, float32 | 3,6 × 10⁻⁶ | 1,000 |
| float16 (fichier pour TensorRT, contrôlé sur CPU) | 0,011 | 1,000 |
| int8 par canal (U8S8) | 0,71 | 0,992 |
| int8 par tenseur (S8S8) | 1,2 | 0,958 |

Un export doit être exact à l'arrondi près : un écart de 10⁻² signale un bug (un mauvais prétraitement, une couche en mode entraînement). Pour l'int8, l'écart sur les logits est grand par nature ; on juge sur l'accord.

**Pourquoi l'accord plutôt que l'accuracy.** PJ2 l'a montré : sur 378 images, une accuracy de 0,89 a un intervalle de Wilson de ± 3,2 points. Comparer deux accuracies indépendantes ne départagerait rien. Mais la version int8 et la référence répondent aux **mêmes** images : on compare des **paires**. L'int8 par canal (U8S8) change 3 prédictions sur 378 ; l'accuracy, elle, monte de 0,892 à 0,894, parce que 2 des bascules corrigent une erreur et 1 en crée une. Ce décompte (combien de bascules dans chaque sens) est le principe du test de McNemar, qu'utilisent les études sérieuses. Le modèle int8 par tenseur bascule 16 images : 11 erreurs créées, 2 corrigées, 3 erreurs changées en une autre erreur, dont 6 bascules sur les seuls objets en métal ; son accuracy « ne perd que 2,4 points », mais il ne se trompe plus sur les mêmes objets.

**Le tableau de décision.** On écrit le budget **avant** de lire les résultats, puis on élimine. Pour TriVision, par exemple : p99 au batch de 1 sous 5 ms, accuracy au moins égale à celle du modèle float32 moins 1 point, accord d'au moins 98 %. Avec les mesures de référence, trois variantes passent : ONNX Runtime float32 (4,66 ms), ONNX Runtime int8 U8S8 (3,31 ms) et OpenVINO int8 (2,14 ms) ; les élèves échouent sur l'accuracy, l'int8 par tenseur sur l'accord, PyTorch sur la latence. Restent les critères qui départagent : la marge de latence, la mémoire, la simplicité du service. L'exercice P11.15 te fait remplir ce tableau avec **tes** mesures de la VM `dev`.

> ✅ **Comment vérifier** — Rejouer la comparaison dans la CI avec quelques dizaines d'images de référence et leurs logits ; vérifier aussi l'accord **par classe** (une quantification peut sacrifier la classe rare, `trash`, qui pèse peu dans l'accuracy globale) ; garder le test pour une seule évaluation finale (PJ2).

> ⚠️ **Pièges**
> - **Juger un modèle int8 sur `allclose`** : il échoue toujours ; c'est l'accord qui compte.
> - **Fixer le budget après avoir vu les résultats** : on finit toujours par trouver une règle qui arrange.
> - **Comparer à une autre référence** que le modèle servi aujourd'hui : l'accord se calcule contre la version en production.
> - **Valider sur le test** à chaque essai : il cesse de mesurer la généralisation (PJ2).

> 🏭 **En entreprise** — Une optimisation part en production comme un nouveau modèle : model card mise à jour (moteur, précision, latence mesurée sur la cible), tests de parité dans la CI, déploiement progressif avec comparaison aux réponses de l'ancienne version (le mode *shadow*, P12). Un recruteur apprécie qu'on parle de bascules et de budget fixé d'avance.

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause probable | Remède |
|---|---|---|
| p99 énorme, p50 normale | premier appel chronométré, ou autre programme actif | échauffement ; machine au repos (§1) |
| p99 qui change beaucoup d'une mesure à l'autre | trop peu d'appels | des centaines d'appels, deux mesures (§1) |
| tous les processus « pèsent » pareil | pic de mémoire hérité du parent | lancer les enfants depuis un petit processus (§1) |
| `Got invalid dimensions for input: images … Expected: 1` | batch figé à l'export | `dynamic_shapes` (§2) |
| `Unexpected input data type. Actual: (tensor(uint8))` | exemple d'export en float32 | exemple du type servi (§2) |
| écart de 10⁻² entre PyTorch et ONNX en float32 | prétraitement différent, mode entraînement côté PyTorch | prétraitement dans le graphe, `model.eval()` (§2, §6) |
| int8 plus lent que float32 | quantification dynamique de convolutions, ou activations int8 sans instruction adaptée | statique ; U8S8 sur x86 ; mesurer (§3) |
| int8 qui perd plusieurs points | par tenseur, calibration pauvre, valeurs aberrantes | par canal, 100 à 500 images variées, *Percentile* ou *Entropy*, puis QAT (§3) |
| élagué, mais pas plus rapide | zéros dans un calcul dense | élagage structuré ou matériel parcimonieux (§4) |
| la parcimonie disparaît au réentraînement | masques non réappliqués | masques après chaque pas (§4) |
| OpenVINO « trop rapide » | calcul en bfloat16 par défaut | `INFERENCE_PRECISION_HINT` (§5) |
| `TRT only supports symmetric quantization` | points zéro non nuls | quantification symétrique (§5) |

## Auto-évaluation

- [ ] Je sais mesurer la latence (p50, p99) et le débit d'un modèle pour plusieurs tailles de batch, et choisir le batch qui tient un budget (§1).
- [ ] Je sais citer cinq règles d'un banc de mesure correct, et dire ce qui fausse une mesure de mémoire (§1).
- [ ] Je sais exporter un modèle en ONNX avec un batch libre et un prétraitement intégré, lire son graphe et expliquer les erreurs de batch et de type (§2).
- [ ] Je sais calculer à la main une échelle et un point zéro, symétriques ou non, et dire pourquoi les poids se quantifient par canal (§3).
- [ ] Je sais choisir entre quantification dynamique, statique et QAT, et pourquoi U8S8 ou S8S8 dépend du processeur (§3).
- [ ] Je sais dire ce que l'élagage non structuré fait gagner (la compression) et ne fait pas gagner (la vitesse d'un calcul dense) (§4).
- [ ] Je sais écrire la loss de distillation et expliquer la température, $T^2$ et $\alpha$ (§4).
- [ ] Je sais choisir un moteur selon la cible (OpenVINO, ONNX Runtime, TensorRT) et ce qu'exige TensorRT d'un modèle int8 (§5).
- [ ] Je sais juger une version optimisée par l'accord et les bascules, sous un budget fixé d'avance (§6).

## Pour aller plus loin

- **La documentation d'ONNX Runtime** : [la quantification](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) (dynamique ou statique, S8S8 ou U8S8, `quant_pre_process`) et [les optimisations de graphe](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html).
- **La documentation de PyTorch 2.11** : [`torch.onnx`](https://docs.pytorch.org/docs/2.11/onnx.html) (l'exportateur `dynamo=True`, `dynamic_shapes`) et [`torch.export`](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/export.html).
- **La documentation d'OpenVINO** : [le greffon CPU](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html) (précision d'inférence, threads, indices de performance).
- **La documentation de TensorRT** : [les types quantifiés et la quantification explicite](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html), et le guide de migration de TensorRT 10 à 11.
- **M. Nagel et coll., « A White Paper on Neural Network Quantization »**, 2021, [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) : la quantification expliquée de bout en bout (PTQ, QAT, par canal, calibration). **B. Jacob et coll., « Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference »**, CVPR 2018, [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) : l'échelle et le point zéro.
- **G. Hinton, O. Vinyals, J. Dean, « Distilling the Knowledge in a Neural Network »**, 2015, [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) ; **S. Han, J. Pool, J. Tran, W. Dally, « Learning both Weights and Connections for Efficient Neural Networks »**, 2015, [arXiv:1506.02626](https://arxiv.org/abs/1506.02626) : l'élagage par magnitude suivi de réentraînement.
