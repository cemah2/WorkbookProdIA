# P08 · La boucle d'entraînement professionnelle et le débogage — fiche de cours

| | |
|---|---|
| **Durée** | 12 h : lecture 2 h 45, questions 1 h, katas 5 h, lab 3 h, entretiens 15 min |
| **Métiers** | ML Engineer, AI Research Engineer |
| **Quand** | après le chapitre 23 de workbookIA (PyTorch en pratique 1 : du dataset au modèle sauvegardé) |
| **Prérequis** | workbookIA ch. 18 (🕰️ « choisir le learning rate » de §18.11 ; 🔬 18.23), ch. 19 (§19.2.1 : courbure et $2/\lambda_{\max}$ ; §19.9 : gradient clipping), ch. 20 (§20.9 : `Dataset`, `DataLoader`, checkpoint), ch. 21 (les CNN), ch. 22 (§22.5 : l'ordre des axes d'un batch de séquences), ch. 23 (§23.6.3 : la loss du premier pas ; §23.7 : la boucle ; §23.9 et §23.10 : sauvegarder, early stopping ; §23.11 : reproductibilité) ; P02 (§6 : pytest), P04 (§8 : fiche des données, empreintes), P05 (§2 : graines ; §5 : MLflow et son serveur), P07 (§3 : autograd ; §5 : hooks ; §6 : `nn.Module`) |
| **Matériel** | 🖥️ la VM `dev` (12 vCPU), et le serveur MLflow de la VM `services` (P05) ; aucun GPU |

## Ce que tu sauras faire

1. **Écrire** un `Dataset` et **régler** un `DataLoader` (workers, mémoire épinglée, `collate_fn`, échantillonneurs) en sachant ce que fait chaque réglage, et **repérer** les pièges du chargement en parallèle (§1).
2. **Assembler** une boucle d'entraînement de production : un script en ligne de commande, des métriques justes, la norme des gradients, le suivi dans MLflow, le test utilisé une seule fois (§2).
3. **Sauvegarder** un checkpoint complet et atomique, et **reprendre** un entraînement au bit près, early stopping compris (§3).
4. **Déboguer** avec méthode un entraînement qui apprend mal : regarder les données, vérifier la loss initiale, surapprendre un batch, lire les gradients, attraper les NaN, trouver le learning rate (§4).
5. **Tester** du code de deep learning : formes, gradients, indépendance des exemples, surapprentissage, reprise (§5).
6. **Choisir** et **documenter** un dataset : licence, empreinte, doublons et conflits d'étiquettes, découpage figé, fiche des données ; c'est le dataset de TriVision (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Un `DataLoader` enchaîne un **échantillonneur** (quels indices), le **`Dataset`** (un exemple par indice) et une fonction **`collate_fn`** (les exemples empilés en batch) ; les **workers** sont des processus qui préparent les batches en parallèle (§1).
2. Chaque worker a sa **copie** du dataset : un générateur aléatoire créé dans `__init__` y est dupliqué, et un dataset **itérable** est lu en entier par chaque worker (§1).
3. Une boucle de production prend sa configuration en ligne de commande, journalise ses paramètres et ses mesures (MLflow), moyenne sur les **exemples**, et ne touche au **test** qu'une fois, à la fin (§2).
4. Un checkpoint **complet** contient le modèle, l'optimiseur, le planning, l'epoch, l'état de l'early stopping et **tous** les générateurs aléatoires ; il s'écrit de façon **atomique** (§3).
5. Avec un checkpoint complet, « 3 epochs, arrêt, reprise, 3 epochs » redonne **exactement** les poids de « 6 epochs », sur la même machine (§3).
6. La plupart des bugs de deep learning ne plantent pas : le modèle apprend **mal**, en silence (§4).
7. La méthode : regarder un batch tel que le modèle le reçoit, comparer à une baseline, vérifier que la loss initiale vaut $\ln C$, surapprendre un batch, lire les normes des gradients, arrêter au premier NaN (§4).
8. Le **range test** fait grandir le learning rate à chaque batch : un bon point de départ est un learning rate **dix fois plus petit** que celui où la loss lissée est la plus basse, à confirmer sur la validation (§4).
9. Le code de ML se teste sur des **comportements** : formes, gradient pour chaque paramètre, exemples indépendants, surapprentissage d'un batch, reprise identique (§5).
10. Un dataset se choisit sur sa **licence**, sa taille et sa ressemblance avec le vrai problème, se télécharge à une révision **figée** avec son empreinte, et se documente dans une fiche ; TriVision utilise TrashNet (§6).

---

## §1 · `Dataset` et `DataLoader`, sous le capot

*Exercices : P08.1, P08.2, P08.7, P08.17 (étape B), P08.18 (étape G).*

**Pourquoi.** Au ch. 23, les images de Fashion-MNIST tenaient dans deux tenseurs, et `DataLoader(TensorDataset(X, y), batch_size=128, shuffle=True)` suffisait. Les vraies données ne ressemblent pas à cela : des milliers de fichiers JPEG à décoder, des séquences de longueurs différentes, des classes très déséquilibrées, un flux qui ne tient pas en mémoire. Il faut alors écrire son propre `Dataset`, choisir comment former les batches, et charger en parallèle sans dupliquer le hasard ni les données.

> 🔗 **Pont** — workbookIA ch. 20, §20.9 (point 3) : un `Dataset` sait sa longueur (`__len__`) et rend l'exemple numéro `i` (`__getitem__`) ; un `DataLoader` le découpe en mini-batches, mélangés à chaque epoch. Ch. 23, §23.11 : le `DataLoader` reçoit son propre générateur (`generator=torch.Generator().manual_seed(0)`) pour un ordre reproductible. Cette section ouvre la boîte.

> 💡 **Intuition** — Une cuisine de restaurant. Le **serveur** prend les commandes : il décide quels plats sortir, et dans quel ordre (l'échantillonneur choisit des indices). Le **cuisinier** prépare un plat à la fois, d'après son numéro (le `Dataset` rend l'exemple `i`). Le **dresseur** pose plusieurs plats sur un plateau (la `collate_fn` empile les exemples en un batch). Avec plusieurs cuisiniers (les workers), les plateaux sortent plus vite, chacun travaillant sur sa propre commande. L'analogie s'arrête là : chaque cuisinier reçoit une **copie** complète de la cuisine, y compris ses dés, ce qui pose les problèmes de hasard plus bas.

> 📖 **Définition** —
> - Un **dataset *map-style*** (« par indice ») définit `__len__` et `__getitem__(i)` : on peut demander n'importe quel exemple, dans n'importe quel ordre. C'est le cas courant (`TensorDataset`, `ImageFolder` de torchvision, ton `SequenceDataset` de P08.7).
> - Un **dataset itérable** (`IterableDataset`) définit seulement `__iter__` : il produit ses exemples **dans son ordre**, comme un flux (des journaux qui arrivent, un fichier trop gros pour la mémoire, un dataset en ligne). On ne peut ni demander l'exemple `i`, ni le mélanger par indices.
> - Un **échantillonneur** (*sampler*) produit les indices d'une epoch ; un **échantillonneur de batches** (*batch sampler*) produit directement des **listes** d'indices, un batch par liste.
> - La **`collate_fn`** (fonction d'assemblage) reçoit la liste des exemples d'un batch et rend le batch ; par défaut, `default_collate` empile les tenseurs de même forme avec `torch.stack`.
> - Un **worker** est un processus (un programme qui tourne à part, avec sa propre mémoire, P01) que le `DataLoader` lance pour préparer les batches en parallèle du processus principal, qui calcule.

```mermaid
flowchart LR
    S["échantillonneur<br/>indices 17, 3, 42…"] --> B["échantillonneur de batches<br/>[17, 3, 42, 8] …"]
    B --> W1["worker 1<br/>dataset[17], dataset[3]…"]
    B --> W2["worker 2<br/>le batch suivant"]
    W1 --> C["collate_fn<br/>exemples → batch"]
    W2 --> C
    C --> M["processus principal<br/>passe avant, loss, backward"]
```

*Les indices partent du processus principal ; chaque worker prépare des batches entiers et les renvoie déjà assemblés ; avec `num_workers=0`, tout se fait dans le processus principal, l'un après l'autre.*

**Exemple minimal : quand `default_collate` ne suffit plus.** Deux séquences de longueurs 5 et 3 ne s'empilent pas (sortie réelle, PyTorch 2.11) :

```python
import torch
from torch.utils.data import default_collate

default_collate([torch.arange(5), torch.arange(3)])
```

```text
RuntimeError: stack expects each tensor to be equal size, but got [5] at entry 0 and [3] at entry 1
```

Le remède est une `collate_fn` à toi, donnée au `DataLoader` (`DataLoader(ds, batch_size=32, collate_fn=ma_fonction)`) : elle complète les séquences courtes par une valeur de remplissage jusqu'à la plus longue **du batch**, et rend aussi les vraies longueurs, pour que le modèle ignore le remplissage (encadré ci-dessous). `torch.nn.utils.rnn.pad_sequence` fait le remplissage. C'est le kata P08.7, qui ajoute un **échantillonneur de batches** qui regroupe les séquences de longueurs voisines : moins de remplissage, donc moins de calcul perdu. Pour des exemples plus riches, une `collate_fn` peut aussi rendre un dictionnaire (`{"tokens": …, "mask": …, "label": …}`) : `default_collate` sait d'ailleurs assembler des dictionnaires et des tuples de tenseurs de même forme.

> 🧩 **Le minimum à savoir — remplissage et masque** — Le ch. 22 (§22.5) mentionne le remplissage en une phrase ; voici ce qu'il faut pour P08.7. Un batch de séquences de longueurs 3, 1 et 4 ne tient dans un tenseur rectangulaire que si l'on **complète** (*padding*) les plus courtes par une valeur convenue (souvent 0) jusqu'à la longueur 4 : `[[5, 2, 9, 0], [7, 0, 0, 0], [1, 1, 3, 8]]`. Le modèle ne doit pas prendre ces 0 pour des données : on lui donne aussi les **longueurs** `[3, 1, 4]`, ou un **masque de remplissage** (*padding mask*), un tenseur de booléens de même forme, vrai sur les positions réelles et faux sur le remplissage : `[[V, V, V, F], [V, F, F, F], [V, V, V, V]]`. Une moyenne, une loss ou une attention (ch. B3) se calcule alors sur les seules positions vraies ; les couches récurrentes de PyTorch le font avec `nn.utils.rnn.pack_padded_sequence` (ch. 22, §22.5). Remplir jusqu'à la plus longue séquence **du batch**, et non du dataset, gaspille moins de calcul ; grouper les séquences de longueurs voisines dans les mêmes batches, encore moins.

**Les échantillonneurs.** `shuffle=True` crée un `RandomSampler` (une permutation par epoch, tirée avec le `generator` du `DataLoader`) ; `shuffle=False`, un `SequentialSampler` (0, 1, 2…). Deux autres servent souvent :
- `SubsetRandomSampler(indices)` ne tire que dans une liste d'indices (une validation prise dans le même dataset) ;
- `WeightedRandomSampler(poids, num_samples, replacement=True)` tire chaque exemple avec une probabilité proportionnelle à son poids. Avec le poids $1 / n_k$ pour un exemple de la classe $k$ (qui compte $n_k$ exemples), chaque classe sort aussi souvent :

```python
labels = torch.tensor([0] * 90 + [1] * 10)  # 90 examples of class 0, 10 of class 1
weights = (1.0 / torch.bincount(labels).float())[labels]  # 1/90 or 1/10 per example
sampler = WeightedRandomSampler(
    weights, num_samples=100, replacement=True, generator=torch.Generator().manual_seed(0)
)
print(torch.bincount(labels[list(sampler)]).tolist())
```

```text
[53, 47]
```

  (`torch.bincount` compte les occurrences de chaque entier ; `list(sampler)` donne les 100 indices tirés.) La classe rare revient presque une fois sur deux, au prix d'exemples répétés (10 exemples tirés 47 fois). C'est une des parades au déséquilibre des classes (§6), avec les poids de la loss (`nn.CrossEntropyLoss(weight=…)`, ch. 23).

**Les workers et leurs réglages.**

| Argument du `DataLoader` | Ce qu'il fait | Quand s'en servir |
|---|---|---|
| `num_workers=0` (défaut) | tout dans le processus principal | données déjà en mémoire, petites, prêtes à l'emploi |
| `num_workers=k` | `k` processus préparent les batches pendant que le principal calcule | décodage d'images, lecture de fichiers, transformations coûteuses |
| `prefetch_factor` | nombre de batches préparés d'avance **par worker** (2 par défaut dès que `num_workers > 0`) | rarement à changer |
| `persistent_workers=True` | garde les workers d'une epoch à l'autre au lieu de les relancer | quand le lancement des workers coûte (gros dataset à copier) |
| `pin_memory=True` | range les batches dans une mémoire **épinglée** (*pinned*, ou *page-locked* : que le système ne déplace jamais), d'où une copie plus rapide vers un GPU | seulement avec un GPU |
| `worker_init_fn` | une fonction appelée au démarrage de chaque worker, avec son numéro | réinitialiser un générateur, ouvrir un fichier par worker |

Chaque worker est un **processus** distinct : sous Linux et avec Python 3.13, il naît par `fork`, une copie de la mémoire du processus principal à ce moment-là. Il a donc sa **propre copie** du dataset et de tout ce qu'il contient. PyTorch le règle d'ailleurs sur **un seul thread** de calcul (un *thread* est un fil d'exécution à l'intérieur d'un processus, P01 ; `torch.set_num_threads(1)` dans chaque worker), pour qu'ils ne se battent pas pour les cœurs. Deux conséquences surprennent.

**Le hasard dupliqué.** PyTorch donne une graine différente à chaque worker pour les générateurs **globaux** (`random`, `torch`, et l'ancien générateur global de NumPy, P05 §2). Mais un générateur **objet** créé dans `__init__` est copié tel quel dans chaque worker. Exemple réel : un dataset qui tire un nombre « aléatoire » par exemple (comme le ferait une **augmentation de données** : des transformations aléatoires des images, retournement ou recadrage, qui varient les exemples d'une epoch à l'autre ; ch. 24), lu par deux workers :

```python
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class Augmented(Dataset):
    def __init__(self):
        self.rng = np.random.default_rng(0)  # created once, then copied into each worker

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return i, int(self.rng.integers(0, 1000))


torch.manual_seed(0)
print([(int(a), int(b)) for a, b in DataLoader(Augmented(), batch_size=None, num_workers=2)])
```

```text
[(0, 850), (1, 850), (2, 636), (3, 636)]
```

(`batch_size=None` rend les exemples un par un, sans batch.) Les exemples 0 et 1, préparés par deux workers différents, ont reçu le **même** tirage : la moitié des augmentations sont des doublons. Le remède est une `worker_init_fn` qui recrée le générateur à partir de la graine que PyTorch a donnée au worker (`torch.utils.data.get_worker_info().seed` : une graine de base, tirée à chaque epoch dans le `generator` du `DataLoader` ou, à défaut, dans le générateur global de PyTorch, plus le numéro du worker ; le `% 2**32`, le reste de la division par $2^{32}$, la ramène dans la plage qu'accepte NumPy, plus petite que celle de PyTorch) :

```python
from torch.utils.data import get_worker_info


def reseed(worker_id):
    info = get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2**32)  # one stream per worker


DataLoader(Augmented(), batch_size=None, num_workers=2, worker_init_fn=reseed)
```

```text
[(0, 720), (1, 515), (2, 830), (3, 646)]
```

Quatre tirages différents, et les mêmes à chaque exécution (graine globale fixée).

**Le flux lu deux fois.** Un dataset itérable lu par deux workers est lu **en entier par chacun** (sortie réelle) :

```python
class Stream(IterableDataset):
    def __iter__(self):
        return iter(range(6))  # a stream of 6 examples: 0, 1, ..., 5


print([b.tolist() for b in DataLoader(Stream(), batch_size=2, num_workers=2)])
```

```text
[[0, 1], [0, 1], [2, 3], [2, 3], [4, 5], [4, 5]]
```

Chaque exemple arrive deux fois. Dans `__iter__`, `get_worker_info()` donne le numéro du worker (`info.id`) et leur nombre (`info.num_workers`) : chaque worker ne doit produire que sa part, par exemple les exemples d'indice `i` tels que `i % num_workers == id`.

**Combien de workers ?** Autant qu'il en faut pour que le calcul n'attende jamais les données, et pas plus que de cœurs libres. Au-delà des cœurs, PyTorch prévient (sortie réelle, sur une machine de 2 cœurs) :

```text
UserWarning: This DataLoader will create 4 worker processes in total. Our suggested max number of worker in current system is 2, which is smaller than what this DataLoader is going to create. Please be aware that excessive worker creation might get DataLoader running slow or even freeze, lower the worker number to avoid potential slowness/freeze if necessary.
```

Des workers coûtent aussi : les lancer, et renvoyer chaque batch au processus principal (il est copié d'un processus à l'autre). Pour des données déjà en mémoire et prêtes, `num_workers=0` est souvent le plus rapide. Tu le mesureras au lab (étape G), et le module P09 apprendra à trouver où passe le temps.

**Comment vérifier.**
- `xb, yb = next(iter(loader))`, puis `xb.shape`, `xb.dtype`, `yb[:20]` : la forme, le type et des labels **mélangés** ;
- `len(loader)` : le nombre de batches par epoch ($\lceil N / B \rceil$, ou $\lfloor N / B \rfloor$ avec `drop_last=True`, ch. 23, §23.7) ;
- compter les exemples vus en une epoch (`sum(len(y) for _, y in loader)`) : exactement $N$, sans doublon ;
- chronométrer une epoch **sans** entraîner (`for _ in loader: pass`) : le coût du chargement seul (lab, étape G).

> ⚠️ **Pièges** —
> - `RuntimeError: stack expects each tensor to be equal size, …` : des exemples de formes différentes ; remède : une `collate_fn` qui remplit, ou un redimensionnement dans `__getitem__`.
> - Des augmentations identiques d'un worker à l'autre, sans aucun message : un générateur créé dans `__init__` ; remède : `worker_init_fn`, ou les générateurs globaux de `torch`.
> - Des exemples en double avec un `IterableDataset` et `num_workers > 1` : remède : partager le flux avec `get_worker_info()`.
> - `shuffle=False` sur des données **rangées par classe** : chaque batch ne contient qu'une classe, et le modèle apprend « la classe du moment ». Remède : `shuffle=True` pour l'entraînement ; regarder les labels d'un batch.
> - `pin_memory=True` sans GPU : `UserWarning: 'pin_memory' argument is set as true but no accelerator is found, then device pinned memory won't be used.` Sans effet, mais inutile.
> - Une `collate_fn` écrite en `lambda` ou en fonction locale : avec la méthode de lancement `forkserver` ou `spawn` (voir l'encadré), le worker ne peut pas la recevoir, parce qu'elle doit lui être envoyée par `pickle` (le module de Python qui transforme un objet en octets et inversement, P06 §1 ; ch. 23 en parle pour `torch.load`) : `PicklingError: Can't pickle <function <lambda> at 0x7fd47fa271a0>: attribute lookup <lambda> on __main__ failed`. Remède : une fonction définie au premier niveau d'un module.

> 🕰️ **Mise à jour (2025) — comment naissent les workers** — **Jusqu'à Python 3.13 :** sous Linux, un worker naît par `fork`, une copie de la mémoire du processus principal ; le dataset et la `collate_fn` n'ont pas besoin d'être sérialisés. · **Depuis Python 3.14 (octobre 2025) :** la méthode par défaut sous Linux devient `forkserver`, déjà proche de `spawn` (la méthode de Windows et de macOS) : le worker démarre d'un processus neuf, et tout ce qu'il reçoit doit passer par `pickle`. Les `lambda` et les fonctions locales ne passent plus, et PyTorch l'explique dans son avertissement. · **Faut-il quand même l'apprendre ?** Oui : le workbook reste en Python 3.13, mais ton code doit tourner partout ; écris des datasets et des `collate_fn` sérialisables. · *Sources :* [documentation de `multiprocessing`](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods), [documentation de `torch.utils.data`](https://docs.pytorch.org/docs/2.11/data.html).

> 🏭 **En entreprise** — Le chargement des données est le premier goulot d'un entraînement : un GPU qui attend ses images coûte aussi cher qu'un GPU qui calcule. Les équipes préparent leurs données une fois (redimensionnées, dans des fichiers regroupés : un cache, comme au lab, ou des formats en flux comme WebDataset), et écrivent des datasets **itérables** pour les très gros volumes, lus depuis un stockage objet (Garage chez toi, P04). Un recruteur attend que tu saches dire pourquoi un entraînement est lent côté données, et ce que changent `num_workers` et `pin_memory`.

---

## §2 · Une boucle d'entraînement de production

*Exercices : P08.3, P08.17 (étapes D et E), P08.19.*

**Pourquoi.** La `fit()` du ch. 23 vit dans un notebook : on la lance, on regarde les courbes, on ajuste. En entreprise, un entraînement tourne **seul**, la nuit, sur un serveur, souvent plusieurs fois avec des réglages différents. Le lendemain, il faut savoir exactement ce qui a tourné, avec quels réglages, sur quelles données, comparer les essais entre eux, et pouvoir relancer. C'est ce qu'ajoute une boucle de production.

> 🔗 **Pont** — workbookIA ch. 23, §23.7 : `train_one_epoch`, `evaluate` et `fit()` ; §23.8.1 : le test n'est pas une validation. P05 §5 : MLflow range les **runs** (une exécution) dans des **expériences**, avec leurs **paramètres** (`log_params`), leurs **mesures** (`log_metrics`, par pas) et leurs **artefacts** (des fichiers, `log_artifact`) ; ton serveur MLflow tourne sur la VM `services`, joint par le tunnel `services-mlflow` (`MLFLOW_TRACKING_URI=http://127.0.0.1:5001`).

> 💡 **Intuition** — La boîte noire d'un avion. Pendant le vol, elle enregistre tout, sans que personne ne la regarde ; après un incident, elle permet de comprendre ce qui s'est passé, minute par minute. Un entraînement de production enregistre de même ses réglages, ses mesures à chaque epoch, ses points de reprise. L'analogie s'arrête là : la boîte noire ne sert qu'après un accident ; le suivi d'un entraînement sert surtout à **comparer** des vols réussis.

> 📖 **Définition** — Une **boucle d'entraînement de production** est un script, lancé en ligne de commande, qui :
> 1. lit sa **configuration** (arguments ou fichier) et la journalise en entier, avec les versions et la machine ;
> 2. fixe ses **graines** et construit données, modèle, optimiseur et **planning** du learning rate (*scheduler* : un objet qui change le learning rate au fil des epochs, ch. 23, §23.10.2 ; ici `CosineAnnealingLR`, qui le fait décroître selon une demi-période de cosinus, ch. 19, §19.8) ;
> 3. à chaque epoch : entraîne, **valide**, journalise des **métriques justes** (dont le learning rate et la norme des gradients), sauvegarde un checkpoint (§3), et décide d'un arrêt anticipé ;
> 4. à la fin : recharge le **meilleur** modèle, l'enregistre comme artefact, et ne l'évalue sur le **test** qu'une fois, si on le lui demande.

```mermaid
flowchart TD
    A["arguments<br/>--lr, --epochs, --run-name…"] --> B["graines, données,<br/>modèle, optimiseur, planning"]
    B --> R{"--resume ?"}
    R -- oui --> L["charger last.pt (§3)"]
    R -- non --> E
    L --> E["epoch : entraîner, valider"]
    E --> M["journaliser dans MLflow<br/>train_loss, val_loss, val_acc, lr, grad_norm"]
    M --> K["meilleure val_loss ? → best.pt<br/>toujours : last.pt (§3)"]
    K --> S{"early stopping<br/>ou dernière epoch ?"}
    S -- non --> E
    S -- oui --> F["recharger best.pt, artefact ;<br/>test une fois (--test)"]
```

**Exemple : `train.py`, le script du lab.** Il reprend le CNN et les deux boucles du ch. 23, rangés dans `fmnist.py`, et ajoute le reste. La ligne de commande (P02 §4, `argparse`) :

```bash
python train.py --run-name baseline --lr 2e-3 --epochs 6
python train.py --help    # every option, with its default value
```

À chaque epoch, il affiche une ligne et envoie les mêmes nombres à MLflow (`mlflow.log_metrics(metrics, step=epoch)`) :

```text
epoch 3/6  train_loss 0.2741  val_loss 0.2685  val_acc 0.9013  lr 1.50e-03  grad_norm 1.56  11.8 s
```

Chaque nombre a une raison d'être :
- `train_loss` : la moyenne des losses des batches **pendant** l'epoch, pendant que les poids changent (ch. 23, §23.7) ;
- `val_loss` et `val_acc` : mesurées en mode évaluation, sans gradient, sur la validation ;
- `lr` : le learning rate **réellement** utilisé pendant l'epoch, lu dans le planning (`scheduler.get_last_lr()`). Un planning mal branché a des effets partout (une loss qui ne baisse plus), mais sa **cause** ne se voit que là ;
- `grad_norm` : la norme de **tous** les gradients réunis en un seul vecteur, $\lVert g \rVert = \sqrt{\sum_p \lVert g_p \rVert^2}$, moyennée sur l'epoch. `torch.nn.utils.clip_grad_norm_(params, max_norm)` la calcule et la **rend**, en plus d'écrêter (ch. 19, §19.9) ; avec `max_norm=float("inf")`, elle mesure sans écrêter. Une norme qui explose annonce une divergence ; une norme presque nulle, un modèle qui n'apprend plus ;
- la durée de l'epoch, pour voir un ralentissement (le chargement, un autre programme sur la machine).

**Des moyennes justes.** Une moyenne de loss se fait sur les **exemples**, pas sur les batches. Avec deux batches de 128 exemples de loss moyenne 0,30 et 0,32, et un dernier batch de 16 exemples de loss 0,90, la moyenne des moyennes vaut $(0{,}30 + 0{,}32 + 0{,}90)/3 \approx 0{,}507$, mais la vraie moyenne sur les 272 exemples vaut $(0{,}30 \times 128 + 0{,}32 \times 128 + 0{,}90 \times 16)/272 \approx 0{,}345$. D'où `total += loss.item() * len(labels)` dans la boucle, et `reduction="sum"` à la validation. Même règle pour l'accuracy : compter les bonnes réponses, diviser à la fin. Et toujours `.item()` (un nombre Python) : additionner les tenseurs de loss garderait leurs graphes en mémoire (P07 §3).

**MLflow, en production.** Quatre gestes, que `train.py` fait pour toi :
- `mlflow.set_experiment("P08-fashion-mnist")`, puis `with mlflow.start_run(run_name=…) as run:` ; le run est marqué `FINISHED` à la sortie normale du bloc, `FAILED` si une exception le quitte (un plantage, un `Ctrl+C`) ;
- `mlflow.log_params(...)` **une fois** : tous les arguments, la version de PyTorch, le nombre de threads, la taille du jeu d'entraînement. Un paramètre ne change jamais de valeur dans un run ; le tenter donne `MlflowException: INVALID_PARAMETER_VALUE: Changing param values is not allowed. Param with key='lr' was already logged with value='0.002' …` ;
- `mlflow.log_metrics(metrics, step=epoch)` à chaque epoch : MLflow trace une courbe par métrique ;
- `mlflow.log_artifact("ckpt/baseline/best.pt")` à la fin : les poids rejoignent le run (dans le stockage de Garage, chez toi).

Après une reprise (§3), `train.py` rouvre **le même run** (`mlflow.start_run(run_id=…)`, avec l'identifiant gardé dans le checkpoint) : ses courbes continuent à l'epoch 4 au lieu d'éclater en deux runs.

**Le test, une seule fois.** Comparer trois learning rates, choisir une epoch d'arrêt, garder le meilleur modèle : tout se décide sur la **validation**. Le test ne sert qu'à **mesurer** le modèle final (ch. 23, §23.8.1 ; P05 §6). `train.py` ne l'évalue donc que si on le lui demande (`--test`) : une option qu'on n'ajoute qu'au run final.

**Comment vérifier.** Dans l'interface de MLflow (`http://127.0.0.1:5001` par le tunnel), l'expérience `P08-fashion-mnist` liste les runs ; un run montre ses paramètres, une courbe par métrique, l'artefact `best.pt`, et son statut. Coche plusieurs runs, puis **Compare** : les courbes se superposent. En Python, `mlflow.search_runs(experiment_names=["P08-fashion-mnist"])` rend un tableau pandas des runs.

> ⚠️ **Pièges** —
> - Une moyenne de moyennes de batches : la loss d'epoch est fausse dès que le dernier batch est plus petit ; remède : pondérer par `len(labels)`.
> - Évaluer le test à chaque run, puis garder le run au meilleur test : c'est choisir sur le test, donc une fuite ; remède : `--test` pour le seul run final.
> - Ne journaliser ni le learning rate ni la norme des gradients : un planning cassé ou une explosion restent invisibles ; remède : les deux, à chaque epoch.
> - Relancer un run avec un autre réglage sous le même identifiant : `Changing param values is not allowed` ; remède : un nouveau run par réglage.
> - Un run resté `RUNNING` pour toujours dans MLflow : le processus a été tué sans pouvoir prévenir le serveur (coupure de courant, `kill -9`, machine reprise) ; seule une exception Python le marque `FAILED`. Remède : le reprendre (`--resume`), ou le clore par l'API : `mlflow.MlflowClient().set_terminated(run_id, status="KILLED")`.
> - Oublier `flush=True` dans les `print` d'un script lancé en arrière-plan : quand la sortie n'est pas un terminal, Python l'accumule dans un **tampon** (*buffer*, une zone de mémoire vidée par paquets) ; les lignes arrivent longtemps après.

> 🏭 **En entreprise** — PyTorch Lightning (`Trainer.fit()`), Accelerate et le `Trainer` de Transformers (deux bibliothèques de Hugging Face, une entreprise dont la plateforme en ligne héberge des modèles et des datasets) écrivent cette boucle pour toi, avec checkpoints, journalisation et entraînement distribué (P10). Ils sont partout ; mais quand ils se comportent mal, il faut savoir ce qu'ils font. Le suivi d'expériences se fait avec MLflow (souvent auto-hébergé, comme chez toi) ou Weights & Biases (un service en ligne). Un recruteur attend une boucle qui journalise tout ce qu'il faut pour **reproduire** et **comparer**, et qui ne touche pas au test.

---

## §3 · Checkpoint complet, reprise exacte, early stopping

*Exercices : P08.4, P08.8, P08.17 (étape F), P08.20.*

**Pourquoi.** Un entraînement de huit heures s'arrête à la sixième : coupure de courant, machine louée reprise par le fournisseur, mise à jour qui redémarre la VM, bug dans la dernière epoch. Recommencer coûte six heures. Repartir des seuls poids donne un **autre** entraînement : Adam repart avec des moments nuls (ses pas ne sont plus ceux qu'il aurait faits), le planning recommence sa courbe, les mini-batches arrivent dans un autre ordre. Il faut un point de reprise qui contienne **tout** ce dont dépend la suite.

> 🔗 **Pont** — workbookIA ch. 23, §23.9.1 : un checkpoint est un dictionnaire de `state_dict` (modèle, optimiseur), avec l'epoch et l'état des générateurs ; §23.10.3 : l'early stopping et son compteur de patience ; §23.11 : graines et reproductibilité sur une même machine. P05 §2 : chaque bibliothèque a son propre générateur, et il faut tous les fixer. Cette section rend la reprise **exacte** et **sûre**.

> 💡 **Intuition** — La sauvegarde d'une partie de jeu vidéo. Noter « niveau 6 » ne suffit pas : il faut la position du personnage, son inventaire, l'argent, les quêtes en cours, et même l'état des dés, pour que le prochain coup de dés soit celui qu'il aurait été. Et une sauvegarde qu'on écrit **par-dessus** l'ancienne ne doit jamais rester à moitié écrite si le jeu plante pendant l'écriture. L'analogie s'arrête là : un jeu ne garantit pas que la suite soit identique au bit près ; un entraînement le peut, sur la même machine.

> 📖 **Définition** — Un **checkpoint complet** (point de reprise) contient tout ce qui détermine la suite de l'entraînement :
>
> | Élément | Ce qu'il garde | Sans lui, à la reprise |
> |---|---|---|
> | `model.state_dict()` | poids et buffers (P07 §6) | on repart de zéro |
> | `optimizer.state_dict()` | moments d'Adam, momentum, learning rate courant | d'autres pas : un entraînement différent, souvent un peu moins bon |
> | `scheduler.state_dict()` | où en est le planning (`last_epoch`) | le planning recommence sa courbe : le learning rate ne suit plus celle prévue |
> | l'epoch (et le nombre de pas) | où reprendre | on refait ou on saute des epochs |
> | l'état de l'early stopping | meilleure mesure, compteur de patience, meilleure epoch | la patience repart à zéro, on garde un « meilleur » modèle moins bon |
> | les **générateurs** : `random.getstate()`, `torch.get_rng_state()`, celui du `DataLoader` (`generator.get_state()`), ceux du GPU s'il y en a, ceux de NumPy si on s'en sert | l'état exact du hasard | un autre ordre des batches, d'autres masques de dropout (les neurones éteints au hasard par le dropout, ch. 20, §20.4.3) : un autre entraînement, pas forcément pire, mais pas reproductible |
>
> Il s'écrit de façon **atomique** : soit l'ancien fichier, soit le nouveau, jamais un fichier à moitié écrit.

**Exemple minimal : capturer et restaurer le hasard.** L'état d'un générateur se lit et se remet :

```python
import random
import torch

g = torch.Generator().manual_seed(0)
states = {"python": random.getstate(), "torch": torch.get_rng_state(), "loader": g.get_state()}
a = (random.random(), torch.rand(1).item(), torch.rand(1, generator=g).item())
random.setstate(states["python"])
torch.set_rng_state(states["torch"])
g.set_state(states["loader"])
b = (random.random(), torch.rand(1).item(), torch.rand(1, generator=g).item())
print(a == b)
```

```text
True
```

Le `DataLoader` tire **dans son générateur** la permutation de chaque epoch (et la graine de ses workers) : restaurer ce générateur, c'est retrouver l'ordre des batches.

**`weights_only=True` et NumPy.** `torch.load` n'accepte par défaut que des tenseurs et des types simples (ch. 23, 🕰️ « charger sans danger ») : un fichier `pickle` peut exécuter du code à son chargement. Les états de Python (un tuple d'entiers), de PyTorch (des tenseurs) et d'un générateur NumPy moderne (`rng.bit_generator.state`, un dictionnaire d'entiers) passent ; l'état de l'**ancien** générateur global de NumPy (`np.random.get_state()`, qui contient un tableau NumPy) ne passe pas (sortie réelle, extrait) :

```text
_pickle.UnpicklingError: Weights only load failed. … WeightsUnpickler error: Unsupported global: GLOBAL numpy._core.multiarray._reconstruct was not an allowed global by default.
```

Si ton code tire avec NumPy, utilise un générateur objet (`np.random.default_rng`) et sauve son `bit_generator.state`.

**L'écriture atomique.** Un processus tué pendant `torch.save` laisse un fichier tronqué, et la reprise échoue alors au pire moment :

```text
RuntimeError: PytorchStreamReader failed reading zip archive: failed finding central directory. This is an internal miniz error. If you are seeing this error, there is a high likelihood that your checkpoint file is corrupted.
```

La parade est classique, pour tout fichier qu'on remplace : écrire dans un fichier **temporaire** du même dossier, puis le **renommer** vers le nom définitif. `os.replace(temporaire, définitif)` est atomique sur un même **système de fichiers** (l'organisation des fichiers d'un disque ; sur la VM `dev`, `/` et `/data` en sont deux différents, P01) : à tout instant, le nom désigne l'ancien fichier complet ou le nouveau fichier complet. C'est une partie du kata P08.8.

```python
import json
import os
from pathlib import Path


def write_json_atomically(data: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)  # the old file or the new one, never half of one
```

**Reprendre, et vérifier la reprise.** Le kata P08.8 écrit `save_checkpoint` et `load_checkpoint` ; `train.py` s'en sert à chaque epoch (`last.pt`) et sur demande (`--resume`). La reprise se vérifie comme un résultat scientifique : on compare un entraînement **sans** interruption à un entraînement **interrompu puis repris**, avec les mêmes réglages. Sur la même machine, avec les mêmes versions et le même nombre de threads, les poids finaux doivent être **identiques au bit près** (`torch.equal` sur chaque tenseur ; `same_weights.py` au lab). Le moindre écart signale un élément oublié. D'une machine à l'autre, l'ordre des additions change (P05 §2) : on compare alors des métriques, pas des bits.

**L'early stopping, à reprendre aussi.** Le compteur de patience vit dans la boucle. S'il n'est pas dans le checkpoint, une reprise après « deux epochs sans amélioration » le remet à zéro, et l'entraînement dure plus longtemps qu'il n'aurait dû ; si la meilleure mesure n'y est pas, le premier « meilleur » modèle après la reprise écrase un `best.pt` meilleur. `train.py` les range dans le champ `extra` du checkpoint, avec l'identifiant du run MLflow.

**Où reprendre ?** `train.py` reprend au début d'une epoch : c'est simple et exact. Reprendre **au milieu** d'une epoch demande aussi la position dans l'échantillonneur, et des outils dédiés (le `StatefulDataLoader` de la bibliothèque torchdata) ; pour des epochs longues, on sauvegarde plutôt tous les `k` pas.

**Comment vérifier.**
- `torch.load(chemin, weights_only=True)` charge le checkpoint, et ses clés sont celles attendues ;
- l'expérience « interrompu puis repris » contre « d'une traite » : identiques au bit (lab, étape F) ;
- tuer le script pendant une sauvegarde (ou simuler une erreur, comme le test de P08.8) : l'ancien `last.pt` reste lisible.

> ⚠️ **Pièges** —
> - Reprendre sans l'optimiseur : Adam repart de moments nuls ; l'entraînement continue, mais autrement. Mesure sur le CNN du lab, repris après l'epoch 3 sans l'état d'AdamW : une loss d'entraînement de 0,2467 à l'epoch 4, au lieu de 0,2426. Remède : `optimizer.state_dict()` dans le checkpoint.
> - Reprendre sans le planning : un planning neuf recommence sa courbe à partir du learning rate courant. Mesure : `CosineAnnealingLR(T_max=10)` de 2e-3, repris après l'epoch 5 avec l'optimiseur mais sans le planning, finit l'epoch 10 à 6,6e-4 au lieu de 4,9e-5 ; et `scheduler.get_last_lr()` affiche alors une valeur fausse. Remède : `scheduler.state_dict()`.
> - Sauvegarder seulement « le meilleur » (`best.pt`) : après un plantage, on reprend d'une epoch ancienne, ou de rien ; remède : `last.pt` à chaque epoch, `best.pt` en plus.
> - `torch.save(model, …)` (l'objet entier, par `pickle`) : le fichier dépend du code exact de la classe, et se charge mal après une modification ; remède : des `state_dict` (ch. 23, §23.9.1).
> - Charger un checkpoint d'origine inconnue avec `weights_only=False` : il peut exécuter du code ; remède : `weights_only=True`, toujours.
> - Un checkpoint sauvé sur GPU, rechargé sur une machine sans GPU : `RuntimeError: Attempting to deserialize object on a CUDA device but torch.cuda.is_available() is False.` ; remède : `torch.load(…, map_location="cpu")`.

> 🏭 **En entreprise** — Les grands entraînements tournent souvent sur des machines louées **interruptibles** (*spot*, ou *preemptible* : bien moins chères, mais que le fournisseur peut reprendre à tout moment) : sans reprise fiable, elles sont inutilisables. On sauvegarde tous les `k` pas plutôt qu'à chaque epoch, sur un stockage objet (S3, Garage chez toi), et l'on garde les `n` derniers checkpoints. Les plus prudents appellent aussi `os.fsync` sur le temporaire avant le renommage, pour que ses octets soient vraiment sur le disque et pas seulement dans la mémoire du système. En entraînement distribué, chaque processus écrit sa part (P10). Un recruteur demande souvent : « qu'y a-t-il dans votre checkpoint, et comment savez-vous que la reprise est exacte ? » (P08.20).

---

## §4 · Déboguer méthodiquement

*Exercices : P08.5, P08.9, P08.10, P08.11, P08.12 à P08.16, P08.17 (étapes C et D), P08.18, P08.19.*

**Pourquoi.** Un bug de logiciel ordinaire plante, avec un message qui dit où. Un bug de deep learning ne plante presque jamais : le modèle s'entraîne, la loss baisse un peu, l'accuracy plafonne à 60 % au lieu de 90 %, et rien ne dit pourquoi. Labels mélangés, softmax de trop, learning rate démesuré, planning mal branché, images permutées : tous produisent « un modèle qui apprend mal ». Chercher au hasard prend des jours. Une **méthode** fait passer des contrôles courts, dans un ordre fixe, chacun avec un résultat **attendu**.

> 🔗 **Pont** — workbookIA ch. 23, §23.2.2 : réduire, isoler, reconstruire ; et l'✋ de §23.6.3 : la loss du premier pas vaut $\ln C$. Ch. 18 (🕰️ « choisir le learning rate », 🔬 18.23) : le *LR range test* de L. N. Smith, que tu as fait en fin de notebook ; ch. 19, §19.2.1 : la plus grande courbure impose $\eta < 2/\lambda_{\max}$ ; ch. 20 (🔬 20.32) : les normes des gradients par couche. P07 §3 et §5 : l'autograd et les hooks, pour regarder à l'intérieur.

> 💡 **Intuition** — Un médecin face à un patient fatigué ne commence pas par une IRM : il prend la température, la tension, fait une prise de sang. Des examens rapides, bon marché, dont il connaît la **valeur normale**, et qui éliminent des familles de causes. L'IRM vient ensuite, si besoin. L'analogie s'arrête là : en deep learning, on peut aussi **opérer** le patient (changer le code) entre deux examens, et c'est même ainsi qu'on confirme un diagnostic.

> 📖 **Définition** — La **méthode de débogage** du module, en sept contrôles, du moins cher au plus cher. Chacun a une valeur attendue ; un écart oriente vers une famille de bugs.
>
> | # | Contrôle | Attendu | Un écart signale… |
> |---|---|---|---|
> | 1 | **Regarder** un batch tel que le modèle le reçoit (images, labels, formes, moyenne et écart-type) | des images lisibles, des labels justes et mélangés, des entrées centrées réduites | données mal préparées : permutation, normalisation, labels décalés, batches d'une seule classe |
> | 2 | Calculer une **baseline** bête (toujours la classe majoritaire ; le hasard) | le modèle doit la battre nettement | un modèle qui n'apprend rien d'utile |
> | 3 | Mesurer la **loss initiale** | $\ln C$ (ou l'entropie des classes avec une initialisation sur les fréquences) | entrées ou initialisation anormales, loss mal branchée |
> | 4 | **Surapprendre un batch** de 16 à 64 exemples | une loss presque nulle en quelques dizaines de pas | un bug du modèle, de la loss ou de l'optimisation |
> | 5 | Lire la **norme des gradients** (totale et par couche) | finie, ni nulle ni énorme, présente pour chaque paramètre | couches gelées ou débranchées, explosion, disparition |
> | 6 | Arrêter au **premier NaN** | des losses toujours finies | learning rate trop grand, `log(0)`, division par zéro, débordement |
> | 7 | Chercher le **learning rate** (range test) | une plage où la loss baisse vite | learning rate hors de la bonne plage |
>
> Règle d'or : **un seul changement à la fois**, et le contrôle qui l'a motivé, relancé après.

**Exemple : les contrôles 3 et 4 sur des modèles cassés.** Sur un batch de 32 exemples aléatoires (20 entrées, 10 classes), le kata P08.10 essaie de faire tomber la loss sous 0,05 avec Adam. Sorties réelles :

| Modèle | Loss initiale | Après l'essai |
|---|---|---|
| un MLP sain (avec batchnorm et dropout, ch. 20 : la batchnorm normalise chaque neurone avec les statistiques du batch, le dropout en éteint au hasard) | 2,293 ($\approx \ln 10 = 2{,}303$) | sous 0,05 en **25 pas** |
| un MLP de même taille, sans batchnorm ni dropout, terminé par une `nn.Softmax` avant `F.cross_entropy` | 2,299 | bloqué à **1,461** après 300 pas |
| un modèle dont la sortie ne dépend pas de l'entrée (un `zeros_like(x)` à la place de `x`) | 2,303 | bloqué à **2,239** après 300 pas |

La loss initiale est normale dans les trois cas : ce contrôle ne voit pas ces bugs-là. Le surapprentissage, si. Et les planchers s'expliquent : `F.cross_entropy` applique déjà une (log-)softmax ; appliquée à des probabilités entre 0 et 1, elle ne peut pas donner plus de $e^1$ fois plus de poids à la bonne classe qu'aux autres, d'où une loss d'au moins $\ln(1 + 9/e) \approx 1{,}461$ pour 10 classes. Un modèle sourd à son entrée ne peut que prédire les fréquences des labels du batch, d'où leur entropie, 2,239.

**La loss initiale.** Un classifieur qui vient d'être créé a des **logits** (ses scores bruts, avant la softmax, ch. 23) presque égaux : il donne $1/C$ à chaque classe, et sa cross-entropy, en **nats** (l'unité du logarithme naturel $\ln$, ch. 6), vaut $-\ln(1/C) = \ln C$, quelles que soient les fréquences des classes. Si l'on initialise le biais de la dernière couche à $\ln p_k$ (les logarithmes des fréquences des classes, avec des poids nuls), le modèle prédit d'emblée ces fréquences, et la loss initiale vaut leur **entropie** $-\sum_k p_k \ln p_k$, plus petite : les premiers pas ne servent plus à apprendre que certaines classes sont rares (kata P08.9). Une loss initiale **très au-dessus** de $\ln C$ (10 au lieu de 2,3) signale des logits énormes dès le départ : entrées non normalisées, initialisation trop grande. Une loss qui **reste** à $\ln C$ signale un modèle qui rend toujours la même chose.

**Les gradients.** Après un `loss.backward()`, chaque paramètre a son `.grad`. Trois lectures :

```python
for name, p in model.named_parameters():
    if p.grad is None:
        print(f"{name}: no gradient (frozen, or not used in forward)")
    else:
        print(f"{name}: grad norm {p.grad.norm():.2e}, weight norm {p.detach().norm():.2e}")
```

`None` : le paramètre n'a pas servi dans la passe avant, ou il est gelé (`requires_grad=False`, P07 §6). Une norme qui décroît fortement de la sortie vers l'entrée : gradients qui **disparaissent** (*vanishing*). Une norme énorme : gradients qui **explosent**, à écrêter (`clip_grad_norm_`, ch. 19, §19.9) ou à soigner par un learning rate plus petit. Pour voir pendant l'entraînement, journalise la norme totale (§2) ; pour voir par couche, un hook sur chaque paramètre (P07 §5).

**Les NaN et les infinis.** Un NaN (*Not a Number*) apparaît par exemple avec `0 * log(0)`, `inf - inf`, `0 / 0` ; un infini, par un débordement (P07 §2). Un seul NaN dans la loss contamine tous les gradients, puis tous les poids : le modèle est perdu. Deux outils :
- une **garde** dans la boucle : `if not math.isfinite(loss.item()): raise FloatingPointError(...)`, **avant** la mise à jour, avec l'epoch et le learning rate dans le message (kata P08.16) ;
- pour trouver **l'opération** fautive : `with torch.autograd.detect_anomaly():` autour de la passe avant et de `backward()`. PyTorch enregistre alors où chaque opération a été créée, et s'arrête à la première passe arrière qui rend un NaN. Exemple, un fichier `anomaly.py` où `x` contient un 0 :

```python
import torch

x = torch.tensor([0.0, 1.0], requires_grad=True)
with torch.autograd.detect_anomaly():
    (torch.log(x) * x).sum().backward()  # at x = 0, the backward of log computes 0 / 0 = nan
```

```text
UserWarning: Anomaly Detection has been enabled. This mode will increase the runtime and should only be enabled for debugging.
UserWarning: Error detected in LogBackward0. Traceback of forward call that caused the error:
  File "/tmp/p08/demo/anomaly.py", line 5, in <module>
    (torch.log(x) * x).sum().backward()  # at x = 0, the backward of log computes 0 / 0 = nan
…
RuntimeError: Function 'LogBackward0' returned nan values in its 0th output.
```

  (sortie réelle, raccourcie : `…` remplace la pile des appels internes). Le message nomme l'opération (`LogBackward0`, la passe arrière d'un `log`) et la ligne de **ton** code qui l'a créée.

Il ne voit que les NaN (pas les infinis), et ralentit beaucoup : on ne l'active que pour chercher.

**Le learning rate : le range test.** Trop petit, le learning rate fait ramper ; trop grand, il fait diverger, et la limite dépend de la courbure de la loss ($\eta < 2/\lambda_{\max}$ pour une descente de gradient simple, ch. 19, §19.2.1). Le **range test** (L. N. Smith, 2015-2017) explore toute l'échelle en un seul court entraînement. Smith faisait croître le learning rate **linéairement** pendant quelques epochs ; la variante devenue courante (le *LR finder* de la bibliothèque fastai, celle du ch. 18 et de ce module) le fait croître **géométriquement**, ce qui donne autant de pas à chaque ordre de grandeur :
1. le learning rate est multiplié par un facteur constant à chaque batch, de $10^{-6}$ à $1$ ou $10$, en une ou deux centaines de pas ;
2. on note la loss de chaque pas, **lissée** par une moyenne mobile exponentielle (*EMA*, chaque nouvelle valeur compte pour 2 %, les anciennes pour le reste), avec une **correction du biais** au début, parce qu'une moyenne partie de 0 sous-estimerait les premières valeurs ;
3. on s'arrête quand la loss lissée dépasse quatre fois son minimum, ou devient NaN ;
4. on remet le modèle et l'optimiseur **dans leur état d'avant** : le test explore, il n'entraîne pas.

La courbe a toujours la même allure : plate (rien ne bouge), puis une descente, un minimum, et une explosion. Au minimum, le learning rate est déjà **trop grand** pour un entraînement entier ; un bon départ est **dix fois plus bas**. Exemple réel, une régression linéaire de 4 variables, SGD par batches de 64 (le test du kata P08.11) : la limite de stabilité calculée vaut $2/\lambda_{\max} = 0{,}207$ ; le minimum de la loss lissée tombe vers 0,5 (0,55 avec la référence du kata ; un peu ailleurs selon les détails de ton code, comme l'ordre des batches), au-delà de la limite, parce que la moyenne mobile réagit avec retard et que quelques pas instables ne divergent pas encore. D'où une suggestion vers 0,05, bien dans la zone stable. Le range test donne un **ordre de grandeur** : le choix final se fait en comparant deux ou trois valeurs sur la **validation** (lab, étape D).

**Un tableau de symptômes.** Le même symptôme a souvent plusieurs causes ; ce tableau dit par quoi commencer.

| Symptôme | Causes probables | Premier contrôle |
|---|---|---|
| loss bloquée exactement à $\ln C$, accuracy au hasard | labels mélangés séparément des images (P08.12), sortie constante, learning rate nul | regarder des paires (image, label) ; surapprendre un batch ; journaliser le learning rate |
| loss qui stagne au-dessus de 0, même sur un batch | softmax en trop (P08.14), ReLU après les logits, modèle trop petit | surapprendre un batch ; regarder les sorties du modèle (négatives ?) |
| accuracy de validation qui varie d'un appel à l'autre | `model.eval()` oublié (P08.13) | évaluer deux fois de suite |
| loss qui baisse puis remonte en flèche, puis NaN | learning rate trop grand (P08.16), `log(0)` | la garde ; le range test |
| tout s'arrête d'apprendre après une ou deux epochs | planning mal branché (appelé à chaque batch), learning rate qui tend vers 0 | journaliser le learning rate |
| accuracy qui oscille, prédictions dominées par une classe | données rangées par classe sans mélange | les labels de quelques batches |
| un CNN qui n'apprend presque rien sur des images couleur | axes permutés avec `reshape` au lieu de `permute` (P08.15) | afficher un canal d'une image convertie |
| train très bon, validation mauvaise | surapprentissage (ch. 9), validation qui ne ressemble pas à l'entraînement (autre distribution) | comparer les distributions ; régulariser |

**Comment vérifier.** Chaque contrôle rend un **nombre** à comparer à une valeur attendue : c'est ce qui le distingue d'une impression. Note chaque contrôle dans un journal d'enquête (symptôme, hypothèse, contrôle, résultat, conclusion) : c'est aussi ce que tu raconteras en entretien (P08.19).

> ⚠️ **Pièges** —
> - Changer trois choses à la fois : si ça marche, on ne sait pas laquelle a compté ; si ça ne marche pas, l'une peut masquer l'autre (plusieurs bugs se cachent souvent mutuellement).
> - Déboguer sur le jeu complet, avec des epochs de dix minutes : un batch, cinquante pas, quelques secondes suffisent pour la plupart des contrôles.
> - Ne regarder que la loss d'entraînement : elle peut baisser pour de mauvaises raisons (un modèle qui apprend l'ordre des batches).
> - Croire un seul contrôle : la loss initiale d'un modèle à ReLU finale est normale, son surapprentissage ne l'est pas.
> - Prendre le minimum du range test comme learning rate : il est déjà trop grand.
> - Laisser `detect_anomaly` activé en production : l'entraînement devient plusieurs fois plus lent.

> 🏭 **En entreprise** — La méthode est connue sous le nom de « recette » d'A. Karpathy (*A Recipe for Training Neural Networks*, 2019) : devenir familier des données, monter un squelette de bout en bout avec des baselines bêtes, surapprendre, puis régulariser et régler. Les équipes l'outillent : contrôles automatiques au démarrage de chaque entraînement (loss initiale, un batch surappris), garde contre les NaN, alertes sur la norme des gradients. « Votre modèle n'apprend pas : que faites-vous ? » est une des questions d'entretien les plus fréquentes pour un poste de ML Engineer (P08.19) ; on attend une méthode, pas une liste d'astuces.

---

## §5 · Tester du code de deep learning

*Exercices : P08.6, P08.10, P08.17 (étape C), P08.21.*

**Pourquoi.** Un test ordinaire compare une sortie à la valeur attendue : `assert add(2, 3) == 5`. Pour un réseau, on ne connaît pas « la bonne sortie » d'une image. Pire, la plupart des bugs du §4 laissent le code tourner sans erreur. Pourtant, chacun viole une **propriété** qu'un test peut vérifier en une seconde : une forme, un gradient manquant, des exemples qui s'influencent, un batch impossible à apprendre, une reprise qui diverge. Ces tests, lancés à chaque modification, empêchent un bug corrigé de revenir.

> 🔗 **Pont** — P02 §6 : pytest, les fixtures (`tmp_path`, un dossier temporaire neuf par test ; `monkeypatch`, qui remplace une fonction le temps d'un test), `parametrize` ; P02 §9 : la CI, qui relance tout à chaque push. P07 §4 : `gradcheck`, un test de passe arrière par différences finies. Les tests de tes katas suivent ces principes.

> 💡 **Intuition** — Les détecteurs de fumée d'une maison. Ils ne disent pas si le dîner est bon ; ils sonnent quand quelque chose brûle. Un test de deep learning ne dit pas si le modèle est bon (c'est le rôle de la validation) ; il sonne quand une propriété de base est violée. L'analogie s'arrête là : un détecteur surveille en permanence ; un test ne voit que ce qu'il vérifie, au moment où on le lance.

> 📖 **Définition** — Les **tests de comportement** d'un code de deep learning vérifient des propriétés, sur des entrées petites et aléatoires (pas de téléchargement, quelques secondes) :
>
> | Test | Propriété vérifiée | Bugs attrapés |
> |---|---|---|
> | forme et type | `model(x)` a la forme `(N, C)` et le type `float32` | couches mal dimensionnées, `view` faux |
> | gradient partout | après `backward()`, chaque paramètre a un `.grad` non nul | couche débranchée, gelée par erreur |
> | indépendance des exemples | en mode évaluation, la sortie d'un exemple ne dépend pas des autres exemples du batch | un mélange d'axes qui touche l'axe du batch (`reshape` de `(N, T, D)` en `(T, N, D)`, ch. 22), une normalisation sur le mauvais axe ; **pas** un mélange des canaux d'une même image (P08.15) : celui-là se voit en regardant les images |
> | loss initiale | proche de $\ln C$ | initialisation, normalisation |
> | surapprentissage d'un batch | la loss d'un petit batch tombe presque à 0 | modèle, loss, optimisation (§4) |
> | reprise | « interrompu puis repris » = « d'une traite », au bit près | checkpoint incomplet (§3) |
> | données | labels dans `[0, C)`, aucune image commune au train et au test, découpage inchangé (empreinte) | fuite, découpage modifié par erreur |

**Exemple : `test_fmnist.py`.** Le kit du lab contient six tests du CNN de Fashion-MNIST, sur des tenseurs aléatoires. Trois d'entre eux :

```python
def test_every_parameter_gets_a_gradient(batch):
    torch.manual_seed(0)
    model = fmnist.build_model()
    F.cross_entropy(model(batch[0]), batch[1]).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, f"no gradient for {missing}"


def test_examples_do_not_influence_each_other_in_eval_mode(batch):
    torch.manual_seed(0)
    model = fmnist.build_model().eval()
    with torch.no_grad():
        together = model(batch[0])
        alone = model(batch[0][3:4])
    torch.testing.assert_close(alone[0], together[3])


def test_model_overfits_one_batch(batch):
    torch.manual_seed(0)
    success, losses = overfit_one_batch(fmnist.build_model(), *batch, lr=1e-2, max_steps=300)
    assert success, f"loss still {losses[-1]:.3f} after {len(losses)} steps"
```

`batch` est une **fixture** du fichier : 16 images aléatoires de 28 × 28 et leurs labels, recréées pour chaque test. Les six tests passent en un peu plus de 2 secondes (sortie réelle, machine de génération) :

```text
......                                                                   [100%]
6 passed in 2.25s
```

L'indépendance des exemples se teste en **mode évaluation** : en mode entraînement, la batchnorm normalise avec les statistiques du batch, et chaque exemple dépend donc des autres, normalement (sur un petit MLP à batchnorm, l'écart atteint 0,78 en mode entraînement).

**Comparer des réels.** On ne compare pas des résultats de calcul par `==`. `torch.testing.assert_close(a, b)` tolère un petit écart (relatif et absolu, choisis d'après le type) et explique l'échec (sortie réelle) :

```text
AssertionError: Tensor-likes are not close!

Mismatched elements: 1 / 2 (50.0%)
Greatest absolute difference: 0.09999990463256836 at index (1,) (up to 1e-05 allowed)
Greatest relative difference: 0.04761900380253792 at index (1,) (up to 1.3e-06 allowed)
```

L'égalité **exacte** (`torch.equal`) est réservée à ce qui doit être identique au bit : deux exécutions du même calcul sur la même machine, la reprise du §3.

**Des tests rapides et stables.** Un test qui échoue « une fois sur dix » (*flaky*, instable) est pire qu'inutile : on apprend à l'ignorer. D'où des graines fixées dans chaque test, des tolérances réalistes, des seuils loin de la frontière (« sous 0,05 en au plus 300 pas » pour un modèle qui y arrive en 25). Un test lent ne sera pas lancé : petites entrées, petits modèles, et un marqueur pour les rares tests longs (`@pytest.mark.slow`, ignoré par `pytest -m "not slow"`).

**Comment vérifier.** Un test doit pouvoir **échouer** : casse volontairement le code (une `nn.Softmax` en fin de modèle, un `requires_grad_(False)` sur une couche) et vérifie que le test concerné échoue, avec un message clair. C'est ainsi que sont vérifiés les tests du workbook (`--impl=stubs` : chaque test doit échouer sur les stubs).

> ⚠️ **Pièges** —
> - Un test qui télécharge les données ou entraîne vraiment : lent, dépendant du réseau, donc bientôt désactivé ; remède : des tenseurs aléatoires, un modèle minuscule.
> - Pas de graine : un test instable ; remède : `torch.manual_seed` au début du test, ou un `torch.Generator` local.
> - `assert a == b` sur des tenseurs : `RuntimeError: Boolean value of Tensor with more than one value is ambiguous` ; remède : `torch.testing.assert_close` ou `torch.equal`.
> - Tester l'indépendance des exemples en mode entraînement : la batchnorm fait échouer un code juste ; remède : `model.eval()`.
> - Un test qui vérifie l'implémentation (« la 3e couche est une `Linear(64, 10)` ») plutôt que le comportement : il casse à chaque modification légitime.

> 🏭 **En entreprise** — Les équipes de ML gardent dans leur CI des tests de formes, de gradients, de surapprentissage et de reprise, sur CPU et en quelques secondes ; les tests sur GPU et les petits entraînements complets tournent la nuit. Les bibliothèques ont leurs outils : `torch.testing`, les tests de passe arrière (`gradcheck`), et dans Lightning une option `fast_dev_run` qui fait passer un batch par toute la boucle pour vérifier qu'elle ne plante pas. Un recruteur te demandera « comment testez-vous du code de deep learning ? » (P08.21) : la réponse attendue nomme des **propriétés**, pas seulement « je regarde la loss ».

---

## §6 · Le dataset de TriVision

*Exercices : P08.6, P08.18 (étape G).*

**Pourquoi.** Le fil rouge du workbook a besoin d'images réelles : TriVision trie des déchets recyclables sur des tapis roulants (le journal de P04 en donnait les classes : bouteilles, canettes, cartons, verre, papier…). Choisir un dataset n'est pas un détail technique : sa **licence** dit si tu as le droit de t'en servir et de publier ton travail, sa **taille** dit si ton homelab sans GPU peut l'entraîner, sa **ressemblance** avec le vrai problème dit si les résultats voudront dire quelque chose, et ses **défauts** (doublons, étiquettes fausses, classes rares) fausseront tes mesures si tu ne les connais pas.

> 🧩 **Le minimum à savoir — empreinte et fiche des données** (vus en P04 §8 et en PJ1, que le parcours AI Research Engineer saute) — Une **empreinte** (*hash*) est une suite de caractères de taille fixe calculée à partir du contenu d'un fichier, par exemple avec l'algorithme SHA-256 (`sha256sum fichier`) : un seul octet changé, et l'empreinte change complètement. Noter l'empreinte d'un fichier téléchargé permet de vérifier, plus tard ou sur une autre machine, qu'on a **exactement** le même. Une **fiche des données** (*datasheet*, *data card*) documente un jeu de données en une page : sa **provenance** (qui, quand, comment), son **contenu** (volumes, formats, classes), ses **défauts connus**, ses conditions d'**usage** (licence, données personnelles), et comment le **reproduire** (commandes et empreintes). Les données elles-mêmes ne vont jamais dans git : seulement la recette pour les retrouver.

> 💡 **Intuition** — Acheter une voiture d'occasion. On vérifie les papiers (la licence : peut-on la conduire, la revendre ?), le kilométrage (la taille), le carnet d'entretien et les accidents (les défauts connus), et l'on garde le contrat (la révision exacte et son empreinte). L'analogie s'arrête là : une voiture ne se duplique pas ; un dataset, si, et l'on doit pouvoir en retrouver **exactement** la même copie dans un an.

> 📖 **Définition** — Les **critères de choix** du dataset de TriVision (`docs/PLAN.md` §4) : des images **réelles** ; une **licence** qui autorise l'usage pédagogique et la publication de tes résultats (portfolio) ; 5 à 30 classes ; un volume **entraînable sur CPU** en mode rapide ; des objets qu'un bras simulé pourra saisir (PJ5). Une **licence** est le texte qui dit ce qu'on a le droit de faire d'une œuvre : **MIT** (permissive : tout usage, à condition de garder la mention de copyright et le texte de la licence) ; **CC BY 4.0** (Creative Commons Attribution : tout usage, à condition de citer les auteurs) ; un dataset **sans licence** n'autorise rien, même s'il est téléchargeable.

**Les deux candidats sérieux** (vérifiés le 1ᵉʳ décembre 2026) :

| | TrashNet | RealWaste |
|---|---|---|
| Auteurs | G. Thung et M. Yang (projet du cours CS 229 de Stanford, 2016) | S. Single, S. Iranmanesh et R. Raad (2023), publié sur le dépôt de l'UCI (l'archive de datasets de l'université de Californie à Irvine, celle d'AI4I en PJ1) |
| Images | 2 527 photos 512 × 384, **un objet posé sur un fond blanc** | 4 752 photos 524 × 524, déchets **à leur arrivée dans une décharge** |
| Classes | 6 : carton (*cardboard*), verre, métal, papier, plastique, autres (*trash*) | 9 : carton, déchets alimentaires, verre, métal, déchets divers, papier, plastique, textiles, végétaux |
| Licence | MIT (dépôt GitHub et page Hugging Face de l'auteur) | CC BY 4.0 |
| Téléchargement | 43 Mo (version redimensionnée), Hugging Face, révision figée | 657 Mo, archive de l'UCI |

**Le choix : TrashNet.** Ses six classes sont des **matériaux**, comme la colonne `material` du journal de P04 ; un objet seul sur un fond uniforme ressemble à ce que voit une caméra au-dessus d'un tapis ; 43 Mo et 2 527 images s'entraînent sur le CPU de ton homelab en minutes ; ses objets (bouteilles, canettes, cartons) se saisissent ; et la licence MIT est la plus simple. Ses **limites**, à écrire dans la fiche : peu d'images, photographiées par trois iPhone en lumière naturelle ou de pièce (pas par une caméra industrielle), une classe *trash* fourre-tout et rare (137 images, 5,4 %), et un fond blanc **plus propre** qu'un vrai tapis. RealWaste, plus réaliste et plus gros, servira peut-être de test de **changement de distribution** (des déchets réels, un autre fond), avec des classes à faire correspondre.

**Exemple : télécharger, vérifier, regarder.** `trivision.py` (kit du lab) télécharge l'archive à une **révision figée** du dépôt Hugging Face (un identifiant de commit, comme un tag git qui ne bouge jamais), vérifie son empreinte, et ignore les fichiers parasites que macOS ajoute aux archives (`__MACOSX/`, `.DS_Store`). Puis il cherche les fichiers identiques octet pour octet (sortie réelle) :

```text
2527 images; per class: {'cardboard': 403, 'glass': 501, 'metal': 410, 'paper': 594, 'plastic': 482, 'trash': 137}
sizes (width, height): {(512, 384): 2527}; modes: {'RGB': 2527}
3 groups of identical files:
   LABEL CONFLICT: glass/glass115.jpg, metal/metal91.jpg
   LABEL CONFLICT: glass/glass176.jpg, plastic/plastic152.jpg
   LABEL CONFLICT: glass/glass389.jpg, plastic/plastic332.jpg
```

Trois photos figurent **deux fois**, sous deux étiquettes différentes : un **conflit d'étiquettes**. Une bouteille vue par le goulot peut être du verre ou du plastique ; on ne sait pas laquelle des deux étiquettes est juste. Les garder, c'est demander au modèle deux réponses pour la même image, et, si les deux copies tombent l'une dans le train et l'autre dans le test, laisser le test contenir une image déjà vue. La décision documentée : **les six fichiers sont exclus**, il reste 2 521 images. Ce défaut n'est signalé ni sur la page du dataset ni dans son dépôt : seule une vérification le trouve.

![24 photos de TrashNet, réduites à 128 × 96 : cartons, bouteilles de verre, canettes, papiers, bouteilles de plastique, un objet de la classe trash, chacun posé sur un fond clair](figures/trivision_look.jpg)

*Ce que voit le modèle (après réduction) : un objet centré, un fond clair mais pas uniforme (ombres, plis, teintes rosées), des objets écrasés ou vus de près. — Photos de TrashNet (G. Thung et M. Yang, licence MIT).*

![Les mêmes 24 photos passées par un reshape au lieu d'un permute : des textures de rayures colorées où l'on ne reconnaît plus aucun objet](figures/trivision_scrambled.jpg)

*Les **mêmes** images, converties de `(H, W, 3)` vers `(3, H, W)` par `reshape` au lieu de `permute` (le bug de P08.15) : la forme est juste, aucune erreur ne survient, mais chaque « canal » mélange les trois couleurs de pixels voisins. Seul un coup d'œil (contrôle 1 du §4) le voit.*

**Le découpage figé.** Pour que PJ2, PJ3 et PJ4 comparent leurs résultats, le découpage en entraînement, validation et test est fait **une fois pour toutes** et versionné dans le workbook : `trivision_split.csv` (2 522 lignes : l'en-tête `file,label,split`, puis une ligne par image : son chemin, sa classe, sa partie). Il est **stratifié** (70 / 15 / 15 % dans **chaque** classe, pour que la classe rare soit présente partout ; ch. 8), tiré avec la graine 2026, sans les six fichiers en conflit : 1 765 images d'entraînement, 378 de validation, 378 de test. Ce petit fichier se versionne, les images non (`.gitignore`) : `trivision.py split` le recalcule à partir des images et vérifie qu'il est identique.

**Le déséquilibre.** La classe *trash* pèse 5,4 % des images, *paper* 23,5 %. Un modèle qui répond toujours *paper* a une accuracy de 23,5 % sur la validation : c'est la **baseline** à battre (§4). L'accuracy globale cache les classes rares : on regarde aussi le **recall** de chaque classe (la part de ses images bien reconnues, ch. 3), et l'on peut rééquilibrer par `WeightedRandomSampler` (§1) ou par les poids de la loss.

**Comment vérifier.** `sha256sum` de l'archive égal à l'empreinte du script ; 2 527 images, puis 2 521 dans le découpage ; `trivision.py split` répond `identical to the official split trivision_split.csv: True` ; une image affichée par classe ressemble à sa classe (étape G du lab).

> ⚠️ **Pièges** —
> - Un dataset trouvé sur un site d'hébergement, recopié par un tiers, sans licence ou sous une licence différente de l'original : remède : remonter à la **source** (le dépôt des auteurs), lire sa licence, la noter.
> - Télécharger « la dernière version » : le fichier peut changer sous tes pieds ; remède : une révision figée et une empreinte.
> - Des doublons entre train et test : un test trop optimiste ; remède : chercher les fichiers identiques (et, pour aller plus loin, les quasi-doublons) **avant** de découper.
> - Un découpage refait à chaque expérience, avec une autre graine ou un autre code : les résultats ne se comparent plus ; remède : un fichier de découpage versionné.
> - Afficher une image `(3, H, W)` avec Matplotlib, qui attend `(H, W, 3)` : `TypeError: Invalid shape (3, 96, 128) for image data` ; remède : `image.permute(1, 2, 0)`.

> 🏭 **En entreprise** — Le choix d'un dataset passe par une revue juridique : licence, droits sur les images, données personnelles (un visage, une plaque d'immatriculation, un nom sur une étiquette). Les données vivent sur un stockage objet, versionnées (DVC, P04), à des révisions figées ; chaque jeu a sa fiche (*datasheet*, T. Gebru et coll., 2018), comme chaque modèle a sa model card (PJ1). Dans une vraie usine, TriVision collecterait ses **propres** images sur le tapis : un dataset public sert à démarrer, et l'écart entre les deux (changement de distribution) est surveillé en production (PJ3).

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause | Remède |
|---|---|---|
| `RuntimeError: stack expects each tensor to be equal size, …` | exemples de formes différentes, `default_collate` | une `collate_fn` qui remplit (§1, P08.7) |
| augmentations identiques d'un worker à l'autre | générateur créé dans `__init__`, copié dans chaque worker | `worker_init_fn` qui le recrée (§1) |
| exemples en double avec plusieurs workers | `IterableDataset` lu en entier par chaque worker | partager le flux avec `get_worker_info()` (§1) |
| `PicklingError: Can't pickle <function <lambda> …>` | `collate_fn` en `lambda` avec `forkserver` ou `spawn` | fonction au premier niveau d'un module (§1) |
| loss d'epoch un peu fausse | moyenne des moyennes de batches | pondérer par la taille des batches (§2) |
| `Changing param values is not allowed` | un paramètre MLflow relogué avec une autre valeur | un run par réglage (§2) |
| loss qui remonte juste après une reprise | optimiseur ou planning absents du checkpoint | checkpoint complet (§3, P08.8) |
| `PytorchStreamReader failed reading zip archive` | checkpoint tronqué par un arrêt pendant l'écriture | écriture atomique, `os.replace` (§3) |
| `Weights only load failed … numpy._core.multiarray._reconstruct` | état de l'ancien générateur global de NumPy | `rng.bit_generator.state` d'un générateur objet (§3) |
| loss bloquée à $\ln C$, accuracy au hasard | labels séparés de leurs images (P08.12) | regarder des paires (image, label) (§4) |
| loss bloquée vers $\ln(1 + (C-1)/e)$ | softmax avant `CrossEntropyLoss` (P08.14) | rendre des logits (§4) |
| validation qui change d'un appel à l'autre | `model.eval()` oublié (P08.13) | `eval()`, puis retour au mode d'avant (§4) |
| loss qui explose puis NaN, sans arrêt | learning rate trop grand (P08.16) | garde contre les NaN ; range test (§4) |
| apprentissage figé après une epoch | planning appelé à chaque batch | `scheduler.step()` une fois par epoch ; journaliser `lr` (§4) |
| `RuntimeError: Boolean value of Tensor with more than one value is ambiguous` | `assert a == b` sur des tenseurs | `torch.testing.assert_close`, `torch.equal` (§5) |
| un score de test trop optimiste | doublons entre le train et le test | chercher les fichiers identiques avant de découper (§6) |

## Auto-évaluation

Coche honnêtement ; reviens à la section indiquée pour chaque « pas encore ».

| Je sais… | Oui | Pas encore |
|---|---|---|
| dire ce que font l'échantillonneur, le `Dataset` et la `collate_fn` d'un `DataLoader`, et pourquoi un générateur créé dans `__init__` pose problème avec plusieurs workers (§1) | | |
| lister ce qu'une boucle de production journalise à chaque epoch, et pourquoi le test n'est évalué qu'une fois (§2) | | |
| énumérer le contenu d'un checkpoint complet, et dire ce qui se passe à la reprise s'il manque chaque élément (§3) | | |
| écrire un fichier de façon atomique, et dire pourquoi (§3) | | |
| dérouler les sept contrôles de la méthode de débogage, avec la valeur attendue de chacun (§4) | | |
| calculer la loss initiale attendue, avec et sans initialisation sur les fréquences des classes (§4) | | |
| lire la courbe d'un range test et en tirer un learning rate de départ (§4) | | |
| écrire quatre tests de comportement pour un modèle, rapides et stables (§5) | | |
| justifier le choix du dataset de TriVision, et citer ses défauts connus (§6) | | |

## Pour aller plus loin

- [Documentation de `torch.utils.data`](https://docs.pytorch.org/docs/2.11/data.html) (PyTorch 2.11) : datasets, échantillonneurs, workers, et la section « Randomness in multi-process data loading ».
- A. Karpathy, [« A Recipe for Training Neural Networks »](http://karpathy.github.io/2019/04/25/recipe/), 2019 : la méthode du §4, par l'un de ceux qui l'ont popularisée.
- L. N. Smith, [« Cyclical Learning Rates for Training Neural Networks »](https://arxiv.org/abs/1506.01186), WACV 2017 : le range test (section 3.3, en version linéaire).
- [Documentation du suivi d'expériences de MLflow](https://mlflow.org/docs/latest/ml/tracking/) : runs, paramètres, métriques, artefacts, reprise d'un run.
- T. Gebru et coll., [« Datasheets for Datasets »](https://arxiv.org/abs/1803.09010), 2018 (*Communications of the ACM*, 2021) : les questions d'une fiche des données.
- [Le dépôt de TrashNet](https://github.com/garythung/trashnet) et [sa page Hugging Face](https://huggingface.co/datasets/garythung/trashnet) : la provenance et la licence du dataset de TriVision.
