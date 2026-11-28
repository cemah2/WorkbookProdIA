# P05 · Des expériences reproductibles — fiche de cours

| | |
|---|---|
| **Durée** | 8 h : lecture 1 h 45, questions 1 h, katas 1 h 50, lab 3 h, entretiens 15 min |
| **Métiers** | ML Engineer, AI Research Engineer |
| **Quand** | après le chapitre 9 de workbookIA (overfitting et régularisation) ; après le module P04 |
| **Prérequis** | workbookIA 0A (§100.8.7 : générateur aléatoire et graine), ch. 8 (jeu de validation §8.4, validation croisée §8.5, utiliser le test §8.6), ch. 9 (overfitting, régularisation) ; P02 (git, `uv.lock`, pytest), P03 (Dockerfile, Compose, tunnel SSH : *Secure Shell*), P04 (Garage sur `services`, empreinte des données, PostgreSQL) |
| **Matériel** | 🖥️ la VM (machine virtuelle) `services` (le serveur MLflow, étape B du lab), la VM `dev` (le reste) ; pas de GPU (processeur graphique) |

## Ce que tu sauras faire

1. **Décrire** une expérience par ses entrées (code, données, configuration, environnement, graine) et ses sorties (métriques, artefacts) (§1).
2. **Trouver** et **fixer** les sources de hasard d'un entraînement, et **mesurer** ce que la graine seule fait varier (§2).
3. **Enregistrer** ce qu'il faut pour refaire un résultat : commit, versions, empreinte des données (§3).
4. **Écrire** une configuration typée et validée (dataclasses), la **stocker** en YAML et la **composer** avec Hydra (surcharges, groupes, balayages) (§4).
5. **Déployer** un serveur MLflow sur ton homelab et y **suivre** tes runs : paramètres, métriques, artefacts, modèles, registre (§5).
6. **Chercher** des hyperparamètres avec Optuna (TPE, élagage) et **comparer** des modèles honnêtement (§6).

## L'essentiel en 10 lignes

> Un résumé à relire **à la fin** : chaque terme est expliqué dans la section indiquée.

1. Une **expérience** transforme des entrées (code, données, configuration, environnement, graine) en sorties (métriques, artefacts) ; elle est **reproductible** si les mêmes entrées redonnent les mêmes sorties (§1).
2. Le hasard se cache partout : découpage, mélange, initialisation, tirages d'une forêt, ordre d'un `set`, ordre des additions. Une **graine** fixe chaque générateur ; `random_state=entier` le fait pour scikit-learn (§2).
3. La graine à elle seule fait varier le score : un écart plus petit que ce bruit ne prouve rien (§2, §6).
4. Pour refaire un run, il faut le **commit** du code (sans modification en cours), les **versions** (`uv.lock`, image Docker) et l'**empreinte** des données (§3).
5. Une **configuration** sort du code : une dataclass la type et la valide, un fichier **YAML** (un format de texte pour les données structurées) la stocke, **Hydra** la compose et la surcharge en ligne de commande (§4).
6. **MLflow** enregistre chaque **run** (paramètres, métriques, tags, artefacts) dans un **serveur** partagé : métadonnées dans PostgreSQL, fichiers dans un stockage compatible S3 (*Simple Storage Service*, le protocole de stockage objet que parle Garage, P04) (§5).
7. Le **registre de modèles** donne un nom, des **versions** et des **alias** (`@champion`) aux modèles : on déploie un alias, pas un fichier (§5).
8. Une **recherche aléatoire** bat une **grille** quand peu d'hyperparamètres comptent ; **TPE** (Optuna) apprend des essais passés ; l'**élagage** arrête tôt les essais sans avenir (§6).
9. On choisit sur la **validation** (ou la validation croisée), on évalue **une fois** sur le test ; le meilleur de N essais surestime toujours un peu son vrai score (§6).
10. Comparer honnêtement : même budget, mêmes données, plusieurs graines, une seule chose changée à la fois (§6).

---

## §1 · Une expérience, de bout en bout

**Pourquoi.** Tu obtiens 97,9 % d'accuracy un mardi. Le vendredi, tu relances « le même » script : 97,3 %. Qu'est-ce qui a changé ? Les données ont été régénérées, une bibliothèque a été mise à jour, tu avais modifié un réglage sans le noter, ou rien du tout et c'est le hasard. Sans trace, impossible de savoir. Dans une équipe, la question devient : « qui a entraîné le modèle en production, avec quelles données, quels réglages, quel code ? ». Ce module apprend à pouvoir toujours y répondre.

> 💡 **Intuition** — Une expérience de ML est une **recette de cuisine** notée dans un carnet de laboratoire : les ingrédients (les données, avec leur lot), les quantités (la configuration), l'ustensile (le code et sa version), la cuisinière (l'environnement : versions, machine), et le résultat goûté (les métriques), avec une photo du plat (les artefacts). L'analogie s'arrête là : une cuisinière n'introduit pas de hasard volontaire, un entraînement si (§2).

> 📖 **Définition** — Une **expérience** (*experiment*) est l'exécution d'un programme d'apprentissage. Ses **entrées** : le **code** (identifié par un commit git), les **données** (identifiées par une empreinte), la **configuration** (hyperparamètres et réglages), l'**environnement** (versions de Python et des bibliothèques, matériel) et les **graines** des générateurs aléatoires. Ses **sorties** : des **métriques** (des nombres : accuracy, loss) et des **artefacts** (des fichiers : le modèle, des graphiques, la configuration). Elle est **reproductible** si les mêmes entrées redonnent les mêmes sorties.

```mermaid
flowchart LR
    C["code<br/>(commit git)"] --> E(("entraînement"))
    D["données<br/>(empreinte SHA-256)"] --> E
    K["configuration<br/>(YAML, Hydra)"] --> E
    V["environnement<br/>(uv.lock, image Docker)"] --> E
    S["graines"] --> E
    E --> M["métriques<br/>(accuracy…)"]
    E --> A["artefacts<br/>(modèle, config.yaml…)"]
    M --> T[("suivi d'expériences<br/>MLflow")]
    A --> T
    C -. "noté dans le run" .-> T
    D -. "noté dans le run" .-> T
    V -. "noté dans le run" .-> T
```

On distingue trois niveaux, du plus strict au plus large : **refaire** à l'identique (mêmes entrées, mêmes octets en sortie : le niveau de ce module) ; **reproduire** (même code et mêmes données, autre machine : les nombres peuvent bouger un peu, la conclusion doit tenir) ; **répliquer** (une autre équipe, d'autres données : la conclusion tient-elle encore ?). Le vocabulaire varie selon les communautés ; retiens l'idée d'une échelle.

> 🔗 **Pont** — workbookIA ch. 8, §8.4 : les **hyperparamètres** se règlent sur un **jeu de validation**, jamais sur le test ; §8.5 : la **validation croisée** à k folds note un réglage sur k découpages ; §8.6 : le test ne sert qu'à l'évaluation finale. Ce module industrialise ce protocole : chaque réglage essayé devient un run enregistré.

**Les données du module.** Le vrai jeu d'images de TriVision n'arrive qu'en P08. En attendant, un petit jeu de **vision** inclus dans scikit-learn, sans téléchargement : les **chiffres manuscrits** (`sklearn.datasets.load_digits`), 1 797 images de 8 × 8 pixels en niveaux de gris (valeurs de 0 à 16), dix classes (0 à 9). C'est une copie du jeu de test de « Optical Recognition of Handwritten Digits » (E. Alpaydin et C. Kaynak, 1998, dépôt de l'université de Californie à Irvine, UCI ; licence *Creative Commons Attribution 4.0*, CC BY 4.0 : réutilisation libre en citant les auteurs). Chaque image est aplatie en 64 nombres : `X` a la forme (1797, 64), `y` contient les chiffres.

> 🧩 **Le minimum à savoir — la forêt aléatoire** — Le modèle du module. Un **arbre de décision** classe un exemple par une suite de questions sur ses features (« le pixel 36 vaut-il plus de 7 ? ») ; chaque réponse mène à une autre question, jusqu'à une **feuille** qui donne la classe. Une **forêt aléatoire** (*random forest*) entraîne beaucoup d'arbres, chacun sur un tirage au hasard des exemples (avec remise) et en ne regardant, à chaque question, qu'un sous-ensemble tiré au hasard des features ; elle prédit la classe majoritaire de ses arbres. Ses hyperparamètres : `n_estimators` (le nombre d'arbres), `max_depth` (le nombre maximal de questions, `None` pour aucune limite), `min_samples_leaf` (le nombre minimal d'exemples par feuille : plus il est grand, plus l'arbre est simple, comme une régularisation, ch. 9), `max_features` (combien de features tirer à chaque question : `"sqrt"`, la racine carrée du nombre de features, ou `"log2"`). Elle tire au hasard : `random_state` fixe ses tirages. Les chapitres 13 (§13.5, les arbres) et 14 (§14.5, les forêts) de workbookIA l'expliqueront en détail.

**Comment vérifier.** Une expérience est bien décrite si un collègue, avec seulement ce qui a été enregistré, peut la relancer et retrouver le même score. C'est exactement ce que fait le script `reproduce.py` du lab (étape F).

> ⚠️ **Piège : le notebook exécuté dans le désordre** — Un notebook garde l'état de toutes les cellules exécutées, dans l'ordre où tu les as lancées, pas dans l'ordre de la page. Un résultat obtenu après avoir relancé la cellule 7 avant la cellule 4 ne se refait pas. Remède : redémarrer le noyau et tout exécuter de haut en bas avant de croire un résultat ; pour ce qui compte, un script lancé en ligne de commande.

> 🏭 **En entreprise** — Le suivi d'expériences est la première brique du **MLOps** (l'ensemble des pratiques qui mettent le ML en production de façon fiable). Un recruteur attend que tu saches dire, pour tout modèle que tu as entraîné : le commit, les données, la configuration, les métriques, et où est le fichier du modèle.

Exercices : P05.1, P05.6.

---

## §2 · Le hasard sous contrôle

**Pourquoi.** Un entraînement de ML tire au hasard volontairement, à beaucoup d'endroits : le découpage entraînement et test, le mélange des exemples, les folds de la validation croisée, l'initialisation des poids d'un réseau, les tirages d'une forêt. Sans contrôle, deux exécutions du même script donnent deux résultats, et l'on ne sait plus si un changement de réglage a aidé ou si c'est la chance.

> 💡 **Intuition** — Un générateur de nombres aléatoires d'ordinateur est un **jeu de cartes battu d'une façon précise** : la **graine** dit comment le battre. Même graine, même ordre de cartes, à chaque fois. L'analogie s'arrête là : chaque bibliothèque a son propre paquet ; battre celui de Python ne bat pas celui de NumPy.

> 📖 **Définition** — Un **générateur pseudo-aléatoire** produit une suite de nombres qui ont l'air tirés au hasard, mais qui sont entièrement déterminés par son état de départ, la **graine** (*seed*). Une exécution est **déterministe** si elle donne exactement le même résultat à chaque fois, pour les mêmes entrées.

> 🔗 **Pont** — workbookIA 0A, §100.8.7 : `np.random.default_rng(42)` crée un générateur NumPy ; la même graine redonne la même suite.

**Exemple : deux bibliothèques, trois générateurs** (sorties réelles).

```python
import random
import numpy as np

random.seed(42)
print([random.randint(1, 6) for _ in range(5)])  # the module random of Python
rng = np.random.default_rng(42)  # a NumPy generator, the modern way
print(rng.integers(1, 7, size=5), rng.integers(1, 7, size=5))
print(np.random.default_rng(42).integers(1, 7, size=5))  # recreated: same numbers
```

```text
[6, 1, 1, 6, 3]
[1 5 4 3 3] [6 1 5 2 1]
[1 5 4 3 3]
```

Le générateur avance à chaque tirage (deux appels, deux suites) ; recréé avec la même graine, il redonne la même suite. Il existe aussi l'ancien générateur **global** de NumPy (`np.random.seed(42)`, puis `np.random.rand()`), qu'on n'utilise plus dans du code neuf, mais que des bibliothèques appellent encore (scikit-learn, quand on ne lui donne pas de graine : ci-dessous) : il faut le fixer aussi.

**Dans scikit-learn : `random_state`.** Chaque fonction ou modèle qui tire au hasard a un argument `random_state` :

| Valeur | Effet |
|---|---|
| `None` (par défaut) | tire dans le générateur **global** de NumPy : un hasard différent à chaque exécution tant que ce générateur n'est pas fixé ; reproductible si `np.random.seed(…)` a été appelé avant, mais fragile (un tirage ajouté ailleurs dans le programme décale toute la suite) |
| un entier (`0`, `42`) | le même hasard à chaque appel : reproductible |
| un `np.random.RandomState` | un générateur **partagé**, qui avance à chaque utilisation |

Mesure réelle, une forêt de 30 arbres sur les chiffres, toujours avec le même découpage (celui du lab : `train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)`), sans `np.random.seed` :

```text
random_state=None : 0.9667, puis 0.9733
random_state=0    : 0.9756, puis 0.9756
RandomState(0) partagé, deux fit successifs : 0.9756, puis 0.9733
```

La troisième ligne surprend : le même objet modèle, réentraîné, ne donne pas le même score, parce que son générateur a avancé pendant le premier `fit`. Pour la reproductibilité, passe un **entier**.

**Le hasard caché.** Trois sources que l'on oublie :
- **l'ordre d'un `set`** de chaînes : la fonction `hash(x)` calcule un entier à partir d'une valeur ; un `set` range ses éléments d'après cet entier (c'est ce qui rend la question « `x` est-il dans le `set` ? » si rapide), et l'ordre dans lequel on le parcourt en découle. Pour les chaînes, Python mélange le calcul de `hash()` à chaque démarrage, par sécurité, avec une graine tirée au hasard, que fixe la variable d'environnement `PYTHONHASHSEED`. L'ordre d'un `set` change donc d'un processus à l'autre (sorties réelles, deux lancements de `python -c "print(list({'line_id', 'class_id', 'confidence', 'latency_ms', 'weight_g'}))"`) :

  ```text
  PYTHONHASHSEED=1 : ['weight_g', 'confidence', 'class_id', 'latency_ms', 'line_id']
  PYTHONHASHSEED=2 : ['weight_g', 'class_id', 'line_id', 'latency_ms', 'confidence']
  ```

  Construire la liste des features à partir d'un `set` change l'ordre des colonnes, donc les tirages d'une forêt, donc le score (kata P05.11). Python lit `PYTHONHASHSEED` **au démarrage** : la fixer dans un programme ne change rien pour lui, seulement pour les processus qu'il lance. (`hash()` n'a rien à voir avec l'empreinte SHA-256 du §3, qu'on appelle aussi *hash* en anglais : c'est un calcul rapide, valable dans un seul processus.) ;
- **l'ordre des additions** : les nombres à virgule flottante ne sont pas associatifs. `(0.1 + 0.2) + 0.3` vaut `0.6000000000000001`, `0.1 + (0.2 + 0.3)` vaut `0.6`. Un calcul réparti sur plusieurs threads, qui additionne dans un ordre variable, peut changer les derniers chiffres d'un résultat ;
- **le GPU** : beaucoup d'opérations sur GPU sont rapides **parce qu'elles** additionnent dans un ordre variable. PyTorch propose un mode déterministe, plus lent (module P07).

> 📖 **Définition** — Fixer **toutes** les graines d'une expérience au même endroit se fait par une fonction, souvent appelée `seed_everything` : elle fixe le module `random`, le générateur global de NumPy, la variable `PYTHONHASHSEED` (pour les processus enfants) et, s'il est là, PyTorch ; elle renvoie un générateur NumPy pour le code de l'expérience. Le kata P05.7 te la fait écrire.

**Combien pèse la graine ?** Même avec tout fixé, **choisir** une graine est un choix : une autre graine donne un autre découpage, une autre forêt, un autre score. L'écart entre graines est un **bruit** de mesure, à connaître avant de comparer deux modèles. Le lab (étape C) te le fait mesurer sur les chiffres ; prédis-le d'abord.

**Comment vérifier.** Appelle deux fois la fonction d'entraînement dans le même processus, puis lance le script deux fois (deux processus, donc deux graines de `hash()` différentes si `PYTHONHASHSEED` n'est pas fixée) : les métriques doivent être identiques au dernier chiffre. Le kata P05.11 automatise ce test avec `subprocess`.

> ⚠️ **Pièges** —
> - **`random_state` oublié** quelque part : `train_test_split`, le modèle, `KFold(shuffle=True)`, `cross_val_score` avec un découpeur mélangé. Un seul oubli suffit.
> - **Une seule graine fixée pour tout le projet, choisie après coup** parce qu'elle donne le meilleur score : c'est sélectionner sur le hasard. Fixe la graine **avant**, et rapporte plusieurs graines.
> - **`PYTHONHASHSEED` dans le script** : trop tard pour ce processus. Fixe-la dans l'environnement (`PYTHONHASHSEED=0 python train.py`), ou mieux, ne dépends pas de l'ordre d'un `set` (trie, ou garde l'ordre des colonnes).
> - **Croire qu'une graine rend le résultat « vrai »** : elle le rend reproductible, pas représentatif.

> 🏭 **En entreprise** — Un entraînement de production fixe ses graines, les enregistre avec le run, et rapporte la moyenne et l'écart-type sur plusieurs graines pour toute comparaison qui compte. En recherche, un papier sérieux donne le nombre de graines et l'écart-type ; « meilleur d'une graine » est un signal d'alerte en relecture.

Exercices : P05.2, P05.7, P05.11, P05.12.

---

## §3 · Figer l'environnement, le code et les données

**Pourquoi.** Les graines ne suffisent pas : la même graine, avec scikit-learn 1.6 puis 1.7, peut donner un autre score si l'algorithme a changé ; le même script, avec des données régénérées, aussi. Il faut pouvoir dire **exactement** quel code, quelles versions et quelles données.

> 📖 **Définition** — Une **empreinte** (*hash*, P04 §8) des données est une suite de caractères calculée à partir de leur contenu ; SHA-256 donne 64 caractères hexadécimaux, et un seul octet changé change toute l'empreinte. Un **commit** git identifie une version exacte du code (P02) ; un dépôt est **modifié** (*dirty*) quand des fichiers suivis ont changé depuis le dernier commit, ou que de nouveaux fichiers non ignorés y sont apparus (non suivis : jamais ajoutés par `git add`) : le commit ne suffit plus alors à retrouver le code. Un **fichier de verrouillage** (`uv.lock`, P02) fixe les versions de toutes les dépendances ; une **image Docker** (P03) fixe en plus le système et Python.

**Ce qu'on enregistre avec chaque run** (les tags du lab, étape D) :

| Quoi | Comment | Exemple du lab |
|---|---|---|
| le code | `git rev-parse HEAD` ; `git status --porcelain` | `git_commit`, `git_dirty` |
| les données | SHA-256 des tableaux (ou du fichier, ou la version DVC, P04) | `data_sha256` |
| l'environnement | les versions des paquets qui comptent (et `uv.lock` dans le dépôt) | `python_version`, `sklearn_version` |
| la configuration | le fichier complet, en artefact | `config.yaml` |
| le hasard | les graines, dans la configuration | `seed` |

`git rev-parse HEAD` affiche l'identifiant complet (40 caractères hexadécimaux) du commit sur lequel tu es ; `git status --porcelain` liste les fichiers modifiés **et** les fichiers non suivis, une ligne par fichier (`??` devant un fichier non suivi), dans un format stable fait pour les scripts : une sortie vide veut dire « rien n'a changé ». Le lab note `git_dirty = true` dès que cette liste n'est pas vide, pour **tout** le dépôt.

**Exemple : l'empreinte d'un tableau.** La fonction du lab (`common.py`) hache la forme, le type et les octets des tableaux :

```python
import hashlib
import numpy as np


def data_fingerprint(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    for array in (X, y):
        h.update(str((array.shape, array.dtype.str)).encode())  # shape and type count too
        h.update(np.ascontiguousarray(array).tobytes())  # the values, as raw bytes
    return h.hexdigest()
```

Sur les chiffres de scikit-learn, elle donne `1769f08a937ec15531233d442f3c54d556a9de4c278c0d65b24830b3e8121212` (lab, étape F) : tu dois retrouver exactement cette valeur. `hashlib.sha256()` crée l'objet qui calcule l'empreinte ; `update` lui donne des octets ; `hexdigest()` rend le résultat en hexadécimal ; `tobytes()` donne les octets d'un tableau NumPy, et `ascontiguousarray` garantit qu'ils sont rangés côte à côte.

**Comment vérifier.** Relancer un run à partir de ce qui a été enregistré, et comparer : c'est le script `reproduce.py` du lab. Il affiche, pour chaque entrée, `same` ou `DIFFERENT`, puis recalcule la métrique.

> ⚠️ **Pièges** —
> - **Entraîner avec des modifications non commitées** : le run note un commit qui ne contient pas le code utilisé (`git_dirty = true`). Commite d'abord ; certaines équipes refusent d'inscrire au registre un modèle venu d'un run `git_dirty`.
> - **Noter « scikit-learn » sans version**, ou installer sans fichier de verrouillage : l'environnement de dans six mois ne sera pas celui d'aujourd'hui.
> - **Hacher le chemin du fichier** au lieu de son contenu : même nom, autres données.

> 🏭 **En entreprise** — La chaîne complète : le code dans git, les données versionnées (DVC, P04), l'environnement figé (fichier de verrouillage et image Docker à un digest précis), et le run qui relie le tout. C'est ce qui permet un audit (« pourquoi le modèle a-t-il refusé ce dossier ? ») et un réentraînement à l'identique.

Exercices : P05.1, P05.6, lab F.

---

## §4 · La configuration : dataclasses, YAML, Hydra

**Pourquoi.** Des hyperparamètres écrits en dur dans le code (`n_estimators=100` au milieu d'une fonction) se changent en modifiant le code, ne s'enregistrent pas, et s'oublient. Il faut une **configuration** : un objet qui rassemble tous les réglages, vérifie qu'ils ont du sens, se lit dans un fichier et se surcharge en ligne de commande.

> 💡 **Intuition** — La configuration est la **fiche de réglages** d'une machine-outil : vitesse, profondeur de coupe, matériau. Le code est la machine ; on ne la démonte pas pour changer la vitesse. L'analogie s'arrête là : une configuration se **compose** (une fiche « modèle » plus une fiche « données »), et chaque essai garde sa fiche exacte.

**1. La dataclass : typée, validée, figée.**

> 📖 **Définition** — Une **dataclass** est une classe Python dont `@dataclass` écrit automatiquement le constructeur, l'affichage et la comparaison à partir des champs annotés. `frozen=True` interdit de modifier un champ après la création. La méthode `__post_init__`, appelée à la fin du constructeur, sert à **valider** les valeurs.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizerConfig:
    lr: float = 0.001
    momentum: float = 0.9

    def __post_init__(self) -> None:
        if not self.lr > 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")


cfg = OptimizerConfig(lr=0.01)
print(cfg)
cfg.lr = 1.0  # FrozenInstanceError: cannot assign to field 'lr'
OptimizerConfig(lr=-1)  # ValueError: lr must be > 0, got -1
```

Sortie réelle de `print(cfg)` : `OptimizerConfig(lr=0.01, momentum=0.9)`. Une valeur absurde échoue **au démarrage**, avec un message qui nomme le champ, et non après deux heures d'entraînement. Les annotations (`lr: float`) ne sont **pas** vérifiées par Python : c'est à `__post_init__` de le faire si l'on y tient (kata P05.8). Une dataclass peut en contenir d'autres (`model: ModelConfig`), avec `field(default_factory=ModelConfig)` pour la valeur par défaut.

**2. Le fichier YAML.** La configuration se range dans un fichier (YAML, présenté en P02), versionné avec le code :

```yaml
seed: 3
model:
  n_estimators: 200
  max_depth: null      # None in Python
```

`yaml.safe_load` le lit en dictionnaires imbriqués. Mais attention à ce que YAML devine (sorties réelles de PyYAML) :

| Écrit dans le fichier | Lu par `yaml.safe_load` | Pourquoi |
|---|---|---|
| `lr: 1e-3` | `'1e-3'` (un **texte**) | PyYAML suit YAML 1.1, qui exige un point **et** un signe dans l'exposant : `1.0e-3`, `1.0e+5` (`1.0e5` reste un texte) |
| `country: no` | `False` | `yes`, `no`, `on`, `off` sont des booléens en YAML 1.1 |
| `version: 3.10` | `3.1` | c'est un nombre à virgule |
| `n: 012` | `10` | un zéro devant : de l'octal (base 8) |
| `max_depth: None` | `'None'` | le « rien » de YAML s'écrit `null` |

**3. Hydra : composer et surcharger.**

> 📖 **Définition** — **Hydra** est une bibliothèque de configuration pour les programmes Python, publiée par Meta. Un décorateur `@hydra.main` lit un fichier de configuration principal, y **compose** d'autres fichiers rangés en **groupes** (un dossier par groupe, un fichier par option), applique les **surcharges** (*overrides*) passées en ligne de commande (`clé=valeur`), et peut lancer un **balayage** (*multirun*, option `-m`) : une exécution par combinaison de valeurs. Hydra s'appuie sur **OmegaConf**, qui représente la configuration (`DictConfig`, lisible par `cfg.model.n_estimators`).

L'arborescence du lab :

```text
conf/
├── config.yaml          defaults: [model: forest, _self_] ; experiment, seed, data
└── model/
    ├── forest.yaml      n_estimators: 100, max_depth: null, min_samples_leaf: 1
    └── forest_fast.yaml n_estimators: 20, max_depth: 8, min_samples_leaf: 2
```

```python
import hydra
from omegaconf import DictConfig


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    print(cfg.model.n_estimators, cfg.seed)
```

- `defaults:` dans `config.yaml` dit quels fichiers des groupes composer : `model: forest` place le contenu de `conf/model/forest.yaml` sous la clé `model` ; `_self_` place ensuite le fichier lui-même (ses valeurs l'emportent sur les précédentes) ;
- `version_base="1.3"` fixe le comportement de Hydra 1.3 (sans lui, Hydra avertit et reprend d'anciens choix par défaut : voir les pièges) ;
- en ligne de commande, `python train.py model.n_estimators=300 seed=1` surcharge deux valeurs ; `model=forest_fast` choisit un autre fichier du groupe ; `python train.py -m model.n_estimators=50,100,200` lance trois exécutions ;
- chaque exécution a son dossier, `outputs/<date>/<heure>/` (ou `multirun/…/0`, `1`, `2`), avec la configuration finale et les surcharges dans `.hydra/` : la trace exacte de ce qui a tourné.

Une clé mal écrite est refusée (sortie réelle, lab étape D4) :

```text
Could not override 'model.n_estimator'.
To append to your config use +model.n_estimator=10
Key 'n_estimator' is not in struct
```

Le `+` permettrait d'**ajouter** une clé nouvelle ; ici, c'était une faute de frappe. Hydra vérifie les **noms** ; pour vérifier les **valeurs** (un nombre d'arbres positif), le lab construit les dataclasses du kata P05.8 à partir de la configuration de Hydra. Hydra sait aussi le faire seul, avec des dataclasses enregistrées comme schémas (les *structured configs*, documentation de Hydra).

**OmegaConf : les interpolations.** Une valeur peut en citer une autre : `raw: ${data.root}/raw` vaut `/data/trivision/raw` si `data.root` vaut `/data/trivision` (sortie réelle). On évite ainsi de répéter un chemin.

**Comment vérifier.** `cat outputs/<date>/<heure>/.hydra/config.yaml` montre la configuration **finale**, après composition et surcharges ; c'est elle qu'on enregistre avec le run (kata P05.9 : l'artefact `config.yaml`).

> ⚠️ **Pièges** —
> - **Les nombres en notation scientifique** dans un YAML lu par PyYAML : `1e-3` devient un texte, et l'erreur n'apparaît que plus loin (`TypeError: '<' not supported between instances of 'str' and 'float'`). Écris `1.0e-3` (`1.0e+5` pour un exposant positif : `1.0e5` reste un texte), ou valide les types (kata P05.8). OmegaConf, lui, lit bien `1e-3` comme un nombre.
> - **Une configuration modifiée à la main entre deux runs**, sans trace : surcharge en ligne de commande, Hydra l'enregistre.
> - **Les chemins relatifs avec Hydra** : avec `version_base="1.3"`, le dossier courant ne change pas. Sans `version_base`, Hydra reprend le comportement de sa version 1.1 : il avertit (`UserWarning: Future Hydra versions will no longer change working directory at job runtime by default.`) et **se place** dans `outputs/<date>/<heure>/`, où `open("data.csv")` ne trouve plus rien. Donne toujours `version_base`, et des chemins absolus ou calculés depuis `__file__`.
> - **Le dossier `outputs/` commité** : il est ignoré par le `.gitignore` du workbook ; dans ton propre projet, ajoute-le.

> 🏭 **En entreprise** — Hydra est répandu en recherche et en deep learning (beaucoup de dépôts de papiers s'en servent) ; d'autres équipes utilisent des dataclasses ou pydantic (présenté en P06) avec un simple fichier YAML. Le principe ne change pas : aucun réglage en dur dans le code, une configuration validée au démarrage, et la configuration exacte enregistrée avec chaque run.

Exercices : P05.3, P05.8, lab D.

---

## §5 · Suivre ses expériences avec MLflow

**Pourquoi.** Des dizaines de runs, des fichiers `resultats_v2_final_bis.csv`, des captures d'écran de courbes : au bout d'une semaine, on ne sait plus quel modèle venait de quels réglages. Il faut un **suivi d'expériences** (*experiment tracking*) : chaque run enregistré automatiquement, au même endroit, interrogeable, comparable, partagé avec l'équipe.

> 💡 **Intuition** — MLflow est le **cahier de laboratoire partagé** de l'équipe, tenu par un secrétaire infatigable : chaque expérience y a sa page (le run), avec ses réglages, ses mesures, ses pièces jointes ; et une armoire à part (le registre) range les modèles retenus, numérotés, avec une étiquette « en service ». L'analogie s'arrête là : le cahier se consulte aussi par programme, avec des filtres et des tris.

> 📖 **Définition** — **MLflow** est un logiciel libre de suivi d'expériences et de gestion de modèles. Un **run** est une exécution enregistrée ; il appartient à une **expérience** (*experiment*, un dossier de runs : `p05-train`) et contient des **paramètres** (des réglages, enregistrés une fois, en texte), des **métriques** (des nombres, éventuellement une valeur par étape : la loss à chaque epoch), des **tags** (des étiquettes libres : `git_commit`) et des **artefacts** (des fichiers). Un **modèle journalisé** (*logged model*) est un modèle sauvegardé avec un run, dans un format que MLflow sait recharger ; il devient un modèle **inscrit au registre** (*registered model*) seulement si on l'y inscrit (ci-dessous). Le **registre de modèles** (*model registry*) donne à des modèles un **nom**, des **versions** numérotées (1, 2, 3…) et des **alias** (`champion`) qui pointent vers une version.

**Exemple minimal, sans serveur** (sortie réelle). MLflow peut tout ranger dans un fichier **SQLite** local (SQLite : une base de données SQL complète, contenue dans un seul fichier, sans serveur à lancer ; Garage s'en servait déjà pour ses métadonnées en P04). L'adresse du stockage est une **URI** (*Uniform Resource Identifier* : une adresse de la forme `schéma:…`, comme `http://…` ou `sqlite:///mlflow.db`) :

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")  # a local store, in a file
mlflow.set_experiment("demo")  # created if it does not exist
for lr in (0.1, 0.01):
    with mlflow.start_run(run_name=f"lr-{lr}"):
        mlflow.log_param("lr", lr)
        loss = 1.0
        for epoch in range(3):
            loss *= 0.5 if lr == 0.1 else 0.8
            mlflow.log_metric("loss", loss, step=epoch)  # one point per epoch
        mlflow.set_tag("author", "ml")
runs = mlflow.search_runs(experiment_names=["demo"], order_by=["metrics.loss ASC"])
print(runs[["tags.mlflow.runName", "params.lr", "metrics.loss", "status"]].to_string(index=False))
```

```text
tags.mlflow.runName params.lr  metrics.loss   status
             lr-0.1       0.1         0.125 FINISHED
            lr-0.01      0.01         0.512 FINISHED
```

- `with mlflow.start_run(...)` ouvre un run et le ferme à la fin du bloc : `FINISHED` si tout s'est bien passé, `FAILED` si une exception est sortie du bloc (kata P05.9) ;
- chaque run a un identifiant, le `run_id` : `run.info.run_id` si le run a été ouvert par `with mlflow.start_run() as run:`, ou la colonne `run_id` de `search_runs` ;
- `log_metric(…, step=epoch)` garde l'**historique** ; `search_runs` ne montre que la dernière valeur. Pour l'historique, on passe par `MlflowClient`, l'interface de plus bas niveau de MLflow (une classe dont chaque méthode est une requête au stockage) : `MlflowClient().get_metric_history(run_id, "loss")` rend une liste d'objets `Metric`, dont les couples `(m.step, m.value)` valent `[(0, 0.5), (1, 0.25), (2, 0.125)]` pour le run `lr-0.1` ;
- `log_params` et `log_metrics` (au pluriel) prennent un dictionnaire ; `log_dict(config, "config.yaml")` écrit un dictionnaire en artefact YAML ;
- `search_runs` renvoie un `DataFrame` pandas, avec des colonnes `params.…`, `metrics.…`, `tags.…` ; on peut filtrer : `filter_string="metrics.cv_accuracy > 0.97"`.

**Journaliser un modèle scikit-learn.** `mlflow.sklearn.log_model(model, name="model")` sauvegarde le modèle avec le run ; `mlflow.sklearn.load_model(f"runs:/{run_id}/model")` le recharge, ou `"models:/trivision-digits@champion"` depuis le registre. Avec MLflow 3.18, le format par défaut des modèles scikit-learn est **skops** (la sérialisation sans `pickle` est arrivée en 3.11), qui n'exécute jamais de code au chargement (contrairement à `pickle`, dont le module P06 montrera le danger) et refuse les types qu'il ne connaît pas. Une forêt contient des arbres de type `sklearn.tree._tree.Tree`, auxquels skops ne fait pas confiance d'office (sortie réelle, extrait) :

```text
mlflow.exceptions.MlflowException: The saved sklearn model references untrusted types. If you are sure loading these types is safe, set the 'skops_trusted_types' parameter when calling 'log_model' or 'save_model' to the list of trusted types. Root error: Untrusted types found in the file: ['sklearn.tree._tree.Tree'].
```

Pour un modèle que **tu** as entraîné, tu peux faire confiance à ce type : `log_model(model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])`. Ne fais jamais confiance en bloc à tout ce que liste un fichier venu d'ailleurs.

**Des fichiers, et le registre** (sortie réelle ; une régression logistique, qui ne demande pas de type de confiance) :

```python
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X, y = load_digits(return_X_y=True)
model = LogisticRegression(max_iter=3000).fit(X, y)
with mlflow.start_run(run_name="registry-demo") as run:
    fig, ax = plt.subplots()
    ax.imshow(X[0].reshape(8, 8), cmap="gray")
    mlflow.log_figure(fig, "first_digit.png")  # a matplotlib figure, as an image artifact
    Path("notes.txt").write_text("trained on the 1797 digits\n")
    mlflow.log_artifact("notes.txt")  # any file of the disk
    mlflow.sklearn.log_model(model, name="model", registered_model_name="demo-digits")
mlflow.MlflowClient().set_registered_model_alias("demo-digits", "champion", version=1)
loaded = mlflow.sklearn.load_model("models:/demo-digits@champion")
print(type(loaded).__name__, loaded.predict(X[:5]))
```

```text
Successfully registered model 'demo-digits'.
Created version '1' of model 'demo-digits'.
LogisticRegression [0 1 2 3 4]
```

- `log_figure` range une figure matplotlib en image dans les artefacts du run ; `log_artifact` y copie n'importe quel fichier ;
- `registered_model_name=` journalise le modèle **et** l'inscrit au registre : le nom est créé s'il n'existe pas, et chaque nouvelle inscription sous ce nom crée la version suivante (1, 2, 3…) ;
- `set_registered_model_alias(nom, alias, version=…)` pose un alias sur une version (ou le déplace, s'il était ailleurs) ;
- `load_model("models:/demo-digits@champion")` charge la version que désigne l'alias : le code qui charge ne change pas quand l'alias se déplace.

**Le serveur de l'équipe.** En local, chacun a son cahier. Pour une équipe, MLflow tourne en **serveur de suivi** (*tracking server*), que les scripts joignent par HTTP (*HyperText Transfer Protocol*, le protocole du web : `MLFLOW_TRACKING_URI=http://…`). Il range :
- les **métadonnées** (expériences, runs, paramètres, métriques, tags, registre) dans une base de données, le **backend store** : PostgreSQL (P04 §5) ;
- les **artefacts** (fichiers, modèles) dans l'**artifact store** : un stockage S3, ici le bucket `mlflow` de Garage (P04 §8). Avec l'option `--artifacts-destination` de `mlflow server`, le serveur sert lui-même d'intermédiaire : les scripts lui envoient les fichiers, et lui seul a la clé S3. (Chaque option de `mlflow server` a une variable d'environnement équivalente : `MLFLOW_ARTIFACTS_DESTINATION` pour celle-ci, `MLFLOW_BACKEND_STORE_URI` pour la base. Le `compose.yaml` du lab utilise ces variables.)

Sur ton homelab (lab, étape B) : un `compose.yaml` sur la VM `services`, avec un service PostgreSQL et un service MLflow construit par un `Dockerfile` (l'image officielle n'a ni le pilote PostgreSQL ni le client S3) ; un **réseau Docker partagé** `services`, créé à part (`external: true`), qui permet à MLflow de joindre Garage par son nom, bien que les deux soient dans des projets Compose différents ; un fichier `compose.override.yaml`, que Compose **fusionne automatiquement** avec le `compose.yaml` du même dossier, pour rattacher Garage à ce réseau sans réécrire son fichier ; une clé Garage **propre** à MLflow, qui n'a accès qu'à son bucket (le **moindre privilège** : chaque programme n'a que les droits dont il a besoin) ; les secrets dans un fichier `.env`, que Compose lit pour remplacer les `${…}` du `compose.yaml` ; le port publié sur la boucle locale de `services`, joint par tunnel SSH, comme le registre de P03.

> 📖 **Définition** — Chaque requête HTTP porte des **en-têtes** (*headers*) : des lignes `Nom: valeur` envoyées avant le contenu ; l'en-tête `Host` donne le nom du serveur visé, tel que le client l'a écrit. Le **DNS rebinding** est une attaque où une page web malveillante, ouverte dans ton navigateur, fait passer ses requêtes pour des requêtes vers un service de ton réseau local (ton serveur MLflow) en changeant ce que son nom de domaine désigne (le DNS, *Domain Name System*, traduit un nom en adresse IP : P01) ; ses requêtes arrivent alors avec **son** nom dans l'en-tête `Host`. Un **middleware** est une couche de code qui examine chaque requête avant l'application. Le **middleware de sécurité** de MLflow 3.18 s'en protège en n'acceptant que les en-têtes `Host` attendus (par défaut : `localhost` et les adresses privées) ; une requête avec un autre `Host` reçoit `Invalid Host header - possible DNS rebinding attack detected` (lab, étape B6).

Pour joindre le serveur sous un autre nom (un nom DNS de ton réseau, par exemple), on ajoute ce nom avec l'option `--allowed-hosts` de `mlflow server`. Le message de démarrage du serveur cite aussi `--cors-allowed-origins` : cette option dit quelles pages web d'**autres** sites ont le droit d'appeler le serveur depuis un navigateur (CORS, *Cross-Origin Resource Sharing*) ; inutile ici, l'interface est servie par MLflow lui-même. Avec le tunnel SSH, ton navigateur demande `127.0.0.1` : rien à régler.

**Comment vérifier.** `curl http://127.0.0.1:5001/health` répond `OK` ; l'interface web montre l'expérience et ses runs ; `mlflow.search_runs(...)` les retrouve par programme ; dans Garage, `garage bucket info mlflow` montre des objets après le premier modèle journalisé.

> ⚠️ **Pièges** —
> - **`MLFLOW_TRACKING_URI` non défini** : les runs partent dans un fichier `mlflow.db` du dossier courant (le comportement par défaut de MLflow 3), et pas sur le serveur. Vérifie `echo $MLFLOW_TRACKING_URI` ; un run sur le serveur affiche `View run … at: http://127.0.0.1:5001/…`.
> - **Un run mal fermé** : sans `with` (ou sans `mlflow.end_run()` dans un `finally`), deux symptômes. Dans un **script** qui plante, MLflow ferme le run ouvert à la sortie du programme, avec le statut `FINISHED` : un échec déguisé en succès. Dans un **notebook**, le run reste actif après l'exception : les `log_*` suivants s'écrivent dans l'ancien run, et le `start_run()` suivant échoue avec `Exception: Run with UUID … is already active. To start a new run, first end the current run with mlflow.end_run().` Le `with` marque le run `FAILED` et le ferme dans les deux cas.
> - **Un paramètre réécrit** : un paramètre est écrit une seule fois par run ; le réécrire avec une autre valeur lève `MlflowException: Changing param values is not allowed. Param with key='lr' was already logged with value='0.1' …`. Ce qui évolue est une métrique.
> - **Exposer le serveur sur le réseau** sans authentification : quiconque y accède peut lire et effacer les runs. Garde-le sur la boucle locale, derrière un tunnel ou un VPN.
> - **Évaluer et choisir sur `test_accuracy`** dans l'interface : c'est sélectionner sur le test (§6).

> 🕰️ **Mise à jour (2026) — MLflow 3** — MLflow 3.0 (juin 2025) a fait des modèles journalisés des objets à part entière (*LoggedModel*, adresses `models:/m-…`), à côté des runs ; la série 3.x a ajouté le middleware de sécurité du serveur, une base SQLite locale par défaut, et, en 3.11, la sérialisation sans `pickle` (skops pour scikit-learn). La version 3.18.0, figée par le workbook, est la dernière en novembre 2026 ; ses nouveautés portent surtout sur les applications d'IA générative (traces, évaluation par des juges), que ce module n'utilise pas. *Sources :* [notes de version de MLflow 3.18.0](https://mlflow.org/releases/3.18.0/) ; [notes de version de MLflow 3.11.1](https://mlflow.org/releases/3.11.1/).

> 🏭 **En entreprise** — MLflow est l'outil libre le plus répandu ; des services en ligne (Weights & Biases, Neptune, Comet) font la même chose, hébergée. Le **registre** est le point de contact entre l'entraînement et la production : le service de prédiction charge `models:/nom@champion` ; promouvoir un nouveau modèle, c'est déplacer l'alias, et revenir en arrière, c'est le remettre sur l'ancienne version, sans redéployer de code (module P06).

Exercices : P05.4, P05.9, P05.13, lab D et E.

---

## §6 · Chercher des hyperparamètres, et comparer honnêtement

**Pourquoi.** Une forêt a au moins quatre hyperparamètres ; un réseau de neurones, une dizaine. Les régler à la main, au jugé, coûte du temps et donne des comparaisons biaisées (on essaie plus longtemps ce qu'on espère voir gagner). Il faut une **recherche** systématique, et une façon honnête d'en lire le résultat.

> 🔗 **Pont** — workbookIA ch. 8, §8.4 : la boucle de recherche d'hyperparamètres (un modèle neuf par réglage, noté sur la validation, on garde le meilleur, puis on l'évalue sur le test) ; §8.5 : la validation croisée à k folds, qui note chaque réglage sur k découpages ; ch. 9 : les hyperparamètres de régularisation contrôlent l'overfitting.

**Grille ou hasard.** Une **recherche en grille** (*grid search*) essaie toutes les combinaisons d'une liste de valeurs par hyperparamètre : 4 hyperparamètres à 5 valeurs chacun font 5⁴ = 625 entraînements, et un cinquième en fait 3 125. Une **recherche aléatoire** (*random search*) tire N combinaisons au hasard dans des intervalles. J. Bergstra et Y. Bengio (2012) ont montré que, quand seuls un ou deux hyperparamètres comptent vraiment (le cas courant), le hasard essaie bien plus de valeurs différentes de ceux qui comptent, pour le même budget : 9 essais en grille 3 × 3 ne testent que 3 valeurs de chaque hyperparamètre, 9 essais au hasard en testent 9.

> 📖 **Définition** — Une **optimisation bayésienne** des hyperparamètres choisit le prochain essai à partir des résultats des essais passés, au lieu de tirer à l'aveugle. **TPE** (*Tree-structured Parzen Estimator*, J. Bergstra et coll., 2011) sépare les essais passés en « bons » et « mauvais », estime pour chaque groupe où tombent leurs valeurs, et propose des valeurs plus probables chez les bons que chez les mauvais. **Optuna** est une bibliothèque Python d'optimisation d'hyperparamètres (Preferred Networks ; T. Akiba et coll., 2019) : une **étude** (*study*) cherche à maximiser ou minimiser une fonction **objectif** ; chaque appel de l'objectif est un **essai** (*trial*), qui demande ses valeurs avec `trial.suggest_int`, `suggest_float` ou `suggest_categorical` ; un **échantillonneur** (*sampler* : TPE par défaut) choisit ces valeurs ; un **élagueur** (*pruner*) arrête tôt les essais sans avenir.

**Exemple minimal** (sortie réelle) : trouver le minimum de (x − 2)² + (y − 3)².

```python
import optuna


def objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", -10, 10)
    y = trial.suggest_int("y", 0, 5)
    return (x - 2) ** 2 + (y - 3) ** 2


study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=40)
print(study.best_params, round(study.best_value, 4))
```

```text
{'x': 2.055267521432878, 'y': 3} 0.0031
```

En 40 essais, TPE a trouvé y = 3 et x proche de 2. Le premier essai (`{'x': 0.976…, 'y': 4}`, valeur 2,05) était tiré au hasard : TPE commence par quelques essais aléatoires avant d'avoir de quoi apprendre. L'espace de recherche se décrit **dans** l'objectif, en Python : un hyperparamètre peut n'exister que si un autre a une certaine valeur (un espace **conditionnel**).

**Les échelles.** `suggest_int("max_depth", 2, 32, log=True)` tire sur une **échelle logarithmique** : autant d'essais entre 2 et 8 qu'entre 8 et 32. C'est le bon choix pour les grandeurs dont l'effet dépend de l'ordre de grandeur (un learning rate de 0,0001 à 0,1, une profondeur) ; `step=50` limite un entier aux multiples de 50 au-dessus du minimum.

**L'élagage.** Un essai peut **rapporter** des valeurs intermédiaires (`trial.report(valeur, step=k)` : après chaque fold, ou chaque epoch) ; `trial.should_prune()` demande à l'élagueur s'il faut s'arrêter, et l'objectif lève alors `optuna.TrialPruned`. Le **MedianPruner** arrête un essai si la **meilleure** valeur qu'il a rapportée jusqu'à l'étape k est moins bonne que la **médiane** des essais **terminés** à cette même étape ; il ne s'active qu'après `n_startup_trials` essais terminés, et à partir de l'étape `n_warmup_steps` (les étapes sont numérotées à partir de 0 : avec `n_warmup_steps=1`, comme au lab, un essai peut être arrêté au plus tôt après son deuxième fold). Au lab, 4 essais sur 30 ont été arrêtés après deux folds, autant de temps gagné.

**La reproductibilité d'une recherche.** `TPESampler(seed=0)` fixe les tirages de l'échantillonneur ; avec des objectifs eux-mêmes déterministes (graines des folds et des forêts) et des essais lancés **un par un**, la recherche entière se refait à l'identique (lab, étape E4). En parallèle (`study.optimize(…, n_jobs=4)`, ou plusieurs machines), l'ordre d'arrivée des résultats varie, et la recherche aussi.

> 🔗 **Pont** — workbookIA ch. 8, §8.4 (encadré 🧮 « la loi du maximum ») : le maximum de plusieurs scores bruités est, en moyenne, plus haut que chacun d'eux ; §8.5.1 (encadré 🧮 « validation croisée imbriquée ») : une validation croisée extérieure autour de toute la procédure de choix. Le chapitre 15 la met en œuvre avec scikit-learn.

**Comparer honnêtement.** Quatre règles :
1. **Choisir sur la validation, évaluer une fois sur le test.** L'objectif de la recherche ne voit que la partie entraînement (validation croisée) ; le test ne sert qu'une fois, au modèle final.
2. **Le gagnant est optimiste.** Le meilleur de N essais bruités a, en partie, eu de la chance : son score de validation **surestime** son vrai score (la « malédiction du vainqueur », *winner's curse*). C'est attendu que l'accuracy de test du modèle choisi soit un peu plus basse que son meilleur score de validation (lab : 0,9733 contre 0,9792). Plus on essaie, plus l'écart peut grandir ; la **validation croisée imbriquée** le mesure.
3. **Connaître le bruit.** Un écart entre deux réglages plus petit que la variation due à la graine (lab, étape C) ne prouve rien. Rapporte la moyenne et l'écart-type sur plusieurs graines, ou sur les folds.
4. **Même budget, une chose à la fois.** Le modèle « nouveau » réglé pendant 100 essais contre la référence réglée pendant 5 : la comparaison mesure surtout l'effort. Et deux runs qui diffèrent par le nombre d'arbres **et** la graine ne disent pas ce qui a joué (lab, étape D5).

**Comment vérifier.** `study.trials_dataframe()` donne tous les essais dans un `DataFrame` ; `optuna.importance.get_param_importances(study)` estime quels hyperparamètres ont compté (au lab : `min_samples_leaf` d'abord) ; dans MLflow, le graphique en coordonnées parallèles montre d'un coup d'œil où passent les meilleurs essais.

> ⚠️ **Pièges** —
> - **`step` ou `log` passés par position** : Optuna 5 les refuse, `trial.suggest_int("n", 50, 300, 50)` donne `TypeError: Trial.suggest_int() takes 4 positional arguments but 5 were given`. Écris `step=50`.
> - **Un intervalle trop étroit**, et le meilleur essai à sa borne (`max_depth=32` quand la borne est 32) : la recherche demande à aller plus loin ; élargis l'intervalle.
> - **Régler sur le test**, même « juste pour voir » : le score de test ne mesure plus rien.
> - **Changer l'espace de recherche au milieu d'une étude** puis comparer les essais : ils ne cherchaient pas la même chose.

> 🕰️ **Mise à jour (2026) — Optuna 5** — Optuna 5.0 (septembre 2026) a changé la configuration par défaut de son échantillonneur pour la première fois depuis la version 1.5 : pour un seul objectif, TPE **multivarié** (il modélise les hyperparamètres ensemble, et non un par un) et la stratégie du **menteur constant** (*constant liar* : les essais encore en cours comptent comme mauvais, pour que des essais lancés en parallèle n'explorent pas tous le même coin) sont désormais actifs par défaut ; pour plusieurs objectifs, TPE remplace NSGA-II (un algorithme génétique) comme échantillonneur par défaut ; les importances sont calculées par PED-ANOVA (S. Watanabe et coll., 2023 : une analyse de la variance, ANOVA, centrée sur la région des meilleurs essais) au lieu de fANOVA (*functional ANOVA* : une analyse de la variance sur un modèle qui imite l'objectif) ; les arguments optionnels doivent être nommés. Conséquence : avec la même graine, Optuna 4 et Optuna 5 ne proposent pas les mêmes essais. Le workbook fige `optuna==5.1.0`. *Source :* [notes de version d'Optuna 5.0.0](https://github.com/optuna/optuna/releases/tag/v5.0.0).

> 🏭 **En entreprise** — La recherche d'hyperparamètres coûte cher (chaque essai est un entraînement) : on fixe un budget, on cherche d'abord grossièrement sur un échantillon, on élague, et on enregistre chaque essai (ici, un run MLflow enfant par essai). En entretien, on attend surtout la discipline : validation séparée du test, budget égal entre modèles comparés, et écart-type sur plusieurs graines.

Exercices : P05.5, P05.6, P05.10, P05.12, P05.14.

---

## Les pièges classiques ⚠️ (récapitulatif)

| Symptôme | Cause | Remède |
|---|---|---|
| le score change à chaque exécution | un `random_state` oublié (découpage, modèle, folds) | un entier partout ; `seed_everything` au début (§2) |
| le score change d'un processus à l'autre, pas dans le même | ordre d'un `set` de chaînes (`PYTHONHASHSEED`) | garder l'ordre des colonnes, trier (§2) |
| le même modèle réentraîné donne un autre score | un `RandomState` partagé passé à `random_state` | un entier (§2) |
| impossible de retrouver le code d'un run | entraînement avec des modifications non commitées | commiter d'abord ; tag `git_dirty` (§3) |
| `lr: 1e-3` devient un texte | PyYAML suit YAML 1.1 | `1.0e-3` (point et signe), ou valider les types (§4) |
| `Could not override 'model.n_estimator'` | faute de frappe dans une surcharge Hydra | corriger le nom ; `+clé=valeur` pour ajouter (§4) |
| les runs n'apparaissent pas sur le serveur | `MLFLOW_TRACKING_URI` non défini : base `mlflow.db` locale | `export MLFLOW_TRACKING_URI=…` (§5) |
| `Untrusted types found in the file: ['sklearn.tree._tree.Tree']` | skops refuse un type inconnu | `skops_trusted_types=[…]` pour un modèle que tu as entraîné (§5) |
| `ModuleNotFoundError: No module named 'psycopg'` dans le serveur | pilote PostgreSQL absent de l'image | `psycopg[binary]` dans le `Dockerfile` (lab B5) |
| `Invalid Host header - possible DNS rebinding attack detected` | en-tête `Host` inconnu du serveur MLflow | passer par le tunnel (`127.0.0.1`), ou `--allowed-hosts` (§5) |
| `TypeError: Trial.suggest_int() takes 4 positional arguments but 5 were given` | `step` passé par position (Optuna 5) | `step=50` (§6) |
| le score de test du modèle choisi est plus bas que sa validation | malédiction du vainqueur | attendu ; ne jamais choisir sur le test (§6) |

## Auto-évaluation

Coche honnêtement ; reviens sur la section indiquée pour chaque « pas encore ».

- [ ] Je sais lister les entrées et les sorties d'une expérience, et ce qu'il faut enregistrer pour la refaire (§1, §3).
- [ ] Je sais trouver les sources de hasard d'un script d'entraînement, y compris l'ordre d'un `set`, et les fixer (§2).
- [ ] Je sais écrire une dataclass figée et validée, et éviter les pièges de YAML (§4).
- [ ] Je sais composer une configuration Hydra, la surcharger en ligne de commande et lancer un balayage (§4).
- [ ] Je sais déployer un serveur MLflow avec PostgreSQL et un stockage S3, et y enregistrer un run avec son modèle (§5).
- [ ] Je sais utiliser le registre de modèles et charger un modèle par son alias (§5).
- [ ] Je sais écrire un objectif Optuna avec élagage, et expliquer pourquoi la recherche aléatoire bat souvent la grille (§6).
- [ ] Je sais dire pourquoi le meilleur score de validation surestime le vrai score, et comment comparer deux modèles honnêtement (§6).

## Pour aller plus loin

- [Documentation de MLflow, « Tracking »](https://mlflow.org/docs/latest/ml/tracking/) : runs, expériences, serveur de suivi.
- [Documentation de Hydra](https://hydra.cc/docs/intro/) : composition, surcharges, balayages, *structured configs*.
- [Tutoriel d'Optuna](https://optuna.readthedocs.io/en/stable/tutorial/index.html) : objectifs, espaces conditionnels, élagage, visualisations.
- J. Bergstra et Y. Bengio, [« Random Search for Hyper-Parameter Optimization »](https://www.jmlr.org/papers/v13/bergstra12a.html), *JMLR* 13, 2012 : pourquoi le hasard bat la grille.
- [scikit-learn, « Controlling randomness »](https://scikit-learn.org/1.6/common_pitfalls.html#controlling-randomness) : `random_state`, entier ou générateur.
