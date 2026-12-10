# Glossaire

> Chaque terme y entre au module qui le définit (BIBLE §6). Format : terme retenu (*autre langue*) — définition courte — module.

| Terme | Autre langue | Définition | Module |
|---|---|---|---|
| `.dockerignore` | — | fichier qui liste ce que `docker build` ne doit pas envoyer dans le contexte de build | P03 |
| 10-crop (évaluation en dix vues) | *10-crop testing* | protocole d'évaluation qui moyenne les prédictions de dix recadrages d'une image (quatre coins, le centre, et leurs miroirs) ; le papier ResNet l'utilise, torchvision évalue sur une seule vue centrale | P15 |
| `__syncthreads()` | — | barrière CUDA : chaque thread d'un bloc attend que tous y soient arrivés | P19 |
| ablation | *ablation study* | expérience qui retire ou change **un seul** élément d'une recette d'entraînement, le reste fixé, pour mesurer ce qu'il apporte | PJ2 |
| Accelerate | — | bibliothèque de Hugging Face qui lance une boucle d'entraînement ordinaire en DDP, FSDP ou DeepSpeed (`accelerator.prepare`, `accelerate launch`) | P10 |
| accélération (passage à l'échelle) | *speedup* | $S(N)$ = débit à N processeurs / débit à 1 | P10 |
| accord (d'une version optimisée) | *agreement* | part des images dont la classe prédite est la même que celle de la référence ; les autres sont les **bascules** | P11 |
| accumulateur | *accumulator* | bloc de sommes partielles gardé dans les registres pendant un produit par tuiles, en float32 même pour des entrées float16 | P19 |
| accumulation des gradients | *gradient accumulation* | `backward()` **ajoute** au `.grad` existant : voulu pour sommer plusieurs mini-batches, une erreur si l'on oublie `zero_grad()` | P07 |
| activation checkpointing | *activation checkpointing, gradient checkpointing* | ne garder pendant la passe avant que l'entrée de chaque segment du modèle, et refaire sa passe avant pendant la passe arrière : moins de mémoire, environ un tiers de temps en plus (`torch.utils.checkpoint`) | P09 |
| activations gardées | *saved activations* | tenseurs que l'autograd garde pendant la passe avant pour la passe arrière ; ils grandissent avec le batch et dominent souvent la mémoire d'un entraînement | P09 |
| AddressSanitizer (ASan) | — | option de compilation (`-fsanitize=address`) qui vérifie chaque accès mémoire et arrête le programme à la première lecture hors d'un tableau ou d'une mémoire rendue, avec le fichier et la ligne | P14 |
| adresse IP | *IP address* | numéro qui identifie une machine sur un réseau, par exemple `192.168.1.50` (IP : *Internet Protocol*) | P01 |
| affûtage (DINO) | *sharpening* | une température du professeur plus basse que celle de l'élève (0,04 contre 0,1), qui rend ses distributions piquées ; seul, il enverrait toutes les images sur un prototype | P18 |
| agent SSH | *SSH agent* | programme qui garde une clé privée déverrouillée pendant la session, pour ne pas retaper sa phrase de passe | P01 |
| Alertmanager | — | service du projet Prometheus qui reçoit les alertes déclenchées, les regroupe et les envoie à des destinataires (e-mail, messagerie, webhook) | P12 |
| alias (registre de modèles) | *alias* | nom stable (`@champion`) qui pointe vers une version d'un modèle du registre ; on charge `models:/nom@alias` | P05 |
| all-gather | — | communication collective : chaque rang reçoit les tenseurs de tous, mis bout à bout | P10 |
| all-reduce | — | communication collective : chaque rang reçoit la somme (ou une autre réduction) des tenseurs de tous ; `dist.all_reduce(t)`, sur place | P10 |
| all-reduce en anneau | *ring all-reduce* | all-reduce où chaque rang n'envoie qu'à son voisin, par morceaux de 1/N : un reduce-scatter puis un all-gather, $2\,\frac{N-1}{N}\,M$ envoyés par rang | P10 |
| AMX | *Advanced Matrix Extensions* | unités de calcul de matrices (int8, bfloat16) des Xeon depuis Sapphire Rapids (2023) ; le Xeon E-2378G du homelab ne les a pas | P11 |
| annexe (d'un papier) | *appendix, supplementary material* | partie d'un papier après les références : hyperparamètres complets, preuves, résultats complémentaires ; souvent là que se trouvent les détails nécessaires à une reproduction | P15 |
| annotation (Kubernetes) | *annotation* | paire clé et valeur informative attachée à un objet, qui ne sert pas à le sélectionner ; des outils la lisent (`prometheus.io/scrape: "true"`) | PJ3 |
| Apache Arrow | — | format standard de tableaux en colonnes **en mémoire**, que pandas, Polars et DuckDB s'échangent sans copie | P04 |
| API | *Application Programming Interface* | ensemble des opérations qu'un programme offre à d'autres ; une API web les expose par des requêtes HTTP | P06 |
| API C, API C++ (d'ONNX Runtime) | — | les fonctions en C, stables, de la bibliothèque ; l'API C++ est une couche d'en-têtes au-dessus (RAII, exceptions) | P14 |
| API descendante (Kubernetes) | *downward API* | moyen par lequel Kubernetes donne à un conteneur des informations sur son propre pod (son nom, ses étiquettes), par variable d'environnement ou par fichier | PJ3 |
| API REST | *REpresentational State Transfer* | API web organisée en ressources (des chemins) sur lesquelles on applique les méthodes HTTP standard | P06 |
| APIRouter | — | objet de FastAPI qui regroupe des routes dans un fichier à part ; `app.include_router(router)` les ajoute à l'application | P06 |
| appareil (PyTorch) | *device* | là où vit un tenseur et où se fait son calcul : `cpu`, `cuda` (GPU NVIDIA), `mps` (puces Apple) ; les opérandes d'une opération doivent être sur le même | P07 |
| apprentissage auto-supervisé | *self-supervised learning*, SSL | entraîner un réseau sur des données sans étiquettes, avec une supervision fabriquée à partir des données (une tâche prétexte), puis le réutiliser avec peu d'étiquettes | P18 |
| apprentissage contrastif | *contrastive learning* | rapprocher les représentations d'une paire positive (deux vues d'une image, une image et sa légende) et éloigner celles des paires négatives | P18 |
| arbre de décision | *decision tree* | modèle qui classe un exemple par une suite de questions sur ses features, jusqu'à une feuille qui donne la classe | P05 |
| artefact | *artifact* | fichier produit par un run et enregistré avec lui (modèle, figure, configuration) | P05 |
| artifact store, backend store | — | pour un serveur MLflow : le stockage des fichiers (un bucket S3) et la base des métadonnées (PostgreSQL) | P05 |
| arXiv | — | serveur de prépublications de la recherche (arxiv.org) ; identifiant `AAMM.NNNNN` (`1512.03385` : ResNet) et versions `v1`, `v2`… ; aucune relecture | P15 |
| ASGI | *Asynchronous Server Gateway Interface* | interface standard entre un serveur web Python (uvicorn) et une application (FastAPI) | P06 |
| assert | — | instruction Python qui vérifie une condition et lève une `AssertionError` si elle est fausse ; c'est l'outil de base d'un test | P00 |
| asynchrone (GPU) | *asynchronous* | un appel PyTorch sur GPU met ses kernels en file et rend la main **avant** la fin du calcul ; il faut synchroniser pour mesurer une durée | P09 |
| asyncio | — | module de Python qui fait avancer plusieurs attentes à la fois dans un seul thread : coroutines (`async def`, `await`), boucle d'événements, tâches, futurs, `asyncio.Queue` | P12 |
| attention groupée (GQA) | *grouped-query attention* | chaque tête de clés et de valeurs sert un groupe de têtes de requêtes ; le KV cache est divisé par la taille du groupe, pour une qualité proche de la MHA | P17 |
| attention multi-requêtes (MQA) | *multi-query attention* | une seule tête de clés et de valeurs pour toutes les têtes de requêtes : le plus petit KV cache, un peu de qualité en moins | P17 |
| augmentation de données | *data augmentation* | transformations aléatoires des exemples (retournement, recadrage d'une image…) qui les varient d'une epoch à l'autre ; vue au ch. 24 de workbookIA | P08 |
| `autocast` | — | `torch.autocast(device_type, dtype)` : dans son bloc, convertit à la volée en 16 bits les entrées des opérations listées (produits de matrices, convolutions), en float32 celles qui en ont besoin ; les poids restent en float32 | P09 |
| autograd | *autograd* | la différentiation automatique de PyTorch : elle enregistre les opérations dans un graphe et le parcourt à l'envers pour calculer les gradients | P07 |
| autotuning (Triton) | *autotuning* | `@triton.autotune` : chronométrer plusieurs configurations d'un kernel (tuiles, warps) au premier appel et garder la plus rapide | P19 |
| AVX-512 | — | jeu d'instructions vectorielles d'Intel qui traite 16 nombres de 32 bits en une instruction ; présent sur le Xeon E-2378G | P01 |
| backbone | — (« épine dorsale ») | dans un réseau pré-entraîné, toutes les couches sauf la tête : les détecteurs généraux qu'on réutilise | PJ2 |
| backend (de SDPA) | *SDPA backend* | le noyau que choisit `F.scaled_dot_product_attention` selon le matériel et les types : FlashAttention (GPU sm80 et plus), économe en mémoire (sm50 et plus), cuDNN, ou la formule (`MATH`) | P17 |
| backend (distribué) | — | bibliothèque qui transporte les tenseurs entre processus : gloo (CPU), NCCL (GPU NVIDIA) | P10 |
| backend (Keras) | — | moteur de calcul auquel Keras 3 confie les opérations : JAX, TensorFlow ou PyTorch, choisi par `KERAS_BACKEND` avant le premier import de Keras | P13 |
| balayage | *sweep, multirun* | lancement d'une exécution par combinaison de valeurs de réglages (`python train.py -m a=1,2`) | P05 |
| bande passante mémoire | *memory bandwidth* | débit entre la mémoire principale et les cœurs de calcul, en octets par seconde ; le second plafond du roofline | P09 |
| bande passante utile | *effective bandwidth* | trafic minimal d'une opération (entrées lues une fois, sortie écrite une fois) divisé par son temps ; proche du maximum du matériel, le kernel limité par la mémoire ne peut plus guère gagner | P19 |
| barrière | *barrier* | communication collective où chaque rang attend que tous soient arrivés (`dist.barrier()`) | P10 |
| bascule (de prédiction) | *flip* | image dont la classe prédite change entre la référence et une version optimisée (exportée, quantifiée, élaguée) | P11 |
| baseline (modèle de référence) | *baseline* | modèle simple (une régression logistique, par exemple) qui fixe le score à battre ; un modèle plus complexe ne vaut que s'il fait nettement mieux | PJ1 |
| batch effectif | *effective batch, global batch* | nombre d'exemples qui contribuent à un pas de l'optimiseur : batch par rang × nombre de rangs × micro-batches accumulés | P10 |
| BatchNorm | *batch normalization* | normalisation de chaque canal sur les exemples du batch (en entraînement), avec des moyennes mobiles pour l'évaluation ; dépend de la taille du batch | P16 |
| bfloat16 | *brain floating point* | réel sur 2 octets avec l'exposant de float32 (même plage) et une mantisse réduite (environ 3 chiffres) ; le type de la précision mixte moderne | P07 |
| bibliothèque d'en-têtes | *header-only library* | bibliothèque dont tout le code est dans les en-têtes : rien à lier (Eigen) | P14 |
| bibliothèque partagée | *shared library, shared object* | fichier de code compilé (`.so`) chargé au lancement par plusieurs programmes ; une bibliothèque **statique** (`.a`) est copiée dans l'exécutable | P14 |
| bilan des tests | *test summary* | résumé affiché à la fin de `pytest` : ✅ réussis, ❌ à corriger, ⏳ pas encore faits, 📂 sans copie | P00 |
| bind mount | — | montage d'un dossier ou d'un fichier de l'hôte dans un conteneur (`-v /chemin:/dans/le/conteneur`) | P03 |
| BLAS | *Basic Linear Algebra Subprograms* | interface standard des bibliothèques de calcul matriciel (produit de matrices…), implémentée par MKL, OpenBLAS… | P07 |
| bloc de base (ResNet) | *BasicBlock* | bloc résiduel de ResNet-18 et ResNet-34 : deux convolutions 3×3 avec batchnorm, plus le raccourci, ReLU après l'addition | P15 |
| bloc de threads | *thread block, CTA* | groupe de threads (jusqu'à 1 024) qui tournent sur un même SM, partagent sa mémoire partagée et peuvent s'attendre (`__syncthreads()`) ; en Triton, un **programme** | P19 |
| bloc résiduel | *residual block* | bloc qui calcule $\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$ : la branche $F$ apprend une correction de l'entrée, le raccourci la transmet intacte | P15 |
| blue/green | *blue/green deployment* | deux environnements complets ; le trafic passe de l'ancien (bleu) au nouveau (vert) d'un coup, et revient par le même aiguillage | P12 |
| BOM | *byte order mark* | « marque d'ordre des octets » : trois octets invisibles (`EF BB BF`) au début de certains fichiers UTF-8 ; pandas les retire avec `encoding="utf-8-sig"` | PJ1 |
| borne | *constraint* | dans `pyproject.toml`, les versions d'une dépendance que le projet accepte (`pandas>=2.2`) | P02 |
| boucle d'événements | *event loop* | fil d'exécution unique qui passe d'une tâche à l'autre chaque fois que l'une attend (réseau, disque) ; un calcul long dedans bloque tout | P06 |
| boucle ouverte (test de charge) | *open-loop load test* | les requêtes partent à un rythme fixé d'avance, que le serveur suive ou non (comme une caméra) ; en boucle fermée, chaque client attend sa réponse avant la suivante et ralentit avec le serveur | PJ3 |
| BPE au niveau octet | *byte-level BPE* | BPE appris sur les octets de l'UTF-8 (l'alphabet de GPT-2) : aucun caractère inconnu ; `Ġ` y note l'espace | P17 |
| branche | *branch* | ligne de travail parallèle dans git ; chaque changement vit sur sa branche avant d'être fusionné dans `main` | P02 |
| broadcast (communication) | — | communication collective : un rang envoie son tenseur à tous les autres ; DDP s'en sert à sa construction | P10 |
| broadcasting | — | combinaison de tenseurs de formes différentes en étendant virtuellement les dimensions de taille 1, sans copie (vues à pas 0) | P07 |
| bucket | — | conteneur nommé d'objets dans un stockage objet (`trivision-data`) | P04 |
| budget (d'une comparaison) | *budget* | ce que coûte une comparaison, en calcul (epochs, heures) et en réglage (nombre d'essais d'hyperparamètres) ; deux méthodes se comparent à budget égal | P16 |
| budget d'erreur | *error budget* | part des requêtes ratées qu'un SLO laisse sur sa période (0,5 % pour un SLO de 99,5 %) ; on le dépense en incidents et en prises de risque | PJ3 |
| buffer (module PyTorch) | *buffer* | tenseur d'état non appris d'un module (`register_buffer`), sauvegardé dans `state_dict()` et déplacé par `.to()` : les statistiques d'une batchnorm | P07 |
| build multi-étapes | *multi-stage build* | Dockerfile à plusieurs `FROM` ; l'image livrée ne récupère des étapes précédentes que le résultat, pas les outils | P03 |
| BuildKit | — | le moteur de construction des images de Docker (journal `#1 … DONE`, `CACHED`) | P03 |
| bulle (pipeline) | *pipeline bubble* | temps où des étages d'un pipeline attendent ; environ $(p-1)/(m+p-1)$ pour $p$ étages et $m$ micro-batches | P10 |
| BYOL | *Bootstrap Your Own Latent* | méthode sans négatives (DeepMind, 2020) : l'élève, muni d'un prédicteur, prédit la projection d'un professeur EMA pour l'autre vue | P18 |
| cache de build | *build cache* | couches déjà construites que Docker réutilise tant que l'instruction et tout ce qui la précède n'ont pas changé | P03 |
| cache de CI | *CI cache* | fichiers conservés d'un passage de la CI à l'autre (les paquets téléchargés), pour aller plus vite | P02 |
| cache L2 | *L2 cache* | cache partagé par tous les SM d'un GPU (4 Mo sur une T4), qui garde les données lues récemment | P19 |
| calcul optimal | *compute-optimal* | pour un budget de calcul C ≈ 6ND, le couple (paramètres, tokens) de plus petite loss ; environ 20 tokens par paramètre selon Chinchilla | P17 |
| calibration (des scores) | *calibration* | qualité d'un score qui se lit comme une probabilité : parmi les exemples notés 0,2, environ 20 % sont positifs | PJ1 |
| calibration (quantification) | *calibration* | mesure, sur 100 à 500 images d'entraînement, de la plage de chaque activation, figée ensuite dans un modèle quantifié statique | P11 |
| callback (Keras) | *callback* | objet dont `fit` appelle les méthodes à des moments fixés (fin d'epoch…) : `ModelCheckpoint`, `EarlyStopping`, `CSVLogger` | P13 |
| canary (déploiement) | *canary release* | la nouvelle version reçoit une petite part du trafic ; une règle écrite d'avance décide de sa promotion ou de son retrait | P12 |
| capacité de calcul (GPU) | *compute capability* | numéro de génération d'un GPU NVIDIA : 7.5 pour la T4 (Turing), 8.0 et plus pour Ampere et ses successeurs (bfloat16 natif) | P09 |
| cardinalité (d'une métrique) | *cardinality* | nombre de séries temporelles d'une métrique (une par combinaison de valeurs d'étiquettes) ; une étiquette à valeurs infinies la fait exploser | P12 |
| centrage (DINO) | *centering* | retrait, avant la softmax du professeur, de la moyenne mobile de ses sorties : aucun prototype ne domine pour toutes les images ; seul, il pousserait vers l'uniforme | P18 |
| certificat | *certificate* | carte d'identité numérique d'un serveur, qui permet au navigateur de vérifier une connexion `https` | P01 |
| cgroups | *control groups* | mécanisme du noyau Linux qui mesure et limite les ressources (mémoire, CPU) d'un groupe de processus | P03 |
| `channels_last` | *NHWC* | rangement d'un batch d'images pixel par pixel (tous les canaux d'un pixel voisins en mémoire), même forme `(N, C, H, W)` ; plus rapide pour les convolutions de oneDNN et cuDNN | P09 |
| chargeur dynamique | *dynamic loader* | programme du système (`ld-linux`) qui trouve et charge les bibliothèques partagées au lancement d'un programme | P14 |
| checkpoint complet | *full checkpoint* | point de reprise qui contient modèle, optimiseur, planning, epoch, état de l'early stopping et état de tous les générateurs aléatoires | P08 |
| cible (CMake) | *target* | produit d'une construction CMake : un programme (`add_executable`) ou une bibliothèque (`add_library`), avec ses sources et ses dépendances | P14 |
| cinq C (première passe) | *five Cs* | ce que l'on sait après la première passe d'un papier : *Category*, *Context*, *Correctness*, *Contributions*, *Clarity* (Keshav, 2007) | P15 |
| clé aléatoire (JAX) | *PRNG key* | valeur explicite d'où JAX tire ses nombres aléatoires (`jax.random.key`) ; même clé, mêmes nombres ; on la découpe avec `jax.random.split` | P13 |
| clé primaire, clé étrangère | *primary key, foreign key* | colonne qui identifie chaque ligne de façon unique ; colonne qui fait référence à la clé primaire d'une autre table | P04 |
| clé privée, clé publique | *private key, public key* | paire de clés SSH : la privée reste sur ton ordinateur, la publique va sur le serveur (`authorized_keys`) | P01 |
| CLIP | *Contrastive Language-Image Pre-training* | deux encodeurs, image et texte, entraînés (OpenAI, 2021) par une InfoNCE symétrique sur 400 millions de paires (image, légende) ; permet le zero-shot | P18 |
| clone | *clone* | nouvelle VM créée à partir d'un modèle ; complet (copie indépendante) ou lié (partage le disque du modèle) | P01 |
| cloud-init | — | programme qui configure une image cloud au premier démarrage (utilisateur, clé SSH, réseau) | P01 |
| CMake | — | outil qui lit la description d'un projet (`CMakeLists.txt`) et écrit les commandes de construction ; `cmake -S . -B build` configure, `cmake --build build` construit | P14 |
| code de sortie | *exit code* | nombre renvoyé par un programme qui se termine : 0 pour un succès, autre chose pour un échec (`echo $?`) | P01 |
| code de statut | *status code* | nombre de trois chiffres d'une réponse HTTP : 2xx réussi, 4xx faute du client (404, 405, 422), 5xx faute du serveur (500, 503) | P06 |
| collate_fn (fonction d'assemblage) | — | fonction qui reçoit la liste des exemples d'un batch et rend le batch ; par défaut `default_collate` empile des tenseurs de même forme | P08 |
| commit de fusion | *merge commit* | commit à deux parents créé par `git merge` pour réunir deux branches | P02 |
| communication collective | *collective communication* | opération que tous les processus d'un groupe appellent, dans le même ordre : broadcast, all-reduce, all-gather, reduce-scatter, barrière | P10 |
| compilateur | *compiler* | programme (`g++`) qui traduit un fichier source et ses en-têtes en fichier objet (code machine) | P14 |
| compile, fit (Keras) | — | `compile` fixe l'optimiseur, la loss et les métriques ; `fit` exécute la boucle d'entraînement et rend un historique | P13 |
| comportement indéfini | *undefined behaviour, UB* | opération que la norme du C++ ne définit pas (lecture hors d'un tableau, mémoire rendue, débordement d'un entier signé) : le programme peut planter, rendre un nombre faux, ou sembler marcher | P14 |
| compose.override.yaml | — | fichier que Docker Compose fusionne automatiquement avec le `compose.yaml` du même dossier | P05 |
| compression (snappy, zstd) | *compression* | algorithme général qui réduit des octets en repérant les motifs répétés ; snappy est rapide, zstd compresse mieux | P04 |
| compteur de versions | *version counter* | nombre augmenté à chaque modification en place d'un tenseur ; l'autograd s'en sert pour refuser un gradient calculé sur une valeur écrasée | P07 |
| compteur, jauge, histogramme | *counter, gauge, histogram* | les types de métriques de Prometheus : une valeur qui ne fait que monter, une valeur qui monte et descend, des observations rangées dans des seaux cumulés | P12 |
| conflit | *merge conflict* | situation où deux branches ont modifié les mêmes lignes : git s'arrête et demande de choisir | P02 |
| conflit d'étiquettes | *label conflict* | une même donnée présente plusieurs fois avec des étiquettes différentes (3 photos de TrashNet) | P08 |
| connexion gardée ouverte | *keep-alive* | connexion TCP réutilisée par un client pour plusieurs requêtes HTTP, au lieu d'en ouvrir une par requête | P06 |
| constructeur, destructeur | *constructor, destructor* | fonctions d'une classe C++ appelées à la création d'un objet et, automatiquement, à sa disparition (fin de son bloc) | P14 |
| containerd | — | moteur de conteneurs (celui que Docker utilise en dessous, et que k3s embarque) ; son outil en ligne de commande est `ctr` | P12 |
| conteneur | *container* | groupe de programmes isolé qui partage le noyau de la machine hôte (LXC, Docker) ; pour Docker, lancé à partir d'une image (P03 §1) | P01 |
| contexte de build | *build context* | dossier envoyé au moteur de construction par `docker build` ; `COPY` ne copie que depuis lui | P03 |
| contigu (tenseur) | *contiguous* | dont les éléments, lus dans l'ordre naturel, se suivent en mémoire ligne par ligne ; `contiguous()` en fait une copie rangée si besoin | P07 |
| contrainte (base de données) | *constraint* | règle que la base fait respecter à chaque écriture : `PRIMARY KEY`, `FOREIGN KEY`, `NOT NULL`, `UNIQUE`, `CHECK` | P04 |
| contrat | *contract* | ce qu'une fonction promet : entrées acceptées, sortie, comportement dans les cas particuliers ; ici, écrit dans la docstring | P00 |
| coordonnées parallèles | *parallel coordinates* | graphique qui trace un essai par ligne, à travers un axe vertical par hyperparamètre et un axe pour la métrique | P05 |
| `COPY` (PostgreSQL) | — | commande qui charge un flux de données (un CSV) d'un bloc, bien plus vite que des `INSERT` ligne par ligne | P04 |
| correction de Bonferroni | *Bonferroni correction* | avec m tests, chacun au seuil α/m (ou chaque p multipliée par m) : la probabilité d'au moins un faux positif reste sous α | P16 |
| correction de Holm | *Holm–Bonferroni method* | correction des comparaisons multiples : les m p-valeurs triées, la k-ième multipliée par (m − k + 1), puis rendues croissantes ; même garantie que Bonferroni, moins stricte | P16 |
| correction du biais (moyenne mobile) | *bias correction* | division d'une moyenne mobile exponentielle partie de 0 par $1 - \beta^{t+1}$, pour que ses premières valeurs ne soient pas sous-estimées | P08 |
| CORS | *Cross-Origin Resource Sharing* | règles qui disent quelles pages web d'autres sites un navigateur laisse appeler un serveur (`--cors-allowed-origins` de MLflow) | P05 |
| couche | *layer* | ensemble de fichiers ajoutés ou modifiés par une instruction d'un Dockerfile ; une image est une pile de couches | P03 |
| couche de prétraitement (Keras) | *preprocessing layer* | couche qui prépare les données dans le modèle : `Normalization` (adaptée aux données), `RandomFlip` (active à l'entraînement) | P13 |
| coupure du graphe | *graph break* | ligne que TorchDynamo ne sait pas capturer (`print`, `.item()`, `if` sur la valeur d'un tenseur) : le modèle est compilé en plusieurs morceaux, avec du Python entre eux | P09 |
| courbe de sensibilité | *sensitivity curve* | la métrique en fonction d'un hyperparamètre (souvent le learning rate, en échelle logarithmique) ; un sommet large signale une méthode robuste | P16 |
| course (accès concurrents) | *race condition* | résultat qui dépend de l'ordre d'exécution des threads (une lecture avant la fin d'une écriture) ; faux de temps en temps | P19 |
| coût des décisions | *decision cost* | somme des coûts des erreurs d'un classifieur sur un jeu de données (en PJ1 : 10 par panne manquée, 1 par inspection inutile) | PJ1 |
| couverture | *coverage* | part des lignes du code exécutées par les tests ; montre le code jamais testé, ne prouve pas qu'il est juste | P02 |
| CrashLoopBackOff | — | état d'un pod dont le conteneur meurt au démarrage et redémarre en boucle, de plus en plus lentement | P12 |
| Creative Commons Attribution (CC BY 4.0) | — | licence qui autorise tout usage d'une œuvre, à condition d'en citer les auteurs | P08 |
| CTE | *Common Table Expression* | résultat intermédiaire nommé par `WITH nom AS (…)` dans une requête SQL | P04 |
| `ctypes` | — | module standard de Python qui appelle des fonctions C d'une bibliothèque partagée ; `extern "C"` garde leur nom tel quel | P19 |
| cubin | *CUDA binary* | le binaire d'un kernel pour une génération de GPU NVIDIA | P19 |
| cuBLAS | — | bibliothèque d'algèbre linéaire de NVIDIA pour GPU ; `torch.matmul` l'appelle | P19 |
| CUDA | — | plateforme et extension de C++ de NVIDIA pour écrire des kernels GPU (`__global__`, `threadIdx`, `<<<blocs, threads>>>`) ; `nvcc` est son compilateur | P19 |
| cuDNN | *CUDA Deep Neural Network library* | bibliothèque de NVIDIA qui calcule les convolutions et normalisations sur GPU, utilisée par PyTorch | P09 |
| cuTile, CUDA Tile | — | modèle de programmation par tuiles de NVIDIA (cuTile Python 1.0 en décembre 2025, avec CUDA 13.1) | P19 |
| CUTLASS | — | bibliothèque C++ de NVIDIA pour écrire des produits de matrices rapides (et leurs épilogues) sur GPU | P19 |
| CutMix | — | augmentation qui colle un rectangle d'une image dans une autre et mélange les étiquettes au prorata des surfaces (`v2.CutMix`) | P15 |
| CVE | *Common Vulnerabilities and Exposures* | faille de sécurité publiée, avec un identifiant (`CVE-2026-…`) et une gravité (LOW à CRITICAL) | P03 |
| dataclass | — | classe Python dont `@dataclass` écrit le constructeur à partir des champs annotés ; `frozen=True` la rend non modifiable, `__post_init__` la valide | P05 |
| dataset itérable | *IterableDataset* | dataset qui produit ses exemples dans son ordre (`__iter__`), comme un flux : ni accès par indice, ni mélange | P08 |
| dataset map-style | *map-style dataset* | dataset qui définit `__len__` et `__getitem__(i)` : accès à n'importe quel exemple, mélange possible | P08 |
| DDP | *DistributedDataParallel* | parallélisme de données de PyTorch : broadcast des poids du rang 0 à la construction, moyenne des gradients (all-reduce par seaux) pendant `backward()` | P10 |
| débit | *throughput* | nombre de requêtes (ou de prédictions) traitées par seconde | P06 |
| débordement, annulation | *overflow, underflow* | un résultat trop grand devient `inf`, un résultat trop petit devient 0 (float16 : au-delà de 65 504, sous $3 \times 10^{-8}$) | P07 |
| décalage (tenseur) | *storage offset* | position, dans le stockage, du premier élément d'un tenseur (`storage_offset()`) | P07 |
| décalage entraînement-service | *training-serving skew* | différence entre le traitement des données à l'entraînement et en production (par exemple deux façons de réduire une image), qui change les prédictions | P14 |
| décodage (génération) | *decoding* | la phase qui génère un token par appel, en relisant tous les poids et le KV cache ; limitée par la mémoire | P17 |
| découpage stratifié | *stratified split* | découpage qui garde la même proportion de chaque classe dans chaque partie | P08 |
| DeepSpeed | — | bibliothèque d'entraînement distribué de Microsoft, qui réalise ZeRO et le déchargement des états vers le CPU ou un disque | P10 |
| délégué (LiteRT) | *delegate* | composant auquel l'interpréteur LiteRT confie des opérations : XNNPACK sur CPU, ou le GPU, ou une puce d'IA | P13 |
| délestage | *load shedding* | refuser tout de suite (503, en-tête `Retry-After`) les requêtes au-delà d'une limite, pour que celles qu'on accepte restent rapides | PJ3 |
| démarrage à froid | *cold start* | temps entre le lancement d'un service et sa première réponse possible (import des bibliothèques, chargement, compilation du modèle) | P11 |
| démon | *daemon* | programme qui tourne en permanence en arrière-plan, comme `dockerd` | P03 |
| Deployment (Kubernetes) | — | objet qui décrit N pods d'un même modèle et les maintient, et remplace une version par une autre (mise à jour progressive, historique des révisions) | P12 |
| dépôt modifié | *dirty* | dépôt git dont des fichiers suivis ont changé depuis le dernier commit, ou qui contient de nouveaux fichiers non suivis (`git status --porcelain` non vide) | P05 |
| dérive des données, des classes, du concept | *data drift, label shift, concept drift* | changement de la distribution des entrées, des proportions des classes, ou de la relation entre entrée et bonne réponse (seule cette dernière exige des étiquettes) | P12 |
| `detach` | — | rend un tenseur sorti du graphe d'autograd, qui partage la mémoire de l'original | P07 |
| detect_anomaly | — | mode de l'autograd (`torch.autograd.detect_anomaly()`) qui retient où chaque opération a été créée et s'arrête à la première passe arrière qui rend un NaN ; lent | P08 |
| déterministe | *deterministic* | qui donne exactement le même résultat à chaque exécution, pour les mêmes entrées | P05 |
| déversement (de registres) | *register spill* | valeurs qu'un thread ne peut pas garder dans ses registres, rangées par le compilateur en mémoire locale (dans la mémoire globale, lente) ; la colonne `spills` de `inspect_kernel.py` | P19 |
| DHCP | — | attribution automatique d'une adresse IP par la box (*Dynamic Host Configuration Protocol*) | P01 |
| digest | — | empreinte (`sha256:…`) du contenu exact d'une image ; contrairement à une étiquette, il ne change jamais | P03 |
| DINO, DINOv2, DINOv3 | *self-distillation with no labels* | auto-distillation sans étiquettes (Meta, 2021) : l'élève imite le professeur EMA, centré et affûté ; v2 (2023) et v3 (2025) en sont les versions à grande échelle, modèles de fondation | P18 |
| distillation | *knowledge distillation* | entraîner un petit modèle (l'élève) sur les probabilités adoucies par une température d'un grand (le professeur) : $\alpha T^2 \mathrm{KL} + (1 - \alpha)\,\mathrm{CE}$ | P11 |
| DistributedSampler | — | échantillonneur qui donne à chaque rang une part disjointe de l'epoch (même permutation partout, graine + epoch) ; `set_epoch(epoch)` à chaque epoch | P10 |
| divergence (d'un warp) | *warp divergence* | threads d'un même warp qui prennent des branches différentes d'un `if` : le warp exécute les deux branches l'une après l'autre | P19 |
| DNS | — | service qui traduit un nom (`github.com`) en adresse IP (*Domain Name System*) | P01 |
| DNS rebinding | — | attaque où une page web fait passer ses requêtes pour des requêtes vers un service du réseau local ; MLflow s'en protège en vérifiant l'en-tête `Host` | P05 |
| Docker Compose | — | outil qui décrit et lance plusieurs conteneurs (services, volumes, réseaux, secrets) à partir d'un fichier `compose.yaml` | P03 |
| Docker Engine | — | logiciel qui construit et exécute les conteneurs sur Linux : le démon `dockerd`, le client `docker`, containerd et runc | P03 |
| Docker Hub | — | registre public par défaut de Docker (`docker.io`), où vivent les images officielles | P03 |
| Dockerfile | — | fichier texte qui décrit, instruction par instruction, la construction d'une image | P03 |
| docstring | — | chaîne de documentation placée au début d'une fonction ; dans le workbook, elle donne le contrat du kata | P00 |
| données tabulaires | *tabular data* | données rangées en tables : une ligne par chose décrite, une colonne par propriété, chacune avec un type | P04 |
| dossier du run | *run folder* | `runs/<nom>/` : la configuration résolue, l'environnement, l'historique par epoch et les checkpoints d'un entraînement, envoyés ensuite dans MLflow | PJ2 |
| downcasting | — | passage d'une colonne au plus petit type qui contient toutes ses valeurs (`int64` vers `int8`) | P04 |
| droits | *permissions* | lecture `r`, écriture `w`, exécution `x`, pour le propriétaire, le groupe et les autres (`chmod`, `chown`) | P01 |
| DTensor | *distributed tensor* | tenseur dont chaque rang ne stocke qu'un morceau (FSDP2) ; `.to_local()` donne ce morceau | P10 |
| DuckDB | — | base de données analytique **embarquée** (dans le programme, sans serveur), en colonnes, qui lance du SQL directement sur des fichiers CSV et Parquet | P04 |
| DVC | *Data Version Control* | outil qui versionne les données à côté de git : git garde un petit fichier `.dvc` avec l'empreinte, les données vont dans un cache et un remote | P04 |
| eager, graphe (TensorFlow) | *eager execution, graph* | exécution ligne à ligne, ou liste d'opérations compilée et optimisée d'un bloc (`tf.function`) | P13 |
| échantillonneur (PyTorch) | *sampler* | objet qui produit les indices d'une epoch pour un `DataLoader` : `RandomSampler` (`shuffle=True`), `SequentialSampler`, `WeightedRandomSampler` (tirage selon des poids)… | P08 |
| échantillonneur de batches | *batch sampler* | objet qui produit, à chaque epoch, des listes d'indices, une par batch ; se donne au `DataLoader` par `batch_sampler=` | P08 |
| échantillonneur, élagueur | *sampler, pruner* | dans Optuna : le composant qui choisit les valeurs de chaque essai (TPE par défaut), et celui qui arrête tôt les essais sans avenir (`MedianPruner`) | P05 |
| échauffement | *warm-up* | premiers appels d'une mesure, non comptés : ils paient les coûts uniques (allocation, choix d'algorithmes, compilation) | P09 |
| échelle logarithmique | *log scale* | tirage d'un hyperparamètre avec autant d'essais par ordre de grandeur (`log=True`) | P05 |
| échouer tôt | *fail fast* | refuser de démarrer (ou s'arrêter) dès qu'une condition nécessaire manque, plutôt que de continuer en produisant des erreurs | P06 |
| écrêtage du gradient | *gradient clipping* | si la norme globale du gradient dépasse un seuil, tous les gradients sont multipliés par le même facteur (seuil / norme) : la direction ne change pas | P16 |
| écriture atomique | *atomic write* | écriture d'un fichier dans un temporaire du même dossier, puis renommage (`os.replace`) : le nom désigne toujours un fichier complet, l'ancien ou le nouveau | P08 |
| édition de liens | *linking* | étape (`ld`) qui rassemble fichiers objets et bibliothèques en un exécutable et relie chaque symbole à sa définition ; son erreur type : `undefined reference` | P14 |
| efficacité (passage à l'échelle) | *scaling efficiency* | $E(N) = S(N)/N$ ; 100 % si N processeurs vont N fois plus vite | P10 |
| effondrement (auto-supervisé) | *collapse* | solution triviale d'une méthode sans négatives : une même sortie pour toutes les images, loss minimale, représentation inutile | P18 |
| effondrement du routeur | *routing collapse* | dans un MoE, quelques experts reçoivent presque tous les tokens et les autres ne servent plus ; la loss d'équilibrage l'évite | P17 |
| Eigen | — | bibliothèque d'en-têtes C++ d'algèbre linéaire ; matrices rangées par colonnes par défaut | P14 |
| Eigen::Map | — | matrice Eigen posée sur une mémoire existante (un `std::vector`, un tableau NumPy), sans copie | P14 |
| élagage | *pruning* | arrêt anticipé d'un essai d'Optuna dont les valeurs intermédiaires sont moins bonnes que celles des autres | P05 |
| élagage (des poids) | *weight pruning* | mettre des poids d'un réseau à zéro, les plus petits en valeur absolue (par magnitude), un par un (non structuré) ou par canaux entiers (structuré), global ou par couche | P11 |
| élagage de partitions | *partition pruning* | lecture d'un dataset partitionné qui n'ouvre que les dossiers dont la valeur correspond au filtre | P04 |
| élève, professeur | *student, teacher* | en auto-distillation, l'élève est entraîné par l'optimiseur ; le professeur, de même architecture, est sa moyenne mobile exponentielle et donne les cibles | P18 |
| EMA (des poids) | *exponential moving average* | copie des poids mise à jour par une moyenne mobile exponentielle des poids entraînés (décroissance 0,9999 dans ConvNeXt), souvent meilleure à l'évaluation | P15 |
| embedding (d'une image) | — | le vecteur que sort l'encodeur (sans tête) pour une image : sa représentation, réutilisée par une sonde, des k plus proches voisins ou une recherche | P18 |
| empreinte | *hash* | suite de caractères de taille fixe calculée à partir d'un contenu (MD5, SHA-256) ; un octet changé change toute l'empreinte | P04 |
| émulation (d'un type) | *emulation* | calcul d'un type que le matériel ne sait pas faire (bfloat16 sur une T4 ou sur un Xeon sans AMX) par des conversions et du code générique : juste, mais lent | P09 |
| en-tête (C++) | *header* | fichier (`.hpp`, `.h`) de déclarations qu'un fichier source inclut par `#include` | P14 |
| en-tête HTTP | *HTTP header* | ligne `Nom: valeur` envoyée avant le contenu d'une requête ou d'une réponse ; `Host` donne le nom du serveur visé | P05 |
| encodage par dictionnaire | *dictionary encoding* | remplacement de chaque valeur d'une colonne par un petit code, quand il y a peu de valeurs distinctes | P04 |
| endpoint, route | *endpoint, route* | une route est une méthode HTTP et un chemin (`POST /predict`) ; l'endpoint est la fonction qui y répond | P06 |
| EndpointSlice | — | objet Kubernetes qui liste les adresses des pods prêts derrière un Service (remplace l'objet Endpoints, déprécié depuis Kubernetes 1.33) | P12 |
| ensemble de gabarits | *prompt ensembling* | plusieurs phrases par classe, dont les vecteurs normalisés sont moyennés puis renormalisés, pour une tête zero-shot plus stable | P18 |
| environnement virtuel | *virtual environment* | dossier (`.venv/`) qui contient une version de Python et les bibliothèques d'un projet, isolées du reste de la machine ; uv le gère (P02 §2) | P01 |
| épilogue | *epilogue* | ce qu'un kernel de produit de matrices fait au résultat avant de l'écrire (biais, activation, conversion), pour éviter un kernel de plus | P19 |
| erreur type | *standard error* | écart-type d'une estimation (une moyenne : s/√n) : de combien elle varierait d'un échantillon à l'autre | P16 |
| espace de noms (Kubernetes) | *namespace* | dossier qui isole les objets d'un projet dans un cluster (`-n trivision`) | P12 |
| essai, étude (Optuna) | *trial, study* | un essai est une évaluation de l'objectif avec des hyperparamètres ; une étude est l'ensemble des essais d'une recherche | P05 |
| estimateur straight-through | *straight-through estimator* (STE) | opération à gradient nul (un arrondi) à l'aller, identité au retour : le gradient passe tel quel | P07 |
| étiquette (d'image) | *tag* | nom lisible et mobile d'une version d'image (`python:3.13-slim`) ; l'éditeur peut la déplacer | P03 |
| étiquette (de métrique) | *label* | paire clé et valeur qui distingue les séries d'une métrique (`status="500"`) ; quelques valeurs connues d'avance seulement | P12 |
| étiquette git | *tag* | nom fixe donné à un commit (`v1`), envoyé sur GitHub par `git push origin v1` | PJ3 |
| étiquette locale de version | *local version label* | suffixe après `+` dans une version de paquet (`2.11.0+cpu`) : la même version, construite autrement | P07 |
| étirement des positions (RoPE) | *RoPE scaling* | ralentir les fréquences de RoPE pour servir un contexte plus long que celui de l'entraînement (interpolation, NTK, YaRN) ; `rope_scaling` dans le `config.json` | P17 |
| étude exploratoire, confirmatoire | *exploratory, confirmatory study* | exploratoire : on fouille librement, les résultats sont des pistes ; confirmatoire : protocole écrit d'avance, nouvelles graines, une règle de décision | P16 |
| exécution asynchrone (JAX) | *asynchronous dispatch* | JAX rend la main avant la fin du calcul ; `block_until_ready()` attend le résultat (indispensable pour chronométrer) | P13 |
| expérience (ML) | *experiment* | exécution d'un apprentissage : code, données, configuration, environnement et graines en entrée ; métriques et artefacts en sortie | P05 |
| expert (MoE) | *expert* | l'un des E MLP d'un bloc de mélange d'experts ; chaque token n'en traverse que k | P17 |
| `EXPLAIN ANALYZE` | — | commande SQL qui exécute une requête et affiche son plan d'exécution avec les durées et nombres de lignes réels | P04 |
| fail2ban | — | service qui bannit temporairement une adresse après plusieurs échecs de connexion | P01 |
| FastAPI | — | framework Python pour écrire des API web, qui valide les requêtes avec pydantic et documente l'API (OpenAPI) | P06 |
| faux négatif | *false negative* | en apprentissage contrastif, une paire traitée comme négative alors que les deux images montrent la même chose (deux bouteilles de verre) | P18 |
| fédération (Prometheus) | *federation* | un serveur Prometheus lit sur un autre, par `/federate`, la dernière valeur des séries choisies (`match[]`) | PJ3 |
| fenêtre glissante (attention) | *sliding-window attention* | chaque token ne voit que ses w prédécesseurs : un coût en O(Tw) ; souvent alternée avec des couches globales | P17 |
| feuille (graphe d'autograd) | *leaf* | tenseur qui ne sort pas d'une opération enregistrée (des données, un paramètre) ; seules les feuilles qui demandent un gradient reçoivent un `.grad` | P07 |
| fiche des données | *data card, datasheet* | page qui documente un jeu de données : provenance, contenu, défauts connus, conditions d'usage, comment le reproduire | P04 |
| fiche modèle | *model card* | document qui accompagne un modèle publié : données, usages prévus et exclus, limites, évaluation, licence | P18 |
| fichier .keras | — | archive zip d'un modèle Keras : architecture (JSON), poids, configuration de compilation ; se recharge sous n'importe quel backend | P13 |
| fichier de verrouillage | *lock file* | fichier (`uv.lock`) qui fixe les versions exactes de toutes les dépendances, indirectes comprises | P02 |
| fichier objet | *object file* | fichier `.o` produit par la compilation d'un fichier source : du code machine dont certains symboles restent à relier | P14 |
| fine-tuning | — (affinage) | réentraîner un modèle pré-entraîné sur une nouvelle tâche, souvent avec un learning rate plus petit pour la backbone | PJ2 |
| fixture | — | fonction pytest qui prépare ce dont un test a besoin (`tmp_path`, `capsys`, `monkeypatch`) ; le test la reçoit en paramètre | P02 |
| FlashAttention | — | l'attention exacte calculée par tuiles en mémoire rapide, avec la softmax en ligne, sans écrire la matrice T × T : mémoire linéaire en T, moins d'accès à la mémoire principale (T. Dao et coll., 2022 ; versions 2, 3 et 4) | P17 |
| Flax, Optax | — | bibliothèques au-dessus de JAX : réseaux de neurones (API NNX) et optimiseurs | P13 |
| float16 | *half precision* | réel sur 2 octets, plus précis que bfloat16 mais de plage réduite (jusqu'à 65 504) | P07 |
| float32, float64 | *single, double precision* | réels sur 4 et 8 octets (environ 7 et 16 chiffres significatifs) ; float32 est le type par défaut de PyTorch | P07 |
| FLOP | *floating-point operation* | une opération en virgule flottante (une multiplication ou une addition) ; FLOP/s : par seconde (GFLOP/s, TFLOPS) | P09 |
| FlopCounterMode | — | outil de PyTorch (`torch.utils.flop_counter`) qui compte les FLOPs d'une passe ; il compte deux FLOPs par multiplication-addition | P15 |
| FMA | *fused multiply-add* | instruction qui calcule $a \times b + c$ en une fois (deux opérations) ; `FFMA` en float32 dans le SASS | P19 |
| fonction asynchrone | *async function* | fonction `async def`, exécutée dans la boucle d'événements ; elle rend la main seulement sur un `await` | P06 |
| fonction de fenêtre | *window function* | calcul SQL sur un groupe de lignes liées (`OVER (PARTITION BY …)`) qui garde toutes les lignes, contrairement à `GROUP BY` | P04 |
| fonction de répartition empirique | *empirical CDF* | pour un échantillon, la part de ses valeurs inférieures ou égales à x | P12 |
| fonction pure | *pure function* | fonction dont le résultat ne dépend que de ses arguments, sans effet de bord : ce que JAX dérive, compile et vectorise | P13 |
| forêt aléatoire | *random forest* | ensemble d'arbres de décision entraînés sur des tirages au hasard des exemples et des features ; prédit la classe majoritaire | P05 |
| fork, spawn, forkserver | *start methods* | façons de lancer un processus Python : copie de la mémoire du parent (`fork`), ou processus neuf qui reçoit tout par `pickle` (`spawn` ; `forkserver`, le défaut sous Linux depuis Python 3.14) | P08 |
| formateur | *formatter* | outil qui réécrit la mise en page du code selon un style fixe (`ruff format`) | P02 |
| forme dynamique | *dynamic shape* | dimension laissée libre dans un graphe exporté (`dynamic_shapes`), le plus souvent celle du batch | P11 |
| forme exec | *exec form* | commande écrite comme un tableau JSON (`CMD ["python", "app.py"]`), lancée sans shell intermédiaire | P03 |
| fournisseur d'exécution | *execution provider* | partie d'ONNX Runtime qui exécute le graphe sur un matériel : CPU, CUDA, TensorRT, OpenVINO… | P11 |
| FSDP | *Fully Sharded Data Parallel* | réalisation de ZeRO-3 dans PyTorch : chaque rang garde 1/N des paramètres, gradients et états, et reconstitue les poids de chaque couche avant de la calculer (`fully_shard`) | P10 |
| fuite de données | *data leakage* | information donnée au modèle à l'entraînement mais inconnue au moment de décider (en PJ1 : les modes de panne) ; score flatteur, modèle inutilisable | PJ1 |
| fusion (d'opérations) | *kernel fusion* | plusieurs opérations élément par élément calculées en une seule passe sur les données, sans écrire les résultats intermédiaires en mémoire ; ce que fait `torch.compile` | P09 |
| gabarit (de prompt) | *prompt template* | phrase à trou (« a photo of {}. ») qui transforme un nom de classe en texte pour un modèle image-texte | P18 |
| Garage | — | logiciel libre de stockage objet compatible S3, léger, pour l'auto-hébergement (installé sur la VM `services`) | P04 |
| garde (`torch.compile`) | *guard* | condition (forme, type, mode des entrées…) sous laquelle un graphe compilé reste valable ; une garde qui échoue provoque une recompilation | P09 |
| garde contre les NaN | *NaN guard* | test, à chaque pas, que la loss est finie (`math.isfinite`), qui arrête l'entraînement avec un message avant toute mise à jour | P08 |
| geler (une couche) | *freeze* | empêcher l'apprentissage de paramètres (`requires_grad_(False)`) : ils ne reçoivent plus de gradient | P07 |
| gestionnaire de contexte | *context manager* | objet utilisé avec `with`, qui agit à l'entrée et à la sortie du bloc (`open` ferme le fichier) ; `@asynccontextmanager` en fabrique un à partir d'une fonction à `yield` | P06 |
| GFLOP/s | *giga floating-point operations per second* | milliards d'opérations en virgule flottante par seconde ; un produit de matrices $n \times n$ en compte $2n^3$ | P07 |
| GHCR | *GitHub Container Registry* | le registre d'images de GitHub (`ghcr.io`) ; un nouveau paquet y est privé par défaut, et le rendre public est irréversible | P12 |
| GIL | *Global Interpreter Lock* | verrou de CPython qui ne laisse qu'un thread à la fois exécuter du code Python dans un processus ; d'où les workers pour utiliser plusieurs cœurs | P06 |
| GitHub Actions | — | système d'intégration continue de GitHub : des workflows YAML dans `.github/workflows/` | P02 |
| GitHub Release | — | page attachée à une étiquette git, avec des notes et des fichiers téléchargeables qui ne sont pas dans le dépôt | PJ3 |
| GitOps | — | déploiement tiré : un agent du cluster (Argo CD, Flux) applique les manifestes d'un dépôt git ; le dépôt fait foi, un retour arrière est un `git revert` | P12 |
| gloo | — | backend de communications collectives de Meta, pour les tenseurs de CPU, par TCP | P10 |
| `grad_fn` | — | attribut d'un tenseur qui désigne le nœud du graphe d'autograd de l'opération qui l'a créé (`MulBackward0`…) | P07 |
| `gradcheck` | — | `torch.autograd.gradcheck` : compare une passe arrière aux différences finies (entrées en float64) | P07 |
| `GradScaler` | — | `torch.amp.GradScaler` : multiplie la loss avant `backward()` (échelle de départ $2^{16}$), divise les gradients avant le pas, saute les pas qui débordent et ajuste l'échelle | P09 |
| Grafana | — | outil de tableaux de bord : des graphiques définis par des requêtes (PromQL) sur des sources de données | P12 |
| graine | *seed* | état de départ d'un générateur pseudo-aléatoire : la même graine redonne la même suite de nombres | P05 |
| graphe dynamique | *dynamic graph* | graphe de calcul reconstruit à chaque passe avant, en suivant le code réellement exécuté (`if` et boucles compris) | P07 |
| grille (de lancement) | *grid* | nombre de programmes (Triton) ou de blocs (CUDA) d'un lancement de kernel, par axe : `kernel[grid](...)`, `kernel<<<blocs, threads>>>(...)` | P19 |
| groupe de lignes | *row group* | tranche d'un fichier Parquet (environ un million de lignes avec PyArrow) dans laquelle chaque colonne forme un bloc, avec ses statistiques | P04 |
| groupe de processus | *process group* | les processus qui coopèrent dans un entraînement distribué ; `dist.init_process_group()` | P10 |
| groupe de threads | *thread pool* | ensemble de threads prêts à exécuter des tâches ; FastAPI y lance les endpoints écrits en `def` | P06 |
| GroupNorm | *group normalization* | normalisation de chaque exemple par groupes de canaux ; `GroupNorm(1, C)` est la layer norm d'une image (tous ses canaux et pixels) | P16 |
| handler | — | dans `logging`, l'objet qui décide où vont les messages (stderr, un fichier) | P02 |
| HARKing | *Hypothesizing After the Results are Known* | présenter comme une hypothèse de départ ce qu'on a trouvé en fouillant les résultats | P16 |
| HBM, SRAM (GPU) | *high-bandwidth memory*, *static RAM* | la mémoire principale d'un GPU (des dizaines de Go, centaines de Go/s ; GDDR6 sur la T4) et sa mémoire rapide intégrée aux multiprocesseurs (des Kio, bien plus rapide) | P17 |
| healthcheck | — | commande qui dit si un conteneur est en bonne santé ; Compose peut attendre qu'un service soit `healthy` | P03 |
| Helion | — | langage de kernels de PyTorch, de plus haut niveau que Triton, qui se compile en Triton et choisit seul ses tailles de tuiles (bêta en octobre 2025) | P19 |
| HMMA | — | instruction SASS des Tensor Cores : un petit produit de matrices en float16 (`HMMA.16816` : 16 × 8 × 16, à partir d'Ampere ; 16 × 8 × 8 sur Turing) | P19 |
| hook (PyTorch) | *hook* | fonction que PyTorch appelle pendant la passe avant ou arrière (sur un tenseur ou un module), pour observer ou modifier | P07 |
| hook git | *git hook* | script lancé automatiquement par git à un moment donné, par exemple avant un commit | P02 |
| HTTP | *HyperText Transfer Protocol* | protocole du web : une requête (méthode, chemin, en-têtes, corps) et une réponse (code de statut, en-têtes, corps) | P06 |
| Hugging Face | — | entreprise dont la plateforme en ligne héberge des modèles et des datasets (à des révisions figées), et qui publie des bibliothèques (Transformers, Accelerate) | P08 |
| Hugging Face Papers | — | pages des papiers d'arXiv sur huggingface.co/papers (modèles, datasets et démos liés, discussion), avec *Daily Papers* et *Trending Papers* | P15 |
| Hydra | — | bibliothèque de configuration (Meta) : composition de fichiers YAML en groupes, surcharges en ligne de commande, balayages | P05 |
| hyperviseur | *hypervisor* | logiciel qui partage le matériel d'un ordinateur entre plusieurs machines virtuelles (Proxmox VE, KVM) | P01 |
| hypothèse (d'une expérience) | *hypothesis* | affirmation vérifiable et chiffrée (« le warmup améliore la précision de validation d'au moins 1 point »), écrite avant les calculs | P16 |
| idempotent | *idempotent* | se dit d'une opération qui a le même effet faite une ou plusieurs fois (`GET`, `PUT`, `DELETE`), qu'un client peut donc renvoyer sans risque | P06 |
| image (Docker) | *image* | modèle en lecture seule d'un conteneur : une pile de couches et une configuration | P03 |
| image cloud | *cloud image* | disque virtuel où le système est déjà installé, configuré au premier démarrage par cloud-init | P01 |
| ImageNet | — | jeu de 1,2 million de photos en 1 000 catégories, sur lequel sont pré-entraînés la plupart des réseaux de vision ; ses conditions d'usage sont non commerciales | PJ2 |
| imagePullSecret | — | secret de Kubernetes qui contient les identifiants d'un registre privé ; un pod le cite pour tirer son image | PJ3 |
| index (base de données) | *index* | structure triée (un arbre B par défaut) qui trouve les lignes d'une valeur sans parcourir toute la table | P04 |
| indice de performance (OpenVINO) | *performance hint* | réglage qui dit à OpenVINO ce qu'on attend : `LATENCY` (chaque appel le plus vite possible) ou `THROUGHPUT` (le plus d'images par seconde, plusieurs appels servis à la fois) ; il choisit en conséquence threads et flux | P11 |
| inférence | *inference* | utilisation d'un modèle entraîné pour prédire sur de nouvelles entrées | P06 |
| inférence en flux | *streaming inference* | noter chaque événement d'un journal partagé (Kafka) au fil de l'eau, sans requête qui attend ni lot nocturne | P12 |
| inférence en ligne, par lots | *online, batch inference* | en ligne : une réponse à chaque requête, avec une faible latence ; par lots : un grand ensemble noté d'un coup, à un moment choisi | P06 |
| inference tensor | — | tenseur créé sous `torch.inference_mode()` : l'autograd refuse de le garder pour un calcul de gradient ; une copie (`.clone()`) hors de ce mode est un tenseur normal | P18 |
| `inference_mode` | — | contexte sans graphe d'autograd, plus strict que `no_grad` : ses tenseurs sont refusés plus tard par l'autograd | P07 |
| InfoNCE (NT-Xent) | *noise-contrastive estimation* | loss contrastive : une cross-entropy où chaque vue doit désigner sa jumelle parmi les autres vues du batch ; vaut ln(2N − 1) au départ | P18 |
| initialisation de He (Kaiming) | *He initialization* | poids tirés d'une loi normale de variance $2/n$, $n$ = nombre d'entrées (*fan_in*) ou de sorties (*fan_out*) d'un neurone ; adaptée aux ReLU | P15 |
| injection de pannes | *fault injection* | provoquer exprès une panne (requêtes en erreur, service arrêté) pour vérifier que la surveillance et la reprise la voient | P12 |
| int8 | — | entier sur 1 octet, de −128 à 127 ; type des modèles quantifiés | P07 |
| intégration continue | *continuous integration, CI* | installation, contrôles et tests relancés automatiquement à chaque modification poussée | P02 |
| intensité arithmétique | *arithmetic intensity* | FLOPs d'une opération divisés par les octets qu'elle doit au moins lire et écrire en mémoire | P09 |
| interblocage | *deadlock* | programme bloqué parce que des processus s'attendent mutuellement (une collective que certains rangs n'appellent pas) | P10 |
| interface réseau | *network interface* | carte réseau, réelle ou virtuelle, avec son nom (`eth0`) ; `GLOO_SOCKET_IFNAME` choisit celle de gloo | P10 |
| interpréteur de Triton | *Triton interpreter* | avec `TRITON_INTERPRET=1`, Triton exécute les kernels en Python et NumPy sur le CPU, programme après programme : exact mais des milliers de fois plus lent, pour les tests | P19 |
| intervalle de confiance bootstrap percentile | *percentile bootstrap confidence interval* | les quantiles 2,5 % et 97,5 % d'une statistique recalculée sur des rééchantillons tirés avec remise ; trop étroit sous une vingtaine de valeurs | P16 |
| intervalle de Student d'une différence appariée | *paired t confidence interval* | $\bar d \pm t_{n-1} s_d/\sqrt{n}$ sur les différences graine par graine ; suppose des différences à peu près normales ; préféré au bootstrap percentile avec peu de graines (avec cinq valeurs, le bootstrap ne couvre qu'environ 84 % au lieu de 95 %) | P16 |
| intervalle de Wilson | *Wilson score interval* | intervalle de confiance d'une proportion (un recall, par exemple), fiable même près de 0 ou de 1 ; `binomtest(k, n).proportion_ci(method="wilson")` | PJ1 |
| ISO 8601 | — | norme d'écriture des dates et heures : `2026-03-02T00:00:00.338Z` (`Z` : UTC) | P04 |
| jalon | *milestone* | étape d'un projet, avec un critère observable « fini quand » | PJ1 |
| jardin des sentiers qui bifurquent | *garden of forking paths* | la somme des petits choix faits après avoir vu les données (graine, epoch, métrique), qui fabrique des résultats sans tricherie consciente | P16 |
| JAX | — | bibliothèque de Google (2018) : NumPy plus des transformations de fonctions (`grad`, `jit`, `vmap`), compilée par XLA | P13 |
| jax.grad, jax.jit, jax.vmap | — | dériver une fonction à valeur scalaire ; la compiler pour des formes d'entrée ; l'appliquer à un lot le long d'un axe (`in_axes`) | P13 |
| jaxpr | — | la liste des opérations que JAX a notées en traçant une fonction (`jax.make_jaxpr`) | P13 |
| jeu d'instructions | *instruction set architecture, ISA* | liste des instructions qu'un processeur sait exécuter (AVX-512, AMX…) ; une bibliothèque n'utilise que celles du processeur, ou celles qu'on lui permet (`ONEDNN_MAX_CPU_ISA`) | P09 |
| jeu de données | *dataset* | ensemble de données rassemblées pour un usage (entraîner, évaluer, analyser) | P04 |
| jointure | *join* | opération qui relie les lignes de deux tables selon une condition ; interne (`JOIN`) ou externe gauche (`LEFT JOIN`) | P04 |
| joker | *wildcard* | caractère qui remplace d'autres caractères dans un nom : `*.csv` désigne tous les fichiers en `.csv` | P01 |
| jour de panne | *game day* | séance où l'on provoque exprès des pannes prévues et réversibles, pour vérifier les alertes, le runbook et le temps de réaction | PJ3 |
| journal (d'événements) | *log* | suite de lignes écrites par un système, une par événement, dans l'ordre, avec l'heure (le journal de tri de TriVision) | P04 |
| journal (systemd) | *journal* | messages des services, lus avec `journalctl` | P01 |
| journal structuré | *structured log* | un événement par ligne, au format JSON, avec un identifiant de requête ; un outil de collecte peut le filtrer | P12 |
| JSON | *JavaScript Object Notation* | format texte de données structurées (objets, listes, nombres, chaînes, `true`, `false`, `null`) ; le corps des requêtes d'une API web | P06 |
| k plus proches voisins pondérés | *weighted k-NN* | les k exemples étiquetés les plus proches au cosinus votent avec le poids exp(cos/τ) (k = 20, τ = 0,07 chez DINO) ; rien à entraîner | P18 |
| k3s | — | distribution légère de Kubernetes en un seul programme, pour les petits serveurs (homelab, périphérie de réseau) | P12 |
| kata | — | fonction à écrire d'après son contrat, vérifiée par des tests automatiques (le mot vient des arts martiaux) | P00 |
| Keras 3 | — | bibliothèque de haut niveau (couches, modèles, `fit`) qui calcule sur JAX, TensorFlow ou PyTorch ; `tf.keras` depuis TensorFlow 2.16 | P13 |
| kernel (GPU) | *kernel* | fonction qui s'exécute sur le GPU, en parallèle sur des milliers de cœurs ; chaque opération PyTorch en lance un ou plusieurs | P09 |
| kernel élément par élément | *elementwise, pointwise kernel* | kernel dont chaque sortie ne dépend que des entrées à la même position (addition, GELU) | P19 |
| kubeconfig | — | fichier (`~/.kube/config`) qui dit à `kubectl` où joindre le cluster et avec quels droits ; un secret | P12 |
| kubectl | — | outil en ligne de commande qui parle à l'API de Kubernetes (`apply`, `get`, `describe`, `logs`, `rollout`) | P12 |
| Kubernetes (k8s) | — | orchestrateur de conteneurs : on décrit l'état voulu dans des manifestes, ses contrôleurs le maintiennent sur plusieurs machines | P12 |
| KV cache | *key-value cache* | les clés et valeurs de chaque couche pour les tokens déjà traités, gardées pendant la génération ; 2 × couches × têtes de clés × taille de tête × tokens × octets | P17 |
| L-BFGS | *limited-memory BFGS* | algorithme d'optimisation qui estime la courbure à partir des derniers gradients ; rapide sur un problème convexe de taille moyenne (`torch.optim.LBFGS`) | P18 |
| label smoothing | *label smoothing* | cible adoucie $(1-\varepsilon)\,\text{one-hot} + \varepsilon/K$ (convention de PyTorch) au lieu du one-hot : le modèle n'est plus récompensé pour une confiance infinie | P15 |
| latence | *latency* | temps entre l'envoi d'une requête et la réception de sa réponse ; on la décrit par ses percentiles (p50, p95, p99) | P06 |
| latence d'un message | *latency* | délai fixe d'un envoi, même minuscule ; temps d'un message $t \approx \alpha + M/\beta$ ($\alpha$ la latence, $\beta$ la bande passante) | P10 |
| LayerNorm | *layer normalization* | normalisation de chaque exemple seul, sur ses propres valeurs (sans statistiques de batch) ; celle des transformers (P17) | P09 |
| layout `src/` | *src layout* | rangement du paquet dans `src/` : il n'est importable qu'une fois le projet installé, comme chez un utilisateur | P02 |
| lecture en trois passes | *three-pass method* | méthode de lecture d'un papier (Keshav) : survol de 10 minutes, lecture d'une heure, puis reconstruction du travail | P15 |
| licence | *license* | texte qui dit ce qu'on a le droit de faire d'une œuvre (code, données) ; sans licence, rien n'est autorisé | P08 |
| licence MIT | *MIT license* | licence permissive : tout usage, à condition de garder la mention de copyright et le texte de la licence | P08 |
| lifespan | *lifespan* | fonction d'une application FastAPI exécutée au démarrage (avant le `yield`) et à l'arrêt (après) ; on y charge le modèle | P06 |
| Liger Kernel | — | bibliothèque de kernels Triton pour entraîner des LLM (LinkedIn, 2024) : normalisations, RoPE, cross-entropy fusionnée à la dernière couche | P19 |
| Lightning | *PyTorch Lightning* | bibliothèque qui range modèle et pas d'entraînement dans un `LightningModule` ; son `Trainer` fait la boucle et le distribué (`strategy="ddp"`) | P10 |
| ligne de cache | *cache line* | bloc de mémoire (64 octets) que le processeur charge d'un coup ; lire la mémoire dans l'ordre utilise tout le bloc | P07 |
| lignée (d'un modèle) | *lineage* | d'où vient une version : les fichiers, commits, runs et données qui l'ont produite, avec leurs empreintes | PJ3 |
| linter | — | outil qui lit le code sans l'exécuter et signale les erreurs probables (`ruff check`) | P02 |
| Lion | *EvoLved Sign Momentum* | optimiseur (Chen et coll., 2023) qui fait un pas de même taille sur chaque poids, dans la direction du signe d'un mélange du gradient et d'un moment ; un seul état par poids | P16 |
| Literal | — | type de `typing` qui énumère les seules valeurs permises (`Literal["A", "B", "C"]`) ; pydantic refuse toute autre valeur | P06 |
| LiteRT | *Lite Runtime* | nom, depuis 2024, de TensorFlow Lite : le runtime de Google pour téléphones et cartes embarquées (fichiers `.tflite`) | P13 |
| liveness, readiness | *liveness, readiness* | vivacité (le processus répond-il ? sinon, redémarrage) et disponibilité (est-il prêt à servir ? sinon, pas de trafic) | P06 |
| livraison continue | *continuous delivery, CD* | chaque modification validée produit un artefact prêt à déployer ; déployé sans intervention : déploiement continu | P12 |
| localhost | — | nom de l'adresse `127.0.0.1`, qui désigne la machine elle-même | P01 |
| locust | — | outil libre de test de charge en Python : des utilisateurs simulés exécutent en boucle les tâches d'un `locustfile.py` | P06 |
| logger | — | objet de `logging` qui produit les messages d'un module, avec un niveau (`DEBUG` à `CRITICAL`) | P02 |
| loi d'Amdahl | *Amdahl's law* | accélérer une partie d'un programme ne réduit que **sa** part du temps : ce qui n'est pas accéléré borne le gain | P09 |
| loi d'échelle | *scaling law* | la loss d'un modèle de langue en loi de puissance des paramètres, des tokens et du calcul (Kaplan et coll., 2020) : une droite en échelles log-log | P17 |
| loi de Little | *Little's law* | dans un système stable, requêtes en cours = débit × latence moyenne (L = λW) | P06 |
| loss d'équilibrage (MoE) | *load-balancing loss* | E × Σ f_e P_e (Switch Transformer) : f_e la part des choix de l'expert e, P_e sa probabilité moyenne ; vaut k si tout est uniforme | P17 |
| loss initiale attendue | *expected initial loss* | loss d'un classifieur qui vient d'être créé : $\ln C$ pour $C$ classes, ou l'entropie des classes si le biais final vaut $\ln p_k$ | P08 |
| LXC | *Linux Containers* | conteneur qui imite un système Linux complet, proposé par Proxmox | P01 |
| machine interruptible | *spot, preemptible instance* | machine louée moins chère, que le fournisseur peut reprendre à tout moment ; exige des checkpoints | P08 |
| machine virtuelle (VM) | *virtual machine* | ordinateur simulé par un hyperviseur, avec son propre noyau et son propre système | P01 |
| MAE | *masked autoencoder* | auto-encodeur masqué (Meta, 2022) : 75 % des patchs cachés, l'encodeur ne voit que les visibles, un petit décodeur reconstruit les pixels des cachés | P18 |
| maintenance prédictive | *predictive maintenance* | intervenir sur une machine avant la panne, quand ses mesures l'annoncent (et non après la panne, ni à date fixe) | PJ1 |
| malédiction du vainqueur | *winner's curse* | le meilleur de N essais bruités surestime son vrai score, parce qu'il a eu en partie de la chance | P05 |
| manifeste (d'un modèle) | *manifest* | carte d'identité d'une version du modèle : empreinte et taille de chaque fichier livré, lignée, mesures, budget appliqué, verdict | PJ3 |
| manifeste (Kubernetes) | *manifest* | fichier YAML qui décrit un objet de Kubernetes (Deployment, Service…) dans son état voulu | P12 |
| mantisse, exposant | *significand, exponent* | les deux parties d'un réel en virgule flottante : les chiffres gardés (la précision) et la puissance de 2 (la plage) | P07 |
| mask token | — | vecteur appris, le même pour toutes les positions cachées, que le décodeur de MAE reçoit à la place d'un patch masqué | P18 |
| masque (Triton) | *mask* | bloc de booléens passé à `tl.load` et `tl.store` : seules les places à `True` sont lues ou écrites ; `other` remplit les autres au chargement | P19 |
| masque de remplissage | *padding mask* | tenseur de booléens de la forme d'un batch rempli : vrai sur les positions réelles, faux sur le remplissage | P08 |
| matrice | *matrix* | dans GitHub Actions, le même job lancé avec plusieurs valeurs (plusieurs versions de Python) | P02 |
| mélange d'experts (MoE) | *mixture of experts* | bloc où un routeur envoie chaque token vers k MLP (experts) sur E : beaucoup de paramètres, peu de calcul par token | P17 |
| mémoire épinglée | *pinned memory, page-locked memory* | mémoire que le système ne déplace jamais ; accélère la copie vers un GPU (`pin_memory=True`), inutile sans GPU | P08 |
| mémoire globale | *global memory* | la mémoire principale d'un GPU (16 Go de GDDR6 à 320 Go/s sur une T4), où vivent les tenseurs | P19 |
| mémoire partagée | *shared memory* | petite mémoire rapide d'un SM (jusqu'à 64 Ko sur une T4), partagée par les threads d'un bloc ; `__shared__` en CUDA | P19 |
| menteur constant | *constant liar* | stratégie de TPE qui compte comme mauvais les essais encore en cours, pour que des essais parallèles n'explorent pas tous le même coin (active par défaut depuis Optuna 5) | P05 |
| merge | — | fusion de deux branches par un commit de fusion ; l'histoire réelle est conservée | P02 |
| mesures appariées | *paired measurements* | deux mesures liées (ici : la même graine pour deux recettes) ; on analyse leurs différences, qui retirent la variation commune | P16 |
| méthode RED | *Rate, Errors, Duration* | les trois signaux d'un service : débit, erreurs, durée des requêtes | P12 |
| méthode statique | *static method* | méthode marquée `@staticmethod`, qui ne reçoit pas `self` et s'appelle sur la classe elle-même | P07 |
| métrique métier | *business metric* | mesure qui traduit l'objectif réel (un coût, un gain) ; c'est elle qui juge le modèle, les métriques techniques aident à le comprendre | PJ1 |
| métrique principale | *primary metric* | l'unique nombre, choisi avant l'expérience, qui tranche ; les autres mesures sont secondaires | P16 |
| MFU | *Model FLOPs Utilization* | FLOPs utiles du modèle par seconde, divisés par le plafond de calcul du matériel ; 46,2 % annoncés pour PaLM en 2022 | P09 |
| micro-batch | *micro-batch* | morceau d'un batch traité seul (passe avant et arrière) quand le batch entier ne tient pas en mémoire ; sa loss est pondérée par sa taille sur celle du batch | P09 |
| middleware | — | couche de code qui examine chaque requête avant l'application (et chaque réponse après) ; celui de MLflow vérifie l'en-tête `Host` | P05 |
| Mio, Gio | *mebibyte, gibibyte* | $2^{20}$ et $2^{30}$ octets (1 Mio ≈ 1,05 Mo) ; PyTorch et `nvidia-smi` comptent la mémoire ainsi (MiB, GiB) | P09 |
| mise à jour progressive | *rolling update* | remplacer les copies d'un service une à une, chacune ne recevant du trafic qu'une fois prête | P12 |
| mise à l'échelle de la loss | *loss scaling* | multiplier la loss par un grand facteur avant `backward()` pour que les petits gradients ne s'annulent pas en float16, puis diviser les gradients avant le pas | P09 |
| mixup | — | augmentation qui entraîne sur $\lambda x_i + (1-\lambda)x_j$ avec la cible mélangée de la même façon, $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$ (Zhang et coll., 2018) | P15 |
| MKL | *Math Kernel Library* | bibliothèque de calcul d'Intel (BLAS et plus) utilisée par PyTorch sur les processeurs x86 | P07 |
| MLflow | — | logiciel libre de suivi d'expériences et de gestion de modèles (runs, paramètres, métriques, artefacts, registre) | P05 |
| MLOps | — | ensemble des pratiques qui mettent le ML en production de façon fiable : suivi d'expériences, registre, déploiement, surveillance | P05 |
| mode brouillon (JPEG) | *draft mode* | décodage d'un JPEG directement à 1/2, 1/4 ou 1/8 de sa taille (`Image.draft` de Pillow) : bien plus rapide que de décoder puis réduire | P09 |
| mode paresseux | *lazy mode* | en Polars, construction d'un plan de requête exécuté seulement par `collect()`, après optimisation | P04 |
| mode strict (pydantic) | *strict mode* | validation sans conversion : `"3"` et `true` sont refusés pour un nombre (`Field(strict=True)`) ; par défaut pydantic convertit (mode souple) | P06 |
| model card | — (fiche du modèle) | document court versionné avec le modèle : usage prévu et exclu, données, performances globales et par sous-groupe, limites (Mitchell et al., 2019) | PJ1 |
| modèle (de VM) | *template* | VM figée qui sert de point de départ ; on la clone, on ne la démarre plus | P01 |
| modèle à accès contrôlé | *gated model* | modèle du Hub dont le téléchargement demande un compte et l'acceptation de sa licence (DINOv3, SAM 3) | P18 |
| modèle de fondation | *foundation model* | grand modèle entraîné une fois sur des données vastes, sans tâche précise, et réutilisé pour beaucoup de tâches (DINOv2, CLIP, SigLIP 2, les LLM) | P18 |
| modèle journalisé | *logged model* | modèle sauvegardé avec un run MLflow, rechargeable par `runs:/<run_id>/model` ; à ne pas confondre avec un modèle inscrit au registre (*registered model*) | P05 |
| modèle séquentiel, fonctionnel (Keras) | *Sequential, functional model* | une pile de couches ; un graphe d'appels de couches sur des tenseurs symboliques (`keras.Input`, puis `keras.Model(inputs, outputs)`) | P13 |
| module d'extension | *extension module* | fichier `.so` compilé que Python importe comme un module (suffixe `.cpython-313-x86_64-linux-gnu.so`) | P14 |
| moindre privilège | *least privilege* | règle qui ne donne à chaque programme que les droits dont il a besoin (une clé Garage limitée au bucket de MLflow) | P05 |
| `mon_travail/` | — | le seul dossier où l'apprenant écrit ; Claude n'y écrit jamais | P00 |
| monter (un disque) | *to mount* | rattacher un disque à un dossier (`/data`) ; `/etc/fstab` liste les montages du démarrage | P01 |
| moteur en flux | *streaming engine* | exécution qui fait passer les données par morceaux, pour traiter plus gros que la mémoire ; par défaut dans Polars 2 | P04 |
| moteur TensorRT | *TensorRT engine* | modèle compilé par TensorRT pour un modèle de GPU et une version de TensorRT précis ; il ne se transporte pas | P11 |
| moyenne mobile exponentielle | *exponential moving average, EMA* | moyenne où chaque nouvelle valeur compte pour une part fixe ($1 - \beta$), les anciennes pour le reste | P08 |
| MPI | *Message Passing Interface* | norme des communications entre processus du calcul scientifique (1994), d'où viennent les communications collectives | P10 |
| multi-crop | — | dans DINO, deux grandes vues et plusieurs petites par image ; le professeur ne voit que les grandes, l'élève toutes | P18 |
| multiplication-addition | *multiply-add, MAC* | une multiplication suivie d'une addition, l'unité des « FLOPs » du papier ResNet ; un compteur de FLOPs en compte deux | P15 |
| multiprocesseur (SM) | *streaming multiprocessor* | unité d'un GPU qui exécute des blocs de threads : cœurs de calcul, Tensor Cores, registres, mémoire partagée ; 40 sur une T4 | P19 |
| Muon | — | optimiseur (K. Jordan, 2024) qui orthogonalise le momentum de chaque matrice de poids par des itérations de Newton-Schulz ; `torch.optim.Muon`, matrices seulement | P16 |
| mutant | *mutant* | copie du code avec un petit bug volontaire ; un bon jeu de tests doit échouer sur chaque mutant (*mutation testing*) | P02 |
| NaN | *Not a Number* | valeur flottante « pas un nombre » (`0/0`, `inf - inf`) ; elle contamine tous les calculs qui la touchent | P08 |
| NAT | *Network Address Translation* | traduction par la box des adresses privées en son adresse publique ; bloque les connexions entrantes non demandées | P01 |
| NCCL | *NVIDIA Collective Communications Library* | backend de communications collectives pour les GPU NVIDIA (NVLink, PCIe, réseau) | P10 |
| niveau x86-64 | *x86-64 microarchitecture level* | palier commun à Intel et AMD : v2 (SSE4.2), v3 (AVX2), v4 (AVX-512) | P01 |
| `nn.ModuleList` | — | liste de sous-modules **enregistrés** (une liste Python ne l'est pas : ses paramètres seraient invisibles) | P07 |
| `nn.Parameter` | — | tenseur qui demande un gradient et qu'un module enregistre comme paramètre : ce que l'optimiseur met à jour | P07 |
| `no_grad` | — | contexte dans lequel aucune opération n'est enregistrée par l'autograd : moins de mémoire, pas de passe arrière | P07 |
| normalisation min-max | *min-max scaling* | transformation linéaire qui ramène des valeurs entre 0 et 1 : $(v - \min) / (\max - \min)$ | P00 |
| norme des gradients | *gradient norm* | longueur du vecteur de tous les gradients réunis ; journalisée pour voir explosions et disparitions (`clip_grad_norm_` la rend) | P08 |
| noyau | *kernel* | cœur du système d'exploitation, qui gère le matériel | P01 |
| noyau de calcul | *kernel* | fonction compilée qui exécute une opération (une addition, un produit de matrices) sur le processeur ou le GPU ; rien à voir avec le noyau du système d'exploitation | P07 |
| Nsight Compute, Nsight Systems | `ncu`, `nsys` | profileurs de NVIDIA : un kernel en détail (occupation, bande passante, débit) ; la chronologie de tout un programme | P19 |
| NuGet | — | le dépôt de paquets de l'écosystème .NET ; Microsoft y publie aussi la bibliothèque C++ d'ONNX Runtime | P14 |
| `NULL` | — | la valeur manquante du SQL ; toute comparaison avec elle vaut « inconnu » (`IS NULL` pour la tester) | P04 |
| NVIDIA Container Toolkit | — | logiciel installé sur l'hôte qui donne aux conteneurs l'accès au GPU (`docker run --gpus all`) | P03 |
| NVLink | — | liaison rapide de NVIDIA entre les GPU d'un même serveur, bien plus rapide que le PCIe | P10 |
| nœud | *node* | une machine d'un entraînement distribué ; `torchrun --nnodes`, `--node-rank` | P10 |
| nœud (Kubernetes) | *node* | une machine du cluster ; le serveur porte le plan de contrôle (API, état, ordonnanceur), un agent fait tourner des pods | P12 |
| occupation (d'un SM) | *occupancy* | nombre de warps actifs sur un SM divisé par le maximum (32 sur Turing) ; limitée par les registres, la mémoire partagée et le nombre de blocs | P19 |
| OLTP, OLAP | *online transaction / analytical processing* | usage transactionnel (beaucoup de petites écritures, base en lignes) ou analytique (grosses lectures, base en colonnes) | P04 |
| OmegaConf | — | bibliothèque de configurations hiérarchiques utilisée par Hydra (`DictConfig`, interpolations `${…}`) | P05 |
| oneDNN | *oneAPI Deep Neural Network Library* | bibliothèque d'Intel qu'utilise PyTorch sur CPU pour les convolutions et les produits en types courts | P07 |
| ONNX | *Open Neural Network Exchange* | format ouvert de modèles : un graphe d'opérateurs standard, versionnés par un opset, et les poids (protobuf, 2 Go au plus par fichier) | P11 |
| ONNX Runtime | — | moteur d'inférence de Microsoft pour les fichiers ONNX : `InferenceSession`, optimisations de graphe, fournisseurs d'exécution, outils de quantification | P11 |
| OOM kill | *out of memory kill* | arrêt d'un processus par le noyau quand il dépasse sa limite de mémoire (code de sortie 137) | P03 |
| OpenAPI | — | norme de description d'une API en JSON (routes, schémas, contraintes) ; FastAPI la publie à `/openapi.json` et en tire `/docs` | P06 |
| OpenReview | — | plateforme de relecture d'ICLR et d'autres conférences, où relectures, réponses des auteurs et décisions sont publiques | P15 |
| OpenVINO | — | moteur d'inférence d'Intel (CPU, GPU intégrés, NPU) qui lit et compile les modèles ONNX ; en bfloat16 par défaut sur un processeur qui l'a | P11 |
| opération en place | *in-place operation* | opération qui modifie un tenseur au lieu d'en créer un (`add_`, `x /= 2`, `x[m] = 0`) | P07 |
| opset | *operator set* | version de la liste des opérateurs ONNX qu'utilise un fichier | P11 |
| optimisation bayésienne | *Bayesian optimization* | recherche d'hyperparamètres qui choisit le prochain essai d'après les résultats des essais passés (TPE en est une) | P05 |
| Optuna | — | bibliothèque Python d'optimisation d'hyperparamètres : études, essais, échantillonneurs (TPE), élagueurs | P05 |
| oracle | *oracle* | implémentation de confiance (NumPy, scikit-learn, PyTorch…) à laquelle un test compare le résultat d'un code | P00 |
| orchestrateur | *orchestrator* | programme qui lance et surveille des conteneurs (Docker Compose, Kubernetes) ; Kubernetes les redémarre et répartit le trafic selon leur santé | P06 |
| ordre par colonnes, par lignes | *column-major, row-major order* | rangement en mémoire d'une matrice colonne après colonne (Eigen, Fortran) ou ligne après ligne (l'ordre C de NumPy et PyTorch) | P14 |
| padding (remplissage) | *padding* | valeurs ajoutées après la fin des séquences courtes pour former un tenseur rectangulaire ; un masque dit lesquelles ignorer | P08 |
| paire positive, paire négative | *positive, negative pair* | deux vues de la même image (positive), ou une vue et la vue d'une autre image (négative) | P18 |
| pandera | — | bibliothèque Python de validation : un schéma de colonnes, de types et de règles, vérifié sur un `DataFrame` | P04 |
| Papers with Code | — | site qui reliait papiers, code et classements par tâche ; fermé par Meta en juillet 2025, son adresse mène aux *Trending Papers* de Hugging Face | P15 |
| paquet installable | *installable package* | projet qui déclare dans `pyproject.toml` comment l'installer ; une fois installé, il s'importe de partout | P02 |
| parallélisme de données | *data parallelism* | chaque processus garde une copie complète du modèle et traite une part de chaque batch ; on fait la moyenne des gradients | P10 |
| parallélisme de tenseurs | *tensor parallelism* | les matrices de chaque couche sont coupées entre plusieurs GPU, qui échangent des résultats dans chaque couche | P10 |
| parallélisme en pipeline | *pipeline parallelism* | les couches du modèle sont réparties entre plusieurs GPU, que des micro-batches traversent à la file | P10 |
| paramètre de chemin | *path parameter* | partie variable d'un chemin d'URL, déclarée entre accolades (`/known/{word}`) et passée en argument à l'endpoint | P06 |
| paramètre, métrique, tag (MLflow) | *param, metric, tag* | un réglage écrit une fois ; un nombre mesuré, éventuellement par étape ; une étiquette libre | P05 |
| paramètres actifs | *active parameters* | les paramètres qu'un token utilise dans un MoE (attention, k experts) ; ils fixent le calcul par token, alors que tous restent en mémoire | P17 |
| parcimonie | *sparsity* | part des poids nuls d'un modèle ; la parcimonie 2:4 (deux poids nuls sur quatre consécutifs) est accélérée par les GPU NVIDIA depuis Ampere | P11 |
| pare-feu | *firewall* | filtre des connexions entrantes ; `ufw` sur Ubuntu | P01 |
| Parquet | *Apache Parquet* | format de fichier en colonnes, encodé, compressé, avec schéma et statistiques ; standard des lacs de données | P04 |
| pas (tenseur) | *stride* | pour chaque dimension, nombre d'éléments du stockage à sauter pour avancer de 1 (`stride()`) | P07 |
| passage à l'échelle faible, fort | *weak, strong scaling* | faible : chaque processus garde son batch, le batch effectif grandit ; fort : le batch effectif reste fixe | P10 |
| passerelle | *gateway* | machine qui relie le réseau local à Internet (la box) | P01 |
| patch | — | carré de p × p pixels d'une image, mis à plat en un vecteur de p·p·C valeurs, puis projeté en un token par un ViT | P18 |
| PATH | — | variable d'environnement qui liste les dossiers où le shell cherche les programmes | P01 |
| PEP | *Python Enhancement Proposal* | document qui propose et décrit une évolution de Python (PEP 703, PEP 779 : Python sans GIL) | P06 |
| Perfetto | — | visualiseur de traces qui tourne dans le navigateur (ui.perfetto.dev), sans envoyer la trace ; il lit les traces JSON de `torch.profiler` | P09 |
| perplexité | *perplexity* | e^L, L la cross-entropy moyenne par token en nats ; ne se compare qu'entre modèles de même tokenizer | P17 |
| pic de loss | *loss spike* | un pas où la loss (ou la norme du gradient) bondit loin au-dessus de son niveau récent ; souvent repéré par rapport à la médiane des pas précédents | P16 |
| pickle | — | format de sérialisation de Python, qui contient des instructions de reconstruction : charger un pickle peut exécuter du code | P06 |
| pipe | — | symbole `|` qui envoie la sortie d'une commande à l'entrée de la suivante | P01 |
| plan d'exécution | *query plan* | la façon dont une base exécute une requête (parcours complet, index…), choisie par le planificateur | P04 |
| planning du learning rate | *learning rate scheduler* | objet qui change le learning rate au fil des epochs (`CosineAnnealingLR`, `MultiStepLR`…) ; `scheduler.step()` une fois par epoch | P08 |
| pod | — | la plus petite unité lancée par Kubernetes : un ou quelques conteneurs qui partagent une adresse ; jetable | P12 |
| poids liés | *weight tying* | un même paramètre utilisé par deux couches (l'embedding d'entrée et la sortie d'un modèle de langage) ; compté une fois | P07 |
| poids maîtres | *master weights* | copie en float32 des paramètres, mise à jour par l'optimiseur pendant un entraînement en précision mixte | P09 |
| poignée (hook) | *handle* | objet rendu par `register_…_hook`, dont `remove()` retire le hook | P07 |
| point d'équilibre (roofline) | *ridge point, machine balance* | plafond de calcul divisé par la bande passante, en FLOP par octet : en dessous, une opération est limitée par la mémoire | P09 |
| point zéro | *zero point* | dans une quantification affine, l'entier qui représente le réel 0 : $q = \text{arrondi}(x/s) + z$ | P07 |
| pointeur intelligent | *smart pointer* | objet C++ qui possède un objet alloué et le détruit lui-même : `std::unique_ptr` (un propriétaire), `std::shared_ptr` (plusieurs) | P14 |
| Polars | — | bibliothèque de `DataFrame` écrite en Rust, sur Arrow, multicœur, avec un mode paresseux | P04 |
| pont réseau | *bridge* | commutateur virtuel (`vmbr0`) qui relie les VM au réseau physique | P01 |
| port | *port* | numéro (1 à 65535) qui désigne un service sur une machine : 22 pour SSH, 8006 pour Proxmox | P01 |
| porte de mise en production | *release gate* | contrôle automatique qui laisse passer une version, ou l'arrête, selon des règles écrites d'avance | PJ3 |
| PostgreSQL | — | système de gestion de base de données relationnel en mode client-serveur (port 5432), avec transactions et contraintes | P04 |
| postmortem | *postmortem, incident review* | récit d'un incident (impact, chronologie, causes, actions), écrit sans chercher de coupable | PJ3 |
| pre-commit | — | outil qui lance des contrôles (ruff, espaces, YAML) avant chaque commit, et refuse le commit s'ils échouent | P02 |
| pré-normalisation | *pre-norm* | la normalisation au début de chaque branche d'un bloc (x + f(Norm(x))) : le chemin résiduel n'en traverse aucune | P17 |
| précision mixte | *mixed precision* | calculs en float16 ou bfloat16 pour la vitesse, poids maîtres et accumulations en float32 pour la justesse | P07 |
| prédicat (GPU) | *predicate* | registre booléen qui conditionne une instruction (`@!P0 LDG…` ne s'exécute que si `P0` est faux) ; c'est ce que devient un masque de Triton | P19 |
| prefill | — | le premier appel d'une génération : tout le prompt en une passe, qui remplit le KV cache | P17 |
| préprocesseur | *preprocessor* | première passe de la compilation : `#include` recopie un fichier, `#pragma once` empêche de le recopier deux fois | P14 |
| prépublication | *preprint* | papier mis en ligne par ses auteurs avant (ou sans) relecture, sur arXiv en général | P15 |
| processus | *process* | programme en cours d'exécution, identifié par son PID | P01 |
| profileur | *profiler* | outil qui enregistre le début et la durée de chaque opération d'un programme ; celui de PyTorch est `torch.profiler` | P09 |
| programme (Triton) | *program* | une exécution d'un kernel Triton, qui traite un bloc de valeurs ; `tl.program_id(axis)` donne son numéro | P19 |
| Prometheus | — | base de données de métriques : lit régulièrement la page `/metrics` des cibles (*scrape*), garde les séries, évalue les règles d'alerte | P12 |
| promotion (d'un modèle) | *promotion* | passage d'une version du registre au statut de modèle servi (alias `champion`) ; en PJ1, par un script qui vérifie des règles | PJ1 |
| promotion de type | *type promotion* | règle qui fixe le type du résultat quand deux types se rencontrent (`int64 + float16` → float16) | P07 |
| PromQL | — | langage de requêtes de Prometheus (`rate`, `sum by`, `histogram_quantile`) | P12 |
| protobuf | *Protocol Buffers* | format binaire de Google pour enregistrer des données structurées ; celui des fichiers ONNX, limité à 2 Go par fichier | P11 |
| protocole écrit d'avance | *pre-registration* | document daté qui fixe, avant les calculs, la question, la métrique, la ligne de base, les graines et la règle de décision d'une expérience | P16 |
| prototype (DINO) | — | une des K sorties de la tête de DINO ; le professeur et l'élève en font une distribution, que la loss compare | P18 |
| PSI | *Population Stability Index* | indice de stabilité : Σ (q − p) ln(q/p) sur les intervalles des quantiles de la référence ; sous 0,1 stable, au-dessus de 0,25 dérive nette | P12 |
| PTQ | *post-training quantization* | quantification d'un modèle déjà entraîné, sans réentraînement, dynamique ou statique | P11 |
| PTX | *Parallel Thread Execution* | l'assembleur virtuel des GPU NVIDIA ; `ptxas` le traduit en SASS pour un GPU donné | P19 |
| ptxas | — | l'assembleur de NVIDIA, de PTX vers SASS ; `ptxas -v` donne les registres par thread, les déversements et la mémoire partagée | P19 |
| publier un port | *publish a port* | relier un port de l'hôte à un port d'un conteneur (`-p 127.0.0.1:8000:8000`) | P03 |
| pull request | *PR, merge request* | page GitHub qui propose de fusionner une branche : modifications, CI, commentaires et approbation | P02 |
| pybind11 | — | bibliothèque d'en-têtes qui expose des fonctions et des classes C++ à Python (`PYBIND11_MODULE`, `m.def`, `py::array_t`) | P14 |
| pydantic | — | bibliothèque Python de validation de données à partir de classes annotées (`BaseModel`, `Field`) | P06 |
| `pyproject.toml` | — | fichier standard de configuration d'un projet Python : nom, dépendances, commande fournie, réglages des outils | P02 |
| PYTHONHASHSEED | — | variable d'environnement qui fixe la graine de `hash()` des chaînes, lue au démarrage de Python ; elle fixe l'ordre des `set` | P05 |
| pytree | — | structure imbriquée (dictionnaire, liste, tuple) de tableaux, acceptée par les transformations de JAX ; `jax.tree.map` agit sur chaque tableau | P13 |
| QAT | *quantization-aware training* | réentraînement avec une fausse quantification dans le `forward` et l'estimateur straight-through dans le `backward` | P11 |
| QDQ (format) | *QuantizeLinear, DequantizeLinear* | notation d'une quantification dans un graphe ONNX : une paire `QuantizeLinear` → `DequantizeLinear` devant chaque tenseur quantifié | P11 |
| QK-Norm | — | une RMSNorm sur les requêtes et les clés de chaque tête avant le produit scalaire, pour la stabilité (Qwen3, Gemma 3) | P17 |
| quantification | *quantization* | représenter des réels par des entiers (int8) et une échelle : $q = \text{arrondi}(x / s)$, $\hat{x} = q s$ | P07 |
| quantification de la plage dynamique, entière (LiteRT) | *dynamic range, full integer quantization* | poids en int8 et calculs en float, sans données ; ou poids et activations en int8, calibrés sur un jeu représentatif | P13 |
| quantification dynamique, statique | *dynamic, static quantization* | dynamique : la plage des activations est mesurée à chaque appel ; statique : elle est calibrée une fois, puis figée | P11 |
| quantification par tenseur, par canal | *per-tensor, per-channel quantization* | une seule échelle pour tout le tenseur, ou une échelle par canal de sortie d'un poids | P11 |
| quantification symétrique, asymétrique | *symmetric, asymmetric quantization* | symétrique : point zéro 0 et $s = \max|x| / 127$ ; asymétrique : point zéro quelconque, pour une plage décalée | P11 |
| quantile, centile | *quantile, percentile* | valeur sous laquelle se trouve une proportion donnée des observations ; le p95 (95ᵉ centile) laisse 95 % des valeurs en dessous | P04 |
| queue de latence | *tail latency* | les latences les plus longues d'un service (au-delà du p95, du p99), celles que vivent les clients malchanceux | P06 |
| raccourci (ResNet) | *shortcut* | chemin qui ajoute l'entrée d'un bloc à sa sortie ; option A : identité complétée de zéros ; B : projection 1×1 quand la forme change ; C : projections partout | P15 |
| RAII | *Resource Acquisition Is Initialization* | règle du C++ : une ressource est prise par le constructeur d'un objet et rendue par son destructeur, à la fin de son bloc | P14 |
| rang | *rank* | numéro d'un processus dans le groupe, de 0 à N − 1 ; le rang 0 affiche, évalue, sauvegarde | P10 |
| rang local | *local rank* | numéro d'un processus sur sa machine, à partir de 0 ; choisit son GPU | P10 |
| range test (du learning rate) | *LR range test, LR finder* | court entraînement où le learning rate grandit à chaque batch ; on part environ dix fois sous le minimum de la loss lissée (L. N. Smith) | P08 |
| rapport technique | *technical report* | document court et structuré (résumé, question, protocole, dispositif, résultats, analyse, limites, reproduction) qui rend compte d'une expérience | P16 |
| RBAC | *role-based access control* | contrôle d'accès de Kubernetes : un Role (des droits dans un espace de noms) donné à une identité par un RoleBinding | PJ3 |
| rebase | — | rejouer les commits d'une branche par-dessus une autre ; historique linéaire, mais nouveaux commits | P02 |
| recherche aléatoire, recherche en grille | *random search, grid search* | essayer N combinaisons tirées au hasard ; essayer toutes les combinaisons d'une liste de valeurs | P05 |
| recompilation | *recompilation* | nouvelle compilation d'un modèle par `torch.compile` quand une garde échoue (par exemple un batch de taille différente) ; `TORCH_LOGS=recompiles` les affiche | P09 |
| recouvrement | *overlap* | faire deux choses en même temps : préparer le batch suivant (workers) ou copier vers le GPU (`non_blocking=True`) pendant le calcul | P09 |
| redirection de port locale | *local port forwarding* | tunnel SSH : un port de ton ordinateur est relié à un port de la machine distante (`LocalForward`) | P01 |
| reduce-scatter | — | communication collective : la somme des tenseurs, dont chaque rang ne reçoit qu'un morceau | P10 |
| réduction | *reduction* | opération qui combine beaucoup de valeurs en une (somme, maximum d'une ligne) ; `tl.sum`, `tl.max` | P19 |
| référence (C++) | *reference* | second nom d'un objet existant (`T&`, `const T&`) : pas de copie ; elle « pend » si l'objet est détruit ou déplacé | P14 |
| registre (d'images) | *registry* | serveur qui stocke et distribue des images (Docker Hub, ghcr.io, `registry:3` sur ton homelab) | P03 |
| registre de modèles | *model registry* | catalogue de modèles nommés, avec des versions numérotées et des alias | P05 |
| registres (GPU) | *registers* | la mémoire privée et la plus rapide de chaque thread ; 65 536 registres de 32 bits par SM sur une T4, au plus 255 par thread | P19 |
| règle 3-2-1 | *3-2-1 rule* | 3 copies des données, sur 2 supports différents, dont 1 hors du lieu | P01 |
| règle d'alerte | *alerting rule* | requête PromQL et durée `for` : en attente (*pending*) quand la requête rend une valeur, déclenchée (*firing*) quand elle en rend une depuis toute la durée | P12 |
| règle d'enregistrement (Prometheus) | *recording rule* | requête évaluée à intervalle régulier, dont le résultat est rangé comme une nouvelle série que les alertes et les tableaux de bord relisent | PJ3 |
| règle de décision | *decision rule* | le calcul et le seuil, fixés d'avance, qui font conclure « effet » ou « pas de preuve d'effet » | P16 |
| regroupement dynamique | *dynamic batching* | le serveur attend quelques millisecondes pour regrouper les requêtes qui arrivent en un seul appel au modèle | P06 |
| relecture par les pairs | *peer review* | évaluation anonyme d'un papier par des chercheurs avant son acceptation à une conférence ou une revue | P15 |
| remote (DVC) | — | stockage distant où `dvc push` envoie les données et d'où `dvc pull` les récupère | P04 |
| rendez-vous (distribué) | *rendezvous* | étape où les processus se retrouvent (le TCPStore, sur le port du maître) et échangent leurs adresses | P10 |
| répliquer (un résultat) | *replicate* | retrouver un résultat avec sa propre implémentation, écrite d'après le texte ; **reproduire** : le retrouver avec le code et les données des auteurs (usage variable selon les communautés) | P15 |
| représentation | *representation* | le vecteur intermédiaire qu'un réseau calcule pour une entrée, réutilisable pour d'autres tâches (voir embedding) | P18 |
| représentation intermédiaire | *intermediate representation, IR* | le programme réécrit par un compilateur dans un langage interne, entre la source et le binaire (TTIR, LLVM IR, PTX) | P19 |
| reprise exacte | *exact resume* | reprise d'un entraînement qui redonne, sur la même machine, exactement les poids d'un entraînement d'une traite | P08 |
| reproductible | *reproducible* | se dit d'une expérience dont les mêmes entrées redonnent les mêmes sorties | P05 |
| requests, limits (Kubernetes) | — | ressources qu'un pod réserve pour être placé, et plafond au-delà duquel il est limité (CPU) ou tué (mémoire, OOMKilled) | P12 |
| réseau Docker | *Docker network* | réseau virtuel qui relie des conteneurs ; sur un réseau créé par l'utilisateur ou par Compose, ils se trouvent par leur nom | P03 |
| ResNet | *residual network* | famille de CNN classiques à blocs résiduels (ResNet-18, ResNet-50 : 18 et 50 couches), fournis par torchvision | P09 |
| retour arrière | *rollback* | revenir à la version précédente, gardée prête (image étiquetée, révision Kubernetes) | P12 |
| révision figée | *pinned revision* | identifiant de commit d'un dépôt (git, Hugging Face) qui désigne une version qui ne changera plus | P08 |
| revue de code | *code review* | relecture d'une modification par un collègue avant sa fusion | P02 |
| RMSNorm | *root mean square normalization* | la LayerNorm sans centrage : chaque exemple divisé par la racine de la moyenne de ses carrés ; la norme des grands modèles de langue | P16 |
| roofline | *roofline model* | modèle de performance : la vitesse atteignable d'une opération est $\min(P,\ I \times B)$ (plafond de calcul, intensité arithmétique, bande passante) | P09 |
| RoPE | *rotary position embedding* | chaque paire de coordonnées des requêtes et des clés tournée de p·θ_i : le score ne dépend que de l'écart des positions (J. Su et coll., 2021) | P17 |
| routeur (MoE) | *router* | la couche linéaire qui donne à chaque token un score par expert ; le top-k de ses probabilités choisit les experts et leurs poids | P17 |
| rpath | *run-time search path* | chemin écrit dans un programme, où le chargeur dynamique cherche ses bibliothèques partagées (`RUNPATH` pour les éditeurs de liens récents) | P14 |
| run | — | une exécution enregistrée dans MLflow, avec ses paramètres, métriques, tags et artefacts | P05 |
| runbook | — | manuel d'exploitation : pour chaque alerte, ce qu'elle signifie, comment confirmer, comment réparer, qui appeler | PJ3 |
| runner | — | machine qui exécute les jobs de la CI (prêtée par GitHub, ou auto-hébergée) | P02 |
| S3 | *Simple Storage Service* | service de stockage objet d'Amazon, dont l'API est devenue un standard (Garage, Ceph…) | P04 |
| safetensors | — | format de poids qui ne contient que des tableaux de nombres et leurs métadonnées, sans code : sûr à charger, contrairement à un pickle | P18 |
| SASS | — | les instructions réelles d'un GPU NVIDIA (`FFMA`, `LDG`, `HMMA`…), rangées dans un cubin ; `cuobjdump --dump-sass` les affiche | P19 |
| sauvegarde | *backup* | copie complète d'une VM ou de données, sur un autre support (`vzdump` dans Proxmox) | P01 |
| SavedModel | — | format de TensorFlow : un dossier avec le graphe, les poids et des points d'entrée nommés (signatures), rechargé par `tf.saved_model.load` | P13 |
| scaled_dot_product_attention (SDPA) | — | la fonction d'attention de PyTorch (`torch.nn.functional`), qui délègue au meilleur backend disponible ; `enable_gqa=True` pour la GQA | P17 |
| scanner de vulnérabilités | *vulnerability scanner* | outil qui compare les paquets d'une image aux bases de CVE (Trivy) | P03 |
| schéma (de données) | *schema* | liste des colonnes d'une table, de leurs types et, pour un schéma de validation, des règles sur leurs valeurs | P04 |
| seau (DDP) | *bucket* | groupe de gradients (25 Mo par défaut) dont DDP lance l'all-reduce dès qu'il est prêt, pendant la passe arrière | P10 |
| secret (Compose) | — | fichier de l'hôte fourni à un service dans `/run/secrets/<nom>`, sans apparaître dans `compose.yaml` ni dans `docker inspect` | P03 |
| sérialiser, désérialiser | *serialize, deserialize* | écrire un objet en octets dans un fichier ; reconstruire l'objet à partir de ces octets | P06 |
| serveur d'inférence | *inference server* | programme qui charge des modèles et les sert par un protocole standard, avec regroupement, versions et métriques (Triton) | P12 |
| service | *service, daemon* | programme qui tourne en arrière-plan, géré par systemd (`systemctl`) | P01 |
| Service (Kubernetes) | — | adresse stable devant les pods choisis par leurs étiquettes ; répartit les connexions entre ceux qui sont prêts (type NodePort : un port de chaque nœud) | P12 |
| ServiceAccount | — | identité d'un pod auprès de l'API de Kubernetes, à laquelle on donne des droits (RBAC) | PJ3 |
| seuil de décision | *decision threshold* | score à partir duquel on décide « positif » ; un hyperparamètre de décision, choisi d'après les coûts sur l'entraînement, jamais sur le test | PJ1 |
| shadow (déploiement) | *shadow deployment* | la nouvelle version reçoit une copie des requêtes, ses réponses ne sont pas renvoyées : on compare sans risque | P12 |
| shell | — | programme qui lit et exécute les commandes tapées dans le terminal (`bash` sur Ubuntu) | P01 |
| SigLIP, SigLIP 2 | *Sigmoid Loss for Language-Image Pre-training* | modèles image-texte de Google (2023, 2025) dont la loss traite chaque paire par une sigmoïde, sans softmax sur le batch ; SigLIP 2 est multilingue | P18 |
| signal | *signal* | message envoyé à un processus : SIGTERM (arrêt propre, `kill`), SIGKILL (arrêt immédiat, `kill -9`) | P01 |
| signature runner (LiteRT) | — | appel d'un modèle LiteRT par le nom de son point d'entrée et de ses entrées : `get_signature_runner("serving_default")` | P13 |
| SimCLR | *Simple framework for Contrastive Learning of visual Representations* | méthode contrastive (Google, 2020) : deux vues augmentées par image, encodeur, tête de projection, InfoNCE sur les 2N vues du batch | P18 |
| SIMT | *single instruction, multiple threads* | modèle d'exécution des GPU NVIDIA : les 32 threads d'un warp exécutent la même instruction, chacun sur ses données | P19 |
| simulation du homelab (types courts) | — | à la génération, mesure sur un processeur récent à qui l'on interdit les instructions que le Xeon E-2378G n'a pas ; elle ne copie que le jeu d'instructions, pas les cœurs ni les caches | P09 |
| skops | — | format de sauvegarde des modèles scikit-learn qui n'exécute pas de code au chargement et refuse les types inconnus | P05 |
| SLI | *service level indicator* | indicateur de niveau de service : la part des « bonnes » requêtes (sans erreur serveur, assez rapides) | PJ3 |
| slim (image) | — | variante réduite d'une image officielle (`python:3.13-slim` : 178 Mo contre 1,61 Go) | P03 |
| SLO | *Service Level Objective* | objectif de niveau de service, par exemple « p99 sous 50 ms, 99,9 % de requêtes réussies sur 30 jours » | P06 |
| snapshot | *snapshot* | état d'une VM à un instant, enregistré sur le même stockage, pour revenir en arrière | P01 |
| socket | — | point de communication entre programmes ; le client `docker` parle au démon par le fichier `/var/run/docker.sock` | P03 |
| softmax en ligne | *online softmax* | la softmax pondérée calculée bloc par bloc en gardant le maximum, la somme des exponentielles et la somme pondérée, corrigés à chaque nouveau maximum (MB3 §8) | P17 |
| softmax fusionné | *fused softmax* | le softmax d'une ligne en un seul kernel : la ligne lue une fois, gardée dans les registres, écrite une fois | P19 |
| sonde (Kubernetes) | *probe* | requête périodique du kubelet : la readiness décide si le pod reçoit du trafic, la liveness s'il faut le redémarrer | P12 |
| sonde linéaire | *linear probe* | régression logistique entraînée sur des représentations gelées et standardisées ; mesure si les classes y sont séparables par des plans | P18 |
| SQL | *Structured Query Language* | langage de requêtes des bases de données : on décrit le résultat voulu (`SELECT … FROM … WHERE …`) | P04 |
| SQLite | — | base de données SQL complète contenue dans un seul fichier, sans serveur ; stockage local par défaut de MLflow 3 (`mlflow.db`) | P05 |
| SQNR | *signal-to-quantization-noise ratio* | $10 \log_{10}$ (énergie du signal / énergie de l'erreur de quantification), en décibels ; +10 dB = 10 fois moins de bruit | P11 |
| squash | — | fusion qui combine tous les commits d'une pull request en un seul commit sur `main` | P02 |
| SSH | *Secure Shell* | protocole et outil pour ouvrir un terminal chiffré sur une machine distante | P01 |
| Starlette | — | bibliothèque web Python sur laquelle repose FastAPI (routes, requêtes, réponses, `TestClient`) | P06 |
| `state_dict` | — | dictionnaire ordonné nom → tenseur des paramètres et buffers persistants d'un module : ce qu'on sauvegarde | P07 |
| std::span | — | vue C++20 sur des éléments contigus (une adresse et une longueur), sans copie | P14 |
| std::vector | — | tableau C++ d'éléments contigus qui peut grandir ; `push_back` peut déplacer tous les éléments | P14 |
| stdout, stderr | *standard output, standard error* | les deux sorties texte d'un programme : les résultats, et les messages (erreurs, avertissements) | P02 |
| stochastic depth | — | régularisation qui saute au hasard des blocs résiduels pendant l'entraînement (taux 0,1 à 0,5 selon la taille dans ConvNeXt) | P15 |
| stockage (Proxmox) | *storage* | emplacement déclaré dans Proxmox pour les disques, images ou sauvegardes (Directory, LVM-Thin, ZFS) | P01 |
| stockage (tenseur) | *storage* | bloc d'éléments d'un même type, à la suite en mémoire, que partagent un tenseur et ses vues | P07 |
| stockage objet | *object storage* | stockage d'objets (contenu et métadonnées) désignés par une clé, dans des buckets ; sans vrais dossiers | P04 |
| stub | *stub* | fichier de départ d'un kata : signatures et docstrings, corps remplacé par `raise NotImplementedError` | P00 |
| sudo | — | préfixe qui exécute une commande avec les droits d'administrateur | P01 |
| suivi d'expériences | *experiment tracking* | enregistrement automatique de chaque run (paramètres, métriques, artefacts, tags) dans un stockage partagé et interrogeable | P05 |
| sur-entraînement | *over-training* | entraîner bien au-delà de 20 tokens par paramètre, pour un modèle plus petit donc moins cher à servir (Llama 3 8B : environ 1 900) | P17 |
| surapprendre un batch | *overfit one batch* | contrôle : un modèle sain fait tomber presque à 0 la loss d'un seul petit batch ; sinon le bug est dans le modèle, la loss ou l'optimisation | P08 |
| surcharge | *override* | valeur de configuration donnée en ligne de commande, qui remplace celle des fichiers (`model.n_estimators=300`) | P05 |
| surcharge (threads) | *oversubscription* | plus de threads qui veulent calculer que de cœurs : ils alternent et se gênent | P10 |
| surface d'attaque | *attack surface* | ensemble des points d'entrée possibles pour un attaquant ; sécuriser, c'est la réduire | P01 |
| Swagger UI | — | page web interactive générée à partir de la description OpenAPI d'une API (`/docs` avec FastAPI) : routes, schémas et requêtes d'essai | P06 |
| SwiGLU | — | le MLP à porte de Llama : w2(SiLU(w1 x) ⊙ w3 x), sans biais, de largeur environ (2/3)·4d pour garder le nombre de paramètres (N. Shazeer, 2020) | P17 |
| symbole | *symbol* | nom d'une fonction ou d'une variable dans un fichier objet ; `nm` les liste (`T` défini, `U` à trouver ailleurs) | P14 |
| SyncBatchNorm | — | BatchNorm dont les statistiques sont calculées sur tous les rangs (un all-reduce par couche), sur GPU seulement | P10 |
| synchroniser (GPU) | *synchronize* | attendre que le GPU ait fini tout ce qui est en file (`torch.cuda.synchronize()`) ; `.item()` et `print(tensor)` le font en silence | P09 |
| `sys.path` | — | liste des dossiers où Python cherche les modules à importer ; son premier élément dépend de la façon de lancer Python | P02 |
| système de fichiers | *file system* | organisation des fichiers d'un disque ; un renommage (`os.replace`) n'est atomique qu'à l'intérieur d'un même système de fichiers | P08 |
| tâche aval | *downstream task* | la tâche qui intéresse vraiment (trier les déchets), pour laquelle on réutilise un réseau pré-entraîné | P18 |
| tâche prétexte | *pretext task* | tâche fabriquée à partir des données seules (retrouver une rotation, une partie cachée, la jumelle d'une vue), qui sert à apprendre sans étiquettes | P18 |
| tampon | *buffer* | zone de mémoire où un programme accumule ce qu'il écrit avant de l'envoyer par paquets ; `print(…, flush=True)` le vide tout de suite | P08 |
| taux d'erreur de la famille | *family-wise error rate*, FWER | probabilité d'au moins un faux positif parmi plusieurs tests ; Bonferroni et Holm le gardent sous α quelle que soit la dépendance entre les tests | P16 |
| taux de combustion | *burn rate* | vitesse à laquelle un incident consomme le budget d'erreur : taux d'erreurs / (1 − SLO) ; à 1, le budget dure exactement la période | PJ3 |
| taux de masquage | *mask ratio* | fraction des patchs cachés par MAE (0,75) ; on garde la partie entière de L × (1 − taux) patchs | P18 |
| tenseur | *tensor* | tableau multidimensionnel de PyTorch : un stockage, une forme, des pas et un décalage, sur un appareil | P07 |
| Tensor Cores | — | unités des GPU NVIDIA spécialisées dans les produits de matrices en types courts (float16, bfloat16, int8) | P07 |
| TensorFlow | — | framework de deep learning et plateforme de production de Google (2015) : moteur C++, SavedModel, TF Serving, `tf.data`, export vers LiteRT | P13 |
| TensorRT | — | compilateur d'inférence de NVIDIA, qui construit un moteur optimisé pour un GPU (fusions, choix des noyaux, float16, int8 symétrique) | P11 |
| test | *test* | fonction `test_…` qui appelle un code et vérifie son résultat ; `pytest` les trouve et les lance | P00 |
| test de charge | *load test* | envoi de nombreuses requêtes simultanées pour mesurer le débit et la latence d'un service sous charge | P06 |
| test de comportement | *behavioral test* | test qui vérifie une propriété (forme, gradient, indépendance des exemples, surapprentissage, reprise) plutôt qu'une sortie exacte | P08 |
| test de fumée | *smoke test* | quelques requêtes réelles juste après un déploiement, pour vérifier que l'essentiel marche | P12 |
| test de Kolmogorov-Smirnov | *KS test* | compare deux échantillons par le plus grand écart entre leurs fonctions de répartition empiriques ; donne une p-valeur | P12 |
| test de parité | *parity test* | comparaison, sur les mêmes entrées, des sorties de deux implémentations du même modèle, à une tolérance fixée d'avance | P13 |
| test de permutation | *permutation test* | test qui recalcule la statistique pour toutes les répartitions des étiquettes (exact) ou pour B répartitions tirées (p = (C + 1)/(B + 1)) | P16 |
| test instable | *flaky test* | test qui échoue parfois sans que le code ait changé (hasard non fixé, seuil trop juste) | P08 |
| test t de Welch | *Welch's t-test* | test paramétrique de deux moyennes à variances différentes : t = (ā − b̄)/√(s²a/na + s²b/nb), loi de Student aux degrés de liberté de Welch | P16 |
| TestClient | — | client de FastAPI qui appelle une application sans serveur ni réseau, pour les tests ; `with TestClient(app)` exécute la lifespan | P06 |
| tête (d'un réseau) | *head* | la dernière couche, propre à la tâche (ici `fc`, 512 → 6) ; remplacée par une couche neuve dans le transfer learning | PJ2 |
| tête de projection | *projection head* | petit MLP après l'encodeur, utilisé pendant le pré-entraînement contrastif seulement ; on évalue la représentation d'avant | P18 |
| tf.data | — | API de TensorFlow qui décrit un pipeline de données : `from_tensor_slices`, `map`, `shuffle`, `batch`, `prefetch` | P13 |
| TF32 | *TensorFloat-32* | format des Tensor Cores (Ampere et plus) : l'exposant du float32 et 10 bits de mantisse ; défaut de `tl.dot` en float32 sur ces GPU | P19 |
| thread | *thread* | fil d'exécution. **Matériel** : chaque cœur du Xeon E-2378G en exécute deux (16 threads pour 8 cœurs, P01). **Logiciel** : une suite d'instructions à l'intérieur d'un processus, qui partage sa mémoire avec les autres threads du processus (P06) | P01 |
| thread (GPU) | *thread* | fil d'exécution d'un kernel, avec ses propres registres ; des milliers tournent à la fois sur un GPU, par warps de 32 | P19 |
| TinyStories | — | environ 2 millions d'histoires courtes générées par GPT-3.5 et GPT-4 avec le vocabulaire d'un jeune enfant (Eldan et Li, 2023 ; CDLA-Sharing-1.0) | P17 |
| `tl.constexpr` | — | argument ou constante d'un kernel Triton connu à la compilation ; chaque valeur différente compile une version du kernel ; une globale lue par un kernel doit en être une | P19 |
| tmux | — | gestionnaire de sessions de terminal qui survivent à la déconnexion | P01 |
| token CLS | *class token* | vecteur appris que le ViT ajoute aux patchs ; sa sortie résume l'image (l'embedding de DINOv2) | P18 |
| `torch.autograd.Function` | — | classe qui définit une opération différentiable avec sa propre passe avant et sa propre passe arrière | P07 |
| `torch.compile` | — | rend un modèle qui, au premier appel, capture son calcul en graphe (TorchDynamo), génère du code fusionné (TorchInductor : C++ sur CPU, Triton sur GPU) et le réutilise | P09 |
| `torch.export` | — | capture d'un modèle PyTorch en graphe d'opérations avec des tailles symboliques (un `ExportedProgram`), base de l'export ONNX | P11 |
| TorchInductor | *Inductor* | le compilateur de `torch.compile` : il écrit du C++ (CPU) ou du Triton (GPU) pour les opérations fusionnées | P19 |
| torchrun | — | lanceur de PyTorch : démarre les processus d'un entraînement distribué et leur donne `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` | P10 |
| torchvision | — | bibliothèque de PyTorch pour la vision : datasets (Fashion-MNIST…), transformations d'images, modèles | P08 |
| TPE | *Tree-structured Parzen Estimator* | méthode d'optimisation bayésienne qui propose des valeurs plus probables chez les bons essais que chez les mauvais | P05 |
| TPU | *Tensor Processing Unit* | puce de calcul de Google conçue pour le deep learning | P13 |
| traçage (JAX) | *tracing* | exécution d'une fonction avec des valeurs symboliques (tracers) pour noter ses opérations, avant de la transformer | P13 |
| trace (profileur) | *trace* | fichier qui enregistre le début et la durée de chaque opération d'une exécution ; `torch.profiler` l'écrit au format JSON de Chrome | P09 |
| transaction | — | groupe d'opérations d'une base qui réussissent toutes (`COMMIT`) ou ne laissent aucune trace (`ROLLBACK`) | P04 |
| transfer learning | — (apprentissage par transfert) | réutiliser un réseau entraîné sur une grande tâche (ImageNet) comme point de départ d'une nouvelle tâche avec peu de données | PJ2 |
| transformers (bibliothèque) | — | la bibliothèque de Hugging Face qui implémente les modèles du Hub (Llama, Qwen, Mixtral…) ; ici, la référence des tests et de `check_llama.py` | P17 |
| TrashNet | — | dataset de 2 527 photos de déchets en 6 classes (G. Thung et M. Yang, 2016, licence MIT) : les images de TriVision | P08 |
| Triton (langage) | — | langage de kernels GPU écrit en Python, utilisé par `torch.compile` sur GPU (P19) ; à ne pas confondre avec le serveur d'inférence Triton (P12) | P09 |
| Triton Inference Server | — | serveur d'inférence de NVIDIA (BSD-3) : dépôt de modèles, `config.pbtxt`, regroupement dynamique, protocole KServe v2, sur CPU et GPU | P12 |
| TTIR, TTGIR | *Triton IR, TritonGPU IR* | représentations intermédiaires du compilateur de Triton : les opérations sur des blocs, puis leur répartition sur les threads et les warps | P19 |
| tuile (produit de matrices) | *tile* | bloc d'une matrice chargé une fois et réutilisé pour beaucoup de multiplications ; le produit par tuiles réduit le trafic en mémoire | P19 |
| typage fort (TensorRT) | *strongly typed network* | réseau dont les types des tenseurs, lus dans le fichier ONNX, décident seuls de la précision ; le seul mode de TensorRT 11 | P11 |
| type (de colonne) | *dtype* | ce que contient une colonne et la place de chaque valeur : `int8` (1 octet), `float32` (4), `category`, `object`… | P04 |
| type de construction | *build type* | réglage de CMake : Release (optimisé, `-O3`), Debug (`-g`, sans optimisation) | P14 |
| type de CPU | *CPU type* | réglage d'une VM qui fixe les instructions qu'elle voit (`host` : toutes) | P01 |
| U8S8, S8S8 | — | les types d'une quantification int8 : activations uint8 ou int8, poids int8 ; sur un Xeon avec VNNI, U8S8 est le rapide | P11 |
| UndefinedBehaviorSanitizer (UBSan) | — | option de compilation (`-fsanitize=undefined`) qui signale à l'exécution les comportements indéfinis (débordement d'un entier signé…) | P14 |
| URI | *Uniform Resource Identifier* | adresse de la forme `schéma:…` (`http://…`, `sqlite:///mlflow.db`, `models:/nom@alias`) | P05 |
| UTC | *Coordinated Universal Time* | le temps universel, sans heure d'été ; celui des journaux informatiques | P04 |
| uv | — | outil d'Astral qui installe Python, crée l'environnement et gère les dépendances d'un projet | P02 |
| uvicorn | — | serveur ASGI qui fait tourner une application FastAPI ; `--workers N` (ou `WEB_CONCURRENCY`) lance N processus | P06 |
| validation croisée | *cross-validation* | couper les données d'entraînement en k parts, entraîner sur k − 1 et mesurer sur la dernière, k fois ; sert à régler un hyperparamètre sans toucher à la validation | P18 |
| variable contrôlée | *controlled variable* | ce qui reste identique d'une configuration à l'autre dans une expérience (données, epochs, matériel…) | P16 |
| variable d'environnement | *environment variable* | valeur nommée que les programmes lancés depuis un terminal peuvent lire (`$HOME`, `$PATH`) | P01 |
| variation entre graines | *seed variance* | dispersion d'une métrique quand seule la graine change ; on compare tout écart à cette variation | P16 |
| vCPU | *virtual CPU* | cœur virtuel donné à une VM | P01 |
| vectorisation | *vectorization* | opération appliquée à une colonne entière en un seul appel, exécutée par du code compilé, au lieu d'une boucle Python | P04 |
| vérificateur de types | *type checker* | outil qui contrôle les annotations de type avant l'exécution (mypy) | P02 |
| VNNI | *Vector Neural Network Instructions* | instructions AVX-512 de produits d'entiers (int8) qui accélèrent l'inférence quantifiée sur CPU | P07 |
| volume | — | stockage géré par Docker, nommé, qui survit aux conteneurs (`-v db-data:/var/lib/postgresql`) | P03 |
| VPN | *Virtual Private Network* | réseau privé chiffré entre des appareils distants (WireGuard, Tailscale) | P01 |
| vue (d'une image) | *view* | version augmentée d'une image (recadrage, couleurs…) ; deux vues de la même image forment une paire positive | P18 |
| vue (tenseur) | *view* | tenseur qui partage le stockage d'un autre, avec d'autres forme, pas ou décalage : écrire dans l'un modifie l'autre | P07 |
| warmup (du learning rate) | *learning rate warmup* | montée progressive du learning rate au début de l'entraînement ; dans *Bag of Tricks*, $i\eta/m$ au batch $i$ des $m$ premiers | P15 |
| warp | *warp* | groupe de 32 threads d'un GPU NVIDIA qui exécutent la même instruction en même temps, chacun sur ses données (SIMT) | P19 |
| webhook | — | requête HTTP `POST` envoyée automatiquement à une adresse choisie quand un événement se produit (une alerte, un push) | P12 |
| worker | *worker* | processus serveur ; plusieurs workers calculent en parallèle sur plusieurs cœurs, chacun avec sa copie du modèle | P06 |
| worker (DataLoader) | *worker* | processus qui prépare des batches en parallèle du processus principal, avec sa propre copie du dataset (`num_workers`) | P08 |
| workflow | — | fichier YAML de GitHub Actions qui décrit une automatisation : événements, jobs, étapes | P02 |
| world size | — | nombre de processus d'un groupe distribué | P10 |
| XLA | *Accelerated Linear Algebra* | compilateur qui fusionne les opérations d'algèbre linéaire pour CPU, GPU et TPU ; utilisé par JAX et TensorFlow | P13 |
| XNNPACK | — | bibliothèque d'opérations rapides sur CPU, délégué par défaut de LiteRT | P13 |
| ZeRO | *Zero Redundancy Optimizer* | découpage entre N rangs des états de l'optimiseur (ZeRO-1), puis des gradients (2), puis des paramètres (3) | P10 |
| zero-shot | — (sans exemple ; « zéro-shot » dans workbookIA) | classer dans des classes décrites par des mots, sans aucun exemple étiqueté, avec un modèle image-texte | P18 |
| µP | *Maximal Update Parametrization* | mise à l'échelle de l'initialisation et des learning rates selon la largeur d'un réseau, pour que les hyperparamètres réglés sur un petit modèle restent bons pour un grand (µTransfer) | P16 |
