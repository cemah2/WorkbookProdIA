# P17 · Lab — Un nano-LLM au format de Llama, entraîné sur ton homelab (exercices P17.9, P17.13 et P17.15)

| | |
|---|---|
| **Machine** | 🖥️ la VM `dev` (étapes A à G) ; 🚀 un notebook Kaggle « GPU T4 x2 » (étape H) ; 🚀⁺ facultatif : une L4 sur Colab Pro (étape I) |
| **Durée** | 3 h de travail (avec l'étape H), plus le calcul, qui tourne seul : sur les 2 vCPU de la machine de génération, 1 min pour l'étape B, 16 min pour l'étape C, 1 min en tout pour les étapes D à F, 22 min pour l'étape G ; sans doute trois à cinq fois moins sur les 12 vCPU de ta VM `dev` (estimation, à mesurer) ; étape H : environ 30 min de GPU Kaggle (estimation) |
| **Ce qui change** | `/data/tinystories` (environ 330 Mo : deux fichiers Parquet, les tokens, le tokenizer) ; le dossier `mon_travail/P17_transformer_moderne/lab/` : `runs/` (les modèles entraînés, environ 21 Mo chacun) ; transformers et tokenizers installés dans ton environnement (étape A) |
| **Prérequis** | la fiche ; les katas **réussis** avant les étapes qui les importent : P17.2, P17.3, P17.5 et P17.7 avant C (le modèle), P17.8 avant D (la génération) |
| **Snapshot conseillé** | non : rien n'est installé hors de ton environnement Python, tout tient dans deux dossiers |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération : **2 vCPU** (Xeon à 2,8 GHz), sans GPU. Sur ta VM `dev` (12 vCPU, AVX-512), les durées seront plus courtes, et les losses **très proches** (les sommes se font dans un autre ordre avec 12 fils ; les écarts d'arrondi grandissent au fil de l'entraînement). Les tokens générés peuvent donc différer.

Le chemin du lab :

```mermaid
flowchart LR
  A["A · préparer<br>(paquets, katas)"] --> B["B · TinyStories<br>et le tokenizer"]
  B --> C["C · entraîner<br>le NanoLLM<br>(P17.13)"]
  C --> D["D · il écrit,<br>et c'est un Llama"]
  C --> F["F · 🔮 📏 le cache<br>(P17.9)"]
  E["E · le coût<br>de l'attention"]
  B --> G["G · 🔮 📏 la loi<br>d'échelle (P17.15)"]
  C --> H["H · 🚀 Kaggle"]
  H -.-> I["I · 🚀⁺ L4"]
```

---

## Étape A · Préparer (15 min)

**A1. Le kit et les paquets.** Depuis la racine du dépôt, sur `dev`, avec ton environnement activé :

```bash
python tools/start_module.py P17                 # katas, feuille de réponses et kit du lab
uv pip install -r requirements.txt               # nouveaux : tokenizers 0.23.3, transformers 5.21.0 (P17)
python -c "import tokenizers, transformers; print(tokenizers.__version__, transformers.__version__)"
```

`tokenizers` apprend et applique le BPE (workbookIA B2, §202.5) ; `transformers` (Hugging Face) sert ici de **référence** : ses couches de Llama et sa loss de Mixtral sont les oracles de plusieurs tests, et `LlamaForCausalLM` celui de l'étape D. Ce sont les versions de workbookIA (BIBLE §5) : si tu as installé l'environnement commun, elles y sont déjà.

```text
0.23.3 5.21.0
```

**A2. Tes katas.** Le modèle du lab les importe ; leurs tests doivent passer :

```bash
python -m pytest modules/P17_transformer_moderne/tests -q
```

Résultat attendu, une fois les six katas faits : `65 passed`. Tant qu'il reste des ⏳, fais au moins P17.2, P17.3, P17.5 et P17.7 avant l'étape C.

**A3. Le dossier du lab.** Toutes les commandes suivantes se lancent depuis `mon_travail/P17_transformer_moderne/lab/` :

```bash
cd mon_travail/P17_transformer_moderne/lab
ls
```

```text
RAPPORT_KAGGLE.md  attention_cost.py  bench_cache.py  check_llama.py  nanollm.py  plot_runs.py
sample.py  scaling.py  sdpa_gpu_bench.py  tinystories.py  train.py
```

---

## Étape B · TinyStories et le tokenizer (10 min, plus 1 min de calcul)

`tinystories.py` télécharge le premier des quatre fichiers d'entraînement de TinyStories (249 Mo) et le fichier de validation (10 Mo), à une révision figée, et vérifie leurs empreintes SHA-256 (P04) ; il apprend un BPE au niveau octet de 4 096 tokens sur 50 000 histoires d'entraînement, puis encode 150 000 histoires d'entraînement et toute la validation, chaque histoire suivie du token `<|endoftext|>`, en tableaux d'entiers de 16 bits (`train.bin`, `val.bin`) qu'on relira sans les charger en mémoire (`np.memmap`).

```bash
sudo mkdir -p /data/tinystories && sudo chown "$USER" /data/tinystories   # une fois
python tinystories.py
```

La première ligne, une seule fois : `mkdir -p` crée le dossier (et ses parents, sans erreur s'il existe déjà), `chown "$USER"` t'en rend propriétaire pour y écrire sans `sudo` ; pour revenir en arrière, `sudo rm -rf /data/tinystories`.

<details>
<summary>Référence (machine de génération, 2 vCPU ; téléchargement depuis le Hub de Hugging Face)</summary>

```text
tinystories-train.parquet: 248,731,111 bytes, SHA-256 OK
tinystories-val.parquet: 9,989,127 bytes, SHA-256 OK
stories: 529,930 in the training shard, 21,990 for validation
tokenizer: 4096 tokens, trained in 5.3 s
example: ['Once', 'Ġupon', 'Ġa', 'Ġtime', ',', 'Ġthere', 'Ġwas', 'Ġa', 'Ġlittle', 'Ġgirl', 'Ġnamed', 'ĠLily', '.']
encoded in 28.1 s: {"revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64", "vocab_size": 4096, "train_stories": 150000, "train_tokens": 34240209, "val_stories": 21990, "val_tokens": 4885461, "chars_per_token": 3.933}
```

La phrase d'exemple fait 13 tokens : les mots fréquents sont des tokens entiers, précédés de `Ġ` (l'espace, dans l'alphabet du BPE au niveau octet, B2 §202.4). 150 000 histoires donnent 34,2 millions de tokens d'entraînement, la validation 4,9 millions ; 3,93 caractères par token. 

</details>

**Comment vérifier** : `ls -la /data/tinystories` montre `train.bin` (68 Mo, 2 octets par token), `val.bin` (9,8 Mo), `tokenizer.json` et `meta.json`.

---

## Étape C · 🧪 Entraîner le NanoLLM (25 min, plus le calcul ; P17.13)

`train.py` construit un `NanoLLM` (`nanollm.py`, avec **tes** katas) de 6 blocs, $d = 256$, 8 têtes de requêtes et 2 de clés, SwiGLU de 704, et l'entraîne avec la recette de B3 (§203.8) : AdamW, warmup de 5 % des pas puis cosinus, écrêtage à 1. Le mode rapide voit 3,3 millions de tokens (805 pas de 16 fenêtres de 256 tokens). Toutes les 100 étapes, il mesure la loss sur les mêmes 131 072 premiers tokens de la validation.

**C1. Avant de lancer**, note dans ta feuille la loss que tu attends à l'étape 0 (B3, §203.8).

**C2. Lance**, en arrière-plan pour pouvoir fermer ta session (P15, étape F) :

```bash
nohup python train.py --out runs/nano > train_nano.log 2>&1 &
tail -f train_nano.log        # Ctrl+C arrête l'affichage, pas l'entraînement
```

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
NanoLLM: 4,230,400 parameters without the embeddings (5,278,976 in all), dim 256, 6 layers, 8 heads, 2 kv heads, SwiGLU 704
training: 805 steps of 4,096 tokens = 3,297,280 tokens, 2 threads, device cpu
step 0: val loss 8.357 (ln 4096 = 8.318)
step   100  tokens    409,600  lr 1.97e-03  train 4.025  val 3.850  ppl  46.98  3,025 tokens/s
step   200  tokens    819,200  lr 1.81e-03  train 3.494  val 3.408  ppl  30.22  3,175 tokens/s
step   300  tokens  1,228,800  lr 1.54e-03  train 3.307  val 3.151  ppl  23.36  3,227 tokens/s
step   400  tokens  1,638,400  lr 1.19e-03  train 3.061  val 2.970  ppl  19.49  3,258 tokens/s
step   500  tokens  2,048,000  lr 8.22e-04  train 2.899  val 2.835  ppl  17.03  3,335 tokens/s
step   600  tokens  2,457,600  lr 5.03e-04  train 2.829  val 2.739  ppl  15.47  3,347 tokens/s
step   700  tokens  2,867,200  lr 2.84e-04  train 2.755  val 2.666  ppl  14.39  3,378 tokens/s
step   800  tokens  3,276,800  lr 2.00e-04  train 2.754  val 2.624  ppl  13.79  3,408 tokens/s
step   805  tokens  3,297,280  lr 2.00e-04  train 2.721  val 2.623  ppl  13.78  3,373 tokens/s
RESULT {"params": 4230400, "params_all": 5278976, "tokens": 3297280, "val_loss": 2.6229, "val_ppl": 13.78, "seconds": 977.6, "flops": 83692879872000}
```

La loss de départ, 8,357, est bien $\ln 4\,096 = 8{,}318$ à 0,04 près : le modèle ne sait rien. Après 400 000 tokens, elle tombe à 3,85 (il a appris les mots fréquents et la ponctuation) ; après 3,3 millions de tokens (16 minutes sur 2 vCPU), à **2,62**, une perplexité de **13,8** : il hésite en moyenne comme entre 14 tokens sur 4 096. La descente ralentit sans s'arrêter : le mode rapide s'arrête bien avant la convergence. La loss d'entraînement (une moyenne mobile des derniers pas, sur des fenêtres tirées au hasard) reste un peu au-dessus de celle de validation : elle retarde de quelques dizaines de pas, et le modèle ne voit qu'une fois chaque token, il n'a pas le temps de sur-apprendre. Débit : 3 373 tokens par seconde, soit environ 86 GFLOP/s ($6 \times 4\,230\,400 \times 3\,373$, P17.14).

</details>

**C3. La courbe** :

```bash
python plot_runs.py runs/nano --out nano.png
```

![La loss de validation du NanoLLM, de 8,36 (ln 4 096, pointillés) à 2,62 en 3,3 millions de tokens, et la loss d'entraînement en moyenne mobile](figures/nano_curve.png)

**C4. 📏 Recopie dans ta feuille** la loss et la perplexité de validation tous les 400 000 tokens environ, et la vitesse de ta machine (tokens par seconde, dernière ligne).

---

## Étape D · Il écrit, et c'est un Llama (10 min)

**D1. Des histoires**, avec ton `generate` (P17.8) et son cache :

```bash
python sample.py runs/nano --prompt "Once upon a time" --samples 2
python sample.py runs/nano --prompt "Tom and his dog" --temperature 0 --samples 1
```

<details>
<summary>Référence (machine de génération)</summary>

```text
$ python sample.py runs/nano --prompt "Once upon a time" --samples 2
--- sample 1
Once upon a time, there was a little girl named Lily. She loved to play with her toys. One day, she went to the park to play with her friends. Lily saw a big tree near her house and said, "Hi, I am a little boy named Max. You are a little boy. The little boy was very excited and played with his ball.

One day, Max saw a big snowman with a big box of bread. He saw a big, scary dog and came to him. The dog fell on the ground and tried to climb up the ball. Max didn't like the ball

--- sample 2
Once upon a time, there was a little girl named Lily. She loved to play outside with her friends. One day, she saw a big rock on the ground. It was a big, black flower!

"Look, I don't know," she said. "It's so pretty!"

"Yes, I like the sound. I like my bucket!" she said.

"You must be an umbrella, Lily. That is dangerous," her mom said.

"Maybe it is a gift," said her mom. "It's a good idea. They can make something fun from

$ python sample.py runs/nano --prompt "Tom and his dog" --temperature 0 --samples 1
--- sample 1
Tom and his dog are friends. They are very happy. They are friends.
```

Les phrases sont grammaticales, le vocabulaire est celui de TinyStories, les dialogues ont leurs guillemets ; mais l'histoire ne tient pas : Lily devient « a little boy named Max », un rocher devient une fleur. En glouton (température 0), le modèle choisit toujours le token le plus probable, se répète (« They are friends ») et finit vite par `<|endoftext|>`. Eldan et Li obtiennent des histoires cohérentes avec quelques millions de paramètres, mais après des centaines de millions de tokens : c'est l'objet de l'étape H.

</details>

**D2. La preuve d'architecture** : les poids copiés dans `LlamaForCausalLM` de transformers, les mêmes logits.

```bash
python check_llama.py --run runs/nano
```

<details>
<summary>Référence (machine de génération)</summary>

```text
attention=kata: logits (2, 64, 4096), largest gap with LlamaForCausalLM 9.54e-06 (logits between -12.73 and 12.24)
attention=sdpa: logits (2, 64, 4096), largest gap with LlamaForCausalLM 0.00e+00 (logits between -12.73 and 12.24)
LlamaForCausalLM: 5,278,976 parameters (tied), NanoLLM: 5,278,976
```

Avec SDPA, l'écart est nul : transformers appelle la même fonction, avec les mêmes opérations dans le même ordre. Avec ta GQA écrite à la main, 1e-5 : l'arrondi du float32 sur des logits de ±12. Et le même nombre de paramètres. Ton NanoLLM **est** un Llama : RMSNorm, SwiGLU, RoPE « rotate half », GQA, sortie liée, tout concorde ; ses poids pourraient être chargés par n'importe quel outil qui lit un Llama de transformers.

</details>

**Si l'écart est grand** (au-dessus de 1e-3) : avec ta GQA seulement, c'est P17.7 ; avec les deux attentions, regarde RMSNorm (l'ε), RoPE (la convention, la base) ou SwiGLU (`w1` et `w3`). Tes tests passaient ? Alors relis la conversion de noms en tête de `check_llama.py`.

---

## Étape E · Le coût de l'attention, sur CPU (10 min, plus 30 s de calcul ; fiche §4, P17.10 e)

`attention_cost.py` mesure ta GQA écrite à la main (P17.7) et `F.scaled_dot_product_attention`, chacune dans un processus Python neuf, pour des longueurs de 512 à 4 096 tokens.

```bash
python attention_cost.py
```

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
causal attention, 8 query heads, 2 kv heads, head size 64, float32
     T  one (8,T,T) matrix  kata: time  kata: memory  SDPA: time  SDPA: memory
   512               8 MiB     0.006 s        41 MiB     0.005 s         4 MiB
  1024              32 MiB     0.031 s       140 MiB     0.010 s         5 MiB
  2048             128 MiB     0.254 s       276 MiB     0.037 s         7 MiB
  4096             512 MiB     1.073 s      1065 MiB     0.129 s        12 MiB
```

La mémoire de ta version grandit comme $T^2$ : de 2 048 à 4 096 tokens, de 276 à 1 065 Mio, environ deux fois la taille d'une matrice de scores (les scores et leur softmax existent en même temps ; aux petites tailles, un surcoût fixe du processus pèse sur la mesure : compare plutôt 2 048 et 4 096). SDPA reste sous 12 Mio, de l'ordre de la taille des entrées : il calcule par blocs. Et il est 8 fois plus rapide à 4 096 tokens, pour les mêmes FLOPs : il n'écrit ni ne relit en mémoire des matrices de 512 Mio.

</details>

⚠️ `--lengths 8192` demande environ 7 Go à ta version écrite à la main : vérifie `free -g` avant.

---

## Étape F · 🔮 📏 Ce que rapporte le cache (15 min ; P17.9)

**F1. 🔮 Prédis** (P17.9) avant de lancer : l'accélération pour 240 nouveaux tokens (moins de 2 fois, de 2 à 10, plus de 10), et comment elle évolue quand la longueur double.

**F2. Mesure** : `bench_cache.py` génère avec ton `generate`, avec et sans cache, après un prompt de 16 tokens, et vérifie que les tokens sont les mêmes.

```bash
python bench_cache.py runs/nano
```

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
model: 5,278,976 parameters, 6 layers, 8 query heads, 2 kv heads; prompt 16 tokens; 2 threads; median of 3
  new  no cache (s)  cache (s)  tok/s no cache  tok/s cache  speed-up  same tokens
   32         0.173      0.084           185.1        381.0      2.1x  True
   64         0.477      0.182           134.2        351.2      2.6x  True
  128         1.310      0.333            97.7        384.6      3.9x  True
  240         3.709      0.552            64.7        434.8      6.7x  True
cache for 256 tokens: 786,432 bytes = 2 x 6 layers x 2 kv heads x 32 x 256 tokens x 4 bytes; with 8 kv heads (MHA): 3,145,728 bytes
```

Les mêmes tokens dans les quatre cas. Avec le cache, le débit reste à peu près constant, 350 à 430 tokens par seconde : chaque appel traite un seul token, et son coût est surtout fixe (lancer six couches de petites opérations). Sans cache, le pas $t$ fait traverser au modèle $16 + t$ tokens : le débit baisse avec la longueur, et l'accélération grandit (2,1 fois à 32 nouveaux tokens, 6,7 fois à 240). Compter les tokens traités prédirait bien plus : à 240, 32 520 contre 255, un facteur 127 ; mais traiter 200 tokens en un seul appel coûte bien moins que 200 appels d'un token, parce que les multiplications de matrices sont plus efficaces sur des blocs. Le cache de 256 tokens pèse 768 Kio en float32 ; sans la GQA (8 têtes de clés), il pèserait 3 Mio. Compare à ta prédiction (P17.9).

</details>

---

## Étape G · 🔮 📏 Une mini loi d'échelle (20 min, plus le calcul ; P17.15)

`scaling.py` entraîne quatre tailles de NanoLLM sur les mêmes 2 millions de tokens, dans l'ordre S1, S2, S3, puis ajuste une droite log-log et **prédit** la loss de S4 avant de l'entraîner ; il reprend là où il s'est arrêté si tu le relances.

| taille | $d$ | blocs | têtes (requêtes / clés) |
|---|---|---|---|
| S1 | 64 | 2 | 4 / 1 |
| S2 | 128 | 3 | 4 / 1 |
| S3 | 192 | 4 | 6 / 2 |
| S4 | 256 | 6 | 8 / 2 (le modèle de l'étape C) |

```bash
nohup python scaling.py > scaling.log 2>&1 &
grep -E "fit|predicted|RESULT" scaling.log        # où en est-il ?
```

**G1. 🔮** Dès que la ligne `fit on S1, S2, S3` apparaît, note la prédiction pour S4 et ta réponse à P17.15 (au-dessus, en dessous, ou à moins de 0,05).

**G2. 📏** À la fin, recopie le tableau et regarde `runs/scaling/scaling.png`.

<details>
<summary>Référence (machine de génération, 2 vCPU)</summary>

```text
fit on S1, S2, S3: L = 8.561 * N^(-0.0767); S4 has 4,230,400 parameters: predicted loss 2.655. Write it down, then wait for S4.

size  N (no emb.)     tokens  val loss     ppl  seconds
  S1       94,528  1,998,848    3.5602   35.17      115
  S2      529,280  1,998,848    3.0994   22.19      226
  S3    1,574,592  1,998,848    2.8720   17.67      397
  S4    4,230,400  1,998,848    2.8608   17.48      596
S4: predicted 2.655, measured 2.861 (gap +0.206); fit on the four sizes: α = 0.0606
```

![À gauche, la loss finale des quatre tailles en log-log, la droite ajustée sur S1 à S3 (α = 0,077) et sa prédiction pour S4, bien sous la mesure ; à droite, chaque point de validation contre le calcul 6ND, une courbe par taille](figures/scaling.png)

Les trois petites tailles s'alignent presque sur une droite en log-log, d'exposant α = 0,077 (le même ordre que les 0,076 de Kaplan et coll., en partie par chance : leur exposant valait pour des modèles entraînés jusqu'à convergence). La droite prédisait **2,655** pour S4 ; la mesure donne **2,861**, 0,21 au-dessus, à peine mieux que S3 (2,872). La figure de droite dit pourquoi : avec 2 millions de tokens, moins d'un demi-token par paramètre, la courbe de S4 descend encore à pic quand l'entraînement s'arrête. À tokens fixes, le grand modèle est sous-entraîné : le terme $B/D^{\beta}$ de Chinchilla, le même pour toutes les tailles, finit par dominer. Le même S4 entraîné sur 3,3 millions de tokens (§6) atteint 2,623, sous la droite. Deux autres lectures. À calcul égal (une même abscisse), la plus petite taille, qui a vu plus de tokens, l'emporte : vers $10^{13}$ FLOPs, S3 est à 3,21 quand S4 est encore à 3,88. Et à tokens égaux, S4 n'apprend pas plus vite que S3 (3,25 contre 3,21 à un million de tokens), alors que les grands modèles sont d'ordinaire plus économes en données : le réglage unique (learning rate 2e-3, warmup de 24 pas) est un suspect, que seule une petite grille par taille trancherait (P16 §3). Compare à ta prédiction (P17.15).

</details>

---

## Étape H · 🚀 Le même entraînement, en grand, sur une T4 de Kaggle (25 min, plus le calcul)

> 🚀 **GPU** — Un notebook Kaggle, réglage *Accelerator* : « GPU T4 x2 » (le script n'en utilise qu'une), *Internet* : activé (pour télécharger TinyStories). Quota : environ 30 h de GPU par semaine (affiché dans les réglages de ton compte). Le GPU et Internet demandent un compte vérifié par téléphone (réglages du compte, *Phone verification*). Limites de la T4 (sm75) : pas de bfloat16 natif, pas de FlashAttention 2 (fiche §4) ; on entraîne donc en **float16** avec `GradScaler` (P09 §3).

Dans une cellule (`!` lance une commande du système dans un notebook ; `%cd` change de dossier) :

```text
!git clone --depth 1 https://github.com/cemah2/WorkbookProdIA.git
%cd WorkbookProdIA/modules/P17_transformer_moderne/lab/depart
!pip install tokenizers==0.23.3
```

`pip` peut afficher un conflit de dépendances avec le transformers préinstallé de Kaggle : sans gravité, le kit n'importe pas transformers dans cette étape (seul `check_llama.py` le fait).

Puis mets **tes** quatre katas utiles (`layers.py`, `rope.py`, `attention.py`, `kv_cache.py`) dans ce dossier, à côté du kit, qui les y cherche. Le plus sûr : une cellule par fichier, qui commence par `%%writefile layers.py` (la commande magique qui écrit la suite de la cellule dans un fichier), suivie du contenu de ton fichier collé. (Le bouton *Upload* du panneau de droite, lui, crée un *dataset* en lecture seule dans `/kaggle/input/<son nom>/` : il faudrait ensuite le recopier avec `!cp /kaggle/input/<son nom>/*.py .`.)

```text
!python tinystories.py --root /kaggle/working/data --stories 529930
!python train.py --data /kaggle/working/data --out runs/t4 --dim 512 --layers 8 --heads 8 --kv-heads 2 \
    --seq-len 512 --batch 32 --tokens 1e8 --lr 1e-3 --eval-every 500 --device cuda --amp
!python sample.py runs/t4 --data /kaggle/working/data
!python sdpa_gpu_bench.py
```

Le modèle a 22 159 872 paramètres hors embeddings et voit 100 millions de tokens. Un notebook interactif s'arrête après une vingtaine de minutes sans activité : garde l'onglet ouvert pendant l'entraînement, ou lance tout le notebook en arrière-plan (*Save Version*, puis *Save & Run All*). Résultats : **à valider sur Kaggle** (aucune référence mesurée à la génération, qui n'a pas de GPU). Note dans `RAPPORT_KAGGLE.md` (modèle fourni) : la durée, les tokens par seconde, la loss et la perplexité finales, deux histoires, et la sortie de `sdpa_gpu_bench.py` (sur T4, la ligne `flash` doit être refusée). Compare la loss à celle de l'étape C : que gagne-t-on avec 5 fois plus de paramètres et 30 fois plus de tokens ?

Le dossier de travail se vide à la fin de la session : pour garder le modèle, `!zip -r t4.zip runs/t4`, puis télécharge `t4.zip` depuis le panneau de droite (*Output*).

---

## Étape I · 🚀⁺ Extension facultative : FlashAttention 2 sur une L4

Sur Colab Pro (abonnement mensuel, environ 10 $ pour 100 unités de calcul ; une L4 en consomme environ 1,7 par heure, d'après des mesures publiées en mars 2026), choisis le GPU L4 (sm89), clone le dépôt comme à l'étape H, puis :

```text
!python sdpa_gpu_bench.py --lengths 1024 2048 4096 8192 16384
```

La ligne `flash` tourne cette fois. Compare-la à `efficient` et à `math` : temps et mémoire, quand T double. Résultats : **à valider** (aucune référence à la génération).

---

## Étape J · Nettoyage (2 min)

```bash
du -sh runs /data/tinystories
rm -rf runs/scaling        # garde runs/nano si tu veux t'en servir en PJ4
```

`/data/tinystories` resservira (PJ4 propose une ablation sur ce nano-LLM) : garde-le, ou supprime-le avec `rm -rf /data/tinystories` (330 Mo).
