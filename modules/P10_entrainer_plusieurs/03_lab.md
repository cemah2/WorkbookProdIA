# P10 · Lab — DDP sur la VM `dev`, sur deux VM, puis sur deux T4 (exercices P10.13 à P10.16)

| | |
|---|---|
| **Machines** | 🖥️ la VM `dev` pour les étapes A à E ; deux nouvelles VM, `worker-1` et `worker-2`, pour F ; 🚀 un notebook Kaggle « GPU T4 x2 » pour G |
| **Durée** | 4 h 40 environ, en trois séances possibles : A à E (1 h 45, P10.13 et P10.16), F (2 h, P10.14), G (50 min, P10.15 ; environ 45 min de quota Kaggle) ; H : 5 min |
| **Ce qui change** | deux VM créées sur le serveur Proxmox (`worker-1` et `worker-2` : 4 vCPU, 8 Go de mémoire, 20 Gio de disque chacune), avec leur pare-feu, uv, Python 3.13 et PyTorch (CPU) ; une copie du kit et du cache de TriVision (93 Mo) sur chacune ; des blocs `Host worker-1` et `Host worker-2` dans `~/.ssh/config` de ton ordinateur et de la VM `dev` ; le dossier `mon_travail/P10_entrainer_plusieurs/` ; un checkpoint dans `/tmp` ; sur Kaggle, une session temporaire |
| **Prérequis** | la fiche (§2 et §3 pour B à D, §5 pour E, §4 pour F, §6 pour G) ; les katas P10.9 et P10.10 **réussis** avant l'étape C (`train_ddp.py` importe tes fonctions) ; le cache `/data/trivision/cache_128x96.pt` du lab de P09 ; un compte Kaggle vérifié par téléphone (`00_setup/README.md`) pour G |
| **Snapshot conseillé** | aucun sur `dev` (rien n'y est installé) ; les deux VM sont neuves : en cas d'erreur, on les détruit et on recommence (`qm destroy 103`) |

> 🖥️ **Homelab** — Les sorties citées viennent de la machine de génération du module : 2 vCPU d'un Xeon récent, 8 Gio de mémoire, Python 3.13, PyTorch 2.11.0, **sans** Proxmox ni seconde VM : les deux nœuds de l'étape F y sont simulés par deux `torchrun` sur la même machine. Ta VM `dev` a 12 vCPU : tes **durées** seront différentes, et c'est voulu, les 🔮 portent sur ces différences. Les losses et accuracies doivent se retrouver à un ou deux centièmes près (P05 §2 : un autre nombre de threads, un autre ordre des additions).

> ⚠️ **Une mesure à la fois** — Pendant une mesure, ne lance rien d'autre sur le serveur : ni un entraînement sur une autre VM, ni JupyterLab qui calcule. Les VM `dev`, `worker-1` et `worker-2` partagent les mêmes cœurs physiques ; deux programmes qui se les disputent faussent les durées.

> 🔮 **Les prédictions** — Chaque 🔮 se note dans ta feuille de réponses (`06_mes_reponses.md`) **avant** de lancer la commande. Les résultats de référence sont repliés : ouvre-les **après** ta mesure. Une prédiction fausse n'est pas une faute : c'est elle qui fixe ce que tu as appris.

---

## Étape A · Préparer (10 min)

**A1. Démarrer le module.** Dans la VM `dev` :

```bash
cd ~/WorkbookProdIA && git pull
source .venv/bin/activate
python tools/start_module.py P10
```

**Résultat attendu** (extrait) : une ligne `✅ créé` par fichier copié dans `mon_travail/P10_entrainer_plusieurs/` : six katas, ta feuille de réponses, et les sept fichiers du kit dans `lab/` (`data.py`, `hello_dist.py`, `ddp_inside.py`, `train_ddp.py`, `allreduce_bench.py`, `fsdp_demo.py`, `trivision_split.csv`).

**A2. Les données.** Le lab de P09 a laissé le cache de TriVision en 128 × 96 :

```bash
cd mon_travail/P10_entrainer_plusieurs/lab
ls -lh /data/trivision/cache_128x96.pt
```

**Résultat attendu** : un fichier de 89 Mio environ (93 Mo). S'il manque : `python data.py cache --dest /data/trivision --size 128x96` (et, si les images manquent aussi, `python data.py download --dest /data/trivision` d'abord, comme en P09).

**A3. Tes katas.** `train_ddp.py` importe `scaled_learning_rate` (P10.9), `save_checkpoint` et `unwrap` (P10.10) depuis **ton** dossier `katas/`. Vérifie qu'ils passent leurs tests :

```bash
cd ~/WorkbookProdIA
python -m pytest modules/P10_entrainer_plusieurs/tests/test_equivalence.py modules/P10_entrainer_plusieurs/tests/test_safe_save.py -q
cd mon_travail/P10_entrainer_plusieurs/lab
```

**Résultat attendu** : `… passed`, aucun `failed`. Sinon, termine ces deux katas avant l'étape C.

---

## Étape B · Premier contact avec `torchrun` (15 min, P10.13)

**B1. Qui suis-je, combien sommes-nous ?** `hello_dist.py` affiche ce que `torchrun` donne à chaque processus, puis fait un all-reduce (chacun apporte son rang + 1) :

```bash
torchrun --standalone --nproc-per-node 4 --tee 3 hello_dist.py
```

- `--standalone` : une seule machine ; le rendez-vous se fait sur elle-même, sur un port libre ;
- `--nproc-per-node 4` : quatre processus ;
- `--tee 3` : préfixe chaque ligne affichée par le numéro du processus (`[default2]:` pour le rang local 2). Sans `--tee`, les lignes s'affichent quand même, sans préfixe ; `--local-ranks-filter 0` n'afficherait que celles du rang local 0.

**Résultat attendu** : l'avertissement `Setting OMP_NUM_THREADS environment variable for each process to be 1 in default…` (encadré de lignes d'étoiles, chacune précédée de la date et de `run.py:851]`), puis quatre lignes, dans un ordre quelconque, du type :

```text
[default2]:[dev] rank 2/4 (gloo, cpu): RANK=2 LOCAL_RANK=2 WORLD_SIZE=4 MASTER_ADDR=localhost MASTER_PORT=… OMP_NUM_THREADS=1; all_reduce -> 10
```

Le port change à chaque lancement (`--standalone` en choisit un libre). Note dans ta feuille pourquoi chaque ligne finit par 10.

> ⚠️ **`errno: 97`** — Si ta VM n'a pas d'IPv6, des lignes `[c10d] The client socket cannot be initialized to connect to [localhost]:… (errno: 97 - Address family not supported by protocol)` peuvent s'afficher : `localhost` désigne aussi l'adresse IPv6 de la boucle locale, que PyTorch essaie d'abord, avant de passer à IPv4. C'est sans conséquence si les lignes `all_reduce -> 10` suivent.

**B2. DDP vu de l'intérieur.** `ddp_inside.py` donne volontairement des poids **différents** aux deux rangs, puis un batch différent à chacun (fiche §3) :

```bash
torchrun --standalone --nproc-per-node 2 ddp_inside.py
```

Réponds dans ta feuille : (a) que fait DDP aux poids du rang 1 au moment de sa construction ? (b) d'où vient le gradient `with DDP` ? Vérifie-le par un calcul ; (c) pourquoi le chargement dans un `nn.Linear` ordinaire échoue-t-il, et comment le script le réussit-il ensuite ?

<details>
<summary>Référence (machine de génération ; à ouvrir après ta mesure)</summary>

```text
rank 0: weight before DDP -0.0037, after -0.0037
rank 1: weight before DDP +0.2576, after -0.0037
rank 0: gradient without DDP -0.4297, with DDP +0.0720 (mean over the 2 ranks)
rank 1: gradient without DDP +0.5737, with DDP +0.0720 (mean over the 2 ranks)
keys of the DDP state_dict: ['module.weight', 'module.bias']
RuntimeError: Error(s) in loading state_dict for Linear: 	Missing key(s) in state_dict: "weight", "bias".  	Unexpected key(s) in state_dict: "module.weight", "module.bias". 
ddp.module.state_dict() loads into a plain model: OK
```

Les nombres sont les mêmes sur ta VM : les graines fixent les poids et les données, et ce petit calcul ne dépend pas du nombre de threads. (a) le broadcast de la construction ; (b) $(-0{,}4297 + 0{,}5737)/2 = 0{,}0720$ ; (c) le préfixe `module.`.

</details>

---

## Étape C · 🔮 DDP sur la VM `dev` (40 min, P10.13)

`train_ddp.py` entraîne le CNN de P09 (220 254 paramètres) sur TriVision en 128 × 96, 3 epochs, AdamW, avec un batch de 64 **par rang**. Lancé par `python`, il tourne seul ; lancé par `torchrun`, il enveloppe le modèle dans DDP, partage les données avec un `DistributedSampler` (et `set_epoch`), recale le learning rate avec **ton** `scaled_learning_rate` (racine carrée par défaut), et règle les threads de chaque processus à `cœurs / processus de la machine` (option `--threads` pour forcer une valeur). Le rang 0 affiche la configuration, la loss de chaque epoch (moyenne sur les rangs), la durée médiane d'un pas, le débit et l'accuracy de validation. `python train_ddp.py --help` liste toutes les options.

**C1. 🔮 Prédis**, pour ta VM (12 vCPU), le classement en images/s des quatre lancements de C2, et réponds : DDP à plusieurs processus battra-t-il un seul processus de 12 threads ? Que donnera le lancement à 2 processus d'**un** thread ? (Repère : la fiche §3 donne les mesures de la machine de génération, qui n'a que 2 vCPU ; pense à ce que coûte un thread de plus sur un petit CNN, et à la taille des images.)

**C2. Mesure.** Note chaque lancement dans le tableau de ta feuille (processus × threads, batch effectif, learning rate, pas médian, images/s, accuracy) :

```bash
python train_ddp.py --dest /data/trivision                                       # 1 x 12
torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /data/trivision     # 2 x 6
torchrun --standalone --nproc-per-node 4 train_ddp.py --dest /data/trivision     # 4 x 3
torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /data/trivision --threads 1
```

La première ligne de chaque sortie donne la configuration réelle (`world 2 (gloo), device cpu, 6 threads per rank; batch 64 per rank, global 128; lr 4.24e-03 (sqrt); 13 steps per epoch`) : vérifie-la avant de noter les durées.

<details>
<summary>Ce que la référence permet de vérifier (machine de génération ; à ouvrir après ta mesure)</summary>

Les durées de la machine de génération (2 vCPU) sont dans la fiche §3 ; celles de ta VM sont à toi. Ce qui doit se retrouver : à 1 processus, `27 steps per epoch`, `lr 3.00e-03`, losses 1,334, 1,084 et 0,985 environ, accuracy autour de 0,62 ; à 2 processus, `13 steps per epoch`, `lr 4.24e-03`, losses 1,406, 1,169 et 1,096, accuracy autour de 0,60 ; à 4 processus, `6 steps per epoch` et `lr 6.00e-03`. Les losses à 2 processus doivent être les mêmes avec 1 ou 6 threads, à quelques millièmes près : le nombre de threads change surtout la vitesse ; il change aussi l'ordre de certaines additions (P05 §2), d'où de petits écarts (sur la machine de génération, à 1 processus : accuracy 0,622 avec 1 thread, 0,616 avec 2, soit 2 images sur 378). La ligne `--threads 1` montre ce que donnerait l'avertissement de `torchrun` si `train_ddp.py` ne réglait pas lui-même ses threads.

</details>

**C3. Le checkpoint.** Un entraînement à 2 processus qui sauvegarde, puis un modèle **ordinaire** qui relit le fichier :

```bash
torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /data/trivision --save /tmp/p10_ckpt.pt
ls /tmp/p10_ckpt*
python -c "
import torch, train_ddp
state = torch.load('/tmp/p10_ckpt.pt', weights_only=True)
model = train_ddp.trinet()
print(model.load_state_dict(state['model']), state['epoch'], state['world'])
"
```

`python -c "…"` exécute les lignes entre guillemets ; `import train_ddp` donne accès à la fonction `trinet()` du script (le CNN, sans DDP). **Résultat attendu** : `checkpoint: /tmp/p10_ckpt.pt (written by rank 0 only)` à la fin de l'entraînement ; **un seul** fichier, sans `.tmp` ; puis `<All keys matched successfully> 3 2` (le modèle chargé sans erreur, l'epoch et le nombre de rangs rangés dans le fichier).

**C4. 🔮 Le batch effectif et le learning rate.** Deux expériences ; prédis le résultat de chacune avant de lancer.

1. **Le même batch effectif, autrement réparti** : 1 processus de 64 images contre 2 processus de 32. Les losses seront-elles identiques, proches, ou différentes ? Pourquoi ?

   ```bash
   python train_ddp.py --dest /data/trivision --threads 6
   torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /data/trivision --batch-size 32
   ```

2. **Trois règles de learning rate à 4 processus** (batch effectif 256, quatre fois le réglage de départ) : laquelle donnera la meilleure accuracy, et l'écart sera-t-il significatif ?

   ```bash
   for rule in none sqrt linear; do
     torchrun --standalone --nproc-per-node 4 train_ddp.py --dest /data/trivision --scale-lr $rule
   done
   ```

   (`for rule in …; do …; done` répète la commande pour chaque valeur, rangée dans la variable `$rule`.)

<details>
<summary>Référence (machine de génération ; à ouvrir après ta mesure)</summary>

1. Sur la machine de génération : 1 processus de 64, losses 1,334, 1,084, 0,986, accuracy 0,622 ; 2 processus de 32, losses 1,352, 1,129, 1,047, accuracy 0,624. Mêmes images à chaque pas (le sampler entrelace les indices), mais des **BatchNorm** calculées sur 32 images au lieu de 64 : les losses diffèrent un peu, l'accuracy pas au-delà du bruit (fiche §3).
2. La machine de génération l'a fait à 2 processus (fiche §3) : 0,619, 0,598 et 0,585, dans le bruit ($\pm$ 0,025 environ sur 378 images). À 4 processus, il n'y a plus que 6 pas par epoch, 18 en tout : compare tes trois accuracies à cet écart type avant de conclure.

</details>

---

## Étape D · 📏 🔮 L'efficacité du passage à l'échelle (30 min, P10.16)

**D1. 🔮 Prédis** l'efficacité $E(N) = \frac{\text{débit à } N \text{ rangs}}{N \times \text{débit à 1 rang}}$ à 2 et à 4 rangs de **3 threads chacun**, par rapport à 1 rang de 3 threads (fiche §6). Plus haute, à peu près égale ou plus basse que les 89 % de la machine de génération (2 rangs d'un thread) ? Pense à ce qui est partagé entre les rangs d'une même VM, et à ce que coûte l'échange quand N grandit.

**D2. Mesure** (le même batch de 64 par rang : passage à l'échelle faible) :

```bash
python train_ddp.py --dest /data/trivision --threads 3
torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /data/trivision --threads 3
torchrun --standalone --nproc-per-node 4 train_ddp.py --dest /data/trivision --threads 3
```

Calcule dans ta feuille $S(N)$ et $E(N)$ à partir des images/s.

**D3. Le coût de l'échange.** `--bench-comm 15` chronomètre 15 pas avec l'all-reduce, puis 15 pas sans (`no_sync`), après 3 pas d'échauffement :

```bash
torchrun --standalone --nproc-per-node 4 train_ddp.py --dest /data/trivision --threads 3 --bench-comm 15
torchrun --standalone --nproc-per-node 4 train_ddp.py --dest /data/trivision --threads 3 --bench-comm 10 --model resnet18 --batch-size 16
```

**D4. La bande passante de ta VM**, entre 2 puis 4 rangs :

```bash
torchrun --standalone --nproc-per-node 2 allreduce_bench.py
torchrun --standalone --nproc-per-node 4 allreduce_bench.py
```

Réponds dans ta feuille : (a) d'où vient la perte d'efficacité (la part de l'échange mesurée en D3, et le reste) ? (b) le coût de l'échange de ResNet-18 est-il cohérent avec ta bande passante (44,7 Mo de gradients) ? (c) à partir de combien de rangs n'en ajouterais-tu plus sur ta VM ?

<details>
<summary>Référence (machine de génération, 2 vCPU, 1 thread par rang ; à ouvrir après ta mesure)</summary>

Extraits (la dernière ligne utile de chaque sortie) :

```text
$ python train_ddp.py --dest /tmp/p08data/tv --epochs 3 --threads 1
step 537.0 ms (median), 119 images/s for the 1 ranks together; whole training 44.8 s
$ torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /tmp/p08data/tv --epochs 3
step 604.8 ms (median), 212 images/s for the 2 ranks together; whole training 23.8 s
```

$S(2) = 212/119 = 1{,}78$, $E(2) = 89\,\%$. `--bench-comm` : 26,0 ms d'échange sur 631,0 (4 %) pour le CNN, 85,9 ms sur 566,2 (15 %) pour ResNet-18 (fiche §6). `allreduce_bench.py` : environ 1 Go/s au-delà de 1 Mio (fiche §2). Sur ta VM, la bande passante d'un all-reduce entre processus de la même VM dépend de la mémoire et des cœurs libres ; à 4 rangs, `busbw` corrige `algbw` du facteur $2 \times 3/4 = 1{,}5$.

</details>

---

## Étape E · Ce que garde chaque rang : DDP contre FSDP (10 min, P10.13)

`fsdp_demo.py` fait un pas d'AdamW sur un réseau de 4 couches linéaires de 2 048 × 2 048, enveloppé dans DDP, puis dans FSDP2 (`fully_shard`, couche par couche, puis la racine), et chaque rang compte ce qu'il garde (fiche §5) :

```bash
torchrun --standalone --nproc-per-node 2 --tee 3 fsdp_demo.py
torchrun --standalone --nproc-per-node 4 --tee 3 fsdp_demo.py
```

Dans ta feuille : compte les paramètres du réseau ($4 \times (2048 \times 2048 + 2048)$), retrouve les mégaoctets de chaque colonne avec 4 octets par valeur (et deux états par paramètre pour AdamW), et explique pourquoi la loss est la même avec DDP et FSDP.

<details>
<summary>Référence (machine de génération ; à ouvrir après ta mesure)</summary>

```text
[default0]:rank 0/2 DDP : parameters   67.1 MB, gradients   67.1 MB, AdamW states  134.3 MB, total  268.6 MB; loss 0.012758
[default0]:rank 0/2 FSDP: parameters   33.6 MB, gradients   33.6 MB, AdamW states   67.1 MB, total  134.3 MB; loss 0.012758
[default0]:rank 0/4 FSDP: parameters   16.8 MB, gradients   16.8 MB, AdamW states   33.6 MB, total   67.1 MB; loss 0.012758
```

Les tailles doivent être **exactement** les mêmes sur ta VM (16 785 408 paramètres) ; la loss, à quelques unités du dernier chiffre près.

</details>

---

## Étape F · 🧪 🔮 Deux VM : `worker-1` et `worker-2` (2 h, P10.14)

> ⚠️ **Ton réseau** — Les adresses de cette étape (`192.168.1.52` pour `worker-1`, `192.168.1.53` pour `worker-2`) suivent celles de `dev` (`.50`) et `services` (`.51`). Adapte-les à ton réseau, vérifie qu'elles sont libres (`ping -c 2 192.168.1.52` doit échouer, comme en P01, étape D2), et remplace-les partout dans cette étape. De même pour les numéros de VM 103 et 104 (`qm list`).

**F1. Créer les deux VM.** Dans le Shell du serveur Proxmox, comme pour `services` (P03, étape G1) :

```bash
qm clone 9000 103 --name worker-1 --full 1
qm set 103 --cores 4 --memory 8192
qm resize 103 scsi0 20G
qm clone 9000 104 --name worker-2 --full 1
qm set 104 --cores 4 --memory 8192
qm resize 104 scsi0 20G
```

Puis, pour **chacune**, refais l'étape D2 de P01 (**VM 103 → Cloud-Init**, puis VM 104) : utilisateur `ml`, un mot de passe solide, **deux** clés SSH, une par ligne (celle de ton ordinateur et celle de la VM `dev`, `cat ~/.ssh/id_ed25519.pub` dans `dev`), l'adresse `192.168.1.52/24` (puis `.53/24`) et ta passerelle ; **Regenerate Image**. Démarre-les et attends la fin du premier démarrage (`qm terminal 103`, Ctrl+O pour sortir) :

```bash
qm start 103
qm start 104
```

Le serveur a 16 threads et 128 Go : avec `dev` (12 vCPU, 48 Go), `services` (4 vCPU, 16 Go) et les deux workers (8 vCPU, 16 Go), il y a plus de vCPU que de threads physiques. Ce n'est pas un problème tant qu'elles ne calculent pas toutes en même temps (l'encadré du début).

**F2. Accès et durcissement.** Sur **ton ordinateur** et dans la VM **`dev`**, ajoute à `~/.ssh/config` deux blocs `Host worker-1` et `Host worker-2` (comme `Host services` en P03, étape G2, avec `HostName 192.168.1.52` et `.53`). Puis, sur chaque worker (`ssh worker-1`, puis `ssh worker-2`), refais les étapes H2 (pare-feu), H3 (fail2ban) et H4 (mises à jour automatiques) de P01. Enfin, autorise **l'autre** worker, et lui seul, à joindre celui-ci sur n'importe quel port (fiche §4 : gloo ouvre des connexions sur des ports choisis par le système) :

```bash
sudo ufw allow from 192.168.1.53      # sur worker-1 : tout ce qui vient de worker-2
sudo ufw allow from 192.168.1.52      # sur worker-2 : tout ce qui vient de worker-1
sudo ufw status
```

**Résultat attendu** : `Status: active`, la règle `OpenSSH ALLOW IN Anywhere` et une règle `Anywhere ALLOW IN 192.168.1.53` (sur `worker-1`).

**F3. PyTorch sur chaque worker.** Les workers n'ont besoin que de PyTorch, torchvision (pour ResNet-18) et NumPy, aux versions du workbook :

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv venv --python 3.13 ~/venv && source ~/venv/bin/activate
uv pip install torch==2.11.0 torchvision==0.26.0 numpy==2.1.3 --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print(torch.__version__, torch.get_num_threads())"
```

(`&&` ne lance la seconde commande que si la première réussit ; P01, étape F4, explique uv et `source`.) **Résultat attendu** : `2.11.0+cpu 4` sur les deux workers.

**F4. Le code et les données.** Depuis la VM **`dev`**, copie le kit, **tes** katas et le cache sur les deux workers (`scp -r` copie un dossier par SSH) :

```bash
cd ~/WorkbookProdIA/mon_travail/P10_entrainer_plusieurs
for w in worker-1 worker-2; do
  ssh $w mkdir -p p10/trivision
  scp -r lab katas $w:p10/
  scp /data/trivision/cache_128x96.pt $w:p10/trivision/
done
```

Sur chaque worker, `~/p10` a maintenant la même organisation que ton dossier de travail : `lab/`, `katas/` (où `train_ddp.py` cherche tes fonctions) et `trivision/`.

**F5. Bonjour à deux nœuds.** Sur chaque worker, trouve l'interface réseau qui porte son adresse, et regarde ce que donne son nom :

```bash
ip -br addr
getent hosts $(hostname)
```

`ip -br addr` liste les interfaces (`-br` : une ligne chacune) ; garde le nom de celle qui porte `192.168.1.52` (ou `.53`), par exemple `eth0`. Si `getent` affiche `127.0.1.1`, le nom de la machine désigne la boucle locale : sans la variable `GLOO_SOCKET_IFNAME`, gloo annoncerait cette adresse à l'autre nœud, qui ne pourrait pas la joindre (fiche §4). Ouvre **deux** terminaux (un par worker), et lance, d'abord sur `worker-1` :

```bash
source ~/venv/bin/activate && cd ~/p10/lab
export GLOO_SOCKET_IFNAME=eth0      # the interface that carries this worker's address
torchrun --nnodes 2 --node-rank 0 --nproc-per-node 1 --master-addr 192.168.1.52 --master-port 29500 hello_dist.py
```

puis sur `worker-2` les mêmes lignes, avec `--node-rank 1` (et toujours `--master-addr 192.168.1.52` : le rendez-vous est sur `worker-1`).

**Résultat attendu** : sur `worker-1`, `[worker-1] rank 0/2 (gloo, cpu): RANK=0 LOCAL_RANK=0 WORLD_SIZE=2 MASTER_ADDR=192.168.1.52 MASTER_PORT=29500 OMP_NUM_THREADS=None; all_reduce -> 3` ; sur `worker-2`, la même ligne avec `rank 1/2` et `RANK=1`, mais `LOCAL_RANK=0`. Si rien ne s'affiche au bout d'une minute : l'indice 2 de P10.14.

**F6. 🔮 Entraîner à deux nœuds.** Prédis d'abord : (a) le débit de `worker-1` seul (4 vCPU), par rapport à celui de ta VM `dev` seule (12 vCPU, étape C2) ; (b) le débit des deux workers ensemble, par rapport à `worker-1` seul ; (c) la bande passante d'un all-reduce entre les deux VM, par rapport à celle mesurée **dans** la VM `dev` (étape D4). Puis, sur `worker-1` seul :

```bash
python train_ddp.py --dest ~/p10/trivision
```

puis les deux mêmes expériences à deux nœuds, l'une après l'autre. Dans **chaque** terminal ouvert sur un worker, prépare d'abord l'environnement (comme en F5) :

```bash
source ~/venv/bin/activate && cd ~/p10/lab
export GLOO_SOCKET_IFNAME=eth0      # your interface name, from ip -br addr
```

1. **L'entraînement.** Sur `worker-1`, puis sur `worker-2` :

   ```bash
   torchrun --nnodes 2 --node-rank 0 --nproc-per-node 1 --master-addr 192.168.1.52 --master-port 29500 train_ddp.py --dest ~/p10/trivision   # on worker-1
   torchrun --nnodes 2 --node-rank 1 --nproc-per-node 1 --master-addr 192.168.1.52 --master-port 29500 train_ddp.py --dest ~/p10/trivision   # on worker-2
   ```

2. **La bande passante**, une fois l'entraînement fini. Sur `worker-1`, puis sur `worker-2` :

   ```bash
   torchrun --nnodes 2 --node-rank 0 --nproc-per-node 1 --master-addr 192.168.1.52 --master-port 29500 allreduce_bench.py   # on worker-1
   torchrun --nnodes 2 --node-rank 1 --nproc-per-node 1 --master-addr 192.168.1.52 --master-port 29500 allreduce_bench.py   # on worker-2
   ```

Le rang 0 (sur `worker-1`) affiche tout ; `worker-2` n'affiche rien tant que tout va bien. Conclus dans ta feuille : le homelab va-t-il plus vite à deux workers qu'avec la VM `dev` seule ? Pourquoi ?

<details>
<summary>Référence (deux nœuds simulés sur la machine de génération ; à ouvrir après ta mesure)</summary>

```text
$ torchrun --nnodes 2 --node-rank 0 --nproc-per-node 1 --master-addr 127.0.0.1 --master-port 29521 train_ddp.py --dest /tmp/p08data/tv --epochs 3 --threads 1
world 2 (gloo), device cpu, 1 threads per rank; batch 64 per rank, global 128; lr 4.24e-03 (sqrt); 13 steps per epoch
epoch 1/3: train loss 1.406 (mean over the 2 ranks)
epoch 2/3: train loss 1.169 (mean over the 2 ranks)
epoch 3/3: train loss 1.096 (mean over the 2 ranks)
step 624.8 ms (median), 205 images/s for the 2 ranks together; whole training 24.9 s
val accuracy 0.598 (rank 0, 378 images)
```

Les losses et l'accuracy sont **celles du lancement `--standalone` à 2 processus** (fiche §3) : deux nœuds ou un seul, le calcul est le même. Tes losses à deux workers doivent donc égaler celles de l'étape C2 à 2 processus, aux derniers chiffres près. Le workbook n'a pas mesuré de vrai réseau entre deux VM : ton débit et ta bande passante sont « à valider sur ton homelab » (`suivi/PROGRESS.md`) ; note-les. Sur la conclusion : les workers partagent les cœurs du même Xeon que `dev` (fiche §4) ; deux fois 4 vCPU, c'est moins que les 12 de `dev`.

</details>

**F7. Les pannes.** Deux expériences, à noter dans ta feuille (fiche §4) :
1. Lance **seulement** le nœud 0 (`hello_dist.py`, sur `worker-1`) et attends une minute. Qu'affiche-t-il ? Arrête-le avec Ctrl+C.
2. Relance l'entraînement de F6 sur les deux workers, avec `--epochs 6` pour avoir le temps ; quand le terminal de `worker-1` (le rang 0, le seul qui affiche les epochs) montre `epoch 1/6`, fais Ctrl+C dans celui de `worker-2`. Que fait `worker-1`, et au bout de combien de temps ? Dans sa sortie, retrouve la ligne qui dit pourquoi.

<details>
<summary>Référence (machine de génération ; à ouvrir après tes deux expériences)</summary>

1. Rien : le nœud 0 attend son partenaire sans rien afficher. Sur la machine de génération, laissé seul, il a attendu 15 minutes avant d'abandonner, avec `torch.distributed.DistStoreError: Timed out after 901 seconds waiting for clients. 1/2 clients joined.`
2. Le nœud 0 échoue environ une seconde après l'arrêt de l'autre, au all-reduce suivant :

```text
[rank0]: RuntimeError: [/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:547] Connection closed by peer [127.0.0.1]:8390
```

puis `torchrun` arrête tout et affiche le résumé `ChildFailedError` (fiche §4). Chez toi, l'adresse est celle de `worker-2`.

</details>

---

## Étape G · 🚀 🔮 📏 DDP sur deux T4 (50 min, P10.15)

> 🚀 **GPU** — Plateforme : **Kaggle** (gratuit). Accélérateur : **GPU T4 x2**, cette fois les deux. Paquets : ceux de Kaggle, **n'installe pas** PyTorch. Durée : environ 45 min de session. Quota : la session compte entière, même quand le GPU ne calcule pas ; arrête-la à la fin (étape G5). Mise en route du compte : `00_setup/README.md` ; le notebook se prépare comme au lab de P09 (étape G).

**G1. Le notebook.** Sur <https://www.kaggle.com/code>, **New Notebook** ; **Settings → Accelerator → GPU T4 x2**, **Internet → On**. Première cellule :

```python
!nvidia-smi
!nproc && free -g
import torch
print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))
```

**Résultat attendu** : deux `Tesla T4` dans `nvidia-smi`, le nombre de cœurs de la session, puis la version de PyTorch de Kaggle, `2` et `Tesla T4`. Note la version.

**G2. Le code, les données et tes katas.** Le kit vient du dépôt **public** du workbook ; or ses katas sont des squelettes (ils lèvent `NotImplementedError`). `train_ddp.py` cherche les fonctions dans un dossier `katas/` voisin de `lab/` : on reconstruit cette organisation dans `/kaggle/working/p10`, et l'on y écrit **tes** deux katas.

```python
!git clone --depth 1 https://github.com/cemah2/workbookprodia
!mkdir -p /kaggle/working/p10/katas
!cp -r workbookprodia/modules/P10_entrainer_plusieurs/lab/depart /kaggle/working/p10/lab
%cd /kaggle/working/p10/lab
!python data.py download --dest /kaggle/working/trivision
!python data.py cache --dest /kaggle/working/trivision --size 256x192
```

(`git clone --depth 1` : la dernière version seulement ; `%cd` change le dossier courant du notebook, P09. Le dépôt cloné contient aussi les solutions du workbook : n'y va pas chercher les tiennes.) Puis **deux cellules**, une par kata. La première ligne `%%writefile chemin` écrit tout le reste de la cellule dans ce fichier ; colle dessous le contenu de **ton** fichier `mon_travail/P10_entrainer_plusieurs/katas/equivalence.py` (ouvre-le dans VS Code, Ctrl+A, Ctrl+C) :

```text
%%writefile /kaggle/working/p10/katas/equivalence.py
(le contenu de ton equivalence.py)
```

Même chose pour `safe_save.py`. Vérifie :

```python
!python -c "import train_ddp; print(train_ddp.scaled_learning_rate(3e-3, 64, 128, 'sqrt'))"
```

**Résultat attendu** : `0.004242640687119286`. Une erreur `NotImplementedError: P10.9` dit que c'est encore le squelette.

**G3. 🔮 Un GPU, puis deux.** ResNet-18 en 256 × 192, précision mixte float16 (`--amp`, P09 §3), 64 images par GPU, 5 epochs. Prédis : (a) l'accélération S à deux GPU (1, 1,5, presque 2, plus de 2 ?) ; (b) l'accuracy à deux GPU par rapport à un seul. Puis :

```python
!python train_ddp.py --dest /kaggle/working/trivision --size 256x192 --model resnet18 --amp --epochs 5
!torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /kaggle/working/trivision --size 256x192 --model resnet18 --amp --epochs 5
```

La première ligne de la seconde sortie doit dire `world 2 (nccl), device cuda:0` : deux processus, NCCL, un GPU chacun. Calcule S et E à partir des images/s.

**G4. 📏 Ce que coûte l'échange sur les T4.**

```python
!torchrun --standalone --nproc-per-node 2 allreduce_bench.py --max-mib 256
!torchrun --standalone --nproc-per-node 2 train_ddp.py --dest /kaggle/working/trivision --size 256x192 --model resnet18 --amp --bench-comm 20
!NCCL_DEBUG=INFO torchrun --standalone --nproc-per-node 2 hello_dist.py 2>&1 | grep -E " via |all_reduce ->"
```

La troisième commande affiche les messages de NCCL qui disent **par où** passent les données (`via P2P/…` : d'un GPU à l'autre directement ; `via SHM/…` : par la mémoire du CPU). Réponds : (a) la bande passante des grandes tailles, comparée aux 16 Go/s environ du PCIe 3.0 x16 dans un sens (fiche §6) ; (b) la part de l'échange dans un pas ; (c) ton efficacité E est-elle expliquée par cette part ?

<details>
<summary>Ce que la référence permet de vérifier (à ouvrir après ta mesure)</summary>

Le workbook n'a pas de mesure validée sur les T4 : elle est « à valider sur Kaggle » dans `suivi/PROGRESS.md`, et la tienne y contribue. Ce qui doit se retrouver : `13 steps per epoch` et `lr 4.24e-03` à deux GPU (comme sur CPU : 1 765 images, 128 par pas) ; une accuracy comparable à celle d'un GPU, à l'écart type près ($\pm$ 0,025) ; une bande passante de l'ordre de quelques Go/s à une dizaine, bien au-dessus du 1 Go/s de gloo sur la machine de génération, et sous les 16 Go/s du PCIe. Si le lancement bloque au démarrage (aucune ligne `epoch 1/5` après une minute) : l'indice 2 de P10.15.

</details>

**G5. Arrête la session** (le bouton d'arrêt de l'éditeur, puis vérifie qu'elle n'est plus active).

---

## Étape H · Ranger (5 min)

```bash
rm -f /tmp/p10_ckpt.pt
```

- **Les workers** : le module P12 (Kubernetes) s'en servira. Arrête-les proprement d'ici là, dans le Shell du serveur Proxmox : `qm shutdown 103 && qm shutdown 104` (`qm start 103` les rallume). Pour les supprimer définitivement (et leurs disques) : `qm destroy 103` et `qm destroy 104`, mais il faudra les recréer en P12.
- **Garde** `/data/trivision/cache_128x96.pt` : le projet PJ2 s'en servira.
- Sur Kaggle, rien à faire : la session arrêtée efface son disque de travail.

## Bilan

Tu as maintenant :
- un entraînement DDP qui tourne sur ta VM `dev`, avec sa meilleure configuration de processus et de threads, mesurée ;
- un checkpoint distribué sûr, relu dans un modèle ordinaire ;
- l'efficacité du passage à l'échelle sur ta VM, et ce qui la fait baisser ;
- deux VM `worker-1` et `worker-2` qui s'entraînent ensemble, et l'expérience de leurs pannes ;
- ton premier entraînement sur deux GPU, avec NCCL, et son accélération mesurée.

Coche les lignes P10.13 à P10.16 de ton tableau de bord (`mon_travail/suivi/tableau_de_bord.md`).
