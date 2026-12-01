# P08 · La boucle d'entraînement professionnelle et le débogage — exercices

> Écris tes réponses dans **ta copie** `mon_travail/P08_boucle_entrainement/06_mes_reponses.md` (créée par `python tools/start_module.py P08`, étape A du lab), et tes katas dans `mon_travail/P08_boucle_entrainement/katas/`. Ne modifie pas les fichiers de `modules/`.
> Indices : `04_indices.md`. Corrigés : `05_solutions.md`. Règle d'étude : **bloqué 15 minutes → indice 1 ; encore 5 minutes → indice 2, puis indice 3**.
> **Ordre conseillé** : l'étape A du lab d'abord (elle installe torchvision et télécharge Fashion-MNIST) ; les questions P08.1 à P08.6 au fil de la lecture de la fiche ; les katas P08.7 à P08.16 ; la suite du lab (P08.17 demande les katas P08.8 à P08.11 ; P08.18 demande P08.9 et P08.10) ; les entretiens (P08.19 à P08.21) à la fin.
> L'énoncé d'un kata donne le **contrat** ; la méthode est dans les indices (BIBLE §8). Lis d'abord la docstring du kata en entier.

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ⏱️ durée indicative.

| N° | Titre | Type | Difficulté | Durée |
|---|---|---|---|---|
| P08.1 | Ce que fait un `DataLoader` | 🧠 | ★ | 10 min |
| P08.2 | Workers : vrai ou faux ? | 🧠 | ★★ | 10 min |
| P08.3 | Une boucle qui ment | 🧠 | ★★ | 10 min |
| P08.4 | Ce qui manque au checkpoint | 🧠 | ★★ | 10 min |
| P08.5 | Diagnostiquer d'après les symptômes | 🧠 | ★★ | 10 min |
| P08.6 | Tester, et choisir un dataset | 🧠 | ★★ | 10 min |
| P08.7 | Des séquences de longueurs variables | 🔨 | ★★ | 50 min |
| P08.8 | Un checkpoint complet, une reprise au bit près | 🔨 | ★★★ | 55 min |
| P08.9 | La loss initiale attendue | 🔨 | ★ | 25 min |
| P08.10 | Le contrôle « surapprend un batch » | 🔨 | ★★ | 25 min |
| P08.11 | Le range test du learning rate | 🔨 | ★★★ | 1 h |
| P08.12 | Images et labels mélangés à part | 🐛 | ★ | 10 min |
| P08.13 | La validation qui change à chaque appel | 🐛 | ★ | 15 min |
| P08.14 | Le classifieur qui plafonne | 🐛 | ★★ | 15 min |
| P08.15 | Les images brouillées | 🐛 | ★ | 15 min |
| P08.16 | La loss qui explose en silence | 🐛 | ★★ | 25 min |
| P08.17 | Fashion-MNIST, entraîné comme un professionnel | 🧪 🔮 📏 | ★★ | 1 h 45 |
| P08.18 | TriVision : les données, puis l'enquête | 🧪 🔮 📏 | ★★ | 1 h 15 |
| P08.19 | « Votre modèle n'apprend pas : que faites-vous ? » | 💼 | ★★ | 5 min |
| P08.20 | « Comment reprenez-vous un entraînement interrompu ? » | 💼 | ★★ | 5 min |
| P08.21 | « Comment testez-vous du code de deep learning ? » | 💼 | ★★ | 5 min |

---

## 🧠 Compréhension

### P08.1 — Ce que fait un `DataLoader` 🧠 ★ ⏱️ 10 min
*P08 §1*

Un dataset `ds` de **10** séquences, et :

```python
loader = DataLoader(
    ds, batch_size=4, shuffle=True, generator=g, collate_fn=pad_collate, num_workers=2
)
```

a) Combien de batches par epoch, et de quelles tailles ? Et avec `drop_last=True` en plus ?
b) Pour le premier batch : qui choisit les indices, qui fabrique chaque exemple, qui les assemble en batch ? Dans quel processus se fait chacune de ces trois étapes ?
c) `ds` est-il un dataset *map-style* ou itérable ? Qu'est-ce qui, dans l'appel, permet de le dire ?
d) Tu remplaces `shuffle=True` par `sampler=WeightedRandomSampler(poids, num_samples=10)`. Qu'est-ce qui change dans les batches ? Peux-tu garder `shuffle=True` en plus ?

### P08.2 — Workers : vrai ou faux ? 🧠 ★★ ⏱️ 10 min
*P08 §1*

Vrai ou faux ? Justifie chaque réponse en une phrase.

a) Avec `num_workers=4`, le modèle calcule sa passe avant sur quatre cœurs de plus.
b) Un worker travaille sur le **même** objet dataset que le processus principal : un attribut modifié dans un worker se voit dans le principal.
c) `random.random()` appelé dans `__getitem__` donne des tirages différents d'un worker à l'autre.
d) Un générateur `self.rng = np.random.default_rng(0)` créé dans `__init__`, puis utilisé dans `__getitem__`, aussi.
e) Sur la VM `dev`, qui n'a pas de GPU, `pin_memory=True` accélère l'entraînement.
f) Pour un dataset déjà en mémoire sous forme de tenseurs prêts à l'emploi, plus de workers, c'est toujours plus rapide.

### P08.3 — Une boucle qui ment 🧠 ★★ ⏱️ 10 min
*P08 §2*

Trouve les **quatre** problèmes les plus graves de cette boucle (il y en a d'autres), et donne pour chacun sa conséquence et sa correction.

```python
for epoch in range(1, epochs + 1):
    batch_losses = []
    for xb, yb in train_loader:
        loss = F.cross_entropy(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_losses.append(loss)
    scheduler.step()
    train_loss = sum(batch_losses) / len(batch_losses)
    test_loss, test_acc = evaluate(model, test_loader)
    mlflow.log_param("lr", optimizer.param_groups[0]["lr"])
    mlflow.log_metrics({"train_loss": float(train_loss), "test_acc": test_acc}, step=epoch)
    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), "best.pt")
```

### P08.4 — Ce qui manque au checkpoint 🧠 ★★ ⏱️ 10 min
*P08 §3*

Un entraînement de 10 epochs : AdamW, `CosineAnnealingLR(T_max=10)`, du dropout, un `DataLoader(shuffle=True, generator=g)`, un early stopping de patience 3. Son checkpoint ne contient que `{"model": model.state_dict(), "epoch": epoch}`. Il plante à la fin de l'epoch 5, et l'on reprend.

a) Pour chaque élément absent (l'état de l'optimiseur, celui du planning, les générateurs aléatoires, l'état de l'early stopping), dis ce qui sera **visible** après la reprise (courbe de MLflow, comportement de l'arrêt, comparaison avec un entraînement d'une traite).
b) Pourquoi écrire dans un fichier temporaire puis appeler `os.replace`, plutôt que `torch.save(checkpoint, "last.pt")` directement ?
c) Un collègue ajoute `np.random.get_state()` au checkpoint, puis le recharge avec `torch.load(…, weights_only=True)`. Que se passe-t-il, et que lui proposes-tu ?

### P08.5 — Diagnostiquer d'après les symptômes 🧠 ★★ ⏱️ 10 min
*P08 §4*

Pour chaque cas, donne ta **première hypothèse** et le **premier contrôle** que tu ferais (un des sept contrôles du §4, ou un « premier contrôle » de son tableau des symptômes), avec le résultat qui confirmerait l'hypothèse.

a) 10 classes. La loss du premier batch vaut 23,7, puis baisse lentement.
b) 6 classes. La loss vaut 1,792 de l'epoch 1 à l'epoch 20 ; l'accuracy de validation reste à 0,312, et l'une des classes représente justement 31,2 % de la validation.
c) 10 classes. La loss tombe de 2,30 à 1,46, puis ne bouge plus, même quand on entraîne sur un seul batch.
d) La loss d'entraînement baisse bien pendant l'epoch 1, puis reste à la même valeur, à quatre décimales près, de l'epoch 2 à la fin ; la norme des gradients reste vers 1.
e) Le même modèle, évalué trois fois de suite sur la même validation : 0,881, puis 0,864, puis 0,877.
f) Les losses des epochs : 2,30, 1,90, 4,10, 37,0, `nan`.

### P08.6 — Tester, et choisir un dataset 🧠 ★★ ⏱️ 10 min
*P08 §5 et §6*

a) Quel test du tableau du §5 attrape en premier chacun de ces bugs : une couche gelée par erreur ; un `reshape` à la place d'un `permute` ; un checkpoint sans le planning ; une `nn.Softmax` en fin de modèle ?
b) Pourquoi tester l'indépendance des exemples en mode évaluation, et pas en mode entraînement ?
c) Un collègue propose un jeu « Garbage classification » de 15 000 images, trouvé sur un site d'hébergement, sans licence indiquée : « il est public, on peut s'en servir ». Que réponds-tu ?
d) Pourquoi `trivision_split.csv` est-il versionné dans git, et pas les images ?
e) Pourquoi exclure les **deux** images d'un conflit d'étiquettes, plutôt que d'en garder une ?

---

## 🔨 Katas

> Chaque kata se teste avec `python -m pytest modules/P08_boucle_entrainement/tests/test_<thème>.py -q` depuis la racine du dépôt (ton code, dans `mon_travail/`). Un test `⏳` est un kata pas encore écrit.

### P08.7 — Des séquences de longueurs variables 🔨 ★★ ⏱️ 50 min
*P08 §1 · `katas/sequences.py` · tests : `test_sequences.py`*

Chaque objet de TriVision passe sous une barre de pesée qui donne une lecture toutes les 10 ms : un objet court en donne peu, un objet long beaucoup. Écris :
- `SequenceDataset`, un dataset *map-style* de séquences d'entiers et de leurs labels ;
- `pad_collate`, la `collate_fn` qui complète les séquences d'un batch jusqu'à la plus longue et rend aussi leurs vraies longueurs ;
- `padding_mask`, le masque des positions réelles ;
- `BucketBatchSampler`, un échantillonneur de batches qui regroupe les séquences de longueurs voisines, et dont l'ordre des batches change à chaque epoch de façon reproductible (`set_epoch`).

Le contrat complet (formes, types, erreurs, exemples) est dans les docstrings.

### P08.8 — Un checkpoint complet, une reprise au bit près 🔨 ★★★ ⏱️ 55 min
*P08 §3 · `katas/checkpoint.py` · tests : `test_checkpoint.py`*

Écris `capture_rng_states`, `restore_rng_states`, `save_checkpoint` (atomique) et `load_checkpoint`. Le test décisif entraîne un petit modèle (dropout, AdamW, planning, `DataLoader` mélangé) **4 epochs d'une traite**, puis **2 epochs, sauvegarde, objets neufs, reprise, 2 epochs**, et compare au bit près les losses, des tirages de `random` et les poids. `train.py` (lab, étapes E et F) se sert de **ton** kata.

### P08.9 — La loss initiale attendue 🔨 ★ ⏱️ 25 min
*P08 §4 · `katas/initial_loss.py` · tests : `test_initial_loss.py`*

Écris `class_frequencies`, `expected_initial_loss` (logits égaux, ou dernière couche initialisée sur les fréquences des classes), `init_last_layer_with_priors` et `measure_initial_loss` (une moyenne sur les exemples, sans changer le modèle). `sanity.py` (lab, étape C) et l'enquête (étape H) s'en servent.

### P08.10 — Le contrôle « surapprend un batch » 🔨 ★★ ⏱️ 25 min
*P08 §4 et §5 · `katas/overfit_check.py` · tests : `test_overfit_check.py`*

Écris `overfit_one_batch` : sur une **copie** du modèle, des pas d'Adam sur un même batch, jusqu'à une loss sous un seuil ou jusqu'à un nombre maximal de pas. Les tests l'essaient sur un modèle sain (il doit réussir) et sur deux modèles cassés (il doit échouer).

### P08.11 — Le range test du learning rate 🔨 ★★★ ⏱️ 1 h
*P08 §4 · `katas/lr_finder.py` · tests : `test_lr_finder.py`*

Écris `lr_schedule` (une progression géométrique), `lr_range_test` (learning rate croissant à chaque batch, loss lissée avec correction du biais, arrêt sur divergence, modèle et optimiseur **remis dans leur état d'avant**) et `suggest_lr` (le learning rate du minimum, divisé par 10). Un des tests vérifie que ta suggestion reste sous la limite de stabilité $2/\lambda_{\max}$ d'une régression linéaire (ch. 19, §19.2.1).

---

## 🐛 Débogage

> Chaque fichier contient du code **qui tourne** mais qui est faux. Trouve le bug, corrige-le dans **ta copie**, et explique dans ta feuille : le symptôme observé, la cause, la correction. Les tests disent si c'est réparé.

### P08.12 — Images et labels mélangés à part 🐛 ★ ⏱️ 10 min
*P08 §4 · `katas/split_bug.py` · tests : `test_split_bug.py`*

`train_val_split` découpe des images en entraînement et validation. Un modèle entraîné sur sa sortie reste au niveau du hasard, et sa loss ne quitte pas $\ln 10$.

### P08.13 — La validation qui change à chaque appel 🐛 ★ ⏱️ 15 min
*P08 §4 · `katas/validation_bug.py` · tests : `test_validation_bug.py`*

`evaluate` mesure un modèle (avec dropout et batchnorm) sur une validation. Deux appels de suite donnent deux résultats différents, et le modèle n'est plus tout à fait le même après l'appel.

### P08.14 — Le classifieur qui plafonne 🐛 ★★ ⏱️ 15 min
*P08 §4 · `katas/classifier_bug.py` · tests : `test_classifier_bug.py`*

`train_classifier` entraîne un petit réseau sur cinq nuages de points bien séparés. La loss baisse, puis s'arrête loin de 0, quel que soit le nombre d'epochs. Note la valeur où elle s'arrête : elle n'est pas due au hasard.

### P08.15 — Les images brouillées 🐛 ★ ⏱️ 15 min
*P08 §4 · `katas/camera_bug.py` · tests : `test_camera_bug.py`*

`to_model_input` convertit des images de caméra `(N, H, W, C)` en `uint8` pour un CNN PyTorch. Un CNN nourri par sa sortie n'apprend presque rien, sans aucun message d'erreur.

### P08.16 — La loss qui explose en silence 🐛 ★★ ⏱️ 25 min
*P08 §4 · `katas/price_bug.py` · tests : `test_price_bug.py`*

`train_price_model` ajuste une régression linéaire par descente de gradient. Sa liste de losses grandit, déborde vers `inf`, puis devient `nan`, et l'entraînement continue jusqu'au bout comme si de rien n'était. Corrige-le de deux façons : une **garde** qui arrête l'entraînement au premier NaN, avec un message utile ; et un learning rate par défaut qui converge. Justifie ton learning rate par un calcul (ch. 19, §19.2.1), pas par des essais.

---

## 🧪 Labs

### P08.17 — Fashion-MNIST, entraîné comme un professionnel 🧪 🔮 📏 ★★ ⏱️ 1 h 45
*P08 §1 à §5 · `03_lab.md`, étapes A à F*

Suis le lab. Ce qui est évalué (dans ta feuille de réponses) :

1. **Étape B** : ce que tu as vérifié sur `batch.png` et dans les deux lignes de `look.py`, et pourquoi.
2. **Étape C** : tes deux prédictions **écrites avant** d'exécuter, la sortie de `sanity.py` et de `test_fmnist.py` avec **tes** katas, et ta comparaison.
3. **Étape D** : ta prédiction, la suggestion de **ton** range test, ton tableau des trois learning rates, et ta conclusion.
4. **Étape E** : ton tableau de mesures (durée d'une epoch, `val_acc` et `test_acc`), et une capture ou une description de ton run dans MLflow.
5. **Étape F** : tes deux prédictions, les deux verdicts de `same_weights.py`, et l'explication de chacun.

### P08.18 — TriVision : les données, puis l'enquête 🧪 🔮 📏 ★★ ⏱️ 1 h 15
*P08 §1, §4 et §6 · `03_lab.md`, étapes G et H*

1. **Étape G** : la sortie de `trivision.py check` et de `split`, ta prédiction puis ton tableau de `bench_loading.py`, et **ta fiche des données de TriVision** (le modèle de la fiche §6, complété par ses faits et par tes vérifications).
2. **Étape H** : ton **journal d'enquête** (pour chaque bug : le symptôme, l'hypothèse, le contrôle et son résultat, la correction), les trois corrections dans ta copie de `mystery_train.py`, et la preuve des trois conditions de l'étape H4 (la sortie finale et le surapprentissage d'un batch).

---

## 💼 Entretiens

> Réponds **à voix haute**, en une minute, sans notes ; enregistre-toi si tu peux. Puis compare avec la réponse modèle de `05_solutions.md`.

### P08.19 — « Votre modèle n'apprend pas : que faites-vous ? » 💼 ★★ ⏱️ 5 min
*P08 §4*

Relances probables : « Et si la loss initiale est normale ? » ; « Comment trouvez-vous le learning rate ? » ; « Racontez-moi un bug de ce genre que vous avez trouvé. »

### P08.20 — « Comment reprenez-vous un entraînement interrompu ? » 💼 ★★ ⏱️ 5 min
*P08 §3*

Relances probables : « Comment savez-vous que la reprise est exacte ? » ; « Et si le processus meurt pendant la sauvegarde ? » ; « Et sur une autre machine ? »

### P08.21 — « Comment testez-vous du code de deep learning ? » 💼 ★★ ⏱️ 5 min
*P08 §5*

Relances probables : « On ne connaît pas la bonne sortie d'un réseau : que testez-vous alors ? » ; « Comment évitez-vous des tests lents ou instables ? » ; « Qu'est-ce qui tourne dans votre CI, et qu'est-ce qui tourne la nuit ? »
