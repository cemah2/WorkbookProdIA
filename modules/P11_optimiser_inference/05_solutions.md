# P11 · Solutions

> Les valeurs mesurées viennent de la machine de génération : 2 vCPU d'un Xeon de génération Sapphire Rapids (avec AMX et bfloat16), Python 3.13, PyTorch 2.11.0, ONNX Runtime 1.32.0, OpenVINO 2026.5.0 ; toutes les sorties sont dans `solutions/lab/references_generation.txt`.

### P11.1 — Lire un profil de latence

a) Deux explications classiques : **l'échauffement** n'a pas été fait (ou pas assez : les premiers appels, plus lents, sont dans les mesures), ou **un autre programme** a pris des cœurs pendant quelques appels. Au batch de 1, un appel dure 4 ms : quelques millisecondes de dérangement doublent sa durée ; à 31 ms, elles se diluent. Vérifier : relancer avec un échauffement plus long, machine au repos, et regarder les durées dans l'ordre (sont-ce les premières ?).

b) Budget de 12 ms : les batches 1 (9,8 ms) et 4 (11,0 ms) passent ; le meilleur débit est au batch de 4 (410 images/s) : `best_batch_size` répond **4**. Budget de 5 ms : aucune ligne n'a une p99 ≤ 5 ms (la p99 du batch 1 vaut 9,8 ms) : **None**.

c) Non, pas tel quel : pour faire un batch de 4, la première pièce attend les trois suivantes, soit 3 × 20 = 60 ms, avant même le calcul. Le profil mesure le temps de **calcul** d'un batch prêt ; la latence vue par une pièce ajoute l'attente du batch. Un serveur qui regroupe les requêtes (le *batching dynamique*, P12) fixe donc une attente maximale. Pour des pièces qui arrivent une par une et un budget de 12 ms : le batch de 1.

d) Dès 16 images, chaque appel a assez de travail pour occuper tous les cœurs : un batch plus grand n'ajoute plus de parallélisme, il allonge seulement chaque appel (le débit plafonne, autour de 540 images/s, la limite de calcul de la machine).

e) Les 100 appels. Sur 20 appels, la p99 se lit entre les deux plus grandes valeurs (à 0,81 du chemin de la 19ᵉ à la 20ᵉ) : un seul appel lent la fait, ou ne la fait pas si aucun n'est tombé dans l'échantillon. 4,7 ms sur 20 appels et 9,8 ms sur 100 disent la même chose : 1 à 2 % des appels sont lents, et 20 appels n'en avaient attrapé aucun.

**Erreurs fréquentes** : lire la p50 au lieu de la p99 pour le budget ; croire qu'un batch plus grand est toujours meilleur ; oublier l'attente du batch dans la latence.

### P11.2 — Ce que contient un fichier ONNX

a) 220 254 paramètres × 4 octets = 881 016 octets ≈ 0,9 Mo ; le graphe lui-même (18 nœuds) ne pèse presque rien.

b) Fondues dans les convolutions : en mode évaluation, une BatchNorm calcule $y = \gamma\,(x - \mu)/\sqrt{\sigma^2 + \epsilon} + \beta$ avec des statistiques figées, soit une multiplication et une addition par canal ; on les reporte dans les poids (multipliés) et le biais (décalé) de la convolution précédente. L'exportateur le fait (passe d'optimisation de `torch.onnx.export`) ; ONNX Runtime le ferait aussi à l'ouverture de la session.

c) `Cast` convertit les pixels `uint8` en float32, `Div` divise par 255, `Sub` retire la moyenne (la seconde `Div` divise par l'écart type) : c'est la normalisation de `Deployable`. Dans le fichier, le prétraitement voyage avec les poids : le service envoie les images brutes, et ne peut plus se tromper de moyenne ou d'ordre des opérations (le décalage entre entraînement et service, *training-serving skew*).

d) `'batch'` est une dimension **nommée et libre** : le graphe accepte n'importe quel nombre d'images. Sans `dynamic_shapes`, la ligne afficherait `UINT8 [2, 3, 96, 128]` (la taille de l'exemple d'`export.py`), et un batch d'une autre taille serait refusé.

e) (1) **Vrai** : il suffit d'ONNX Runtime (ou d'un autre moteur) ; ni Python ni PyTorch ne sont nécessaires (un service en C++ peut le charger). (2) **Faux** : l'ordre des additions change (fusions, autres noyaux de calcul) ; l'étape B mesure 3,6 × 10⁻⁶ d'écart sur les logits. (3) **Faux** : `torch.export` refuse un `if` qui dépend des valeurs d'un tenseur (une erreur qui cite la ligne) ; un `if` sur une constante ou une forme connue est figé dans la branche suivie par l'exemple.

### P11.3 — Échelle et point zéro, à la main

a) Plage $[0 ; 6{,}2]$ (elle contient déjà 0) : $s = 6{,}2/255 \approx 0{,}02431$, $z = 0 - \text{arrondi}(0/s) = 0$.
- 2,0 → $2{,}0/s \approx 82{,}26$ → **82** → $\hat{x} = 82\,s \approx 1{,}994$ (à $s/2$ près, comme prévu) ;
- 6,2 → **255** → 6,2 ;
- 7,0 → $287{,}9$, borné à **255** → 6,2 (saturé) ;
- −0,5 → $-20{,}6$ → $-21$, borné à **0** → 0 (saturé).

b) $s = 0{,}4/127 \approx 0{,}003150$ ; 0,25 → $79{,}4$ → **79** ; −0,4 → **−127** ; 0,001 → $0{,}32$ → **0** (trop petit pour une graduation). La plage utilise les entiers de −127 à 79 : **207 valeurs** sur 256 ; le côté négatif, plus large, fixe l'échelle, et une partie des entiers positifs (80 à 127) ne sert pas.

c) Par tenseur : $s = 2{,}0/127 \approx 0{,}0157$ ; le petit canal tient en $0{,}02/s \approx 1{,}3$ pas : il ne prend que **trois valeurs**, −1, 0 et 1. Presque toute son information est perdue. Par canal : son échelle propre, $0{,}02/127$, lui rend ses 255 valeurs. Conclusion : les poids se quantifient par canal, d'autant plus que les plages des canaux diffèrent (le cas de `layer4.1.conv2`, fiche §3).

d) 11 179 590 octets ≈ 11,2 Mo pour les poids. Le fichier quantifié fait 11 352 377 octets : il reste environ 0,17 Mo, qui contiennent les échelles et les points zéro (une paire par canal et par activation), les **biais**, gardés en int32 ou en float32, les poids de la normalisation, et la description du graphe (106 nœuds de plus : `QuantizeLinear`, `DequantizeLinear`).

e) Pour que le réel 0 soit représenté **exactement** : les zéros sont partout (remplissage des convolutions, sorties éteintes des ReLU, poids élagués). Si 0 tombait entre deux graduations, chaque zéro deviendrait une petite valeur non nulle, la même erreur répétée des milliers de fois, dans le même sens : un biais systématique.

### P11.4 — Quantifier, élaguer ou distiller ?

a) **Quantifier en int8** (statique, par canal) : 45 Mo → environ 11,4 Mo, et la caméra calcule justement en int8. Si 16 Mo restaient trop justes avec l'exécutable, on combinerait avec un modèle plus petit.

b) **Quantifier** (int8 statique par canal, U8S8 sur un Xeon avec VNNI) ou changer de moteur (ONNX Runtime ou OpenVINO) : la mesure de référence donne 2,4 fois pour le seul changement de moteur, puis 2,1 fois de plus en int8, pour 3 bascules sur 378. À mesurer sur la VM, mais c'est la première piste.

c) Qu'il mesure : un élagage **non structuré** laisse les matrices denses ; une convolution dense multiplie les zéros aussi vite que le reste. La mesure de référence (fiche §4) : 70 % de zéros, latence inchangée, et le fichier ONNX pèse toujours 44,8 Mo. Pour accélérer, il faudrait un élagage **structuré** (des canaux entiers retirés) ou un moteur parcimonieux ; et à 80 % sans réentraînement, l'accuracy s'effondre (0,331).

d) **Distiller** : le professeur étiquette (en probabilités adoucies) le million d'images sans étiquette, et l'élève, 20 fois plus petit, apprend sur 1 010 000 images au lieu de 10 000. C'est le cas où la distillation donne le plus ; puis quantifier l'élève.

e) La parcimonie **2:4** : dans chaque groupe de 4 poids consécutifs, 2 sont nuls ; les cœurs tensoriels des GPU NVIDIA depuis Ampere (A100) sautent ces zéros et doublent le débit des multiplications, avec TensorRT. Il faut élaguer selon ce motif, puis réentraîner.

### P11.5 — Le bon moteur pour la cible

a) **U8S8** (activations uint8, poids int8) : l'instruction VNNI `vpdpbusd` multiplie des octets **non signés** par des octets **signés** ; avec des activations int8, le moteur doit les convertir d'abord, et perd l'avantage (sur la machine de génération, S8S8 n'était pas plus rapide que float32). Les gains seront probablement **plus petits** que ceux de la machine de génération : celle-ci a AMX (des unités de calcul de matrices), que ta VM n'a pas ; la simulation de l'étape E (OpenVINO sans AMX) perd un tiers du débit int8 au batch de 32 (1 126 images/s au lieu de 1 752). Mais c'est ta mesure qui tranche.

b) « Dans quel type OpenVINO a-t-il calculé ? » Sur un Xeon qui a bfloat16 (et AMX), OpenVINO l'utilise **par défaut** : la mesure de référence donne 1,30 ms en bfloat16 contre 4,15 ms en float32 forcé (`INFERENCE_PRECISION_HINT`). Il compare un modèle en bfloat16 à un modèle en float32 : il faut fixer la précision des deux côtés, et vérifier l'accord.

c) Le fichier contient des points zéro non nuls (une quantification asymétrique, comme les activations uint8 d'ONNX Runtime) ; TensorRT ne connaît que la quantification **symétrique**. Dans `quantize_onnx.py`, c'est l'option `--tensorrt` : activations et poids en int8, avec `extra_options={"ActivationSymmetric": True, "WeightSymmetric": True}`.

d) Un moteur TensorRT est construit pour **un** modèle de GPU (et une version de TensorRT) : sur une autre carte, il refuse de se charger (ou se reconstruit, si on l'a permis). On déploie le fichier **ONNX**, et on construit le moteur sur la machine cible, ou dans une étape de construction par type de GPU.

e) `AttributeError` : TensorRT 11 a retiré `BuilderFlag.FP16` (et tout le typage faible). On convertit d'abord le fichier ONNX en float16 (l'outil AutoCast de NVIDIA ModelOpt, ou le convertisseur `onnxruntime.transformers.float16`, comme le kit), puis on construit un réseau fortement typé : les types du fichier décident de la précision.

### P11.6 — Le budget de perte d'accuracy

a) Par canal (U8S8) : $337 + 2 - 1 = 338$ justes, accuracy $338/378 = 0{,}894$ ; accord $(378 - 3)/378 = 0{,}992$. Par tenseur (S8S8) : $337 + 2 - 11 = 328$ (les 3 erreurs changées en une autre ne comptent pas), accuracy $0{,}868$ ; accord $(378 - 16)/378 = 0{,}958$.

b) Non : les deux intervalles se chevauchent largement ($[0{,}856 ; 0{,}919]$ et $[0{,}830 ; 0{,}898]$) ; comparées comme deux expériences indépendantes, ces accuracies ne se départagent pas. Mais les deux versions répondent aux **mêmes** images : la question devient « parmi les images où elles diffèrent, dans quel sens ? ». Par tenseur, 11 erreurs créées pour 2 corrigées : un déséquilibre très net (le test de McNemar, qui ne regarde que ces bascules, le jugerait significatif au seuil de 5 % ; avec 13 bascules discordantes, la probabilité d'un partage aussi inégal, 11 contre 2 ou pire, par hasard, est d'environ 2 %). Par canal, 2 contre 1 : rien à signaler.

c) $55/61 \approx 0{,}902$ sur le métal, contre 0,958 sur l'ensemble : la quantification par tenseur abîme surtout une classe. Une moyenne globale cache ce genre de dégât ; on surveille l'accord **par classe**, et en particulier pour les classes rares (`trash`, 21 images), où une seule bascule fait perdre près de 5 points d'accord ($1/21$) ; sur si peu d'images, on suit le nombre de bascules plutôt qu'un pourcentage.

d) Un exemple : « p99 au batch de 1 ≤ 5 ms sur le PC de la ligne ; accuracy de validation ≥ celle du modèle float32 moins 1 point ; accord ≥ 0,98, et aucune classe sous 0,95. » Il retient la version **par canal** (0,894, 0,992, 3 bascules) et écarte la version par tenseur (accord 0,958, métal à 0,902). Écrit avant la mesure, ce budget ne peut pas être ajusté pour faire passer une variante.

### P11.7 — Quantifier et déquantifier

```python
def affine_params(x_min, x_max, *, qmin=-128, qmax=127, symmetric=False):
    if x_min > x_max:
        raise ValueError(f"x_min ({x_min}) must not exceed x_max ({x_max})")
    if qmin >= qmax:
        raise ValueError(f"qmin ({qmin}) must be smaller than qmax ({qmax})")
    if symmetric and qmin >= 0:
        raise ValueError("a symmetric range needs signed integers (qmin < 0)")
    x_min, x_max = min(float(x_min), 0.0), max(float(x_max), 0.0)
    if symmetric:
        scale = max(abs(x_min), abs(x_max)) / qmax
        return (scale if scale > 0 else 1.0), 0
    scale = (x_max - x_min) / (qmax - qmin)
    if scale == 0:
        scale = 1.0
    zero_point = qmin - round(x_min / scale)
    return scale, int(min(max(zero_point, qmin), qmax))


def _along(values, x, axis):  # scales shaped to broadcast along `axis`
    values = torch.as_tensor(values, dtype=torch.float64)
    if axis is None:
        return values
    shape = [1] * x.dim()
    shape[axis] = -1
    return values.reshape(shape)


def quantize(x, scale, zero_point, *, qmin=-128, qmax=127, axis=None):
    q = torch.round(x.to(torch.float64) / _along(scale, x, axis)) + _along(zero_point, x, axis)
    return q.clamp(qmin, qmax).to(torch.int32)


def dequantize(q, scale, zero_point, *, axis=None):
    back = (q.to(torch.float64) - _along(zero_point, q, axis)) * _along(scale, q, axis)
    return back.to(torch.float32)
```

`per_channel_params` range un canal par ligne (`w.movedim(axis, 0).reshape(w.shape[axis], -1)`), prend le minimum et le maximum de chaque ligne et appelle `affine_params` ; `round_trip_error` quantifie puis déquantifie et renvoie la moyenne des écarts absolus (le code complet est dans `solutions/katas/quantize.py`).

**Démarche** : la formule de la fiche §3, avec ses trois précautions : la plage élargie à 0, l'échelle nulle remplacée par 1, le point zéro borné. Le calcul en float64 évite qu'un quotient comme $0{,}3/0{,}1$ tombe à $2{,}9999998$ en float32 et s'arrondisse du mauvais côté. Les tests comparent à `torch.quantize_per_tensor` (int8 et uint8), à `torch.quantize_per_channel` (axes 0 et 1) et à `torch.fake_quantize_per_tensor_affine`, puis vérifient qu'avec des canaux d'échelles très différentes, l'erreur moyenne par canal est moins de la moitié de celle par tenseur. Sur ton modèle (lab, étape D5), la référence donne `per tensor 5.325e-04, per channel 1.538e-04`.

**Erreurs fréquentes** : `int(x / s + 0.5)` (arrondit les demis toujours vers le haut, et mal les négatifs ; `torch.round` arrondit au pair) ; oublier d'élargir la plage à 0 (le point zéro sort de $[q_{\min}, q_{\max}]$) ; borner avant d'ajouter le point zéro ; une échelle par canal de forme `(C,)` qui se diffuse sur la **dernière** dimension au lieu de l'axe demandé (pas d'erreur si les tailles coïncident : de mauvaises valeurs) ; renvoyer des `torch.int8` (débordent dès que $q_{\max} > 127$, en uint8).

**Variante** : PyTorch a ses propres tenseurs quantifiés (`torch.quantize_per_channel(...).int_repr()`, les oracles des tests), et ses observateurs (`MinMaxObserver`, dans `torch.ao.quantization`, dépréciés au profit de torchao) calculent ces mêmes paramètres pendant la calibration.

### P11.8 — Un banc de latence par taille de batch

```python
def latency_profile(run, batch_sizes, *, warmup=5, iters=50, clock=time.perf_counter):
    if not batch_sizes or min(batch_sizes) < 1:
        raise ValueError(f"batch sizes must be >= 1, got {list(batch_sizes)}")
    if iters < 1 or warmup < 0:
        raise ValueError(f"need iters >= 1 and warmup >= 0, got iters={iters}, warmup={warmup}")
    profile = {}
    for b in batch_sizes:
        for _ in range(warmup):
            run(b)
        seconds = []
        for _ in range(iters):
            start = clock()
            run(b)
            seconds.append(clock() - start)
        ms = np.asarray(seconds) * 1000
        p50, p95, p99 = np.percentile(ms, [50, 95, 99])
        profile[b] = {
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
            "mean_ms": float(ms.mean()),
            "images_per_s": b * iters / float(np.sum(seconds)),
        }
    return profile


def best_batch_size(profile, p99_budget_ms):
    ok = [b for b, stats in profile.items() if stats["p99_ms"] <= p99_budget_ms]
    if not ok:
        return None
    return max(sorted(ok), key=lambda b: profile[b]["images_per_s"])
```

`budget_report` trie les tailles et formate chaque ligne avec `f"b={b}: p50 {p50:.2f} ms, p99 {p99:.2f} ms, {ips:.0f} img/s, ok"` (ou `over budget`).

**Démarche** : P09.7 a posé l'échauffement et le chronométrage d'un appel ; P06.9, les percentiles. Ici, les deux se combinent par taille de batch, et le débit se calcule sur la **somme** des durées mesurées (pas sur la durée totale de la boucle, qui inclurait l'échauffement). Les tests font durer chaque appel d'échauffement une seconde entière sur une horloge factice : si l'échauffement était chronométré, les percentiles exploseraient (le message d'échec le suggère). `max` sur une liste **triée** rend, à débit égal, la première rencontrée : la plus petite taille.

**Erreurs fréquentes** : chronométrer toute la boucle puis diviser (on perd la distribution, donc les percentiles) ; lire l'horloge **une** fois par appel (`start` repris de l'itération précédente : l'écriture dans la liste est comptée) ; `max(ok, key=…)` sans tri (à débit égal, le résultat dépend de l'ordre du dictionnaire) ; oublier `float(...)` (des `np.float64` : les tests acceptent les égalités numériques, mais un JSON, par exemple, n'en veut pas).

**Variante** : un vrai service mesure de bout en bout (réseau, sérialisation, attente du batch), et sous charge : plusieurs clients simultanés, comme locust en P06. Le profil d'un modèle seul donne la borne basse.

### P11.9 — La loss de distillation

```python
def soft_targets(logits, temperature):
    if temperature <= 0:
        raise ValueError(f"the temperature must be > 0, got {temperature}")
    return torch.softmax(logits / temperature, dim=-1)


def distillation_loss(student_logits, teacher_logits, labels, *, temperature=4.0, alpha=0.5):
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    p_teacher = soft_targets(teacher_logits.detach(), temperature)
    log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
    soft = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * temperature**2
    hard = F.cross_entropy(student_logits, labels)
    return alpha * soft + (1 - alpha) * hard
```

**Démarche** : la formule de la fiche §4. `F.kl_div(input, target)` calcule la KL de `target` vers la distribution dont `input` est le **logarithme** : l'ordre des arguments est l'inverse de la notation $\mathrm{KL}(p \parallel q)$, le piège classique (workbookIA §6.9 insiste sur le sens). `reduction="batchmean"` divise la somme par le nombre d'exemples, ce qui donne la vraie moyenne de la KL ; `"mean"` diviserait aussi par le nombre de classes. `log_softmax` reste fini avec des logits de ±1 000, là où `torch.log(torch.softmax(...))` donne `-inf`. Pourquoi $T^2$ : le gradient de la KL par rapport aux logits de l'élève vaut $(p_{\text{élève}} - p_{\text{prof}})/T$, et la différence de probabilités adoucies rétrécit elle-même comme $1/T$ ; le produit, comme $1/T^2$. Le test le vérifie : à $T = 10$ et $T = 40$, la norme du gradient reste la même à 25 % près.

**Erreurs fréquentes** : `F.kl_div(p_teacher.log(), p_student)` (le sens inversé : une autre quantité, et le gradient part vers le professeur) ; oublier `detach()` (le gradient remonte dans le professeur, et son entraînement le modifie s'il est dans l'optimiseur) ; calculer l'entropie croisée sur les logits divisés par $T$ ; `reduction="mean"` (6 fois trop petit avec 6 classes).

**Variante** : l'entraînement de référence (lab, étape G) : 0,738 seul, 0,741 avec $\alpha = 0{,}5$, 0,749 avec $\alpha = 0{,}9$, tous dans le bruit. Avec un élève plus large (`trinet(width=48)`, environ 4 fois plus de paramètres), ou de nombreuses images sans étiquette, l'écart avec l'entraînement seul est généralement plus net : à mesurer.

### P11.10 — La parité entre deux versions d'un modèle

```python
def _as_array(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def compare_outputs(reference, candidate, *, atol=1e-4, rtol=1e-3):
    ref, cand = _as_array(reference), _as_array(candidate)
    if ref.shape != cand.shape or ref.ndim != 2:
        raise ValueError(
            f"expected two 2-D arrays of the same shape, got {ref.shape} and {cand.shape}"
        )
    diff = np.abs(cand - ref)
    max_abs = float(diff.max()) if diff.size else 0.0
    scale = float(np.abs(ref).max()) if ref.size else 0.0
    same = ref.argmax(axis=1) == cand.argmax(axis=1)
    return {
        "max_abs": max_abs,
        "max_rel": max_abs / scale if scale > 0 else 0.0,
        "allclose": bool(np.isfinite(cand).all())
        and bool((diff <= atol + rtol * np.abs(ref)).all()),
        "agreement": float(same.mean()) if len(same) else 1.0,
        "flips": [int(i) for i in np.flatnonzero(~same)],
    }


def ort_run(path, inputs):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {session.get_inputs()[0].name: inputs})[0]


def check_export(model, onnx_path, inputs, *, atol=1e-4, rtol=1e-3):
    model.eval()
    with torch.inference_mode():
        reference = model(inputs)
    return compare_outputs(reference, ort_run(onnx_path, inputs.numpy()), atol=atol, rtol=rtol)
```

**Démarche** : `np.allclose` sert d'oracle, et sa règle est asymétrique (la tolérance relative porte sur la **référence**) : on la recopie, sans oublier les NaN (une comparaison avec NaN est toujours fausse, mais `diff <= …` sur un NaN donne `False`, et `isfinite` attrape aussi les infinis). Le nom de l'entrée se lit sur la session : le test donne un fichier dont l'entrée s'appelle `pixels`. Le dernier test passe un modèle **en mode entraînement** à `check_export` : sans `model.eval()`, la BatchNorm calcule ses statistiques sur le batch, et les sorties s'écartent nettement de celles du graphe exporté.

**Erreurs fréquentes** : `{"images": inputs}` écrit en dur ; `max_rel` calculé élément par élément (des divisions par des logits proches de 0 font des rapports énormes, qui ne disent rien) ; oublier la conversion des tenseurs (`np.asarray` sur un tenseur qui demande un gradient échoue) ; `torch.no_grad()` sans `model.eval()` (pas de gradient, mais toujours le mode entraînement).

**Variante** : `torch.onnx.export(..., verify=True)` fait une partie de ce contrôle à l'export ; en CI, on garde un fichier de logits attendus (le *golden set*) plutôt que le modèle PyTorch, pour tester le service sans PyTorch.

### P11.11 — L'élagage par magnitude

```python
def prunable_weights(model):
    return [
        (f"{name}.weight", module.weight)
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d | nn.Linear)
    ]


def _keep_largest(scores, sparsity):
    keep = torch.ones_like(scores, dtype=torch.bool)
    k = round(sparsity * scores.numel())
    if k > 0:
        keep[torch.topk(scores, k, largest=False).indices] = False
    return keep


def magnitude_masks(model, sparsity, *, scope="global"):
    if not 0 <= sparsity < 1:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    if scope not in ("global", "layer"):
        raise ValueError(f'scope must be "global" or "layer", got {scope!r}')
    weights = prunable_weights(model)
    if scope == "layer":
        return {
            n: _keep_largest(w.detach().abs().flatten(), sparsity).view_as(w) for n, w in weights
        }
    keep = _keep_largest(torch.cat([w.detach().abs().flatten() for _, w in weights]), sparsity)
    masks, start = {}, 0
    for name, w in weights:
        masks[name] = keep[start : start + w.numel()].view_as(w)
        start += w.numel()
    return masks


def apply_masks(model, masks):
    weights = dict(prunable_weights(model))
    with torch.no_grad():
        for name, mask in masks.items():
            weights[name].mul_(mask)
```

`sparsity_report` compte les poids exactement nuls, au total et par poids (code complet dans `solutions/katas/prune.py`).

**Démarche** : la même règle que `torch.nn.utils.prune` (`L1Unstructured`) : le nombre de poids retirés est `round(sparsity * n)`, et `torch.topk(..., largest=False)` les choisit, ce qui décide aussi des égalités. Pour le global, les valeurs absolues de toutes les couches sont concaténées dans l'ordre de `prunable_weights`, puis le masque est redécoupé dans le même ordre. Le dernier test multiplie par 0,01 les poids de la couche finale : l'élagage global la vide la première, ce qui montre aussi son défaut (une couche entière peut disparaître).

**Erreurs fréquentes** : un seuil `w.abs() < quantile` (les égalités et l'arrondi du quantile ne retirent pas exactement k poids) ; élaguer les biais et la BatchNorm ; `weight * mask` sans `_` (un nouveau tenseur, le modèle ne change pas) ; modifier les poids dans `magnitude_masks` (le contrat demande seulement les masques).

**Variante** : `torch.nn.utils.prune` ne change pas les poids : il ajoute un paramètre `weight_orig`, un tampon `weight_mask` et un *hook* (P07 §5) qui recalcule `weight = weight_orig * weight_mask` avant chaque passe ; `prune.remove` rend ensuite l'élagage permanent. C'est commode pour réentraîner (les masques restent appliqués), au prix de deux fois plus de mémoire.

### P11.12 — Un export que le serveur refuse

```python
def export_for_serving(model, path, *, height=96, width=128):
    model.eval()
    example = torch.randint(0, 256, (2, 3, height, width), dtype=torch.uint8)  # bug 2: uint8
    torch.onnx.export(
        model,
        (example,),
        path,
        input_names=["images"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),  # bug 1: a free batch dimension
        dynamo=True,
    )
    return Path(path)
```

**La reproduction** affiche d'abord `[('images', [1, 3, 96, 128], 'tensor(float)')]` : une entrée en float32, de batch 1. Puis :
- `uint8 (1, 3, 96, 128) -> [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Unexpected input data type. Actual: (tensor(uint8)) , expected: (tensor(float))` : causé par `example = torch.rand(1, 3, height, width)`, un exemple en float32 ; le graphe prend le **type** de l'exemple, et la conversion `images.float()` de `forward` n'y laisse aucune trace (sur un float32, elle ne fait rien) ;
- `float32 (8, 3, 96, 128) -> [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: images for the following indices` (la ligne suivante dit `index: 0 Got: 8 Expected: 1`) : causé par l'**absence** de `dynamic_shapes` ; toutes les dimensions sont celles de l'exemple.

**Erreurs fréquentes** : corriger un seul des deux bugs (les tests en vérifient trois choses : le type, la dimension libre, des batches de 1, 8 et 3) ; `dynamic_shapes={"x": …}` (les clés doivent être les noms des arguments de `forward`, ici `images` ; le tuple évite la question) ; un exemple uint8 créé par `torch.rand(...).to(torch.uint8)` (que des zéros : ça marche, mais un exemple réaliste attrape plus de problèmes).

**Variante** : l'ancien exportateur (`dynamo=False`) déclarait les dimensions libres avec `dynamic_axes={"images": {0: "batch"}}` ; tu le liras dans du code plus ancien.

### P11.13 — Le modèle TriVision sur ton Xeon

**Étapes A et B.** Ta validation doit retrouver l'accuracy de ton run de PJ2 (référence : 337/378 = 0,892). La description du graphe : 44,8 Mo = 11,2 millions de poids × 4 octets ; une entrée `UINT8 ['batch', 3, 96, 128]` (dimension libre nommée `batch`) ; 20 `Conv` = les 20 convolutions de ResNet-18 (dont les 3 convolutions 1 × 1 des raccourcis) ; aucune `BatchNormalization` : fondues dans les convolutions ; `Cast`, `Div`, `Sub` : la normalisation de `Deployable` ; `max_abs` de l'ordre de 10⁻⁶ parce que les deux moteurs n'additionnent pas dans le même ordre.

**Étape C.** Accélération due au moteur (référence) : $9{,}16/3{,}74 = 2{,}4$ ; due aux seules optimisations de graphe : $6{,}23/3{,}74 = 1{,}7$. Sur ta VM, le rapport PyTorch / ONNX Runtime au batch de 1 dépend du coût fixe de chaque opération en mode eager, qui ne diminue pas avec les threads ; il devrait rester de l'ordre de 2 ou plus. La latence au batch de 1 ne baisse pas proportionnellement aux threads (référence : 1 thread 7,51 ms, 2 threads 3,74 ms ; à 12 threads, attends-toi à bien moins que 6 fois mieux que 2 threads), le débit d'un gros batch suit mieux.

**Étape D.** La version retenue doit être la plus rapide **parmi celles qui gardent l'accord** : sur la machine de génération, `ort-int8-u8` (1,76 ms, accord 0,992). La calibration sur 50 images (référence) : 5 bascules au lieu de 3, accuracy 0,884 au lieu de 0,894, vitesse inchangée. L'erreur d'aller-retour : `per tensor 5.325e-04, per channel 1.538e-04` sur le modèle de référence ; sur le tien, du même ordre, et toujours plus petite par canal.

**Étape E.** Sur ta VM, OpenVINO calcule en float32 (pas de bfloat16) ; la ligne simulée de la référence (1,72 ms et 1 126 images/s en int8) est la prévision. Si `ov-int8` y bat nettement `ort-int8-u8`, c'est que le compilateur d'OpenVINO tire mieux parti de VNNI sur ce modèle ; s'ils sont proches, le choix se fera sur la simplicité du service.

**Étape F.** (1) Le global retire les poids là où ils sont petits, c'est-à-dire surtout dans les grosses couches de la fin, très redondantes ; le par couche impose la même proportion à la première convolution (9 408 poids), qui n'a aucune marge. (2) Une convolution dense multiplie chaque poids, nul ou non : même nombre d'opérations, même temps ; et le fichier ONNX stocke tous les poids, zéros compris (seule la compression, gzip, voit les zéros : 16,6 Mo à 70 %). (3) Un élagage **structuré** (retirer des canaux entiers et reconstruire des couches plus étroites), ou un moteur et un matériel qui sautent les zéros (parcimonie 2:4 sur les GPU NVIDIA depuis Ampere ; sur CPU, des noyaux parcimonieux spécialisés).

**Étape G.** Référence : 0,738 seul, 0,741 distillé ; l'élève répond en 0,9 à 1,2 ms dans ONNX Runtime, le professeur int8 en 1,76 ms, avec 15 points d'accuracy de plus. Conclusion attendue : sur ce problème, le petit CNN est trop petit pour imiter ResNet-18 ; la quantification du professeur approche sa vitesse (1,76 ms contre 0,9 à 1,2 ms) sans rien perdre en accuracy.

### P11.14 — TensorRT sur une T4

Pas de référence mesurée : l'étape H n'a pas pu être exécutée à la génération (pas de GPU). Garde tes mesures dans ta feuille : envoyées avec ton retour d'étude (demande E de `docs/METHODE.md`), elles deviendront la référence du module. Ce qu'on attend de ta réponse :
- **La précision pour la T4** : float16 ou int8, selon l'accord ; la T4 calcule 8 fois plus vite en float16 mixte qu'en float32 (65 contre 8,1 TFLOPS annoncés, P09), et l'int8 de TensorRT doit encore gagner au batch de 32. L'int8 symétrique a coûté, sur CPU, 0,881 d'accuracy et 97,4 % d'accord : à confirmer sur le GPU.
- **La comparaison avec ton Xeon** : au batch de 1, un si petit modèle (11 millions de paramètres, des images de 128 × 96) occupe mal un GPU, et le Xeon en int8 n'est pas loin ; au batch de 32, le GPU l'emporte nettement.
- **TensorRT contre PyTorch en float16** : les fusions de couches et le choix des noyaux par chronométrage (le moteur), et l'absence de Python à chaque opération ; le gain est le plus grand aux petits batches.

### P11.15 — Le tableau latence et accuracy

**La référence** (machine de génération, budget de la fiche §6 : p99 ≤ 5 ms au batch de 1, accuracy ≥ 0,882, accord ≥ 0,98) élimine : PyTorch (p99 12,28 ms), ONNX Runtime sans optimisations (8,18), l'int8 dynamique (latence, accord), l'int8 par tenseur (latence, accord 0,958), l'int8 S8S8 par canal (p99 12,04 ms), OpenVINO float32 (8,03 ms), les deux élèves (accuracy), le modèle élagué (accuracy 0,881, accord 0,931). Restent :

| variante | p99 (ms) | accuracy | accord | Mo | mémoire (Mo) |
|---|---|---|---|---|---|
| `ort-fp32` | 4,66 | 0,892 | 1,000 | 44,8 | 282 |
| `ort-int8-u8` | 3,31 | 0,894 | 0,992 | 11,4 | 129 |
| `ov-int8` | 2,14 | 0,892 | 0,989 | 11,4 | 233 |

**Un choix argumenté** : `ort-int8-u8`. La marge de latence est confortable (3,31 ms pour 5), la mémoire la plus basse (129 Mo), le fichier 4 fois plus petit, et le service ne dépend que d'ONNX Runtime, qui servira aussi la référence float32 en secours (même fichier d'entrée, même code). `ov-int8` est plus rapide, mais ajoute une seconde bibliothèque, un temps de compilation au démarrage, et son avantage repose en partie sur AMX, absent du homelab. `ort-fp32` reste la solution de repli, sans aucune bascule. Le risque principal : 3 bascules sur 378, à surveiller par classe.

**D'une machine à l'autre**, les lignes qui changent le plus sont celles qui dépendent des instructions du processeur : l'int8 (VNNI, AMX), OpenVINO (bfloat16, AMX) ; les lignes float32 de PyTorch et d'ONNX Runtime changent surtout avec le nombre de cœurs. Ce qui ne change pas : les tailles, les accuracies, les accords (le même modèle sur les mêmes images, à l'ordre des additions près). Ton choix peut donc différer de la référence : c'est le tableau de **ta** cible qui décide.

### P11.16 — « Notre modèle est trop lent en production : que faites-vous ? »

**Réponse modèle.** « D'abord mesurer sur la machine de production : p50 et p99, débit, mémoire, pour plusieurs tailles de batch, et savoir où passe le temps (le modèle, le prétraitement, le réseau, l'attente). Si c'est le modèle, je procède du moins risqué au plus risqué. Un, changer de moteur sans toucher aux poids : export ONNX, ONNX Runtime ou OpenVINO sur CPU, TensorRT sur GPU ; sur un ResNet-18, j'ai mesuré 2,4 fois moins de latence rien qu'avec ONNX Runtime. Deux, quantifier en int8, statique, par canal, avec 200 images de calibration : encore 2 fois, pour 3 prédictions changées sur 378. Trois, seulement si ça ne suffit pas, un modèle plus petit, distillé. Chaque étape est validée contre un budget fixé d'avance : latence, accuracy, accord avec la version en production. »

**Relances** : « Par quoi commencez-vous ? » → la mesure, puis le changement de moteur (aucun risque sur les réponses, gain souvent important) ; vérifier aussi les threads et la taille de batch. « Et si l'int8 fait perdre 3 points ? » → regarder où (quelles classes, quelles couches : la première et la dernière sont souvent sensibles), essayer par canal, une calibration plus riche ou la méthode percentile, garder quelques couches en float32, puis la QAT. « Comment savez-vous que rien n'est cassé ? » → accord et bascules sur un jeu de référence, par classe, dans la CI, puis un déploiement en mode *shadow* qui compare aux réponses de l'ancienne version.

**Ce qui coûte cher** : proposer un GPU d'emblée sans avoir mesuré ; parler de moyenne au lieu de p99 ; annoncer un élagage non structuré pour accélérer un CPU.

### P11.17 — « Expliquez-moi la quantification int8 »

**Réponse modèle.** « On représente chaque réel par un entier de 8 bits : $q = \text{arrondi}(x/s) + z$, où l'échelle $s$ et le point zéro $z$ viennent de la plage à couvrir. Le modèle devient 4 fois plus petit, lit 4 fois moins de mémoire, et les processeurs qui ont des instructions de produits d'entiers, VNNI sur les Xeon, les cœurs tensoriels sur les GPU NVIDIA, calculent plus vite. Les poids se quantifient une fois, par canal, parce que leurs plages varient d'un canal à l'autre ; pour les activations, on mesure leur plage une fois sur quelques centaines d'images, c'est la quantification statique, ou à chaque appel, la dynamique, qui convient aux couches linéaires des Transformers mais pas aux convolutions. On juge le résultat sur l'accord avec le modèle float32, pas seulement sur l'accuracy. »

**Relances** : « Dynamique ou statique ? » → statique pour les CNN (dynamique mesurée 5 à 7 fois plus lente que float32 sur un ResNet-18) ; dynamique pour les LSTM et les Transformers, où les plages des activations varient beaucoup d'une entrée à l'autre. « Pourquoi par canal ? » → une seule échelle réglée sur le canal le plus large écrase les petits ; mesuré : 10 dB de bruit en moins sur une couche de ResNet-18, et 3 bascules au lieu de 16. « La QAT ? » → réentraîner avec une fausse quantification dans le `forward` et l'estimateur *straight-through* dans le `backward`, quand la quantification après entraînement perd trop, typiquement sur les petits modèles.

**Ce qui coûte cher** : confondre quantification et simple conversion de type (`x.to(torch.int8)` tronque et déborde) ; ignorer que le gain dépend du matériel ; calibrer sur le jeu de test.

### P11.18 — « ONNX, torch.export, TensorRT : quelle différence ? »

**Réponse modèle.** « `torch.export` capture un modèle PyTorch en graphe d'opérations, avec des formes symboliques : c'est l'étape de capture, qui refuse ce qu'elle ne sait pas figer. ONNX est un format de fichier ouvert : un graphe d'opérateurs standard et des poids, que `torch.onnx.export` produit à partir de cette capture, et que beaucoup de moteurs savent lire : ONNX Runtime, OpenVINO, TensorRT. TensorRT, enfin, est un compilateur de NVIDIA : il prend le graphe ONNX et construit un moteur optimisé pour **un** GPU précis, avec fusions, choix des noyaux, float16 ou int8. Donc : capture, format portable, compilation pour une cible. »

**Relances** : « Pourquoi ne pas servir PyTorch directement ? » → c'est possible, mais plus lourd (plusieurs centaines de Mo de mémoire, Python obligatoire) et plus lent en mode eager ; mesuré : 9,2 ms contre 3,7 ms avec ONNX Runtime pour le même modèle. « Que peut-on perdre à l'export ? » → le flux de contrôle qui dépend des données, les opérations personnalisées sans équivalent ONNX, la dimension de batch si on oublie de la libérer, le prétraitement s'il n'est pas dans le graphe. « Un moteur TensorRT se déploie-t-il partout ? » → non : il dépend du modèle de GPU et de la version de TensorRT ; on déploie l'ONNX et on construit le moteur sur la cible.

**Ce qui coûte cher** : dire qu'ONNX « accélère » (c'est le moteur qui accélère) ; ignorer la parité numérique ; présenter TorchScript comme l'avenir (il est en fin de vie).
