# Ressources gratuites

> Chaque module cite ses propres ressources, vérifiées à sa génération (BIBLE §17). Cette liste générale donne les références de base, par phase. Toutes sont gratuites ; la plupart sont en anglais.

## GPU en ligne (parties 🚀)

| Ressource | Pour quoi |
|---|---|
| [Kaggle Notebooks](https://www.kaggle.com/code) | **la plateforme par défaut** : deux T4 gratuites, environ 30 h par semaine (BIBLE §4.2) |
| [Google Colab](https://colab.research.google.com/) | secours gratuit ; Colab Pro (payant) donne accès à une L4 pour les extensions 🚀⁺ |
| [RunPod](https://www.runpod.io/) | location de machines GPU à l'heure, avec SSH (extensions 🚀⁺, projets PJ3 et PJ4) |
| [Modal](https://modal.com/) | crédits gratuits mensuels pour lancer des scripts sur GPU |

## Outils de l'ingénieur (phase 1)

| Ressource | Pour quoi |
|---|---|
| [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/) (MIT) | terminal, shell, git, outils du développeur |
| [Documentation de Proxmox VE](https://pve.proxmox.com/wiki/Main_Page) | VM, conteneurs LXC, stockage, réseau, sauvegardes |
| [Documentation d'Ubuntu Server](https://documentation.ubuntu.com/server/) | administration de la VM `dev` |
| [Documentation de cloud-init](https://cloudinit.readthedocs.io/) | configuration des VM au premier démarrage |
| [VS Code Remote - SSH](https://code.visualstudio.com/docs/remote/ssh) | travailler sur la VM depuis l'éditeur de ton ordinateur |
| [Documentation de uv](https://docs.astral.sh/uv/) | environnements et dépendances Python |
| [Documentation de pytest](https://docs.pytest.org/) | écrire et organiser des tests |
| [Pro Git](https://git-scm.com/book/fr/v2) (en français) | git en profondeur |
| [Documentation de ruff](https://docs.astral.sh/ruff/) | linter et formateur : chaque règle, avec un exemple |
| [Documentation de mypy](https://mypy.readthedocs.io/) | annotations et vérification des types |
| [pre-commit](https://pre-commit.com/) | contrôles automatiques avant chaque commit |
| [Documentation de GitHub Actions](https://docs.github.com/fr/actions) | intégration continue |
| [The Twelve-Factor App](https://12factor.net/fr/) (en français) | configuration par l'environnement et autres règles des applications modernes |
| [Documentation de Docker](https://docs.docker.com/) | images, conteneurs, Compose |
| [Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/) | Dockerfiles de projets Python gérés par uv |
| [Documentation de Trivy](https://trivy.dev/) | analyse des vulnérabilités des images |

## Données, expériences, production (phases 2 et 4)

| Ressource | Pour quoi |
|---|---|
| [Documentation de DuckDB](https://duckdb.org/docs/) | SQL sur des fichiers |
| [Documentation d'Apache Parquet](https://parquet.apache.org/docs/) | le format en colonnes : groupes de lignes, encodages, statistiques (P04) |
| [Documentation de PostgreSQL, « Using EXPLAIN »](https://www.postgresql.org/docs/current/using-explain.html) | lire un plan d'exécution (P04) |
| [Guide de l'utilisateur de Polars](https://docs.pola.rs/) | DataFrames paresseux, moteur en flux (P04) |
| [Documentation de pandera](https://pandera.readthedocs.io/) | schémas de validation des données (P04) |
| [Documentation de DVC](https://doc.dvc.org/) | versionner les données (P04) |
| [Documentation de Garage](https://garagehq.deuxfleurs.fr/documentation/quick-start/) | stockage objet S3 auto-hébergé (P04) |
| [Documentation de MLflow](https://mlflow.org/docs/latest/) | suivi d'expériences, registre de modèles |
| [Documentation de Hydra](https://hydra.cc/docs/intro/) | configuration : composition, surcharges, balayages (P05) |
| [Tutoriel d'Optuna](https://optuna.readthedocs.io/en/stable/tutorial/index.html) | recherche d'hyperparamètres, élagage (P05) |
| [J. Bergstra et Y. Bengio, « Random Search for Hyper-Parameter Optimization », JMLR 2012](https://www.jmlr.org/papers/v13/bergstra12a.html) | pourquoi le hasard bat la grille (P05) |
| [Documentation de FastAPI](https://fastapi.tiangolo.com/) | API d'inférence ; la page « Lifespan Events » pour charger un modèle au démarrage (P06) |
| [Documentation de pydantic, « Strict Mode »](https://pydantic.dev/docs/validation/latest/concepts/strict_mode/) | valider sans conversion silencieuse (P06) |
| [scikit-learn, « Model persistence »](https://scikit-learn.org/1.6/model_persistence.html) | `pickle`, `joblib`, skops, ONNX : risques et limites (P06) |
| [Documentation de skops](https://skops.readthedocs.io/en/latest/persistence.html) | sauvegarde sûre des modèles scikit-learn (P06) |
| [Documentation de locust](https://docs.locust.io/en/stable/running-without-web-ui.html) | tests de charge, mode sans interface (P06) |
| [MDN, « HTTP response status codes »](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status) | les codes de statut HTTP, expliqués (P06) |
| [scikit-learn, « Tuning the decision threshold for class prediction »](https://scikit-learn.org/1.6/modules/classification_threshold.html) | `TunedThresholdClassifierCV`, choisir le seuil d'après un coût (PJ1) |
| [AI4I 2020 Predictive Maintenance Dataset (UCI)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) | le jeu de données de PJ1 : variables, règles qui ont produit les pannes, licence CC BY 4.0 |
| [M. Mitchell et al., « Model Cards for Model Reporting », FAT* 2019](https://arxiv.org/abs/1810.03993) | l'article qui propose les model cards (PJ1) |
| [Documentation d'ONNX Runtime](https://onnxruntime.ai/docs/) | inférence optimisée |
| [Documentation de Kubernetes](https://kubernetes.io/fr/docs/home/) (en partie en français) | déploiement, orchestration |
| [ONNX Runtime : quantification](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) et [optimisations de graphe](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html) | dynamique ou statique, S8S8 ou U8S8, `quant_pre_process` ; niveaux d'optimisation du graphe (P11) |
| [PyTorch 2.11 : `torch.onnx`](https://docs.pytorch.org/docs/2.11/onnx.html) et [`torch.export`](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/export.html) | l'exportateur `dynamo=True`, `dynamic_shapes`, la capture d'un graphe (P11) |
| [OpenVINO : le greffon CPU](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html) | précision d'inférence, threads, indices de performance (P11) |
| [TensorRT : types quantifiés](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) | quantification explicite (QDQ), symétrique ; réseaux fortement typés de TensorRT 11 (P11) |
| [M. Nagel et coll., « A White Paper on Neural Network Quantization »](https://arxiv.org/abs/2106.08295) et [B. Jacob et coll., « Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference »](https://arxiv.org/abs/1712.05877) | la quantification de bout en bout : échelle, point zéro, PTQ, QAT, par canal (P11) |
| [G. Hinton, O. Vinyals, J. Dean, « Distilling the Knowledge in a Neural Network »](https://arxiv.org/abs/1503.02531) et [S. Han et coll., « Learning both Weights and Connections for Efficient Neural Networks »](https://arxiv.org/abs/1506.02626) | la distillation ; l'élagage par magnitude suivi de réentraînement (P11) |
| [Netron](https://netron.app) | voir le graphe d'un fichier ONNX dans le navigateur (P11) |
| [Triton : le dépôt de modèles](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html) et [la configuration d'un modèle](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html) | servir un modèle ONNX, regroupement dynamique, instances (P12) |
| [Prometheus : types de métriques](https://prometheus.io/docs/concepts/metric_types/), [bases de PromQL](https://prometheus.io/docs/prometheus/latest/querying/basics/) et [tests unitaires des règles](https://prometheus.io/docs/prometheus/latest/configuration/unit_testing_rules/) | métriques, requêtes, alertes testées avec promtool (P12) |
| [Documentation de Grafana](https://grafana.com/docs/grafana/latest/) | tableaux de bord, approvisionnement par fichiers (P12) |
| [Kubernetes : les Deployments](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) et [les sondes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/) | mise à jour progressive, retour arrière, readiness et liveness (P12) |
| [Documentation de k3s](https://docs.k3s.io/) | installation, prérequis réseau et pare-feu (P12) |
| [B. Beyer et coll., *Site Reliability Engineering*, « Monitoring Distributed Systems »](https://sre.google/sre-book/monitoring-distributed-systems/) | les quatre signaux, alerter sur les symptômes (P12) |
| [S. Rabanser et coll., « Failing Loudly », NeurIPS 2019](https://arxiv.org/abs/1810.11953) | détecter une dérive des données : tests comparés (P12) |
| [Keras : l'API fonctionnelle](https://keras.io/guides/functional_api/), [l'entraînement avec `fit`](https://keras.io/guides/training_with_built_in_methods/) et [les callbacks](https://keras.io/guides/writing_your_own_callbacks/) | écrire et entraîner un modèle Keras 3 (P13) |
| [Migrer de Keras 2 vers Keras 3](https://keras.io/guides/migrating_to_keras_3/) | lire et faire tourner du vieux code Keras (P13) |
| [TensorFlow : le guide de `tf.data`](https://www.tensorflow.org/guide/data) et [ses performances](https://www.tensorflow.org/guide/data_performance) | pipelines de données, `prefetch`, `map` en parallèle (P13) |
| [JAX : « How to think in JAX »](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html) et [« The Sharp Bits »](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html) | fonctions pures, `jit`, `grad`, `vmap`, et leurs pièges (P13) |
| [LiteRT : présentation](https://ai.google.dev/edge/litert) et [quantification après entraînement](https://ai.google.dev/edge/litert/models/post_training_quantization) | exporter et quantifier pour les appareils (P13) |
| [Keras : `Model.export`](https://keras.io/api/models/model_saving_apis/export/) | les formats d'export de Keras 3 et leurs options (P13) |
| [LearnCpp](https://www.learncpp.com/) | un cours de C++ moderne gratuit et complet, pour aller plus loin que P14 |
| [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines) | les règles du C++ moderne (RAII, pointeurs intelligents, `const`) (P14) |
| [Le tutoriel de CMake](https://cmake.org/cmake/help/latest/guide/tutorial/index.html) | construire un projet C++ pas à pas (P14) |
| [Eigen](https://libeigen.gitlab.io/) | l'algèbre linéaire en C++ : démarrage, tutoriel, ordre de rangement (P14) |
| [pybind11 et NumPy](https://pybind11.readthedocs.io/en/latest/advanced/pycpp/numpy.html) | `py::array_t`, `c_style`, `forcecast`, accès `unchecked` (P14) |
| [ONNX Runtime en C++](https://onnxruntime.ai/docs/get-started/with-cpp.html) | l'API C++ d'ONNX Runtime et ses paquets (P14) |
| [B. Beyer et coll., *The Site Reliability Workbook*, « Alerting on SLOs »](https://sre.google/workbook/alerting-on-slos/) | SLO, budget d'erreur, taux de combustion, alertes à deux fenêtres (PJ3) |
| [Prometheus : la fédération](https://prometheus.io/docs/prometheus/latest/federation/) et [la découverte des cibles dans Kubernetes](https://prometheus.io/docs/prometheus/latest/configuration/configuration/#kubernetes_sd_config) | `/federate`, `honor_labels`, `kubernetes_sd_configs` et les étiquettes `__meta_kubernetes_*` (PJ3) |
| [Kubernetes : RBAC](https://kubernetes.io/docs/reference/access-authn-authz/rbac/) et [l'API descendante](https://kubernetes.io/docs/concepts/workloads/pods/downward-api/) | Roles, RoleBindings, ServiceAccounts ; le nom du pod dans le conteneur (PJ3) |
| [GitHub : travailler avec le registre de conteneurs](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry) et [la visibilité d'un paquet](https://docs.github.com/en/packages/learn-github-packages/configuring-a-packages-access-control-and-visibility) | GHCR, jetons, paquets privés et publics (PJ3) |

## Deep learning d'ingénieur (phases 3 et 5)

| Ressource | Pour quoi |
|---|---|
| [Documentation et tutoriels de PyTorch](https://pytorch.org/tutorials/) | la référence ; en particulier les tutoriels sur le profilage, la précision mixte et le distribué |
| [PyTorch, « Tensor Views »](https://docs.pytorch.org/docs/2.11/tensor_view.html) | la liste des opérations qui rendent des vues (P07) |
| [PyTorch, « Autograd mechanics »](https://docs.pytorch.org/docs/2.11/notes/autograd.html) | le graphe, le compteur de versions, `no_grad` et `inference_mode` (P07) |
| [PyTorch, « Extending PyTorch »](https://docs.pytorch.org/docs/2.11/notes/extending.html) | écrire une `torch.autograd.Function` (P07) |
| [E. Yang, « PyTorch internals »](http://blog.ezyang.com/2019/05/pytorch-internals/) | stockage, pas et autograd vus de l'intérieur, par un développeur de PyTorch (P07) |
| [PyTorch, `torch.utils.data`](https://docs.pytorch.org/docs/2.11/data.html) | datasets, échantillonneurs, workers, « Randomness in multi-process data loading » (P08) |
| [A. Karpathy, « A Recipe for Training Neural Networks »](http://karpathy.github.io/2019/04/25/recipe/) | la méthode pour déboguer un entraînement qui apprend mal (P08) |
| [L. N. Smith, « Cyclical Learning Rates for Training Neural Networks »](https://arxiv.org/abs/1506.01186) | le range test du learning rate (P08) |
| [T. Gebru et coll., « Datasheets for Datasets »](https://arxiv.org/abs/1803.09010) | les questions d'une fiche des données (P08) |
| [TrashNet](https://huggingface.co/datasets/garythung/trashnet) (G. Thung et M. Yang, licence MIT) | les images du fil rouge TriVision (P08, PJ2 à PJ5) |
| [torchvision, « Models and pre-trained weights »](https://docs.pytorch.org/vision/stable/models.html) | les modèles pré-entraînés, leurs poids (`IMAGENET1K_V1`…), leurs transformations, et l'avertissement sur la licence des poids (PJ2) |
| [K. He et coll., « Deep Residual Learning for Image Recognition »](https://arxiv.org/abs/1512.03385) et [J. Yosinski et coll., « How transferable are features in deep neural networks? »](https://arxiv.org/abs/1411.1792) | ResNet, et pourquoi les premières couches d'un réseau se réutilisent d'une tâche à l'autre (PJ2) |
| [PyTorch, `torch.profiler`](https://docs.pytorch.org/docs/2.11/profiler.html) et [Perfetto](https://ui.perfetto.dev) | profiler une boucle d'entraînement, lire sa trace dans le navigateur (P09) |
| [PyTorch, `torch.amp`](https://docs.pytorch.org/docs/2.11/amp.html) | `autocast`, la liste de ses opérations, le `GradScaler` (P09) |
| [P. Micikevicius et coll., « Mixed Precision Training »](https://arxiv.org/abs/1710.03740) | poids maîtres en float32 et mise à l'échelle de la loss (P09) |
| [T. Chen et coll., « Training Deep Nets with Sublinear Memory Cost »](https://arxiv.org/abs/1604.06174) | l'activation checkpointing (P09) |
| [Tutoriel de `torch.compile`](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) et [de `channels_last`](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html) | compiler un modèle, ranger les images pixel par pixel (P09) |
| S. Williams, A. Waterman, D. Patterson, « Roofline: An Insightful Visual Performance Model for Multicore Architectures », *Communications of the ACM*, 2009 | le modèle roofline (P09) |
| Fiches techniques de NVIDIA : [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), [L4](https://www.nvidia.com/en-us/data-center/l4/) | plafonds de calcul par type, bande passante, mémoire (P09) |
| [PyTorch, `torch.distributed`](https://docs.pytorch.org/docs/2.11/distributed.html), [`torchrun`](https://docs.pytorch.org/docs/2.11/elastic/run.html) et [le tutoriel de DDP](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) | groupes de processus, collectives, backends, lancement, DDP (P10) |
| [PyTorch, FSDP2 (`fully_shard`)](https://docs.pytorch.org/docs/2.11/distributed.fsdp.fully_shard.html) | découper paramètres, gradients et états de l'optimiseur (P10) |
| [S. Li et coll., « PyTorch Distributed »](https://arxiv.org/abs/2006.15704) | comment DDP range les gradients en seaux et recouvre les échanges (P10) |
| [P. Goyal et coll., « Accurate, Large Minibatch SGD »](https://arxiv.org/abs/1706.02677) et [S. Malladi et coll., « On the SDEs and Scaling Rules for Adaptive Gradient Algorithms »](https://arxiv.org/abs/2205.10287) | le learning rate d'un grand batch : règle linéaire (SGD), racine carrée (Adam) (P10) |
| [S. Rajbhandari et coll., « ZeRO »](https://arxiv.org/abs/1910.02054) et [Y. Zhao et coll., « PyTorch FSDP »](https://arxiv.org/abs/2304.11277) | découper les états d'un entraînement entre GPU (P10) |
| [Meta, « The Llama 3 Herd of Models », §3.3](https://arxiv.org/abs/2407.21783) | quatre formes de parallélisme sur 16 384 GPU (P10) |
| [NVIDIA, nccl-tests](https://github.com/NVIDIA/nccl-tests) | mesurer les collectives sur GPU ; `algbw` et `busbw` (P10) |
| [Dive into Deep Learning](https://d2l.ai/) | un livre gratuit avec du code PyTorch, JAX et TensorFlow côte à côte |
| [Understanding Deep Learning](https://udlbook.github.io/udlbook/) (S. Prince) | un livre gratuit, clair, à jour sur les architectures modernes |
| [nanoGPT](https://github.com/karpathy/nanoGPT) (A. Karpathy) | un GPT minimal et lisible, base du module P17 |
| [Cours Hugging Face](https://huggingface.co/learn) | Transformers, LLM, modèles de diffusion, robotique |
| [arXiv](https://arxiv.org/) et [Hugging Face Papers](https://huggingface.co/papers) | trouver et lire les papiers (module P15) |
| [S. Keshav, « How to Read a Paper » (2007)](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf) | la lecture en trois passes et les cinq C (P15) |
| [OpenReview](https://openreview.net/) | les relectures publiques d'ICLR et d'autres conférences ; par exemple [celles de mixup](https://openreview.net/forum?id=r1Ddp1-Rb) (P15) |
| [T. He et coll., « Bag of Tricks for Image Classification with Convolutional Neural Networks »](https://arxiv.org/abs/1812.01187) | warmup, cosinus, label smoothing, mixup, et leur tableau d'ablation (P15) |
| [H. Zhang et coll., « mixup: Beyond Empirical Risk Minimization »](https://arxiv.org/abs/1710.09412) et [son code officiel](https://github.com/facebookresearch/mixup-cifar10) | mixup, son code de référence (licence CC-BY-NC) (P15) |
| [R. Müller, S. Kornblith, G. Hinton, « When Does Label Smoothing Help? »](https://arxiv.org/abs/1906.02629) | calibration, et pourquoi un professeur lissé distille mal (P15) |
| [R. Wightman, H. Touvron, H. Jégou, « ResNet strikes back »](https://arxiv.org/abs/2110.00476) | la même ResNet-50 à 80,4 % avec une recette moderne (P15) |
| [ML Reproducibility Challenge](https://reproml.org/) | des reproductions de papiers récents, avec leurs rapports (P15, PJ4) |
| [A. Gelman, E. Loken, « The garden of forking paths » (2013)](https://sites.stat.columbia.edu/gelman/research/unpublished/p_hacking.pdf) | comment des choix faits après coup fabriquent des résultats (P16) |
| [J. Dodge et coll., « Show Your Work: Improved Reporting of Experimental Results »](https://arxiv.org/abs/1909.03004) | comparer des méthodes en fonction du budget de réglage (P16) |
| [X. Bouthillier et coll., « Accounting for Variance in Machine Learning Benchmarks »](https://arxiv.org/abs/2103.03098) | les sources de variance d'un entraînement et leur poids (P16) |
| [SciPy, `permutation_test`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) et [`bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) | les oracles des katas P16.3 et P16.4, et leurs options (P16) |
| [X. Chen et coll., « Symbolic Discovery of Optimization Algorithms »](https://arxiv.org/abs/2302.06675) et [son code](https://github.com/google/automl/tree/master/lion) | Lion, sa formule, son réglage (§5 du papier) (P16) |
| [K. Jordan, « Muon: An optimizer for hidden layers in neural networks »](https://kellerjordan.github.io/posts/muon/) et [`torch.optim.Muon`](https://docs.pytorch.org/docs/2.11/generated/torch.optim.Muon.html) | Muon, son principe et son usage (P16) |
| [G. Yang et coll., « Tensor Programs V » (µP)](https://arxiv.org/abs/2203.03466) | régler un petit modèle et transférer au grand (P16) |
| [A. Chowdhery et coll., « PaLM », §5.1](https://arxiv.org/abs/2204.02311) | les pics de loss d'un très grand entraînement, et leur parade (P16) |
| [N. Rougier et coll., « Ten Simple Rules for Better Figures »](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833) | des figures honnêtes et lisibles (P16) |
| [B. Zhang, R. Sennrich, « Root Mean Square Layer Normalization »](https://arxiv.org/abs/1910.07467) et [N. Shazeer, « GLU Variants Improve Transformer »](https://arxiv.org/abs/2002.05202) | RMSNorm et SwiGLU, les deux pièces du bloc de Llama (P17) |
| [H. Touvron et coll., « LLaMA »](https://arxiv.org/abs/2302.13971) | le bloc pré-norm RMSNorm + SwiGLU + RoPE, devenu la norme des modèles ouverts (P17) |
| [J. Su et coll., « RoFormer »](https://arxiv.org/abs/2104.09864) et [B. Peng et coll., « YaRN »](https://arxiv.org/abs/2309.00071) | RoPE, et l'étirement de son contexte (P17) |
| [J. Ainslie et coll., « GQA »](https://arxiv.org/abs/2305.13245) | l'attention groupée, et la conversion d'un modèle MHA (P17) |
| [T. Dao et coll., « FlashAttention »](https://arxiv.org/abs/2205.14135), [« FlashAttention-2 »](https://arxiv.org/abs/2307.08691) et le [tutoriel SDPA de PyTorch](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html) | l'attention par tuiles, et ses backends dans PyTorch (P17) |
| [W. Fedus et coll., « Switch Transformers »](https://arxiv.org/abs/2101.03961) et [A. Jiang et coll., « Mixtral of Experts »](https://arxiv.org/abs/2401.04088) | le mélange d'experts, son routage et sa loss d'équilibrage (P17) |
| [J. Kaplan et coll., « Scaling Laws for Neural Language Models »](https://arxiv.org/abs/2001.08361) et [J. Hoffmann et coll., « Chinchilla »](https://arxiv.org/abs/2203.15556) | les lois d'échelle et le calcul optimal (P17) |
| [R. Eldan, Y. Li, « TinyStories »](https://arxiv.org/abs/2305.07759) et [le dataset](https://huggingface.co/datasets/roneneldan/TinyStories) | les données du nano-LLM (P17) |
| [S. Raschka, « LLM Architecture Gallery »](https://sebastianraschka.com/llm-architecture-gallery/) | les architectures des modèles ouverts récents, côte à côte (P17) |
| [T. Chen et coll., « SimCLR »](https://arxiv.org/abs/2002.05709) et [A. van den Oord et coll., « CPC »](https://arxiv.org/abs/1807.03748) | l'apprentissage contrastif et la loss InfoNCE (P18) |
| [J.-B. Grill et coll., « BYOL »](https://arxiv.org/abs/2006.07733) et [M. Caron et coll., « DINO »](https://arxiv.org/abs/2104.14294) | l'auto-supervisé sans négatives : professeur à moyenne mobile, centrage et affûtage (P18) |
| [K. He et coll., « Masked Autoencoders Are Scalable Vision Learners »](https://arxiv.org/abs/2111.06377) | MAE, l'auto-encodeur masqué (P18) |
| [A. Radford et coll., « CLIP »](https://arxiv.org/abs/2103.00020), [X. Zhai et coll., « SigLIP »](https://arxiv.org/abs/2303.15343) et [M. Tschannen et coll., « SigLIP 2 »](https://arxiv.org/abs/2502.14786) | l'apprentissage image-texte et le zero-shot (P18) |
| [M. Oquab et coll., « DINOv2 »](https://arxiv.org/abs/2304.07193) et [O. Siméoni et coll., « DINOv3 »](https://arxiv.org/abs/2508.10104) | les modèles de fondation auto-supervisés de Meta (P18) |
| [R. Balestriero et coll., « A Cookbook of Self-Supervised Learning »](https://arxiv.org/abs/2304.12210) | un guide pratique des méthodes auto-supervisées et de leurs réglages (P18) |
| [Tutoriels de Triton](https://triton-lang.org/main/getting-started/tutorials/index.html) et [P. Tillet, H. T. Kung, D. Cox, « Triton »](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf) | écrire des kernels GPU par blocs : addition, softmax fusionné, produit de matrices (P19) |
| [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) et [Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/) | le modèle de programmation de CUDA, la hiérarchie mémoire, les limites d'un SM de T4 (P19) |
| [M. Milakov, N. Gimelshein, « Online normalizer calculation for softmax »](https://arxiv.org/abs/1805.02867) | le softmax en ligne, brique de FlashAttention (P19) |
| [Liger Kernel](https://github.com/linkedin/Liger-Kernel) et [son rapport, arXiv:2410.10989](https://arxiv.org/abs/2410.10989) | des kernels Triton de production pour entraîner des LLM (P19) |
| [GPU MODE, cours](https://github.com/gpu-mode/lectures) | une série gratuite de cours sur l'écriture et le profilage de kernels (P19) |

## Option vision 3D et IA incarnée (phase 6)

| Ressource | Pour quoi |
|---|---|
| [Documentation d'OpenCV](https://docs.opencv.org/) | calibration, géométrie, vision classique |
| [Documentation de MuJoCo](https://mujoco.readthedocs.io/) | simulation physique |
| [Documentation de LeRobot](https://huggingface.co/docs/lerobot) | apprentissage robotique, datasets et politiques pré-entraînées |
| [Modern Robotics](https://hades.mech.northwestern.edu/index.php/Modern_Robotics) (K. Lynch et F. Park) | livre et vidéos gratuits : repères, transformations, cinématique |
| [Documentation de ROS 2](https://docs.ros.org/) | pour aller plus loin que l'option (présentée en P23) |
