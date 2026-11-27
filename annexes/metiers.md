# Les métiers visés, et ce que le workbook t'apprend pour chacun

> Les intitulés varient beaucoup d'une entreprise à l'autre : lis toujours le détail d'une offre plutôt que son titre. Ce document relie les compétences travaillées aux trois métiers ; il s'enrichit à chaque module publié.

## Les trois métiers

| | **Machine Learning Engineer** | **AI Research Engineer** (ingénieur R&D en IA) | **Ingénieur en robotique intelligente** |
|---|---|---|---|
| **Place dans le workbook** | filière principale | filière secondaire | option compacte (phase 6) |
| **Mission** | concevoir, entraîner, optimiser et mettre en production des modèles, puis les maintenir | étudier et faire évoluer les architectures et les méthodes d'apprentissage, les implémenter et les évaluer rigoureusement | développer des robots autonomes : perception, localisation, navigation, manipulation |
| **Livrables typiques** | pipelines d'entraînement, modèles optimisés, services d'inférence, tableaux de bord de surveillance | prototypes, reproductions de papiers, études d'ablation, rapports techniques, parfois des publications | logiciels embarqués, modules de perception, politiques de contrôle, intégration matérielle |
| **Outils du quotidien** | Python, PyTorch (parfois TensorFlow), Docker, Kubernetes, MLflow, ONNX, cloud, CI/CD | Python, PyTorch, JAX, clusters GPU, Triton ou CUDA, outils de suivi d'expériences | C++, Python, ROS 2, OpenCV, simulateurs (Gazebo, MuJoCo, Isaac Sim), matériel embarqué |
| **Ce que le workbook ne couvre pas** | le cloud d'un fournisseur précis (AWS, GCP, Azure) : les principes vus sur le homelab s'y transposent | la recherche fondamentale et la publication ; les grands clusters multi-GPU | la mécanique, l'électronique, la commande avancée, le SLAM, ROS 2 en profondeur (BIBLE §20, D1) |

## Compétences et modules

| Compétence | Modules et projets | MLE | R&D | Robotique |
|---|---|:-:|:-:|:-:|
| Linux, serveurs distants, virtualisation | P01 | ●●● | ●● | ●●● |
| Python professionnel, tests, git, CI | P02 | ●●● | ●●● | ●●● |
| Conteneurs | P03 | ●●● | ●● | ●● |
| SQL, formats de données, validation, versionnement | P04 | ●●● | ● | ● |
| Expériences reproductibles, suivi, recherche d'hyperparamètres | P05, P16 | ●●● | ●●● | ●● |
| Servir un modèle, API, tests de charge | P06, PJ1 | ●●● | ● | ● |
| PyTorch en profondeur, boucle d'entraînement, débogage | P07, P08, PJ2 | ●●● | ●●● | ●● |
| Performance de l'entraînement, distribué | P09, P10 | ●●● | ●●● | ● |
| Optimisation de l'inférence (quantification, ONNX, TensorRT) | P11, PJ3 | ●●● | ●● | ●●● |
| Production : serving, Kubernetes, surveillance, dérive | P12, PJ3 | ●●● | ● | ● |
| Keras 3, TensorFlow, JAX | P13 | ●● | ●● | ● |
| C++ | P14 (option) | ● | ● | ●●● |
| Lire un papier, le reproduire, mener une ablation | P15, P16, PJ4 | ● | ●●● | ●● |
| Architectures modernes (Transformer, auto-supervisé) | P17, P18 | ●● | ●●● | ●● |
| Kernels GPU | P19 | ● | ●●● | ● |
| LLM en production | P20 | ●●● | ●● | ● |
| Géométrie 3D, caméras, perception | P21, P22 | ● | ● | ●●● |
| Apprentissage robotique en simulation | P23, PJ5 | | ●● | ●●● |
| Entretiens : ML coding, system design, discussion de papier | P24, 💼 de chaque module | ●●● | ●●● | ●●● |

● utile · ●● important · ●●● cœur du métier

## Construire ton portfolio

- **Un dépôt par projet** (PJ1 à PJ5), chacun avec un README soigné : le problème, les résultats chiffrés, les limites, comment reproduire, une démo (capture ou vidéo courte).
- **Les projets qui parlent le plus à un recruteur** : PJ3 pour un poste de ML engineer (un modèle optimisé, déployé et surveillé, sur une infrastructure que tu as montée toi-même) ; PJ4 pour un poste de R&D (une reproduction honnête et une ablation originale, avec un rapport).
- **Ton homelab lui-même** : un schéma de ton infrastructure (VM, services, réseau) dans ton README de profil GitHub montre que tu sais travailler sur un vrai système.
- **Ta régularité** : des commits fréquents et lisibles, sur les trois workbooks.

*(Sections à venir avec P24 : le déroulé type d'un recrutement par métier, une check-list de candidature.)*
