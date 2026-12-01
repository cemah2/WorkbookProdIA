# Installer le workbook

Le workbook se pratique surtout sur ton **homelab** : la VM `dev` que tu crées sur ton serveur Proxmox au module P01. Ce guide installe le dépôt sur une machine Linux (la VM `dev`, ou n'importe quel Linux, macOS ou Windows avec WSL) en cinq commandes.

> 💡 **Si tu débutes** — fais d'abord le module P01 : il crée la VM `dev` et explique chacune des commandes ci-dessous. Ce guide sert de mémo, ou si tu veux lire P00 avant d'avoir ton homelab.

## 1. Installer uv

`uv` est un outil qui installe Python et crée des environnements virtuels (un dossier isolé qui contient une version de Python et des bibliothèques propres à un projet ; le module P02 l'explique en détail).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Ferme puis rouvre le terminal, et vérifie : `uv --version` doit afficher un numéro de version.

## 2. Cloner le dépôt

```bash
git clone https://github.com/cemah2/WorkbookProdIA.git
cd WorkbookProdIA
```

## 3. Créer l'environnement et installer les dépendances

```bash
uv venv --python 3.13 .venv          # crée .venv/ avec Python 3.13 (téléchargé s'il manque)
source .venv/bin/activate            # active l'environnement : ton invite commence par (.venv)
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu   # PyTorch, version CPU
uv pip install -r requirements.txt   # installe les versions figées du workbook
```

PyTorch (utilisé à partir du module P07) et torchvision (à partir de P08) s'installent **avant** le reste, depuis le dépôt de paquets de PyTorch, rubrique `cpu` : le paquet de PyPI embarque les bibliothèques CUDA (plusieurs gigaoctets), inutiles sans GPU. `requirements.txt` demande les mêmes versions, que les versions CPU (`2.11.0+cpu`, `0.26.0+cpu`) satisfont. Les modules P07 et P08 (lab, étape A) expliquent ces commandes.

À chaque nouvelle session de terminal, réactive l'environnement avec `source .venv/bin/activate`.

> 🔗 **Pont** — Les versions sont les mêmes que dans workbookIA : si tu as déjà un environnement Python 3.13 pour workbookIA, tu peux l'utiliser ici aussi.

## 4. Vérifier

```bash
python 00_setup/check_env.py
```

Chaque ligne affiche ✅ (bon), ⚠️ (ça marche, mais c'est différent de la référence) ou ❌ (à corriger, le remède est écrit sur la ligne). Avant P01 et P03, les avertissements sur `uv`, Docker et l'AVX-512 sont normaux.

## 5. Démarrer

```bash
python tools/start_module.py P00
```

Puis ouvre `modules/P00_mode_emploi/01_cours.md`.

## Et le GPU ?

Ton serveur n'a pas de GPU. Les parties qui en ont besoin sont marquées 🚀 et se font sur **[Kaggle](https://www.kaggle.com/code)**, gratuitement : des notebooks avec deux GPU NVIDIA T4, environ 30 heures par semaine. Tout le reste tourne sur le homelab.

1. Crée un compte Kaggle et **vérifie-le avec ton numéro de téléphone** (sans vérification, pas de GPU ni d'accès à Internet depuis les notebooks).
2. Dans un notebook : panneau de droite, **Settings → Accelerator → GPU T4 x2**, et **Internet → On**.
3. Ton quota restant s'affiche dans les réglages de ton compte. Il compte le temps où la session est ouverte, même si le GPU ne calcule pas : arrête la session dès que tu as fini.

Chaque lab 🚀 donne ses propres instructions (paquets à installer, durée, quota consommé). Les quelques extensions marquées 🚀⁺ demandent un GPU plus récent que la T4 ; elles sont **facultatives** (Colab Pro ou location à l'heure sur RunPod, payants), et leurs résultats de référence sont dans les solutions.

## Mettre à jour le workbook

Les nouveaux modules arrivent par `git pull`. Ton travail est dans `mon_travail/`, où Claude n'écrit jamais : il n'y a donc pas de conflit. Si tu versionnes aussi ton travail (conseillé), fais `git pull --rebase` avant `git push`.
