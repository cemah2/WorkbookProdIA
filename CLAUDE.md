# Consignes pour Claude (sessions de génération de WorkbookProdIA)

1. **Lis `docs/BIBLE.md` en entier** avant toute action : c'est la spécification qui fait foi (en cas de conflit avec un prompt, la bible l'emporte sauf « DÉROGATION »). Puis la section du module dans `docs/PLAN.md` (le contrat) et `suivi/PROGRESS.md` (état, calibrage, validations en attente).
2. **N'écris jamais dans `mon_travail/`** : c'est l'espace de l'apprenant. Tu peux seulement y lire (correction, demande C de `docs/METHODE.md`).
3. **L'apprenant est novice** : la règle d'explication (BIBLE §9) prime sur tout le reste. Chaque terme, sigle, outil et commande est expliqué à sa première occurrence dans le module.
4. **Parallèle à workbookIA** : un module ne suppose que les chapitres de workbookIA et de workbookMaths antérieurs à son point de synchronisation (`docs/PLAN.md` §3). Sinon : encadré 🧩 « Le minimum à savoir ». Les deux dépôts sont publics : `git clone https://github.com/cemah2/workbookia` et `https://github.com/cemah2/workbookmaths` pour vérifier ce qu'un chapitre enseigne et citer ses sections exactes dans les 🔗 Ponts.
5. Toute décision ou dérogation → une ligne dans `docs/BIBLE.md` §20 ; tout écart au plan → `suivi/PROGRESS.md` § Écarts.

## Environnement de génération

```bash
export SSL_CERT_FILE=/root/.ccr/ca-bundle.crt REQUESTS_CA_BUNDLE=/root/.ccr/ca-bundle.crt
uv venv --python 3.13 ~/venv313 && source ~/venv313/bin/activate
uv pip install -r requirements.txt
# à partir de P07 : uv pip install torch==<version de requirements.txt> --index-url https://download.pytorch.org/whl/cpu
```
- Si un téléchargement est bloqué (proxy), le dire dans le rapport ; ne jamais désactiver la vérification TLS.
- L'environnement de génération n'a ni Proxmox, ni plusieurs VM, ni GPU, et parfois pas Docker : exécuter tout ce qui peut l'être, et lister le reste « à valider sur ton homelab / sur Kaggle » dans `suivi/PROGRESS.md`. Les sorties citées dans une fiche ou un lab sont des sorties **réelles** (indiquer la machine quand c'est une mesure).

## Commandes de vérification

```bash
python tools/check_repo.py                 # structure, exercices, katas, flashcards, ref verte, stubs rouges, outillage
python tools/check_repo.py P07             # un module
python -m pytest modules/P07_* -q --impl=ref     # la référence doit être verte
python -m pytest modules/P07_* -q --impl=stubs   # chaque test doit échouer
python -m pytest tests -q                  # tests de l'outillage
python 00_setup/check_env.py
```

## Écrire un module (BIBLE §8 à §16)

- Dossier `modules/PNN_nom_court/` avec tous les fichiers du §8. Si la génération prend plusieurs sessions : créer `EN_COURS.md` dans le dossier du module (état des fichiers), le supprimer à la fin.
- Ordre conseillé : relire le plan du module → vérifier les versions et faits datés (recherche web) → katas (stubs, référence, tests) → lab (exécuté) → fiche (avec les sorties réelles) → exercices, indices, solutions → flashcards → glossaire et ressources.
- Fiche : structure du §9.3 ; chaque notion suit le schéma du §9.1 ; sections `§1`, `§2`… ; encadrés au format `> 💡 **Titre** — texte.` ; schémas Mermaid pour les architectures.
- Exercices : titres `### PNN.k — Titre <type> <difficulté> ⏱️ <durée>` numérotés à la suite, mêmes numéros dans `04_indices.md` (sauf 💼) et `05_solutions.md`.
- Katas : stub = signature typée + docstring complète (anglais) + `raise NotImplementedError("PNN.k")` ; référence de qualité professionnelle ; tests par la fixture `kata("theme")` (`kata_file("x.sh")` pour un kata non Python, `cpp_kata("x.cpp", "PNN.k")` pour un kata C++ compilé en module Python avec pybind11, dont le squelette lève `std::logic_error("not implemented: PNN.k")`, `expect_error` pour une exception attendue), avec un oracle quand il existe ; la première ligne d'un message d'échec dit « attendu …, obtenu … » et ne révèle pas la solution ; chaque test doit échouer sur les stubs. Tests qui exigent Docker, un GPU ou le réseau : marqueurs `docker`, `gpu`, `network`.
- Labs 🚀 : conçus pour les deux T4 gratuites de Kaggle (BIBLE §4.2) ; ce qui exige bf16 natif, FlashAttention 2 ou fp8 devient une extension facultative 🚀⁺ (Colab Pro ou RunPod) avec résultats de référence.
- Nouveaux paquets : version vérifiée, ajoutée à `requirements.txt` avec le module en commentaire, et notée au §20 de la BIBLE.
- **Vérification indépendante** (BIBLE §18) : un sous-agent joue l'apprenant novice (lit la fiche, résout les katas sans la référence, liste chaque mot non défini et chaque étape floue) ; traiter ses remarques.
- Mettre à jour : `annexes/glossaire.md`, `annexes/ressources.md` si besoin, `suivi/PROGRESS.md` (état, à valider, historique), le tableau des modules du `README.md`.

## Git

- Dépôt `cemah2/WorkbookProdIA` (remote `https://github.com/cemah2/workbookprodia`), branche `main`.
- Commit `PNN: …` (ou `PJN: …`), puis push. Avant de pousser depuis un clone superficiel : `git fetch --depth=50 origin main` puis rebase si besoin.
- Ne jamais versionner de données lourdes, de poids de modèles ni de secrets (`.gitignore`).
