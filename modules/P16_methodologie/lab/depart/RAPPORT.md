# Rapport technique — <titre : la question, en quelques mots>

> Modèle à remplir (P16 §6, lab étape H). Une à deux pages. Chaque chiffre vient de tes fichiers
> `results/*.jsonl` ou des sorties d'`analyze.py`. Supprime ces lignes d'aide à la fin.

**Auteur, date** : …  ·  **Empreinte du protocole** (`sha256sum protocol_ablation.json`, avant les calculs) : …

## Résumé

Trois phrases : la question ; le dispositif (données, modèle, nombre de graines) ; ce qui est démontré et ce qui ne l'est pas, avec les chiffres (différence et intervalle).

## Question et hypothèses

- Question :
- Hypothèses, chiffrées (une par configuration) :
- Métrique principale :
- Règle de décision (recopiée du protocole) :

## Dispositif

| élément | valeur |
|---|---|
| données | TriVision (les photos de déchets du dataset public TrashNet, six classes), cache 64 × 48, 1 765 images d'entraînement, 378 de validation, 378 de test (P08) |
| modèle | TriNet (220 254 paramètres avec batch norm) |
| recette de base | … |
| configurations | … |
| graines | … (et pourquoi pas la graine 0) |
| budget | epochs, nombre d'essais de réglage par optimiseur, durée totale de calcul |
| machine, versions | … |

## Résultats

Le tableau d'`analyze.py` (moyenne, écart-type, valeurs par graine ; différences, intervalles bootstrap et de Student, p-valeurs, décision ; différences par graine) :

```text
(colle ici la sortie)
```

![Les entraînements, graine par graine, et les différences appariées](results/ablation.png)

*Légende : ce que représente chaque point, chaque barre (écart-type ? intervalle à 95 % ?), ce que montre la figure.*

## Analyse

Pour chaque configuration : ce que dit le test (avec la p corrigée), ce que disent les intervalles (avec cinq graines, celui de Student d'abord : fiche §2), et ce qu'en disent les courbes (pics, divergence). Les écarts au protocole, s'il y en a eu (une analyse ajoutée après coup en est un : dis-le).

## Limites

Au moins trois menaces à la validité (dataset, architecture, échelle, nombre de graines, réglage sur la validation…), et ce qu'il faudrait pour les lever.

## Conclusion et suite

Ce que l'équipe peut décider ; l'expérience suivante, et son coût.

## Reproduire

```bash
(les commandes, dans l'ordre)
```

Commit du workbook : … ; précision de test de la recette retenue (une seule fois, à la fin) : …
