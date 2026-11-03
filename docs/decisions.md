# Décisions techniques

Chaque décision : contexte, choix, raison, alternatives écartées. Une décision remplacée n'est pas supprimée : on ajoute une nouvelle entrée qui la référence.

## D01 : Python 3 + NumPy (31/10, A.PI et T.BE)

- Contexte : le sujet autorise n'importe quel langage qui tourne sur le dump, mais interdit les bibliothèques de réseaux de neurones.
- Choix : Python 3 avec NumPy pour tout le calcul matriciel.
- Raison : NumPy fait les produits de matrices en C (rapide) sans rien savoir des réseaux de neurones ; tout le module (couches, gradients, optimiseurs) reste écrit par nous.
- Écarté : C/C++ (temps de développement trop long sur 8 jours), Python pur (entraînement beaucoup trop lent).

## D02 : sortie "full" à 5 classes (31/10, A.PI et T.BE)

- Choix : `Nothing`, `Check White`, `Check Black`, `Checkmate White`, `Checkmate Black`, dans cet ordre (indices 0 à 4).
- Raison : c'est la version la plus complète demandée par le sujet ; les versions "basic" et "medium" s'en déduisent en regroupant les classes.
- Le pat (stalemate) est hors périmètre : absent du dataset, traité en bonus.

## D03 : encodage des entrées sur 773 valeurs (02/11, T.BE)

- Choix :
  - 768 valeurs : 12 plans de 64 cases en one-hot, ordre des pièces `PNBRQKpnbrqk` (blanches puis noires), cases dans l'ordre du FEN (a8 = 0, h8 = 7, ..., h1 = 63) ;
  - 1 valeur : trait (1 = Blancs, 0 = Noirs) ;
  - 4 valeurs : roques `KQkq`.
- Raison : représentation sans perte de la position ; le trait est indispensable car "Check White" signifie que les Noirs, qui ont le trait, sont en échec.
- Écarté : un nombre par case (valeur de la pièce) qui crée un ordre artificiel entre les pièces.

## D04 : en passant et compteurs ignorés à l'encodage (02/11, T.BE)

- Choix : les champs en passant, demi-coups et numéro de coup sont validés mais pas encodés.
- Raison : en passant présent dans 209 lignes sur 723 019 ; les compteurs n'influencent pas l'état échec / mat.

## D05 : validation stricte du FEN (02/11, T.BE)

- Choix : 6 champs, 8 rangées de 8 cases, pièces connues, exactement un roi par couleur, trait `w`/`b`, roques sans doublon, en passant sur la 3e ou 6e rangée, compteurs entiers positifs.
- Raison : une entrée invalide doit donner une erreur claire (exit 84) plutôt qu'une prédiction absurde. Vérifié : les 723 019 lignes du dataset passent.

## D06 : stockage des entrées en uint8 (02/11, T.BE)

- Choix : les entrées encodées sont stockées en `uint8` et converties en `float32` batch par batch.
- Raison : 723 019 x 773 en float32 = ~2,2 Go ; en uint8 = 533 Mo (mesuré).

## D07 : environnement de correction (02/11, T.BE)

- Constat : l'image `epitechcontent/epitest-docker` fournit Python 3.12.3, NumPy 1.26.4 et matplotlib 3.6.3, les mêmes versions qu'en local.
- Choix : NumPy utilisable partout ; matplotlib réservé aux scripts de benchmark, l'analyzer n'en dépend pas.

## D08 : dédoublonnage sur l'entrée encodée (02/11, T.BE)

- Constat : aucune ligne strictement identique, mais 7 460 positions ne diffèrent que par les compteurs ou l'en passant, donc donnent la même entrée de 773 valeurs (aucune avec un label contradictoire).
- Choix : clé de dédoublonnage = plateau + trait + roques ; on garde la première occurrence. 715 559 positions restent.
- Raison : sans ça, une même entrée peut se retrouver dans train et dans test, ce qui gonfle artificiellement le score.

## D09 : découpage 80 / 10 / 10 stratifié (02/11, T.BE)

- Choix : découpage par groupe (classe x fichier source), graine 42, paramètres dans `configs/data.conf`. Résultat : 572 448 / 71 557 / 71 554.
- Raison : chaque split a les mêmes proportions de classes et de nombre de pièces (vérifié avec `scripts/dataset_stats.py --splits`) ; la graine fixe rend le fichier `data/dataset.npz` identique à chaque exécution (vérifié par md5).
- Le test n'est utilisé qu'une fois, pour l'évaluation finale ; la validation sert à l'early stopping et aux choix d'hyperparamètres.

## D10 : hyperparamètres du mode --train (03/11, T.BE)

- Contexte : la commande imposée par le sujet (`--train [--save SAVEFILE] LOADFILE CHESSFILE`) ne permet pas de passer une configuration.
- Choix : l'analyzer lit les réglages d'entraînement dans le `.nn` lui-même (`metadata["training"]`, même format que `configs/train.conf`) ; à défaut, il utilise `configs/train.conf`. Clés obligatoires : `seed`, `batch_size`, `epochs`, `patience`, `val_ratio`, `optimizer`, `schedule`.
- Raison : un réseau généré transporte ses propres hyperparamètres, l'entraînement est reproductible sans option supplémentaire.
- `val_ratio` (0,1) : part des lignes du CHESSFILE mise de côté pour l'early stopping.

## D11 : contrôles au chargement d'un réseau (03/11, T.BE)

- Choix : l'analyzer refuse (exit 84) un réseau dont l'entrée n'a pas 773 valeurs ou dont la sortie n'a pas autant de neurones que de classes ; les noms des classes viennent de `metadata["classes"]`.
- Raison : un réseau incompatible donnerait des prédictions absurdes ou planterait au milieu du fichier.
