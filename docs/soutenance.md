# Préparation de la soutenance

Questions probables et réponses courtes. Les chiffres viennent de `docs/experiments.md`, les choix de `docs/decisions.md`.

## Le réseau livré en 30 secondes

- Entrée : 773 valeurs (12 plans de 64 cases en one-hot, trait, 4 roques).
- Architecture : 773 -> 512 -> 256 -> 128 -> 5, ReLU, dropout 0,2 après chaque couche cachée, 561 157 paramètres.
- Entraînement : Adam (lr 0,001), batch 256, L2 0,0001, cross-entropy, early stopping (patience 5), train doublé par inversion des couleurs, arrêt seul à l'époque 40.
- Prédiction : moyenne des réponses sur la position et sur sa version aux couleurs inversées.
- Résultat sur le test, jamais vu pendant les choix : 92,8 % d'accuracy, macro-F1 0,915 (89,4 % avant la symétrie des couleurs).
- Erreur principale : échec confondu avec mat de la même couleur (8 % des "Check White" prédits "Checkmate White").

## Le module

**Comment se passe un forward ?**
Chaque couche transforme la sortie de la précédente. Une couche dense calcule `X @ W + b` sur tout le batch d'un coup (une ligne par position) ; l'activation est appliquée ensuite, élément par élément. La dernière couche donne 5 scores bruts, transformés en probabilités par le softmax.

**Et le backward ?**
On part du gradient de la loss par rapport aux sorties, puis chaque couche, dans l'ordre inverse, reçoit le gradient de sa sortie et renvoie celui de son entrée (règle de la chaîne). Une couche dense calcule au passage ses propres gradients : `dW = Xᵀ @ grad`, `db = somme de grad sur le batch`, et renvoie `grad @ Wᵀ`. Chaque couche garde ce qu'il lui faut du forward (entrées, masque de ReLU, masque du dropout).

**Comment savez-vous que vos gradients sont justes ?**
Par vérification numérique (`tests/test_gradients.py`) : on décale chaque poids de ±ε, on mesure la variation de la loss, et on compare à ce que donne le backward. Comparaison avec `np.testing.assert_allclose`, avec une tolérance relative et une tolérance absolue pour les gradients proches de zéro.

**Pourquoi softmax et cross-entropy ensemble ?**
Le gradient combiné est très simple : `probabilités - one-hot(vraie classe)`, divisé par la taille du batch. Le calculer d'un bloc évite de dériver le softmax seul et reste stable numériquement (on soustrait le maximum avant l'exponentielle).

**Pourquoi la cross-entropy et pas la MSE ?**
Avec le softmax, elle traite les 5 sorties comme des probabilités et pénalise fortement (logarithme) une mauvaise réponse donnée avec confiance. La MSE rapproche chaque score brut de 0 ou de 1, un objectif de régression plutôt que de classification. Mesuré : sur le dataset complet, +0,048 de macro-F1 pour la cross-entropy.

**Les algorithmes pour choisir la loss ?**
On a fait les deux : comparaison directe à configuration égale (cross-entropy, cross-entropy pondérée, MSE), et la loss fait partie de l'espace de la recherche aléatoire. Les deux donnent la cross-entropy non pondérée.

**Comment marche Adam ?**
Pour chaque poids, Adam garde une moyenne glissante du gradient (la direction, β1 = 0,9) et une moyenne glissante de son carré (l'amplitude, β2 = 0,999). Le pas vaut `lr x moyenne / (racine(moyenne des carrés) + ε)` : chaque poids a son propre pas, plus petit quand son gradient varie beaucoup. Au début, les deux moyennes partent de 0 et sont trop petites : on les corrige en les divisant par `1 - β^t`.

**Comment est appliqué le L2 ?**
On ajoute `weight_decay x poids` au gradient avant la mise à jour (L2 classique, pas la variante AdamW). Il est appliqué aux poids comme aux biais.

**Comment marche le dropout ?**
Pendant l'entraînement seulement, chaque neurone est mis à 0 avec une probabilité de 0,2, et les autres sont multipliés par 1 / 0,8 pour garder la même moyenne. Le réseau ne peut pas compter sur un neurone précis, il apprend des caractéristiques plus robustes. En prédiction, le dropout ne fait rien.

**Et l'early stopping ?**
Après chaque époque, on mesure la loss sur la validation. Si elle ne s'améliore pas pendant 5 époques de suite, on arrête et on remet les poids de la meilleure époque. Le nombre d'époques n'a plus à être deviné.

**Pourquoi l'initialisation He ?**
Elle tire les poids avec un écart type de `racine(2 / nombre d'entrées)`. Avec ReLU, la moitié des valeurs est annulée ; le facteur 2 compense, et le signal garde à peu près la même amplitude d'une couche à l'autre. Xavier et LeCun sont prévus pour tanh et sigmoid.

## Les hyperparamètres

**Pourquoi 3 couches de 512, 256 et 128 ?**
Sur le dataset complet, à graine égale : 512-256-128 fait 90,2 % en validation, contre 89,2 % pour 256-128 et 89,4 % pour 1024-512, qui a 2,4 fois plus de paramètres et commence à sur-apprendre. Une seule couche perd 2,5 points de macro-F1.

**Pourquoi ReLU ?**
Elle est aussi bonne que LeakyReLU et bien meilleure que tanh (-0,04 de macro-F1) et sigmoid (-0,09). tanh et sigmoid saturent : leur dérivée tend vers 0 pour les grandes valeurs, le gradient s'affaiblit en traversant les couches et l'apprentissage ralentit.

**Pourquoi un learning rate de 0,001 ?**
10 fois plus petit, le réseau apprend trop lentement ; 10 fois plus grand, il ne fait pas mieux. Le schedule cosinus n'a rien apporté.

**Pourquoi un batch de 256 ?**
Compromis : un grand batch fait moins de pas par époque et profite mieux des produits de matrices (plus rapide) ; un petit batch donne un gradient plus bruité mais plus de mises à jour. La recherche aléatoire ne montre pas de taille clairement meilleure.

**Comment évitez-vous l'overfitting ?**
Trois protections : dropout, L2 et early stopping. Sans aucune, sur 20 % des données : 99,3 % sur le train contre 70,7 % en validation, et la loss de validation monte de 0,69 à 2,37. Avec dropout et L2, elle reste à 0,83 ; l'early stopping garde la meilleure époque. Le réseau livré a 90,5 % sur le train et 89,7 % en validation : l'écart est faible.

**Comment avez-vous cherché les hyperparamètres ?**
Recherche aléatoire de 30 essais (plus efficace qu'une grille à budget égal : elle teste plus de valeurs différentes par paramètre), plus des comparaisons à un seul facteur. Sur 20 % des données pour aller vite, puis confirmation sur le dataset complet.

**Comment savez-vous qu'un écart est réel ?**
On a entraîné la même configuration avec 5 graines différentes : la macro-F1 varie de 0,692 à 0,703. Un écart inférieur à 0,01 n'est donc pas significatif. Dans chaque comparaison, toutes les variantes partent de la même graine.

**Pourquoi la macro-F1 comme critère ?**
C'est la moyenne des F1 des 5 classes : elle pénalise un réseau qui sacrifie une classe rare, ce que l'accuracy cache. `Nothing` représente 41 % des positions.

**Le test a-t-il servi à choisir ?**
Non. Tous les choix se font sur la validation ; le test n'est évalué qu'une fois, sur le réseau final.

## La symétrie des couleurs

**Qu'est-ce que l'inversion des couleurs ?**
On retourne le plateau de haut en bas, on échange les pièces blanches et noires, le trait et les roques. La position obtenue a exactement le même état, avec l'autre couleur : un "Check White" devient un "Check Black". Sur le vecteur de 773 valeurs, c'est une permutation des cases et des plans, sans recalculer le FEN.

**À quoi sert-elle à l'entraînement ?**
Augmentation de données : on ajoute au train la version inversée de chaque position, ce qui le double sans rien inventer (chaque nouvelle position est exacte). Le réseau apprend que la couleur ne change pas la logique d'échec et de mat. Gain : 89,8 % -> 92,2 % en validation. La validation et le test ne sont pas augmentés, pour rester comparables.

**Et à la prédiction ?**
Test-time augmentation : le réseau donne ses probabilités pour la position et pour sa version inversée ; on remet les couleurs à l'endroit et on additionne avant de choisir. Le réseau ne se trompe pas sur les mêmes positions dans les deux versions, la moyenne en rattrape une partie : +1 point. Coût : deux passages au lieu d'un.

**Est-ce que c'est encore de l'apprentissage ?**
Oui : aucune règle des échecs n'est codée (pas de calcul de coups ni de cases attaquées). On exploite seulement une symétrie des données, comme on retourne des images pour entraîner un réseau de vision.

**Pourquoi ne pas avoir pris le réseau 1024-512-256 ?**
Avec augmentation, il fait 93,5 % en validation contre 93,2 % : 0,3 point, sous le bruit d'un demi-point, pour 2,6 fois plus de paramètres et une prédiction deux fois plus lente.

## Le bonus pat

**Comment le réseau apprend-il le pat sans pat dans le dataset ?**
On en fabrique. Des règles des échecs écrites par nous (coups légaux, échec) étiquettent des positions : on tire un petit pat au hasard puis on ajoute des pièces une par une tant que la position reste un pat. 60 000 pats de 3 à 31 pièces, plus 60 000 exemples proches (une pièce déplacée, ce n'est plus un pat) pour que le réseau apprenne la vraie différence.

**Les règles ne font-elles pas le travail à la place du réseau ?**
Non : elles ne servent qu'à étiqueter les exemples d'entraînement, comme le "regular algorithm" que cite le sujet. En prédiction, seul le réseau répond. Les règles sont vérifiées sur les 723 019 labels du dataset, sans erreur.

**Résultat ?**
92,9 % des pats retrouvés, et 92,7 % sur le dataset d'origine (le réseau livré fait 92,8 %) : apprendre le pat ne dégrade pas le reste. Limite : sur les exemples proches, 42,5 % seulement ; distinguer un pat d'une position où une seule case se libère demande de vérifier chaque coup.

## La parallélisation

**Qu'est-ce qui est parallélisé ?**
La recherche d'hyperparamètres : les essais sont indépendants, `scripts/search.py` les lance dans plusieurs processus (`multiprocessing`), chacun limité à quelques threads de calcul. Les données sont écrites une fois en `.npy` et lues par tous sans copie.

**Quel gain ?**
2,1 fois plus rapide sur 4 essais (57 s contre 119 s). La recherche aléatoire a fait 39 minutes d'entraînement en 7 minutes.

**Et un seul entraînement en parallèle ?**
C'est le bonus `bonus/parallel.py` : chaque batch est découpé entre plusieurs processus, chacun calcule les gradients de sa part, le processus principal les additionne et met à jour les poids avec Adam. Poids et gradients sont en mémoire partagée, donc rien n'est recopié entre deux batchs. Un test vérifie que les poids obtenus sont les mêmes qu'avec un seul processus.

**Quel gain pour un seul entraînement ?**
Dans le conteneur de correction, où NumPy n'utilise qu'un cœur : x1,9 à 2 processus, x3,3 à 4, x4,2 à 6, puis plus rien. En local, seulement x1,4 : le calcul y est déjà 50 fois plus rapide, et la partie non parallèle (mise à jour Adam, 3,8 ms sur 14,5 ms par batch, et les échanges) limite le gain : c'est la loi d'Amdahl. La suite logique serait de répartir aussi la mise à jour Adam.

## Le suivi et les fichiers

**Comment suit-on un entraînement en cours ?**
Une ligne de progression pendant chaque époque (pourcentage, loss courante, temps restant), une ligne de résultat à la fin de chaque époque, et un historique CSV écrit après chaque époque, lisible pendant l'entraînement (`tail -f`).

**Où sont les hyperparamètres ?**
`configs/basic_network.conf` (architecture, loss), `configs/train.conf` (optimiseur, batch, époques, patience), `configs/search.conf` (recherche). Le générateur copie les réglages d'entraînement dans le `.nn`, que `--train` relit.

**Où sont les résultats ?**
`benchmarks/` : un dossier par expérience (résultats, courbes CSV, graphiques), plus l'historique et le score de test du réseau livré.

## Les limites

**Pourquoi le réseau confond-il échec et mat ?**
Il voit bien qu'un roi est attaqué, mais un mat demande de vérifier qu'aucune parade n'existe (fuite, prise, interposition). L'encodage ne donne que la position des pièces, pas les cases attaquées : le réseau doit tout déduire.

**Que feriez-vous autrement ?**
Mesurer la vitesse de calcul dès le premier jour (200 s par époque avant OpenBLAS, 12 s après), fixer la graine de chaque comparaison avant de lancer, se méfier des conclusions sur un sous-échantillon, ajouter les cases attaquées à l'encodage, prévoir une recherche plus guidée qu'aléatoire.

**Ça tourne sur la machine de correction ?**
Oui, vérifié dans l'image `epitechcontent/epitest-docker` sur un clone propre : `make re`, tests unitaires et fonctionnels, prédiction sur 18 000 positions des 9 sources en 8,7 s. NumPy y utilise la bibliothèque de calcul de référence (6 GFLOP/s contre 329 en local) : la prédiction et un `--train` sur un petit fichier restent rapides, mais l'entraînement complet du réseau livré se fait en local.
