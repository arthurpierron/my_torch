# Expériences et justification des hyperparamètres

Chaque section répond à une question, donne le résultat chiffré et la conclusion. Le résumé des choix et leur chronologie sont dans [hyperparametres.md](hyperparametres.md). Les graphiques sont produits à partir des fichiers de `benchmarks/` avec `scripts/plot.py` (`curves` pour les courbes, `confusion` et `classes` pour les rapports de test, `search` pour la recherche aléatoire, `parallel` pour les temps). matplotlib est fourni par l'image `epitechcontent/epitest-docker`, qui peut servir à les régénérer sans rien installer.

## Protocole commun

- Données : `data/dataset.npz` produit par `scripts/prepare_data.py` (715 559 positions, découpage 80/10/10 stratifié).
- Comparaisons rapides : 20 % du train (114 489 positions) et 20 % de la validation (14 311), tirés une fois avec la graine 42, identiques pour toutes les expériences.
- Configuration de référence (`base` dans `configs/search.conf`) : 773 -> 256 -> 128 -> 5, ReLU, init He, dropout 0,2, Adam lr 0,001, batch 256, L2 0,0001, cross-entropy, 15 époques, early stopping patience 5.
- Une comparaison ne change qu'un paramètre à la fois, et toutes ses variantes partent de la même graine : même initialisation, même ordre des données.
- Critère : macro-F1 sur la validation (moyenne des F1 des 5 classes). Il pénalise un réseau qui sacrifie les classes rares, contrairement à l'accuracy.
- Reproduire une expérience : `python3 scripts/search.py NOM` (NOM = `loss`, `depth`, `width`, `overfitting`, `activation`, `initializer`, `learning_rate`, `seeds`, `full_data` ou `random`).
- Résultats : `benchmarks/NOM/results.csv` (un essai par ligne, trié du meilleur au moins bon), `benchmarks/NOM/histories/*.csv` (courbes par époque), `benchmarks/NOM/summary.json` (temps, parallélisme).

## Bruit dû au hasard

- Question : à partir de quel écart une différence est-elle réelle ?
- Protocole : la configuration de référence entraînée 5 fois avec 5 graines différentes (`seeds`).
- Résultat : macro-F1 entre 0,692 et 0,703.
- Conclusion : un écart inférieur à environ 0,01 n'est pas significatif. Toutes les conclusions suivantes en tiennent compte.
- Graphiques : [loss](../benchmarks/seeds/loss.png), [accuracy](../benchmarks/seeds/accuracy.png).

## Baseline sur le dataset complet

- Configuration de référence, 30 époques, train complet (`scripts/train.py`).
- Validation : 88,1 % d'accuracy, loss encore en baisse à l'époque 30 (pas d'overfitting).
- Test : 87,9 % d'accuracy, macro-F1 0,861.
- Erreur principale : confusion entre échec et mat de la même couleur (1 439 "Check White" prédits "Checkmate White", 1 101 "Checkmate Black" prédits "Check Black"). Hypothèse : le réseau repère bien qu'un roi est attaqué, mais vérifier qu'il n'a aucune parade (fuite, prise, interposition) est plus difficile.
- Fichiers : `benchmarks/baseline_history.csv`, `benchmarks/baseline_test.json`.

## Fonction de loss

- Question : quelle loss pour classer en 5 classes ?
- Candidates :
  - cross-entropy : la sortie passe par un softmax (5 probabilités qui somment à 1), la loss vaut `-log(probabilité de la bonne classe)`. Elle punit très fort une erreur sûre d'elle, et son gradient reste simple (`probabilités - réponse attendue`) ;
  - cross-entropy pondérée : même chose, chaque exemple compte `n / (5 x effectif de sa classe)` pour compenser le déséquilibre ;
  - MSE : moyenne des carrés des écarts entre les 5 sorties et la réponse attendue en one-hot. Pensée pour prédire des nombres, pas des probabilités.
- Résultat sur 20 % (`loss`) : MSE 0,722, cross-entropy 0,691, pondérée 0,666.
- Lecture : la cross-entropy atteint son meilleur score à l'époque 6 puis la loss de validation remonte (overfitting), la MSE progresse encore à l'époque 15. Sur peu de données, la MSE apprend plus lentement et sur-apprend donc plus tard.
- La pondération fait baisser le score : le déséquilibre est modéré (rapport 3,8), et forcer le réseau à prédire plus souvent les classes rares lui fait perdre en précision sur `Nothing`.
- Recherche aléatoire (30 essais) : moyenne de macro-F1 0,662 avec la cross-entropy, 0,640 avec la pondérée, 0,639 avec la MSE.
- Dataset complet : cross-entropy 0,864, MSE 0,816 (plafonne dès l'époque 21).
- Conclusion : cross-entropy, sans pondération. C'est la loss adaptée à une sortie en probabilités, elle gagne nettement dès qu'il y a assez de données, et son avantage sur 20 % n'était masqué que par un overfitting plus précoce, que la régularisation et l'early stopping gèrent.
- Graphiques : [loss](../benchmarks/loss/loss.png), [accuracy](../benchmarks/loss/accuracy.png).

## Nombre de couches et de neurones

- Question : quelle profondeur et quelle largeur ?
- Profondeur à 256 neurones par couche (`depth`) : 1 couche 0,719, 2 couches 0,693, 3 couches 0,680, 4 couches 0,681.
- Largeur à 2 couches (`width`) : 64 neurones 0,697, 128 0,700, 256 0,693, 512 0,696. Tous les écarts sont dans le bruit.
- Lecture : sur 114 000 positions, chaque couche en plus ajoute des paramètres (65 000 pour une couche de 256) et le réseau sur-apprend plus tôt (meilleure époque 14 pour 1 couche, 5 pour 3 ou 4 couches). La largeur change peu le score mais beaucoup le temps : 13 s pour 64 neurones, 66 s pour 512.
- Recherche aléatoire : aucune profondeur ne domine (moyennes entre 0,633 et 0,655).
- Dataset complet : 2 couches (256-128) 0,864, 1 couche (256) 0,839.
- Conclusion : 2 couches cachées, 256 puis 128 neurones. Avec 5 fois plus de données, la capacité en plus sert au lieu de faire sur-apprendre. La première couche large capte les motifs de pièces (773 entrées), la seconde, plus petite, les combine avant les 5 sorties ; 128 neurones suffisent, l'écart de largeur restant dans le bruit.
- Graphiques : profondeur [loss](../benchmarks/depth/loss.png), [accuracy](../benchmarks/depth/accuracy.png), largeur [loss](../benchmarks/width/loss.png), [accuracy](../benchmarks/width/accuracy.png).

## Overfitting

- Question : les protections contre l'overfitting servent-elles vraiment ?
- Protocole : 30 époques sans arrêt anticipé (`overfitting`), en activant L2, dropout, les deux ou aucun, et une variante avec early stopping seul.
- Sans protection : à l'époque 30, 99,3 % de réussite sur le train contre 70,7 % sur la validation, et la loss de validation passe de 0,691 (époque 4) à 2,373. Le réseau apprend les positions par cœur.
- L2 seul : loss de validation finale 1,499. Dropout seul : 1,048. Les deux : 0,829.
- Meilleur score atteint : les deux 0,691, dropout seul 0,686, L2 seul 0,679, aucun 0,677.
- Early stopping seul : même meilleur score que sans protection (il garde l'époque 4), mais s'arrête à l'époque 9 au lieu de 30 (33 s au lieu de 96 s) et restaure les poids de l'époque 4.
- Conclusion : on garde les trois. Dropout et L2 freinent l'apprentissage par cœur et ensemble donnent le meilleur score ; l'early stopping garantit que le réseau livré est celui de la meilleure époque, sans avoir à deviner le bon nombre d'époques.
- Graphiques : [loss](../benchmarks/overfitting/loss.png), [accuracy](../benchmarks/overfitting/accuracy.png) (la courbe early_stopping est confondue avec no_regularization jusqu'à son arrêt).

## Fonctions d'activation

- Question : quelle non-linéarité entre les couches ?
- Résultat (`activation`) : LeakyReLU 0,691, ReLU 0,691, tanh 0,653, sigmoid 0,601 (tanh et sigmoid avec init Xavier, adaptée à elles).
- Lecture : tanh et sigmoid saturent (leur dérivée tend vers 0 pour les grandes valeurs), le gradient s'affaiblit en traversant les couches et l'apprentissage ralentit : leur meilleure époque est la dernière, elles n'ont pas fini d'apprendre.
- Recherche aléatoire : LeakyReLU 0,677 en moyenne, ReLU 0,654, tanh 0,610.
- Conclusion : ReLU. LeakyReLU fait jeu égal sur la comparaison directe ; ReLU est plus simple et plus rapide.
- Graphiques : [loss](../benchmarks/activation/loss.png), [accuracy](../benchmarks/activation/accuracy.png).

## Initialisation des poids

- Résultat (`initializer`) : LeCun 0,705, Xavier 0,694, He 0,691.
- Conclusion : écart à la limite du bruit (0,014). He reste le choix théorique pour ReLU (il compense le fait que ReLU annule la moitié des valeurs) ; LeCun est à confirmer sur le dataset complet.
- Graphiques : [loss](../benchmarks/initializer/loss.png), [accuracy](../benchmarks/initializer/accuracy.png).

## Learning rate

- Résultat (`learning_rate`) : 0,01 0,695, 0,001 0,691, 0,001 avec cosine 0,688, 0,0001 0,632.
- Lecture : 0,0001 est trop lent (meilleure époque = dernière). 0,01 et 0,001 sont équivalents ici (écart dans le bruit). Le schedule cosine n'apporte rien sur 15 époques.
- Conclusion : 0,001, valeur par défaut recommandée pour Adam, aussi bonne que 0,01 ici.
- Graphiques : [loss](../benchmarks/learning_rate/loss.png), [accuracy](../benchmarks/learning_rate/accuracy.png).

## Confirmation sur le dataset complet

- Question : les conclusions tirées sur 20 % des données tiennent-elles sur 100 % ?
- Protocole : 3 candidats, train complet, 30 époques (`python3 scripts/search.py full_data --subset 1.0 --workers 3 --threads 4`).
- Résultat : cross-entropy 256-128 0,864 (88,1 % d'accuracy), cross-entropy 256 0,839, MSE 256-128 0,816.
- Conclusion : le classement s'inverse. Sur 20 %, les modèles qui apprennent lentement (MSE, 1 couche) gagnaient parce qu'ils sur-apprenaient plus tard ; sur 100 %, la cross-entropy à 2 couches n'a pas d'overfitting et progresse encore à l'époque 30. Les comparaisons rapides servent à éliminer les mauvaises options (sigmoid, tanh, lr 0,0001, pondération), pas à départager des options proches.
- Graphiques : [loss](../benchmarks/full_data/loss.png), [accuracy](../benchmarks/full_data/accuracy.png).

## Recherche aléatoire

- Algorithme : random search, 30 essais tirés dans l'espace `random.space` de `configs/search.conf` (nombre de couches, neurones, activation, init, dropout, lr en échelle logarithmique, batch, L2, loss). À budget égal, il explore plus de valeurs différentes par paramètre qu'une grille.
- Meilleur essai : 1 couche de 512, LeakyReLU, Xavier, dropout 0,1, lr 0,0025, batch 512, cross-entropy : 0,703.
- Conclusion : aucun essai ne bat nettement les comparaisons dirigées (1 couche 0,719, MSE 0,722). L'espace est grand pour 30 essais ; la recherche sert surtout à confirmer les tendances (ReLU ou LeakyReLU, cross-entropy, tanh à éviter).
- Graphique : [impact de chaque hyperparamètre](../benchmarks/random/impact.png). Un point par essai, un trait pour la moyenne. Avec 30 essais, certaines valeurs sont peu représentées (un seul essai sans dropout) : ces moyennes indiquent une tendance, pas une preuve.

## Parallélisation

- Les entraînements d'une expérience sont indépendants : `scripts/search.py` les lance en parallèle avec `multiprocessing` (N processus), chacun limité à T threads de calcul (`OPENBLAS_NUM_THREADS`) pour ne pas se disputer les 12 cœurs.
- Mesure sur les 4 essais de `width` : 1 processus x 12 threads 119 s, 4 processus x 3 threads 57 s, soit 2,1 fois plus rapide (`benchmarks/parallel/`).
- Recherche aléatoire : 2 346 s d'entraînement cumulé faites en 423 s avec 6 processus x 2 threads.
- Pourquoi pas plus : un seul entraînement utilise déjà plusieurs cœurs via OpenBLAS (multiplications de matrices en parallèle), mais mal sur des petites matrices ; plusieurs entraînements à peu de threads occupent mieux la machine.
- Graphique : [temps total](../benchmarks/parallel/wall_time.png).

## Suivre un entraînement

- Une ligne par époque (loss train, loss et accuracy validation, durée), affichée immédiatement.
- Dans un terminal, une ligne de progression pendant l'époque : pourcentage, positions traitées, loss moyenne courante, temps restant estimé.
- L'historique CSV (`--history` de `scripts/train.py`, `histories/` de `scripts/search.py`) est complété à chaque époque : on peut suivre un entraînement long depuis un autre terminal (`tail -f`).
- `scripts/search.py` affiche aussi chaque époque de chaque essai, préfixée par son nom, et un récapitulatif à la fin de chaque essai.

## Fonctionnalités au-delà du minimum

- Optimiseurs : SGD, SGD avec momentum, Adam (avec correction du biais).
- Planification du learning rate : constant, step decay, cosine.
- Initialisations : He, Xavier, LeCun (normales et uniformes), uniforme.
- Régularisation : L2, dropout, early stopping avec restauration des meilleurs poids.
- Losses : cross-entropy (pondérable par classe), MSE.
- Générateur de réseaux depuis un fichier de configuration (`my_torch_generator`).
- Recherche d'hyperparamètres automatique et parallèle, comparaisons reproductibles.
- Métriques : précision, rappel, F1 par classe, macro-F1, matrice de confusion, ventilation par fichier source.
- Suivi en direct de l'entraînement.

## Hyperparamètres retenus

- Architecture : 773 -> 512 -> 256 -> 128 -> 5. Une seule couche perd 2,5 points de macro-F1 sur le dataset complet ; une troisième couche en gagne 1 (voir "Taille du réseau sur le dataset complet") ; doubler encore la largeur ne change rien de mesurable et coûte du temps.
- Activation : ReLU. Aussi bonne que LeakyReLU, nettement meilleure que tanh (-0,04) et sigmoid (-0,09).
- Initialisation : He, adaptée à ReLU. LeCun est légèrement devant sur 20 % mais à la limite du bruit.
- Loss : cross-entropy non pondérée. Meilleure sur le dataset complet (+0,048 contre la MSE), la pondération fait baisser le score.
- Optimiseur : Adam, lr 0,001. Un lr 10 fois plus petit apprend trop lentement, 10 fois plus grand n'apporte rien.
- Batch : 256. Compromis entre vitesse (moins de pas par époque) et qualité ; les essais aléatoires ne montrent pas de taille clairement meilleure.
- Régularisation : dropout 0,2 + L2 0,0001 + early stopping (patience 5). Sans eux, 99,3 % sur le train contre 70,7 % en validation sur 20 % des données.
- Données : train augmenté par inversion des couleurs, prédiction symétrique (voir "Symétrie des couleurs").
- Époques : 100 au maximum, l'early stopping décide. La baseline progressait encore à l'époque 30 ; avec 100, le réseau livré s'arrête seul à l'époque 40 (meilleure époque 35).

## Taille du réseau sur le dataset complet

- Question : le plafond à 88 % vient-il d'un réseau trop petit ?
- Protocole : 4 tailles, train complet, jusqu'à 100 époques avec early stopping, même graine (`python3 scripts/search.py capacity --subset 1.0 --workers 4 --threads 3`, 46 minutes pour 118 minutes d'entraînement cumulé).
- Résultat (macro-F1, accuracy et loss de validation, meilleure époque) :
  - 512-256-128 : 0,886, 90,2 %, 0,247, époque 60 (29 s par époque) ;
  - 256-128 : 0,876, 89,2 %, 0,270, époque 70 (17 s par époque) ;
  - 1024-512 : 0,876, 89,4 %, 0,270, époque 50 (51 s par époque) ;
  - 512-256 : 0,869, 88,7 %, 0,283, époque 27 (35 s par époque).
- Lecture :
  - la troisième couche apporte le gain : 1 point d'accuracy et une loss de validation nettement plus basse (0,247 contre 0,270) ;
  - 1024-512 a 2,4 fois plus de paramètres que 512-256-128 (1,32 million contre 560 000) sans faire mieux, et commence à sur-apprendre (91,8 % sur le train contre 89,4 % en validation) ;
  - 512-256 s'est arrêté dès l'époque 32 : un plateau passager de 5 époques a suffi à déclencher l'early stopping. Une patience plus longue lui aurait sans doute permis d'aller plus loin ;
  - 256-128 atteint ici 89,2 % contre 88,7 % pour l'ancien réseau livré, à configuration identique ; de même, 512-256-128 fait 90,2 % ici et 89,7 % une fois livré (arrêt à l'époque 44 au lieu de 65) : l'initialisation et le moment de l'arrêt font varier le résultat d'environ un demi-point.
- Conclusion : 512-256-128 est retenu pour le réseau livré. Sur 20 % des données, les réseaux profonds perdaient parce qu'ils sur-apprenaient ; sur 100 %, la capacité en plus sert.
- Graphiques : [loss](../benchmarks/capacity/loss.png), [accuracy](../benchmarks/capacity/accuracy.png).

## Symétrie des couleurs

- Question : comment passer le palier "High accuracy" de la correction automatique, alors que le réseau plafonne à 89 % ?
- Constat : inverser les couleurs d'une position (plateau retourné verticalement, pièces blanches et noires échangées, trait et roques échangés) ne change pas son état ; seule la couleur du label s'échange ("Check White" devient "Check Black"). Le réseau en tient mal compte : 89,8 % sur la validation, 89,2 % sur la même validation inversée.
- Deux usages, codés dans `analyzer/augment.py` :
  - augmentation : `scripts/train.py --augment` ajoute au train sa version inversée, soit 1 144 896 positions au lieu de 572 448 (validation et test inchangés) ;
  - prédiction symétrique : l'analyzer prédit sur la position et sur sa version inversée, et additionne les deux jeux de probabilités (couleurs remises à l'endroit) avant de choisir la classe.
- Protocole : 512-256-128 avec la même graine que le réseau précédent, puis 1024-512-256 pour voir si plus de données justifient un réseau plus grand. Les deux tournent en parallèle (6 threads chacun).
- Résultat (accuracy de validation, prédiction simple puis symétrique) :
  - 512-256-128 sans augmentation : 89,8 % et 91,5 % ;
  - 512-256-128 avec augmentation : 92,2 % et 93,2 % (macro-F1 0,919), arrêt à l'époque 40, 33 minutes ;
  - 1024-512-256 avec augmentation : 92,4 % et 93,5 % (macro-F1 0,921), arrêt à l'époque 39, 58 minutes.
- Lecture :
  - l'augmentation apporte 2,4 points, la prédiction symétrique 1 à 1,7 point de plus ; les deux s'additionnent ;
  - doubler les données ne provoque pas d'overfitting : à la meilleure époque, 89,7 % sur le train (mesuré avec le dropout actif) contre 92,2 % en validation ;
  - 1024-512-256 a 2,6 fois plus de paramètres (1,45 million) pour 0,3 point, sous le bruit d'un demi-point mesuré avant ; il double aussi le temps de prédiction.
- Conclusion : 512-256-128 avec augmentation et prédiction symétrique. C'est de l'apprentissage pur : aucune règle des échecs n'est codée, on exploite seulement une symétrie des données.
- Graphiques : [loss](../benchmarks/augment/loss.png), [accuracy](../benchmarks/augment/accuracy.png).

## Réseau livré

- `my_torch_network_full.nn` : 512-256-128 entraîné avec augmentation, jusqu'à 100 époques, arrêt automatique à l'époque 40 (meilleure époque 35).
- Reproduire : `./my_torch_generator configs/basic_network.conf 1` puis `python3 scripts/train.py basic_network_1.nn --augment --save my_torch_network_full.nn --history benchmarks/final_history.csv`.
- Validation : loss 0,205, 92,2 % d'accuracy en prédiction simple et 93,2 % en prédiction symétrique, contre 89,8 % et 91,5 % pour la version précédente. C'est sur ce critère que le réseau a été choisi.
- Test (évalué une seule fois, après le choix) : 92,8 % d'accuracy, macro-F1 0,915 en prédiction symétrique ; 91,7 % et 0,902 en prédiction simple. Version précédente : 89,4 % et 0,877 ; baseline : 87,9 % et 0,861. Fichiers : `benchmarks/final_history.csv`, `benchmarks/final_test.json`, `benchmarks/final_test_plain.json`.
- Par source (test) : 94,7 % sur 10 pièces, 92,3 % sur 20 pièces, 91,7 % sur les positions à nombre de pièces variable.
- Erreur principale : toujours échec contre mat de la même couleur, mais en baisse (1 062 "Check White" prédits "Checkmate White" contre 1 468, 863 "Check Black" prédits "Checkmate Black" contre 1 146).
- Graphiques : baseline et réseau livré [final_loss](../benchmarks/final_loss.png), [final_accuracy](../benchmarks/final_accuracy.png), test [final_confusion](../benchmarks/final_confusion.png), [final_classes](../benchmarks/final_classes.png).

## Environnement de correction

- Protocole : clone propre de `docs/plan` lancé dans l'image `epitechcontent/epitest-docker` (Python 3.12.3, NumPy 1.26.4), dataset monté en lecture seule.
- `make re`, les 85 tests unitaires et les 33 tests fonctionnels passent.
- Prédiction : 18 000 positions tirées des 9 fichiers (2 000 par fichier, mélangées) en 8,7 s avec la prédiction symétrique (4,3 s sans), code de sortie 0. Ces positions incluent des positions du train : c'est une vérification de chargement et de vitesse, pas un score.
- `--train` sur 2 000 positions : 1,6 s par époque.
- Calcul : NumPy y utilise la bibliothèque de calcul de référence, 6 GFLOP/s contre 329 en local avec OpenBLAS. Un entraînement complet y serait environ 50 fois plus lent ; il se fait en local.

## Bonus : pat (6e classe)

- Question : le réseau peut-il reconnaître le pat, alors que le dataset fourni n'en contient aucun ?
- Étiquetage (`bonus/chess_rules.py`) : génération des coups légaux (prise en passant, pièces clouées ; le roque n'est jamais le seul coup possible, il est ignoré) et test d'échec. Vérifié sur tout le dataset : les 723 019 labels sont retrouvés sans erreur (`bonus/verify_rules.py dataset`, 19 s). Ces règles ne servent qu'à étiqueter les exemples : la prédiction reste faite par le réseau seul.
- Génération (`bonus/generate_stalemates.py`, `bonus/configs/stalemate.conf`) : tirer des positions au hasard ne donne qu'environ un pat pour 1 000 essais à 3 ou 4 pièces, quasiment aucun au-delà. On tire donc un petit pat au hasard, puis on ajoute des pièces une par une en ne gardant que les ajouts qui conservent le pat, jusqu'à la taille voulue. 20 000 pats par groupe de 3 à 9, 10 à 19 et 20 à 31 pièces (en moyenne 6,1, 14,5 et 22,7 pièces, contre 6,5, 14,5 et 23,6 dans le dataset), en 12 minutes sur 12 cœurs.
- Exemples proches : pour chaque pat, une pièce est déplacée jusqu'à obtenir une position qui n'est plus un pat (surtout "Nothing", aussi des échecs et des mats). Sans eux, le réseau pourrait apprendre "position générée = pat" au lieu de la vraie différence.
- Données (`bonus/configs/data.conf`) : dataset d'origine + 120 000 positions générées, dédoublonnées et découpées 80 / 10 / 10 comme avant (835 336 positions, dont 59 812 pats).
- Réseau (`bonus/configs/stalemate_network.conf`) : même architecture et mêmes réglages que le réseau livré, 6 sorties, augmentation par inversion des couleurs (le pat reste un pat) et prédiction symétrique. Arrêt à l'époque 42 (meilleure époque 37), 36 minutes.
- Résultat sur le test : 89,2 % d'accuracy et macro-F1 0,874 sur les 6 classes. Pats : 92,9 % retrouvés (5 556 sur 5 981), précision 63,6 %.
  - positions du dataset d'origine : 92,7 % (réseau livré : 92,8 %) ; seules 31 sur 71 554 sont prises pour un pat ;
  - exemples proches : 42,5 % seulement, la moitié est prise pour un pat.
- Lecture : le réseau reconnaît très bien la forme d'un pat (roi bloqué, pièces adverses qui contrôlent les cases autour) sans perdre en qualité sur les 5 classes d'origine. Il ne sait pas en revanche trancher quand une seule pièce bouge et rouvre une case : il faudrait vérifier chaque coup, ce que l'encodage ne montre pas directement. Autre limite : les pats générés sont artificiels, le camp qui doit jouer y a 3,1 pièces en moyenne contre 11,4 pour l'adversaire.
- Utilisation : `./my_torch_analyzer --predict bonus/my_torch_network_stalemate.nn FICHIER` (l'analyzer lit les classes dans le réseau). Reproduire : `python3 bonus/generate_stalemates.py`, `python3 scripts/prepare_data.py bonus/configs/data.conf`, `./my_torch_generator bonus/configs/stalemate_network.conf 1`, puis `python3 scripts/train.py stalemate_network_1.nn --data bonus/data/stalemate.npz --augment --save bonus/my_torch_network_stalemate.nn --history benchmarks/stalemate/history.csv`.
- Graphiques : [loss](../benchmarks/stalemate/loss.png), [accuracy](../benchmarks/stalemate/accuracy.png), [confusion](../benchmarks/stalemate/confusion.png).

## Bonus : entraînement parallèle d'un seul réseau

- Question : peut-on accélérer un entraînement, et pas seulement lancer plusieurs entraînements en même temps ?
- Méthode (`bonus/parallel.py`) : chaque batch est découpé entre N processus. Chacun calcule les gradients de sa part, pondérés par sa taille ; le processus principal les additionne et applique Adam. Poids, gradients et indices du batch sont en mémoire partagée : rien n'est recopié entre deux batchs, seuls de petits messages passent par des pipes. `ParallelNetwork` hérite de `Network`, donc l'early stopping, les schedules et l'historique restent ceux du module.
- Vérification : sur un batch identique, les poids après mise à jour sont les mêmes qu'avec un seul processus (`bonus/test_parallel.py`).
- Protocole (`bonus/benchmark_parallel.py`) : une époque sur 10 000 positions (conteneur) ou 50 000 (local), réseau livré 512-256-128, 1 thread de calcul par processus.
- Conteneur `epitechcontent/epitest-docker` (calcul sans multithread) : 1 processus 8,3 s ; 2 processus 4,5 s (x1,9) ; 4 processus 2,5 s (x3,3) ; 6 processus 2,0 s (x4,2) ; au-delà, plus de gain.
- Local (OpenBLAS) : x1,2 à 2 processus, x1,4 à 4. Un seul processus avec 12 threads va aussi vite qu'avec 1 : sur des matrices de cette taille, OpenBLAS ne parallélise presque rien.
- Lecture : par batch, la passe avant et arrière coûte 10,7 ms (partagée entre les processus) et la mise à jour Adam 3,8 ms (faite par le seul processus principal). Plus il y a de processus, plus cette partie non parallèle et les échanges pèsent (loi d'Amdahl) ; dans le conteneur, le calcul est 50 fois plus lent, donc la part parallélisable domine.
- Pour aller plus loin : répartir aussi la mise à jour Adam entre les processus (chacun sa tranche de poids).
- Graphique : [speedup](../benchmarks/parallel_training/speedup.png). Mesures : `benchmarks/parallel_training/epitest.csv`, `benchmarks/parallel_training/local.csv`.

## Si c'était à refaire

- Mesurer la vitesse de calcul dès le premier jour : NumPy utilisait la bibliothèque de calcul de référence, une époque prenait 200 s au lieu de 12 s avec OpenBLAS. Tout le calendrier d'expériences en dépendait.
- Fixer la graine de chaque comparaison avant de lancer : la première série d'expériences donnait des graines différentes à chaque variante, et les écarts mesurés étaient du même ordre que le hasard. Mesurer le bruit (expérience `seeds`) en premier.
- Se méfier des comparaisons sur un sous-échantillon : sur 20 % des données, la MSE et la couche unique gagnaient ; sur le dataset complet, c'est l'inverse. Valider toute conclusion serrée sur les données complètes.
- Prévoir dès le départ une recherche plus guidée qu'aléatoire (algorithme génétique ou recherche par étapes) : 30 essais tirés au hasard dans un espace à 9 dimensions trouvent les tendances, pas l'optimum.
- Chercher les symétries des données dès le départ : l'inversion des couleurs a rapporté plus (3,4 points sur le test) que tous les réglages d'hyperparamètres réunis.
- Encoder plus d'information sur la position : la principale erreur est échec contre mat. Ajouter, par exemple, les cases attaquées par chaque camp aiderait le réseau à voir les parades, au prix d'un encodage plus long.
- Côté organisation : figer la branche principale du dépôt dès le premier push (la branche par défaut est restée `docs/plan`), et créer `docs/history.md` dès la première étape.
