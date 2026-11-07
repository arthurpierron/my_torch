# Décisions

Entrée la plus récente en haut. Statuts possibles : `Validée`, `Provisoire`, `À vérifier`, `Reportée`. Le détail chiffré des expériences est dans `docs/experiments.md`.

---

### Pat : exemples générés et étiquetés par les règles | A.PI

- **Quoi** : bonus dans `bonus/`. Des règles des échecs écrites par nous (coups légaux, échec) étiquettent des positions générées : 60 000 pats obtenus en faisant grossir de petits pats tirés au hasard, et 60 000 exemples proches (un pat dont une pièce a bougé). Un réseau à 6 classes est entraîné sur le dataset d'origine plus ces positions.
- **Pourquoi** : le dataset ne contient aucun pat et le sujet le cite en bonus. Les règles sont vérifiées sur les 723 019 labels du dataset ; elles ne servent qu'à étiqueter, la prédiction reste faite par le réseau.
- **Impact** : 92,9 % des pats retrouvés et 92,7 % sur le dataset d'origine (réseau livré : 92,8 %). Les exemples proches restent difficiles (42,5 %). Le réseau livré à 5 classes n'est pas modifié ; `scripts/prepare_data.py` accepte maintenant plusieurs dossiers et une liste de classes.
- **Avis** : Provisoire. Les pats générés sont artificiels : le camp qui doit jouer y a 3,1 pièces en moyenne contre 11,4 pour l'adversaire. Des pats tirés de vraies parties seraient un meilleur test.

### Entraînement parallèle par découpage du batch | A.PI

- **Quoi** : bonus `bonus/parallel.py` et `bonus/train_parallel.py`. Chaque batch est réparti entre plusieurs processus qui calculent leurs gradients ; le processus principal les additionne et applique Adam. Poids, gradients et indices sont en mémoire partagée.
- **Pourquoi** : bonus "parallel computing" du sujet. Des processus plutôt que des threads, car en Python un seul thread exécute du code Python à la fois (GIL) ; la mémoire partagée évite de recopier 2 Mo de poids à chaque batch.
- **Impact** : x4,2 à 6 processus dans le conteneur de correction, mais seulement x1,4 en local, où la mise à jour Adam centralisée devient le goulot. L'entraînement normal (`scripts/train.py`) n'est pas modifié.
- **Avis** : Provisoire. Répartir aussi la mise à jour Adam entre les processus est la prochaine étape.

### Prédiction symétrique | A.PI

- **Quoi** : `--predict` interroge le réseau sur la position et sur sa version aux couleurs inversées, additionne les probabilités (couleurs remises à l'endroit) et choisit la classe la plus probable.
- **Pourquoi** : inverser les couleurs ne change pas l'état d'une position, mais le réseau ne se trompe pas sur les mêmes positions dans les deux versions. La moyenne corrige une partie des erreurs : +1 point en validation sur le réseau livré.
- **Impact** : deux passages par position, 8,7 s pour 18 000 positions dans le conteneur de correction au lieu de 4,3 s. `scripts/evaluate.py --plain` mesure sans.
- **Avis** : Validée.

### Augmentation par inversion des couleurs | A.PI

- **Quoi** : `scripts/train.py --augment` ajoute au train la version inversée de chaque position (plateau retourné, couleurs, trait et roques échangés, label de l'autre couleur). Validation et test ne sont pas augmentés.
- **Pourquoi** : le réseau plafonnait à 89 % et échouait au palier "High accuracy" de la correction automatique. Les nouvelles positions sont exactes, sans règle des échecs à coder : 92,2 % en validation au lieu de 89,8 %.
- **Impact** : train doublé (1 144 896 positions), 33 minutes d'entraînement. Réseau livré à 92,8 % d'accuracy et macro-F1 0,915 sur le test.
- **Avis** : Validée. Un réseau plus grand (1024-512-256) n'apporte que 0,3 point, dans le bruit.

### Dataset dans le dossier dataset/ | T.BE

- **Quoi** : le dataset se trouve dans `dataset/` à la racine ; `configs/data.conf` et `tests/functional.sh` pointent vers ce dossier.
- **Pourquoi** : c'est l'emplacement du plan et de `.gitignore` ; `configs/data.conf` pointait vers `DOCS/dataset`, un dossier local qui n'existait que sur une machine.
- **Impact** : mêmes commandes sur les deux machines ; `data/dataset.npz` reste identique (même empreinte md5), car les noms des sources sont relatifs au dossier du dataset.
- **Avis** : Validée.

### Rendu sur main à partir de docs/plan | A.PI

- **Quoi** : `docs/plan` reste la branche d'intégration (PR et merges) ; `main` est remise au niveau de `docs/plan` par avance rapide avant le rendu.
- **Pourquoi** : la branche par défaut du dépôt est `docs/plan` et ne peut pas être changée sans droits d'administration ; `main` n'avait plus de commit propre.
- **Impact** : les deux branches ont le même contenu au rendu ; toute nouvelle branche part de `docs/plan`.
- **Avis** : Validée. À refaire après chaque merge tardif sur `docs/plan`.

### Métaheuristique de recherche | A.PI

- **Quoi** : pas d'algorithme génétique ni de recuit simulé (étape 5.03).
- **Pourquoi** : la recherche aléatoire et les comparaisons fixes ont suffi à trouver les tendances ; le gain restant venait de la taille du réseau, testée directement sur le dataset complet.
- **Impact** : la recherche d'hyperparamètres reste aléatoire (30 essais) plus des comparaisons à un facteur.
- **Avis** : Reportée. Première piste si le projet continue (section "Si c'était à refaire").

### Architecture 773 -> 512 -> 256 -> 128 -> 5 | A.PI

- **Quoi** : 3 couches cachées de 512, 256 et 128 neurones, ReLU, dropout 0,2 après chacune.
- **Pourquoi** : sur le dataset complet, elle bat 256-128 (89,7 % contre 88,7 % en validation, loss 0,255 contre 0,280) ; 1024-512, 2,4 fois plus gros, ne fait pas mieux et commence à sur-apprendre.
- **Impact** : environ 2,4 fois plus de calcul qu'en 256-128. Avec l'augmentation et la prédiction symétrique, réseau livré à 92,8 % sur le test.
- **Avis** : Validée. Le réseau livré est gelé, toute nouvelle version doit le battre en validation.

### Nombre d'époques piloté par l'early stopping | A.PI

- **Quoi** : 100 époques au maximum, l'early stopping (patience 5) arrête l'entraînement.
- **Pourquoi** : à 30 époques, la loss de validation baissait encore ; avec 100, l'arrêt se fait seul entre 40 et 70 époques selon la taille.
- **Impact** : pas de nombre d'époques à régler à la main ; le meilleur réseau rencontré est restauré.
- **Avis** : Provisoire. Une patience de 5 a coupé 512-256 sur un plateau passager ; 10 serait plus sûre pour les gros réseaux.

### Dropout 0,2, L2 0,0001 et early stopping | A.PI

- **Quoi** : les trois protections contre l'overfitting sont actives ensemble.
- **Pourquoi** : sans elles, 99,3 % sur le train contre 70,7 % en validation après 30 époques sur 20 % des données ; dropout et L2 ensemble ramènent la loss de validation finale de 2,373 à 0,829 et donnent le meilleur score, l'early stopping garde la meilleure époque.
- **Impact** : le réseau livré a 90,5 % sur le train et 89,7 % en validation à sa meilleure époque.
- **Avis** : Validée. Les valeurs exactes de dropout et de L2 n'ont été testées qu'en recherche aléatoire, sans écart net.

### Adam, learning rate 0,001, batch 256 | A.PI

- **Quoi** : optimiseur Adam avec un learning rate constant de 0,001 et des mini-batchs de 256 positions.
- **Pourquoi** : un learning rate 10 fois plus petit apprend trop lentement, 10 fois plus grand n'apporte rien ; le schedule cosinus ne fait pas mieux ; le batch de 256 est un compromis vitesse / qualité.
- **Impact** : réglages dans `configs/train.conf`, copiés dans chaque `.nn` généré.
- **Avis** : Validée.

### ReLU et initialisation He | A.PI

- **Quoi** : activation ReLU dans les couches cachées, poids initialisés par He.
- **Pourquoi** : ReLU égale LeakyReLU et bat nettement tanh (-0,04 de macro-F1) et sigmoid (-0,09) ; He est l'initialisation prévue pour ReLU ; LeCun (+0,014) et Xavier sont à la limite du bruit.
- **Impact** : aucune.
- **Avis** : Validée. LeCun n'a pas été confirmé sur le dataset complet.

### Cross-entropy non pondérée | A.PI

- **Quoi** : loss cross-entropy avec softmax, sans poids par classe.
- **Pourquoi** : sur le dataset complet, elle bat la MSE de 0,048 de macro-F1 ; la pondération par classe fait baisser le score, le déséquilibre (rapport 3,8) étant modéré. Sur 20 % des données, la MSE semblait meilleure : la conclusion s'est inversée sur les données complètes.
- **Impact** : la MSE et la cross-entropy pondérée restent disponibles dans la config.
- **Avis** : Validée.

### Protocole de comparaison des hyperparamètres | A.PI

- **Quoi** : un seul paramètre change à la fois, toutes les variantes d'une comparaison partent de la même graine, sur 20 % des données ; les conclusions serrées sont confirmées sur le dataset complet. Critère : macro-F1 sur la validation ; le test n'est évalué qu'une fois, sur le réseau final.
- **Pourquoi** : avec une graine par variante, les écarts mesurés étaient du même ordre que le hasard (0,692 à 0,703 de macro-F1 sur 5 graines) ; la macro-F1 pénalise un réseau qui sacrifie les classes rares.
- **Impact** : un écart inférieur à 0,01 de macro-F1 est considéré comme non significatif.
- **Avis** : Validée.

### Recherche d'hyperparamètres en parallèle | A.PI

- **Quoi** : `scripts/search.py` lance les essais dans des processus séparés (`multiprocessing`), chacun limité à quelques threads de calcul ; les données sont partagées par fichiers `.npy` lus en mémoire projetée.
- **Pourquoi** : un entraînement seul utilise mal les 12 cœurs ; plusieurs entraînements en parallèle les occupent mieux. Gain mesuré : 2,1 fois plus rapide à 4 processus.
- **Impact** : la recherche aléatoire de 30 essais tient en 7 minutes au lieu de 39.
- **Avis** : Validée. Paralléliser un seul entraînement (bonus 8.02) n'est pas fait.

### OpenBLAS pour NumPy | A.PI

- **Quoi** : NumPy doit utiliser OpenBLAS (`libopenblas0-pthread`) et non la bibliothèque de calcul de référence.
- **Pourquoi** : une époque prenait 200 s avec la bibliothèque de référence, 12 s avec OpenBLAS.
- **Impact** : les tests de gradients comparent avec une tolérance relative et absolue (`np.testing.assert_allclose`), car l'ordre des additions change les arrondis.
- **Avis** : Validée. Le conteneur de correction utilise la bibliothèque de référence (6 GFLOP/s contre 329 en local) : la prédiction (18 000 positions en 4,3 s) et un `--train` sur un petit fichier restent rapides, seul l'entraînement complet du réseau livré doit se faire en local.

### Suivi de l'entraînement en direct | A.PI

- **Quoi** : une ligne de progression (pourcentage, loss, temps restant) sur la sortie d'erreur pendant chaque époque, une ligne de résultat par époque, et un historique CSV écrit après chaque époque.
- **Pourquoi** : demandé à la soutenance intermédiaire ; un entraînement de 20 minutes sans retour ne permet pas de savoir s'il avance.
- **Impact** : la ligne de progression n'apparaît que dans un terminal, pour ne pas polluer les redirections ; les courbes sont dans `benchmarks/*/histories`.
- **Avis** : Validée.

### Générateur de réseaux | A.PI

- **Quoi** : `my_torch_generator` construit des réseaux vierges à partir d'un `.conf` JSON, avec la graine `seed + i` pour le i-ème réseau, et les écrit dans le dossier courant ; les réglages d'entraînement référencés par le `.conf` sont copiés dans le `.nn`.
- **Pourquoi** : un réseau généré transporte tout ce qu'il faut pour être entraîné par `--train`, et chaque réseau d'une série est différent mais reproductible.
- **Impact** : toute erreur de config donne un message clair et le code 84.
- **Avis** : Validée.

### Format .nn en archive NumPy | A.PI

- **Quoi** : un `.nn` est une archive NumPy contenant les poids, les biais et un JSON qui décrit les couches, la loss et les métadonnées (classes, taille d'entrée, réglages d'entraînement).
- **Pourquoi** : lecture et écriture sans dépendance, extension libre, architecture reconstruite sans code spécifique.
- **Impact** : le réseau livré pèse 2,1 Mo.
- **Avis** : Validée.

### Contrôles au chargement d'un réseau | T.BE

- **Quoi** : l'analyzer refuse (code 84) un réseau dont l'entrée n'a pas 773 valeurs ou dont la sortie n'a pas autant de neurones que de classes ; les noms des classes viennent de `metadata["classes"]`.
- **Pourquoi** : un réseau incompatible donnerait des prédictions absurdes ou planterait au milieu du fichier.
- **Impact** : l'erreur apparaît dès le chargement, avant toute lecture du fichier d'entrée.
- **Avis** : Validée.

### Hyperparamètres du mode --train lus dans le .nn | T.BE

- **Quoi** : l'analyzer lit les réglages d'entraînement dans le `.nn` (`metadata["training"]`, même format que `configs/train.conf`) et, à défaut, dans `configs/train.conf`. Clés obligatoires : `seed`, `batch_size`, `epochs`, `patience`, `val_ratio`, `optimizer`, `schedule`. `val_ratio` (0,1) est la part du fichier mise de côté pour l'early stopping.
- **Pourquoi** : la commande imposée par le sujet (`--train [--save SAVEFILE] LOADFILE CHESSFILE`) ne permet pas de passer une configuration.
- **Impact** : l'entraînement est reproductible sans option supplémentaire.
- **Avis** : Validée.

### Découpage 80 / 10 / 10 stratifié | T.BE

- **Quoi** : découpage par groupe (classe x fichier source), graine 42, paramètres dans `configs/data.conf`. Résultat : 572 448 / 71 557 / 71 554 positions.
- **Pourquoi** : chaque split a les mêmes proportions de classes et de nombre de pièces (vérifié avec `scripts/dataset_stats.py --splits`) ; la graine fixe rend `data/dataset.npz` identique à chaque exécution (vérifié par md5).
- **Impact** : le test n'est utilisé qu'une fois, pour l'évaluation finale ; la validation sert à l'early stopping et aux choix d'hyperparamètres.
- **Avis** : Validée.

### Dédoublonnage sur l'entrée encodée | T.BE

- **Quoi** : clé de dédoublonnage = plateau + trait + roques ; la première occurrence est gardée. 715 559 positions restent.
- **Pourquoi** : aucune ligne strictement identique, mais 7 460 positions ne diffèrent que par les compteurs ou l'en passant et donnent la même entrée (aucune avec un label contradictoire). Sans ça, une même entrée peut se retrouver dans le train et dans le test.
- **Impact** : les scores de test ne sont pas gonflés par des positions déjà vues.
- **Avis** : Validée.

### Environnement de correction | T.BE

- **Quoi** : NumPy utilisable partout ; matplotlib réservé aux scripts de benchmark, l'analyzer n'en dépend pas.
- **Pourquoi** : l'image `epitechcontent/epitest-docker` fournit Python 3.12.3, NumPy 1.26.4 et matplotlib 3.6.3, les mêmes versions qu'en local.
- **Impact** : aucune dépendance à installer pour la correction.
- **Avis** : Validée.

### Stockage des entrées en uint8 | T.BE

- **Quoi** : les entrées encodées sont stockées en `uint8` et converties en `float32` batch par batch.
- **Pourquoi** : 723 019 x 773 valeurs en float32 font environ 2,2 Go ; en uint8, 533 Mo (mesuré).
- **Impact** : le dataset complet tient en mémoire.
- **Avis** : Validée.

### Validation stricte du FEN | T.BE

- **Quoi** : 6 champs, 8 rangées de 8 cases, pièces connues, exactement un roi par couleur, trait `w`/`b`, roques sans doublon, en passant sur la 3e ou 6e rangée, compteurs entiers positifs.
- **Pourquoi** : une entrée invalide doit donner une erreur claire (code 84) plutôt qu'une prédiction absurde.
- **Impact** : les 723 019 lignes du dataset passent la validation (vérifié).
- **Avis** : Validée.

### En passant et compteurs ignorés à l'encodage | T.BE

- **Quoi** : les champs en passant, demi-coups et numéro de coup sont validés mais pas encodés.
- **Pourquoi** : en passant n'est présent que dans 209 lignes sur 723 019 ; les compteurs n'influencent pas l'état échec ou mat.
- **Impact** : des positions qui ne diffèrent que par ces champs donnent la même entrée (voir le dédoublonnage).
- **Avis** : Validée.

### Encodage des entrées sur 773 valeurs | T.BE

- **Quoi** :
  - 768 valeurs : 12 plans de 64 cases en one-hot, ordre des pièces `PNBRQKpnbrqk` (blanches puis noires), cases dans l'ordre du FEN (a8 = 0, h8 = 7, ..., h1 = 63) ;
  - 1 valeur : trait (1 = Blancs, 0 = Noirs) ;
  - 4 valeurs : roques `KQkq`.
- **Pourquoi** : représentation sans perte de la position ; le trait est indispensable car "Check White" signifie que les Noirs, qui ont le trait, sont en échec. Un nombre par case (valeur de la pièce) créerait un ordre artificiel entre les pièces.
- **Impact** : la principale erreur restante (échec contre mat) pourrait venir de ce que l'encodage ne montre pas les cases attaquées.
- **Avis** : Validée. Ajouter les cases attaquées est la première piste d'amélioration.

### Sortie à 5 classes | A.PI, T.BE

- **Quoi** : `Nothing`, `Check White`, `Check Black`, `Checkmate White`, `Checkmate Black`, dans cet ordre (indices 0 à 4).
- **Pourquoi** : c'est la version la plus complète demandée par le sujet ; les versions "basic" et "medium" s'en déduisent en regroupant les classes.
- **Impact** : le pat (stalemate), absent du dataset, est hors périmètre.
- **Avis** : Reportée pour le pat, traité en bonus (8.01) si le temps le permet.

### Python 3 et NumPy | A.PI, T.BE

- **Quoi** : Python 3 avec NumPy pour tout le calcul matriciel.
- **Pourquoi** : le sujet interdit les bibliothèques de réseaux de neurones ; NumPy fait les produits de matrices en C sans rien savoir des réseaux, tout le module (couches, gradients, optimiseurs) reste écrit par nous. C/C++ demandait trop de temps sur 8 jours, Python pur était trop lent.
- **Impact** : NumPy est la seule dépendance de l'analyzer.
- **Avis** : Validée.
