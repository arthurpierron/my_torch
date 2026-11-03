# Plan du projet my_torch

Projet : module de réseau de neurones (from scratch) + exécutable `my_torch_analyzer` qui prédit l'état d'un échiquier FEN.
Équipe : A.PI et T.BE.
Période : du samedi 31/10 au samedi 07/11 (8 jours, rendu le 07/11).
Stack : Python 3 + NumPy (aucune lib de réseau de neurones).
Cible : sortie "full" à 5 classes (`Nothing`, `Check White`, `Check Black`, `Checkmate White`, `Checkmate Black`).

## Rappel des exigences du sujet

Obligatoire (MUST) :
- Binaire `my_torch_analyzer`, compilé via un Makefile avec `re`, `clean`, `fclean` (en Python : le Makefile rend le script exécutable / le copie à la racine).
- Erreurs sur la sortie d'erreur, code de sortie 84 ; 0 sinon.
- Solution basée sur du machine learning entraîné en apprentissage supervisé.
- Module NN permettant au minimum : créer, sauvegarder/charger, entraîner un réseau.
- Mode `--predict` : une prédiction par échiquier, dans l'ordre du fichier.
- Mode `--train [--save SAVEFILE]` : sans `--save`, on écrase LOADFILE.
- Éviter l'overfitting pendant l'entraînement.
- Garder tous les scripts d'entraînement pour pouvoir reproduire le réseau.
- Pousser un réseau pré-entraîné dont le nom commence par `my_torch_network` (évalué automatiquement).
- Fournir un README.
- Pouvoir justifier tous les choix (hyperparamètres compris) et montrer les datasets en soutenance.

Fortement conseillé (SHOULD) :
- Documentation professionnelle des benchmarks, avec preuves visuelles (graphiques).
- Générateur de réseaux vierges à partir de fichiers de configuration (`my_torch_generator`).
- Optimisation des hyperparamètres (recherche automatique, métaheuristique).
- Optimisations de l'apprentissage : mini-batch, initialisation (He, Xavier, LeCun), dropout, etc.

Bonus (dans `bonus/`) :
- Gestion du pat (stalemate).
- Parallélisation de l'apprentissage.
- Plusieurs courbes d'apprentissage sur le même graphe.
- Métriques multiples.
- IA d'échecs complète.

## Retours de la soutenance intermédiaire (03/11)

Points demandés par le jury, avec l'étape qui les couvre :
- Paralléliser le code : 5.02 (recherche en parallèle sur les 12 cœurs, gain mesuré).
- Un fichier d'hyperparamètres : `configs/train.conf` et `configs/basic_network.conf` (2.07, 2.11).
- Les fonctions d'activation, au choix dans la config et comparées : 2.03, 4.07.
- Les résultats de l'apprentissage dans des fichiers séparés : 2.12 (historique CSV écrit à chaque époque), 5.01 (résultats des essais), 6.02.
- Justifier le nombre de couches et de neurones : 4.09, 5.01, 5.04.
- Justifier la loss, par comparaison et par recherche automatique : 2.13, 4.08, 5.01.
- Éviter l'overfitting : 2.07 à 2.09, 4.03, 4.04.
- Suivre l'apprentissage pendant l'exécution : 2.12.
- Ce qu'on referait autrement : 6.05.
- Les bonus utiles (Adam, schedules, initialisations, générateur, recherche parallèle) : listés dans 6.02.
- Une doc qui justifie chaque hyperparamètre : 5.04, 6.04.

## Constats sur le dataset fourni

- 723 019 positions réparties dans `dataset/{check,checkmate,nothing}/{10_pieces,20_pieces,many_pieces}.txt`.
- Format d'une ligne : les 6 champs FEN, puis le label (1 ou 2 mots).
- Répartition : `Nothing` 300 000, `Check White` 135 587, `Check Black` 113 713, `Checkmate White` 94 295, `Checkmate Black` 79 424. Déséquilibre modéré (rapport ~3,8 entre la plus grande et la plus petite classe).
- 3 179 positions en double : à dédoublonner avant le découpage train/val/test pour ne pas fausser les scores.
- En passant quasi absent (209 lignes) ; aucun pat dans le dataset.
- Le trait (`w`/`b`) est déterminant : "Check White" signifie que les Noirs ont le trait et sont en échec. Il doit faire partie des entrées.
- Mémoire : 723k x 773 entrées en float32 = ~2,2 Go. Stocker en `uint8` (~560 Mo) et convertir en float32 batch par batch.

## Architecture cible du dépôt

- `my_torch/` : le module NN (package Python importable).
  - `layers.py` : couche dense, dropout.
  - `activations.py` : ReLU, LeakyReLU, sigmoid, tanh, softmax.
  - `losses.py` : cross-entropy (avec softmax fusionné), MSE.
  - `initializers.py` : He, Xavier, LeCun, uniforme.
  - `optimizers.py` : SGD, momentum, Adam.
  - `network.py` : assemblage, forward, backward, fit, predict.
  - `serialization.py` : save/load du réseau.
  - `metrics.py` : accuracy, précision, rappel, F1, matrice de confusion.
- `analyzer/` : encodage FEN, lecture des fichiers, CLI.
- `my_torch_analyzer` : point d'entrée (script avec shebang, rendu exécutable par le Makefile).
- `my_torch_generator` : génère des réseaux vierges depuis un `.conf`.
- `configs/` : fichiers de configuration (architecture, hyperparamètres, chemins).
- `scripts/` : préparation des données, entraînement, recherche d'hyperparamètres, benchmarks.
- `benchmarks/` : résultats bruts (CSV/JSON) et graphiques (PNG).
- `tests/` : tests unitaires et fonctionnels.
- `bonus/` : tout ce qui est bonus, avec son propre Makefile si besoin.
- `docs/` : `plan.md`, `decisions.md`, `history.md`, `benchmarks.md`.
- `my_torch_network_full.nn` : réseau livré, à la racine.
- `.gitignore` : `dataset/`, caches `.npz`, `__pycache__/`, `.env`, réseaux intermédiaires.

## Choix techniques de départ (à valider en 1.01)

- Encodage d'entrée : 12 plans de 64 cases en one-hot (6 pièces x 2 couleurs) = 768, + trait (1), + roques (4) = 773 entrées. En passant ignoré au départ (trop rare).
- Sortie : 5 neurones, softmax, cross-entropy.
- Réseau de base : 773 -> 256 -> 128 -> 5, ReLU, init He.
- Optimiseur : Adam, lr 1e-3, mini-batch 256.
- Régularisation : L2 1e-4, dropout 0,2, early stopping (patience 5) sur la loss de validation.
- Découpage : 80 / 10 / 10 stratifié par classe et par fichier source (10, 20, many pièces), graine fixe.
- Format du `.nn` : archive NumPy (`np.savez` dans un fichier ouvert, donc extension libre) contenant les poids, les biais et un JSON d'architecture (couches, activations, encodage utilisé, liste des classes).
- Format `.conf` : JSON (lisible, pas de dépendance).
- Toutes les valeurs (hyperparamètres, chemins, graines, seuils) passent par `configs/` ou des arguments : rien en dur.
- Dépendances : NumPy pour le module et l'analyzer. matplotlib uniquement pour les scripts de benchmark (à valider en 0.04, l'analyzer ne doit pas en dépendre).

## Organisation du binôme

- A.PI : propriétaire du module NN (phase 2) puis de l'optimisation des hyperparamètres (phase 5).
- T.BE : propriétaire des données et de l'analyzer (phases 1 et 3) puis des benchmarks (phase 6).
- Phase 4 (entraînement, anti-overfitting) et phase 7 (finalisation) en commun.
- Chaque phase sur sa propre branche : `feat/data`, `feat/nn-core`, `feat/analyzer`, `feat/training`, `feat/hyperparams`, `docs/benchmarks`, etc.
- Relecture croisée : chaque merge sur `main` est relu par l'autre.
- Points de synchro : 15 min le matin (objectifs du jour), 15 min le soir (état, blocages, mise à jour de `docs/history.md` et `docs/decisions.md`).
- Interface entre les deux parties fixée dès J1 (étape 1.01) : `encode(fen) -> np.ndarray[773]`, `Network.fit(X, y, ...)`, `Network.predict(X)`, `save(path)`, `load(path)`. Chacun peut avancer sans attendre l'autre.

## Phase 0 : initialisation du dépôt

### 0.01 Plan du projet (A.PI)
- Rédaction de ce fichier à partir du sujet et de l'analyse du dataset.

### 0.02 Structure du dépôt (A.PI)
- Créer l'arborescence décrite plus haut avec des fichiers vides.
- `.gitignore` (dataset, caches, `.env`, `__pycache__`, réseaux intermédiaires).
- Makefile squelette : `all`, `re`, `clean`, `fclean` (copie/chmod de `my_torch_analyzer` et `my_torch_generator`, suppression des caches).
- Fini quand : `make re` passe et `./my_torch_analyzer` existe à la racine.

### 0.03 Fichiers de suivi (T.BE)
- Créer `docs/decisions.md` et `docs/history.md` au format de `ressources/exemples/` (dossier absent du dépôt pour l'instant : à récupérer ou à créer).
- Première entrée de `decisions.md` : langage Python + NumPy, cible 5 classes.

### 0.04 Vérification de l'environnement "dump" (T.BE)
- Vérifier la version de Python et la présence de NumPy sur l'image de correction (`epitest-docker` ou équivalent).
- Vérifier si matplotlib est disponible ; sinon il reste réservé aux scripts hors analyzer.
- Fini quand : un `my_torch_analyzer` "hello world" qui importe NumPy tourne dans le conteneur.

## Phase 1 : données (T.BE)

### 1.01 Contrat d'interface et encodage (T.BE + A.PI, 30 min ensemble)
- Fixer l'encodage (773 entrées), l'ordre des classes, les signatures de l'interface.
- Consigner dans `docs/decisions.md`.

### 1.02 Parseur FEN
- Lire les 6 champs FEN, valider chaque champ (8 rangées, 8 cases par rangée, pièces valides, trait `w`/`b`, roques, en passant, compteurs entiers).
- Lever une erreur claire en cas de FEN invalide (l'analyzer la transformera en exit 84).
- Séparer FEN et label éventuel (label sur 1 ou 2 mots).
- Fini quand : les 723 019 lignes passent sans erreur, et des FEN cassés sont rejetés.

### 1.03 Encodeur
- `encode(fen) -> np.ndarray[773]` en `uint8`.
- Version vectorisée pour encoder un fichier entier rapidement.
- Tests : position initiale, échiquier vide avec 2 rois, trait noir, roques partiels.

### 1.04 Labels
- Mapping label <-> indice, conservé dans le `.nn` pour que l'analyzer affiche toujours le bon texte.
- Fonction de repli "medium" (Check / Checkmate / Nothing) si besoin pour comparer.

### 1.05 Préparation du dataset
- Script `scripts/prepare_data.py` : lecture de tous les fichiers, dédoublonnage, découpage stratifié 80/10/10 avec graine fixe, sauvegarde en `.npz` compressé (`train`, `val`, `test`).
- Chemins et ratios lus dans `configs/data.conf`.
- Fini quand : relancer le script produit exactement les mêmes fichiers.

### 1.06 Statistiques du dataset
- Script qui sort la répartition par classe et par fichier source, pour chaque split.
- Graphique de répartition (sert en soutenance et dans `docs/benchmarks.md`).

## Phase 2 : module NN (A.PI)

### 2.01 Initialisations
- He, Xavier (normal et uniforme), LeCun, uniforme simple, avec graine contrôlable.

### 2.02 Couche dense
- Forward `X @ W + b`, backward qui renvoie le gradient d'entrée et stocke `dW`, `db`.
- Tout en float32, opérations vectorisées sur le batch.

### 2.03 Activations
- ReLU, LeakyReLU, sigmoid, tanh, chacune avec forward et dérivée.
- Softmax numériquement stable (soustraction du max).

### 2.04 Fonctions de coût
- Cross-entropy fusionnée avec softmax (gradient `p - y`), avec clipping pour éviter `log(0)`.
- Pondération par classe optionnelle (pour le déséquilibre).
- MSE pour les tests et la comparaison.

### 2.05 Réseau
- Classe `Network` : liste de couches, `forward`, `backward`, `predict`, `predict_proba`.
- Mode entraînement / inférence (pour le dropout).

### 2.06 Vérification des gradients
- Gradient numérique par différences finies sur un petit réseau, comparé au backward.
- Test sur XOR et sur un petit problème jouet : le réseau doit converger.
- Fini quand : écart relatif < 1e-5 sur toutes les couches.

### 2.07 Optimiseurs
- SGD, SGD + momentum, Adam.
- Régularisation L2 (weight decay) intégrée à l'optimiseur.
- Planification du learning rate : constant, step decay, cosine (au choix dans la config).

### 2.08 Boucle d'entraînement
- `fit(X_train, y_train, X_val, y_val, config)` : mélange à chaque époque, mini-batch, conversion uint8 -> float32 par batch.
- Historique par époque : loss et accuracy train/val, temps.
- Early stopping avec restauration des meilleurs poids.
- Callback / journal pour écrire l'historique en CSV (consommé par les benchmarks).

### 2.09 Dropout
- Couche dropout (inverted dropout), inactive en prédiction.

### 2.10 Sauvegarde / chargement
- `save(path)` / `load(path)` : architecture + poids + encodage + classes + hyperparamètres utilisés.
- Test aller-retour : prédictions identiques avant et après sauvegarde.
- Vérifier que le fichier reste léger (quelques Mo).

### 2.11 Générateur `my_torch_generator`
- Usage conforme au sujet : `./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]`.
- Produit `nom_1.nn`, `nom_2.nn`, ... avec des initialisations différentes.
- `--help`, gestion d'erreurs (exit 84).
- Exemple de config fourni : `configs/basic_network.conf`.

### 2.12 Suivi de l'entraînement en direct
- Pendant chaque époque : avancement en pourcentage, loss moyenne courante, temps restant estimé.
- Historique CSV complété à chaque époque, pour suivre un entraînement long depuis un autre terminal.

### 2.13 MSE utilisable en classification
- MSE accepte directement les indices de classe (conversion en one-hot interne), pour pouvoir la comparer à la cross-entropy avec les mêmes scripts.

## Phase 3 : analyzer (T.BE)

### 3.01 Parsing des arguments
- `--help`, `--predict`, `--train`, `--save SAVEFILE`, `LOADFILE`, `CHESSFILE`.
- Texte d'aide identique à celui du sujet.

### 3.02 Gestion d'erreurs
- Cas à couvrir : aucun argument, option inconnue, `--predict` et `--train` ensemble, aucun des deux, `--save` sans `--train`, `--save` sans valeur, fichier absent ou illisible, `.nn` corrompu, FEN invalide, fichier vide, label inconnu en mode train.
- Message sur stderr, exit 84.

### 3.03 Mode predict
- Charger le réseau, encoder toutes les lignes, prédire par batch, afficher une ligne par échiquier dans l'ordre.
- Ignorer le label s'il est présent.
- Si le label est présent, possibilité d'afficher un score en option (hors sortie standard pour ne pas casser l'autograder).
- Mesurer le temps sur 100 000 lignes : doit rester de l'ordre de quelques secondes.

### 3.04 Mode train
- Charger le réseau, lire FEN + label, entraîner avec les hyperparamètres de la config, sauvegarder dans SAVEFILE ou LOADFILE.
- Découpage validation interne pour l'early stopping (ratio lu en config).

### 3.05 Makefile final
- `all` produit `my_torch_analyzer` et `my_torch_generator` exécutables à la racine.
- `clean` supprime caches et `__pycache__`, `fclean` supprime en plus les binaires copiés, `re` = `fclean` + `all`.
- Règle `tests_run` qui lance les tests.

### 3.06 Tests fonctionnels
- Script `tests/functional.sh` : sorties attendues, codes de retour, cas d'erreur de 3.02.
- Comparer la sortie de `--predict` avec la colonne label d'un fichier de test.

## Phase 4 : entraînement et anti-overfitting (A.PI + T.BE)

### 4.01 Baseline
- Premier entraînement complet avec la config de départ.
- Noter accuracy val/test globale et par classe dans `docs/benchmarks.md`.

### 4.02 Métriques
- Accuracy, précision, rappel, F1 par classe et macro-F1, matrice de confusion.
- Ventilation par fichier source (10, 20, many pièces) pour voir où le réseau se trompe.

### 4.03 Détection de l'overfitting
- Courbes loss train vs val : écart qui grandit = overfitting.
- Early stopping actif par défaut.

### 4.04 Régularisation
- Comparer sans / avec L2, sans / avec dropout, à configuration égale.
- Garder les courbes de chaque essai pour le benchmark.

### 4.05 Déséquilibre des classes
- Comparer pondération par classe vs sur-échantillonnage vs rien, en regardant le macro-F1.

### 4.06 Learning rate
- Comparer quelques lr et un schedule (step ou cosine).

### 4.07 Comparatif d'initialisations et d'activations
- He vs Xavier vs LeCun ; ReLU vs LeakyReLU vs tanh. Courbes superposées.

### 4.08 Comparatif des losses
- Cross-entropy vs cross-entropy pondérée par classe vs MSE, à configuration égale, sur la macro-F1.

### 4.09 Nombre de couches et de neurones
- Profondeur (1 à 4 couches cachées) à largeur fixe, puis largeur (64 à 512 neurones) à profondeur fixe.

## Phase 5 : optimisation des hyperparamètres (A.PI)

### 5.01 Script de recherche
- `scripts/search.py` : random search (plus efficace que la grille à budget égal) sur l'espace défini dans `configs/search.conf` : nombre et taille des couches, lr, batch size, dropout, L2, activation, init, loss.
- Le même script lance aussi les comparaisons de la phase 4 (liste d'essais fixée dans `configs/experiments/*.conf`).
- Chaque essai entraîné sur un sous-échantillon (par ex. 20 %) avec un nombre d'époques réduit pour tenir dans le temps.
- Résultats écrits en CSV (un essai par ligne).

### 5.02 Parallélisation
- Lancer les essais en parallèle avec `multiprocessing` (12 cœurs disponibles sur la machine), en limitant les threads BLAS par processus.
- Mesurer le gain de temps (graphique pour le bonus parallélisation).

### 5.03 Métaheuristique (si le temps le permet)
- Algorithme génétique simple ou recuit simulé sur l'espace d'hyperparamètres, comparé au random search.

### 5.04 Analyse
- Top 5 des configurations, impact de chaque hyperparamètre (graphiques).
- Choix argumenté de la config finale dans `docs/decisions.md`.

### 5.05 Entraînement final
- Entraîner la config retenue sur train complet, early stopping sur val, évaluation unique sur test.
- Sauvegarder `my_torch_network_full.nn` à la racine, avec la commande exacte de reproduction dans le README.

### 5.06 Gel du réseau livré
- Vérifier le chargement par `./my_torch_analyzer --predict my_torch_network_full.nn ...` sur un fichier mélangé des 9 sources.
- Plus aucune modification du réseau livré après cette étape sauf bug bloquant.

## Phase 6 : benchmarks et documentation (T.BE, relecture A.PI)

### 6.01 Scripts de graphiques
- `scripts/plot.py` : courbes loss/accuracy, plusieurs courbes sur un même graphe, matrices de confusion, barres par classe.
- Sorties PNG dans `benchmarks/`.

### 6.02 `docs/benchmarks.md`
- Pour chaque expérience : question posée, protocole, graphique, conclusion en une ou deux phrases.
- Expériences minimum : baseline, régularisation, déséquilibre, lr, init/activation, recherche d'hyperparamètres, modèle final, temps d'entraînement et de prédiction.

### 6.03 README
- Présentation, installation (`make`), usage de l'analyzer et du générateur, format `.conf` et `.nn`, encodage des entrées, procédure complète pour reproduire le réseau livré, résultats clés, liens vers `docs/`.

### 6.04 Mise à jour du suivi
- `docs/decisions.md` complet (chaque hyperparamètre justifié).
- `docs/history.md` à jour pour chaque étape.

### 6.05 Si c'était à refaire
- Section courte dans `docs/experiments.md` : ce qu'on changerait (temps d'entraînement, organisation, choix techniques) et pourquoi.

## Phase 7 : finalisation et soutenance (A.PI + T.BE)

### 7.01 Test sur l'environnement de correction
- Clone propre du dépôt, `make re`, prédiction sur un fichier de test, cas d'erreur, dans le conteneur dump.

### 7.02 Nettoyage
- Pas de code mort, pas de `print` de debug, pas de fichiers inutiles (binaires, caches, gros réseaux intermédiaires).
- Vérifier que le dataset n'est pas poussé mais reste disponible en local pour la soutenance.

### 7.03 Préparation de la soutenance
- Chacun doit pouvoir expliquer : forward/backward, cross-entropy + softmax, Adam, dropout, early stopping, encodage FEN, chaque hyperparamètre retenu, les graphiques.
- Liste de questions probables et réponses courtes, répétition croisée (A.PI interroge T.BE et inversement).

### 7.04 Rendu
- Merge final sur `main`, tag, vérification du dépôt distant.

## Phase 8 : bonus (seulement si les phases 0 à 7 sont terminées)

### 8.01 Pat (stalemate)
- Le dataset n'en contient pas : il faudrait générer des positions de pat et les étiqueter avec un algorithme classique (à écrire soi-même, pas de nouvelle dépendance sans accord).
- Ajouter une 6e classe dans un réseau séparé, dans `bonus/`.

### 8.02 Parallélisation de l'entraînement
- Découpage du batch sur plusieurs processus avec moyenne des gradients, comparaison des temps.

### 8.03 Tableau de bord des métriques
- Toutes les courbes de tous les modèles sur un même graphe, métriques multiples.

## Calendrier jour par jour

### J1 samedi 31/10 : démarrage
- A.PI : 0.01, 0.02, puis 2.01 à 2.03.
- T.BE : 0.03, 0.04, puis 1.02 et 1.03.
- Ensemble : 1.01 (contrat d'interface) en début d'après-midi.
- Objectif du soir : dépôt structuré, environnement dump vérifié, encodeur FEN fonctionnel, couche dense + activations codées.

### J2 dimanche 01/11 : coeur du module et des données
- A.PI : 2.04 à 2.06 (loss, réseau, gradient check, XOR qui converge).
- T.BE : 1.04 à 1.06 (labels, dataset préparé en `.npz`, stats), puis 3.01.
- Objectif du soir : gradients vérifiés, dataset prêt et reproductible.

### J3 lundi 02/11 : premier pipeline complet
- A.PI : 2.07 à 2.10 (optimiseurs, boucle d'entraînement, dropout, save/load).
- T.BE : 3.02 à 3.05 (erreurs, predict, train, Makefile).
- Objectif du soir : `./my_torch_analyzer --train` puis `--predict` fonctionnent de bout en bout sur un petit sous-ensemble. Premier merge sur `main`.

### J4 mardi 03/11 : baseline et anti-overfitting
- A.PI : 2.11 (générateur), 4.01, 4.03.
- T.BE : 3.06 (tests fonctionnels), 4.02 (métriques), 6.01 (premiers graphiques).
- Ensemble le soir : lecture des résultats de la baseline, décision des expériences de J5.
- Objectif du soir : baseline mesurée sur test, un premier `my_torch_network_full.nn` livrable (filet de sécurité).

### J5 mercredi 04/11 : expériences
- A.PI : 4.04, 4.06, 4.07, puis 5.01 et 5.02 (lancer la recherche la nuit).
- T.BE : 4.05, graphiques de chaque expérience, début de `docs/benchmarks.md`.
- Objectif du soir : toutes les comparaisons de la phase 4 faites avec leurs graphiques ; recherche d'hyperparamètres en cours.

### J6 jeudi 05/11 : modèle final
- A.PI : 5.04, 5.05, 5.06 (éventuellement 5.03 si la recherche a fini tôt).
- T.BE : suite de 6.02, 6.03 (README), 7.01 sur le réseau final.
- Objectif du soir : réseau final gelé et poussé, testé dans le conteneur dump.

### J7 vendredi 06/11 : documentation et finitions
- A.PI : relecture du README et de `docs/benchmarks.md`, 6.04, puis bonus 8.02 ou 8.03 si tout est vert.
- T.BE : finalisation de `docs/benchmarks.md`, 7.02.
- Ensemble l'après-midi : 7.03 (répétition de soutenance).
- Objectif du soir : dépôt complet, propre, documenté. Code freeze.

### J8 samedi 07/11 : rendu
- Matinée : 7.01 une dernière fois sur un clone propre, corrections bloquantes uniquement.
- 7.04 au plus tard en début d'après-midi (heure limite exacte à confirmer).
- Le reste : marge.

## Jalons et filets de sécurité

- Fin J3 : pipeline bout en bout. Si ce n'est pas atteint, on coupe la phase 5 au strict minimum (random search court).
- Fin J4 : un réseau livrable existe déjà à la racine. Toute amélioration ultérieure doit le battre sur le test pour le remplacer.
- Fin J6 : réseau final gelé. Plus d'expérience après.
- Fin J7 : code freeze. J8 ne sert qu'à vérifier et rendre.

## Risques identifiés

- NumPy absent du dump : vérifié en 0.04 dès J1 ; sinon repli Python pur pour la prédiction uniquement (poids chargés, forward seul).
- Entraînement trop lent : sous-échantillonner pour les expériences, entraînement complet uniquement pour le modèle final, recherche lancée la nuit.
- Mémoire : stockage `uint8` et conversion par batch.
- Fuite entre train et test : dédoublonnage avant découpage.
- Confusion Check White / Check Black : le trait est une entrée explicite ; surveiller la matrice de confusion.
- Dépendance entre les deux membres : interface fixée dès J1, chacun teste avec des bouchons en attendant l'autre.

## Points ouverts

- Heure limite exacte du rendu le 07/11.
- Disponibilité de matplotlib sur la machine de chacun (benchmarks).
- Contenu de `ressources/exemples/` (modèles de `decisions.md` et `history.md`) : absent du dépôt.
