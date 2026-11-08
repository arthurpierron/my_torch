# Historique

Entrée la plus récente en haut, sans date.

---

### Configuration complète dans le README | 6.03 | A.PI

- `README.md` : exemples complets de `.conf` et `train.conf`, paramètres de chaque optimiseur, schedule et couche, `data.conf`, `search.conf` et options des scripts.

### Résumé des hyperparamètres | 6.04 | A.PI

- `docs/hyperparametres.md` : création, chaque hyperparamètre retenu avec sa raison et la chronologie des changements.
- `docs/experiments.md` : lien vers le résumé, époque d'arrêt du réseau livré corrigée.
- `README.md` : lien vers le résumé.

### Nettoyage | 7.02 | A.PI

- `scripts/plot.py` : suppression de `write_history`, jamais appelée (l'historique est écrit par `scripts/train.py`).
- `analyzer/labels.py`, `tests/test_labels.py` : suppression de `to_medium` et de son test, jamais utilisée hors des tests.
- `benchmarks/`, `bonus/`, `scripts/` : suppression des `.gitkeep` devenus inutiles.

### Bonus pat et entraînement parallèle | 8.01-8.02 | A.PI

- `bonus/chess_rules.py` : coups légaux et état d'une position (rien, échec, mat, pat).
- `bonus/verify_rules.py` : comparaison des règles avec tous les labels d'un dataset.
- `bonus/generate_stalemates.py` : génération de pats et d'exemples proches étiquetés.
- `bonus/configs/` : génération, données et réseau à 6 classes.
- `bonus/my_torch_network_stalemate.nn` : réseau à 6 classes entraîné.
- `bonus/parallel.py` : entraînement d'un réseau réparti sur plusieurs processus, en mémoire partagée.
- `bonus/train_parallel.py`, `bonus/benchmark_parallel.py`, `bonus/plot_parallel.py` : entraînement, mesure et graphique.
- `bonus/test_stalemate.py`, `bonus/test_parallel.py` : tests des deux bonus.
- `bonus/__init__.py` : `bonus/` importable comme package.
- `scripts/prepare_data.py` : plusieurs dossiers de données et liste de classes dans la config.
- `scripts/train.py`, `analyzer/augment.py` : inversion des couleurs pour n'importe quelle liste de classes.
- `benchmarks/stalemate/`, `benchmarks/parallel_training/` : historiques, mesures et graphiques.
- `docs/experiments.md`, `docs/decisions.md`, `docs/soutenance.md`, `README.md` : résultats et justification des bonus.

### Symétrie des couleurs | 5.05 | A.PI

- `analyzer/augment.py` : inversion des couleurs d'une position encodée et prédiction symétrique.
- `analyzer/modes.py` : `--predict` utilise la prédiction symétrique.
- `scripts/train.py` : option `--augment`.
- `scripts/evaluate.py` : prédiction symétrique par défaut, option `--plain`.
- `tests/test_augment.py` : inversion comparée à un FEN inversé à la main, labels, prédiction.
- `tests/test_analyzer.py` : prédiction attendue alignée sur la prédiction symétrique.
- `my_torch_network_full.nn` : réseau réentraîné avec augmentation.
- `benchmarks/augment/` : courbes avec et sans augmentation, et en 1024-512-256.
- `benchmarks/final_*` : historique, scores de test et graphiques du nouveau réseau.
- `docs/experiments.md`, `docs/decisions.md`, `docs/soutenance.md`, `README.md` : résultats et justification.

### README | 6.03 | T.BE

- `README.md` : présentation, installation, utilisation, formats des fichiers, reproduction du réseau livré, résultats.

### Graphiques de la recherche aléatoire et de la parallélisation | 5.02, 5.04 | T.BE

- `scripts/plot.py` : commandes `search` et `parallel`.
- `benchmarks/random/impact.png`, `benchmarks/parallel/wall_time.png` : graphiques manquants.
- `docs/experiments.md` : liens vers ces graphiques.

### Chemin du dataset | 1.05 | T.BE

- `configs/data.conf`, `tests/functional.sh` : le dataset est lu dans `dataset/`.
- `docs/decisions.md` : décision sur l'emplacement du dataset.

### Graphiques, test de l'environnement de correction et fiche de soutenance | 5.04, 7.01, 7.03 | A.PI

- `benchmarks/*/loss.png`, `benchmarks/*/accuracy.png` : courbes train et validation de chaque expérience.
- `benchmarks/final_*.png` : courbes de la baseline et du réseau livré, matrice de confusion et F1 par classe sur le test.
- `docs/experiments.md` : liens vers les graphiques, section sur l'environnement de correction.
- `docs/decisions.md` : avis sur OpenBLAS mis à jour avec les mesures du conteneur.
- `docs/soutenance.md` : création, questions probables et réponses courtes.

### Fichiers de suivi au format de référence | 6.04 | A.PI

- `docs/decisions.md` : décisions converties au format de référence (plus récente en haut, statut), ajout des décisions sur le module, la recherche et les hyperparamètres retenus.
- `docs/history.md` : création, historique reconstruit depuis les commits.

### Réseau livré en 512-256-128 | 4.09-5.05 | A.PI

- `configs/basic_network.conf` : troisième couche cachée, 512-256-128.
- `configs/search.conf` : expérience `capacity` (4 tailles sur le dataset complet).
- `benchmarks/capacity/` : résultats et courbes de l'expérience de taille.
- `my_torch_network_full.nn` : réseau réentraîné en 512-256-128.
- `benchmarks/final_history.csv`, `benchmarks/final_test.json` : courbes et score de test du nouveau réseau.
- `docs/experiments.md` : section sur la taille du réseau, hyperparamètres retenus et réseau livré mis à jour.
- `tests/test_generator.py` : test aligné sur la nouvelle architecture.

### Entraînement final jusqu'à 100 époques | 5.05 | A.PI

- `configs/train.conf` : 100 époques au maximum, l'early stopping décide.
- `my_torch_network_full.nn` : réseau réentraîné, arrêt automatique à l'époque 51.
- `benchmarks/final_history.csv`, `benchmarks/final_test.json` : courbes et score de test.
- `docs/experiments.md` : section sur le réseau livré.

### Rapport d'expériences et retours de soutenance | 6.05 | A.PI

- `docs/experiments.md` : création, une section par question avec protocole, résultat et conclusion, et "si c'était à refaire".
- `docs/plan.md` : retours de la soutenance intermédiaire, étapes 2.12, 2.13, 4.08, 4.09 et 6.05.

### Recherche d'hyperparamètres en parallèle | 4.03-5.02 | A.PI

- `scripts/search.py` : recherche aléatoire et comparaisons fixes, lancées en parallèle avec `multiprocessing`.
- `configs/search.conf` : configuration de référence, espace de recherche et liste des expériences.
- `benchmarks/` : un dossier par expérience (résultats, courbes, temps).
- `tests/test_search.py` : tirage des essais, construction des réseaux, exécution complète sur 2 processus.

### Script d'entraînement et baseline | 4.01 | A.PI

- `scripts/train.py` : entraînement d'un `.nn` sur le dataset préparé, historique CSV écrit à chaque époque.
- `my_torch_network_full.nn` : premier réseau livrable (baseline 256-128, 30 époques).
- `benchmarks/baseline_history.csv`, `benchmarks/baseline_test.json` : courbes et score de test de la baseline.

### Suivi en direct et MSE sur indices de classe | 2.12-2.13 | A.PI

- `my_torch/network.py` : rappel après chaque batch pendant l'entraînement.
- `my_torch/losses.py` : la MSE accepte des indices de classe (one-hot interne).
- `analyzer/modes.py` : ligne de progression sur la sortie d'erreur, graine du dropout fixée.
- `tests/test_training.py` : tests du rappel par batch et de la MSE sur indices.

### Générateur de réseaux | 2.11 | A.PI

- `my_torch/generator.py` : construction des couches et de la loss depuis un `.conf`, une graine par réseau.
- `my_torch_generator.py` : interface en ligne de commande, aide et erreurs (code 84).
- `configs/basic_network.conf` : réseau de base 256-128.
- `tests/test_generator.py` : génération, reproductibilité, compatibilité avec l'analyzer, configs invalides.

### Tests fonctionnels de l'analyzer | 3.06 | T.BE

- `tests/functional.sh` : scénarios de bout en bout (predict, train, erreurs, précision sur un échantillon).
- `Makefile` : lancement des tests fonctionnels.

### Script de graphiques | 6.01 | T.BE

- `scripts/plot.py` : courbes loss et accuracy, comparaisons, matrices de confusion, barres par classe.

### Métriques et évaluation | 4.02 | T.BE

- `my_torch/metrics.py` : accuracy, précision, rappel, F1, macro-F1, matrice de confusion.
- `scripts/evaluate.py` : évaluation d'un réseau sur un split, détail par fichier source, export JSON.
- `tests/test_metrics.py` : tests des métriques.

### Règle tests_run | 3.05 | T.BE

- `Makefile` : règle `tests_run`.

### Modes predict et train | 3.02-3.04 | T.BE

- `analyzer/chessfile.py` : lecture d'un fichier de positions.
- `analyzer/modes.py` : modes `--predict` et `--train`, contrôles du réseau chargé.
- `my_torch_analyzer.py` : branchement des modes et gestion des erreurs (code 84).
- `configs/train.conf` : part de validation (`val_ratio`).
- `docs/decisions.md` : décisions sur les hyperparamètres de `--train` et les contrôles au chargement.
- `tests/test_analyzer.py` : tests des deux modes et des erreurs.

### Optimiseurs, entraînement, dropout et sauvegarde | 2.07-2.10 | A.PI

- `my_torch/optimizers.py` : SGD, momentum, Adam, schedules de learning rate.
- `my_torch/network.py` : boucle d'entraînement par mini-batchs, early stopping, prédiction.
- `my_torch/layers.py` : couche dropout.
- `my_torch/losses.py` : poids par classe convertis en tableau NumPy.
- `my_torch/serialization.py` : sauvegarde et chargement des `.nn`.
- `my_torch/config.py` : lecture des fichiers `.conf`.
- `configs/train.conf` : réglages d'entraînement par défaut.
- `tests/` : tests des optimiseurs, de la sauvegarde et de l'entraînement, mise à jour des tests de gradients et XOR.

### Parsing des arguments de l'analyzer | 3.01 | T.BE

- `analyzer/cli.py` : lecture et validation des arguments.
- `my_torch_analyzer.py` : point d'entrée branché sur le parsing.
- `tests/test_cli.py` : tests des arguments valides et invalides.

### Statistiques du dataset | 1.06 | T.BE

- `scripts/dataset_stats.py` : répartition par classe, par source et par split.
- `benchmarks/dataset_distribution.png` : graphique de répartition.

### Préparation du dataset | 1.05 | T.BE

- `scripts/prepare_data.py` : encodage, dédoublonnage et découpage 80 / 10 / 10 vers `data/dataset.npz`.
- `configs/data.conf` : chemins, proportions et graine du découpage.

### Fichier de décisions et labels | 0.03, 1.04 | T.BE

- `docs/decisions.md` : création, premières décisions (langage, sorties, encodage, données).
- `analyzer/labels.py` : correspondance entre labels et indices de classe.
- `tests/test_labels.py` : tests des labels.
- `.gitignore` : dossier `DOCS/`.

### Parseur et encodeur FEN | 1.02-1.03 | T.BE

- `analyzer/fen.py` : validation d'un FEN et encodage sur 773 valeurs.
- `tests/test_fen.py` : tests du parsing et de l'encodage.

### Pertes, réseau et vérification des gradients | 2.04-2.06 | A.PI

- `my_torch/losses.py` : cross-entropy avec softmax et MSE.
- `my_torch/network.py` : assemblage des couches, forward et backward.
- `tests/test_gradients.py` : comparaison des gradients avec des différences finies.
- `tests/test_xor.py` : apprentissage du XOR.

### Initialisations, couche dense et activations | 2.01-2.03 | A.PI

- `my_torch/initializers.py` : He, Xavier, LeCun et uniforme.
- `my_torch/layers.py` : couche dense.
- `my_torch/activations.py` : ReLU, LeakyReLU, sigmoid, tanh, softmax.

### Structure du dépôt | 0.02 | A.PI

- `Makefile` : règles de base et création des exécutables.
- `.gitignore` : données, réseaux intermédiaires, caches, `.env`.
- `my_torch_analyzer.py`, `my_torch_generator.py` : points d'entrée.
- `my_torch/`, `analyzer/` : modules vides.
- `benchmarks/`, `bonus/`, `configs/`, `scripts/`, `tests/` : dossiers vides.

### Plan du projet | 0.01 | A.PI

- `docs/plan.md` : création, phases, étapes, calendrier et risques.
