# my_torch

Un module de réseaux de neurones écrit de zéro en Python et NumPy, et un analyseur d'échiquiers qui s'en sert : à partir d'une position au format FEN, il prédit l'état de la partie.

```
$> ./my_torch_analyzer --predict my_torch_network_full.nn chessboards.txt
Checkmate Black
Nothing
Nothing
Check White
Nothing
```

Le réseau livré obtient **92,8 % d'accuracy et un macro-F1 de 0,915** sur 71 554 positions jamais utilisées pour l'entraîner ni pour le choisir.

## Installation

Il faut Python 3 et NumPy. matplotlib ne sert qu'à produire les graphiques ; l'analyseur et le générateur n'en dépendent pas. Aucune bibliothèque de réseaux de neurones n'est utilisée.

```
make            # crée ./my_torch_analyzer et ./my_torch_generator
make clean      # supprime les caches
make fclean     # supprime aussi les exécutables
make re         # fclean puis all
make tests_run  # tests unitaires et fonctionnels
```

## Analyser des échiquiers

```
./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE
```

| Argument | Rôle |
|---|---|
| `--predict` | Affiche une prédiction par échiquier, dans l'ordre du fichier. Une réponse attendue en fin de ligne est ignorée. Le réseau est interrogé sur la position et sur sa version aux couleurs inversées, et les deux réponses sont moyennées. |
| `--train` | Entraîne le réseau. Chaque ligne doit se terminer par la réponse attendue. |
| `--save SAVEFILE` | Avec `--train` uniquement : sauvegarde dans `SAVEFILE`. Sans cette option, `LOADFILE` est écrasé. |
| `LOADFILE` | Fichier `.nn` contenant le réseau. |
| `CHESSFILE` | Fichier de positions, une par ligne. |

Les réponses possibles sont `Nothing`, `Check White`, `Check Black`, `Checkmate White` et `Checkmate Black`. La couleur est celle du camp qui attaque : `Check White` signifie que les Blancs mettent le roi noir en échec. Le pat n'est pas géré.

Exemple de ligne pour `--train` :

```
8/8/R2k4/4r1p1/8/5K2/5P2/8 b - - 7 59 Check White
```

En cas d'erreur (argument invalide, fichier absent, réseau corrompu ou incompatible, FEN invalide, réponse inconnue), le programme écrit un message sur la sortie d'erreur et quitte avec le code 84.

## Générer des réseaux vierges

```
./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]
```

`./my_torch_generator configs/basic_network.conf 3` crée `basic_network_1.nn`, `basic_network_2.nn` et `basic_network_3.nn` dans le dossier courant, chacun avec une graine différente.

## Formats de fichiers

### Configuration d'un réseau (`.conf`, JSON)

Tout ce qui définit un réseau se règle ici, sans toucher au code. Exemple complet, le réseau livré ([configs/basic_network.conf](configs/basic_network.conf)) :

```json
{
    "seed": 42,
    "input_size": 773,
    "classes": ["Nothing", "Check White", "Check Black", "Checkmate White", "Checkmate Black"],
    "layers": [
        {"type": "dense", "size": 512, "initializer": "he_normal"},
        {"type": "relu"},
        {"type": "dropout", "rate": 0.2},
        {"type": "dense", "size": 256, "initializer": "he_normal"},
        {"type": "relu"},
        {"type": "dropout", "rate": 0.2},
        {"type": "dense", "size": 128, "initializer": "he_normal"},
        {"type": "relu"},
        {"type": "dropout", "rate": 0.2},
        {"type": "dense", "size": 5, "initializer": "he_normal"}
    ],
    "loss": {"name": "cross_entropy"},
    "training": "train.conf"
}
```

| Clé | Contenu |
|---|---|
| `seed` | Graine de base. Le réseau numéro `i` utilise `seed + i`. |
| `input_size` | Nombre d'entrées. Doit rester à 773 pour l'analyseur. |
| `classes` | Noms des sorties, dans l'ordre. La dernière couche `dense` doit avoir autant de neurones. |
| `layers` | Liste des couches, dans l'ordre, voir ci-dessous. Le nombre de couches et de neurones est libre. |
| `loss` | `{"name": "cross_entropy"}` ou `{"name": "mse"}`. La cross-entropy accepte `class_weights`, une liste d'un poids par classe, par exemple `[0.5, 1.0, 1.0, 1.5, 1.5]`. |
| `training` | Fichier des réglages d'entraînement, relatif au `.conf`. |

| Type de couche | Paramètres |
|---|---|
| `dense` | `size` (nombre de neurones), `initializer` : `he_normal`, `he_uniform`, `xavier_normal`, `xavier_uniform`, `lecun_normal`, `lecun_uniform`, ou `uniform` avec `limit` |
| `relu`, `sigmoid`, `tanh` | aucun |
| `leaky_relu` | `alpha`, la pente pour les valeurs négatives (par exemple 0.01) |
| `dropout` | `rate`, la part de neurones éteints pendant l'entraînement, entre 0 et 1 exclu |

Par exemple, pour passer une couche en tanh avec l'initialisation adaptée, ou en LeakyReLU :

```json
{"type": "dense", "size": 512, "initializer": "xavier_normal"},
{"type": "tanh"},
```

```json
{"type": "dense", "size": 512, "initializer": "he_normal"},
{"type": "leaky_relu", "alpha": 0.01},
```

### Réglages d'entraînement (`train.conf`, JSON)

Exemple, les réglages du réseau livré ([configs/train.conf](configs/train.conf)) :

```json
{
    "seed": 42,
    "batch_size": 256,
    "epochs": 100,
    "patience": 5,
    "val_ratio": 0.1,
    "optimizer": {
        "name": "adam",
        "learning_rate": 0.001,
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-8,
        "weight_decay": 0.0001
    },
    "schedule": {
        "name": "constant"
    }
}
```

| Clé | Contenu |
|---|---|
| `seed` | Graine du mélange des données et du dropout. |
| `batch_size` | Nombre de positions par mise à jour des poids. |
| `epochs` | Nombre maximum de passages sur les données. |
| `patience` | Early stopping : arrêt après ce nombre d'époques sans amélioration de la loss de validation, puis retour aux meilleurs poids. |
| `val_ratio` | Avec `--train` seulement : part du fichier gardée pour la validation, entre 0 et 1 exclu. |
| `optimizer` | `adam` avec `learning_rate`, `beta1`, `beta2`, `epsilon`, `weight_decay` ; ou `sgd` avec `learning_rate`, `momentum`, `weight_decay`. `weight_decay` est la régularisation L2 (0 pour la désactiver). Tous les paramètres sont obligatoires. |
| `schedule` | Évolution du learning rate : `constant` ; `step_decay` avec `step_size` (nombre d'époques) et `factor` (multiplicateur) ; `cosine` (baisse progressive du learning rate vers 0 au fil des époques). |

Par exemple, SGD avec momentum et un learning rate divisé par 2 toutes les 10 époques :

```json
"optimizer": {"name": "sgd", "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.0001},
"schedule": {"name": "step_decay", "step_size": 10, "factor": 0.5}
```

Une configuration s'applique à un **nouveau** réseau : modifier un `.conf` ne change pas un `.nn` déjà créé. Après une modification, il faut régénérer puis réentraîner :

```
./my_torch_generator configs/basic_network.conf 1
python3 scripts/train.py basic_network_1.nn --augment --save mon_reseau.nn
```

Les réglages d'entraînement sont copiés dans le `.nn` à sa génération : `--train` les relit depuis le réseau, et ne lit `configs/train.conf` que si le réseau n'en contient pas.

### Préparation des données (`data.conf`, JSON)

[configs/data.conf](configs/data.conf), lu par `scripts/prepare_data.py` :

| Clé | Contenu |
|---|---|
| `dataset_dir` | Dossier des positions (`dataset`), ou liste de dossiers. Chaque dossier contient `*/*.txt`. |
| `output` | Fichier produit (`data/dataset.npz`). |
| `seed` | Graine du découpage. |
| `ratios` | Parts de `train`, `val` et `test`, de somme 1. |
| `classes` | Optionnel : liste des classes, par défaut les 5 du sujet (le bonus pat en ajoute une). |

### Recherche d'hyperparamètres (`search.conf`, JSON)

[configs/search.conf](configs/search.conf), lu par `scripts/search.py` :

| Clé | Contenu |
|---|---|
| `data`, `output_dir`, `network` | Dataset préparé, dossier des résultats, configuration de réseau servant de modèle. |
| `subset`, `workers`, `threads`, `seed` | Part des données utilisée, nombre de processus, threads de calcul par processus, graine. |
| `base` | Réglages communs à tous les essais : `hidden` (liste des tailles de couches), `activation`, `alpha`, `initializer`, `dropout` (0 pour aucune), `learning_rate`, `batch_size`, `weight_decay`, `loss` (`cross_entropy`, `balanced_cross_entropy` ou `mse`), `epochs`, et en option `patience` et `schedule`. |
| `experiments` | Comparaisons nommées : chaque variante ne donne que ce qui change par rapport à `base`. |
| `random` | Recherche aléatoire : `trials` (nombre d'essais) et `space`, une liste de valeurs par réglage ou `{"log_uniform": [min, max]}` ; `hidden_layers` et `neurons` donnent le nombre et la taille des couches. |

Par exemple, une nouvelle comparaison de trois activations, lancée avec `python3 scripts/search.py mes_activations` :

```json
"experiments": {
    "mes_activations": [
        {"name": "relu"},
        {"name": "tanh", "activation": "tanh", "initializer": "xavier_normal"},
        {"name": "leaky_relu", "activation": "leaky_relu", "alpha": 0.05}
    ]
}
```

### Réseau (`.nn`)

Une archive NumPy compressée qui contient :

- `architecture` : un texte JSON avec les couches, la loss et les métadonnées (`classes`, `input_size`, `seed`, `training`) ;
- `weights_i` et `biases_i` : les poids et les biais de la couche numéro `i`.

Le réseau emporte ses réglages d'entraînement, car la commande `--train` imposée par le sujet ne permet pas d'en passer. S'il n'en contient pas, l'analyseur utilise `configs/train.conf`.

## Encodage d'une position

Chaque position devient 773 valeurs de 0 ou 1 :

| Indices | Contenu |
|---|---|
| 0 à 767 | 12 plans de 64 cases, un par type de pièce, dans l'ordre `PNBRQKpnbrqk`. Dans un plan, les cases vont de a8 (0) à h1 (63). |
| 768 | Trait : 1 si c'est aux Blancs de jouer. |
| 769 à 772 | Roques encore possibles : `K`, `Q`, `k`, `q`. |

La prise en passant et les compteurs de coups sont validés mais pas encodés. Les raisons de ces choix sont dans [docs/decisions.md](docs/decisions.md).

## Reproduire le réseau livré

Le dataset n'est pas dans le dépôt : il doit être placé dans `dataset/`, sous la forme `dataset/{check,checkmate,nothing}/{10_pieces,20_pieces,many_pieces}.txt`.

```
make
python3 scripts/prepare_data.py
./my_torch_generator configs/basic_network.conf 1
python3 scripts/train.py basic_network_1.nn --augment --save mon_reseau.nn --history mon_historique.csv
python3 scripts/evaluate.py mon_reseau.nn --split test --output mon_test.json
```

| Étape | Résultat |
|---|---|
| `prepare_data.py` | `data/dataset.npz` : 715 559 positions après retrait des doublons, découpées en 80 / 10 / 10. Le fichier est identique à chaque exécution. |
| `my_torch_generator` | Le réseau vierge, avec les graines de la configuration. |
| `train.py` | L'entraînement : `--augment` double le train avec les positions aux couleurs inversées ; environ 30 minutes sur 12 cœurs avec OpenBLAS, arrêt automatique par early stopping. |
| `evaluate.py` | Les scores : accuracy, macro-F1, détail par classe et par nombre de pièces, matrice de confusion. |

Les graines sont fixées, mais le score peut varier légèrement d'une machine à l'autre. L'image `epitechcontent/epitest-docker` calcule environ 50 fois moins vite : l'entraînement complet se fait hors de cette image.

Pour refaire une expérience : `python3 scripts/search.py NOM` (voir [docs/experiments.md](docs/experiments.md)).

Options des scripts :

| Commande | Options |
|---|---|
| `scripts/prepare_data.py [CONFIG]` | Configuration des données, `configs/data.conf` par défaut. |
| `scripts/train.py RESEAU --save NN` | `--data` (dataset préparé), `--history CSV` (courbes écrites à chaque époque), `--augment` (ajoute les positions aux couleurs inversées). |
| `scripts/evaluate.py RESEAU` | `--data`, `--split` (`train`, `val` ou `test`, `val` par défaut), `--output JSON`, `--plain` (sans la prédiction symétrique). |
| `scripts/search.py EXPERIENCE` | `--config`, `--workers`, `--threads`, `--subset`, `--output-dir` : remplacent les valeurs de `search.conf`. |

## Résultats

Réseau livré : 773 → 512 → 256 → 128 → 5, ReLU, dropout 0,2, Adam (learning rate 0,001), batch 256, L2 0,0001, cross-entropy, early stopping, train augmenté par inversion des couleurs, prédiction symétrique.

| Classe | F1 sur le test |
|---|---|
| Nothing | 0,967 |
| Checkmate Black | 0,906 |
| Check Black | 0,902 |
| Check White | 0,899 |
| Checkmate White | 0,898 |

L'erreur la plus fréquente est de confondre échec et mat de la même couleur. Le réseau repère bien qu'un roi est attaqué, mais il lui est plus difficile de savoir si ce roi peut s'échapper.

![Matrice de confusion du réseau livré sur le test](benchmarks/final_confusion.png)

## Bonus

Tout est dans `bonus/`. Le détail des mesures est dans [docs/experiments.md](docs/experiments.md).

### Pat

`bonus/my_torch_network_stalemate.nn` reconnaît une 6e situation, `Stalemate`, avec le même analyseur :

```
./my_torch_analyzer --predict bonus/my_torch_network_stalemate.nn chessboards.txt
```

Le dataset fourni ne contient aucun pat : des règles des échecs écrites pour l'occasion (`bonus/chess_rules.py`, vérifiées sur les 723 019 labels du dataset) étiquettent 60 000 pats générés et 60 000 positions presque identiques qui n'en sont pas. Sur le test, 92,9 % des pats sont retrouvés et le réseau garde 92,7 % sur les positions du dataset d'origine.

```
python3 bonus/generate_stalemates.py
python3 scripts/prepare_data.py bonus/configs/data.conf
./my_torch_generator bonus/configs/stalemate_network.conf 1
python3 scripts/train.py stalemate_network_1.nn --data bonus/data/stalemate.npz --augment --save bonus/my_torch_network_stalemate.nn
```

### Entraînement parallèle

`bonus/train_parallel.py` entraîne un seul réseau sur plusieurs processus : chaque batch est réparti entre eux, les gradients sont additionnés et les poids restent en mémoire partagée. Dans l'image `epitechcontent/epitest-docker`, l'entraînement va 4,2 fois plus vite avec 6 processus.

```
python3 bonus/train_parallel.py basic_network_1.nn --augment --workers 6 --threads 1 --save mon_reseau.nn
python3 bonus/benchmark_parallel.py --positions 10000 --setups 0x1 2x1 4x1 6x1 --output mesures.csv
```

![Accélération de l'entraînement selon le nombre de processus](benchmarks/parallel_training/speedup.png)

## Organisation du dépôt

| Chemin | Contenu |
|---|---|
| `my_torch/` | Le module générique : couches, activations, losses, optimiseurs, entraînement, sauvegarde, métriques, générateur. |
| `analyzer/` | Ce qui concerne les échecs : FEN, labels, arguments, modes predict et train. |
| `configs/` | Configurations du réseau, de l'entraînement, des données et de la recherche. |
| `scripts/` | Préparation des données, statistiques, entraînement, recherche, évaluation, graphiques. |
| `benchmarks/` | Résultats bruts et graphiques de chaque expérience. |
| `tests/` | Tests unitaires et `functional.sh`. |
| `docs/` | Voir ci-dessous. |

## Documentation

- [docs/hyperparametres.md](docs/hyperparametres.md) : le choix de chaque hyperparamètre en une ligne, et la chronologie des changements.
- [docs/experiments.md](docs/experiments.md) : chaque expérience, avec son protocole, ses résultats, ses graphiques et sa conclusion.
- [docs/decisions.md](docs/decisions.md) : les choix techniques et leurs raisons.
- [docs/soutenance.md](docs/soutenance.md) : questions probables et réponses courtes.
- [docs/plan.md](docs/plan.md) : le plan du projet.
- [docs/history.md](docs/history.md) : l'historique des étapes.
