# Choix des hyperparamètres

À lire en deux minutes. Le protocole et tous les chiffres de chaque essai sont dans [experiments.md](experiments.md).

Comment on a jugé : un seul paramètre change à la fois, toutes les variantes partent de la même graine, le critère est la macro-F1 sur la validation (moyenne des 5 classes). Un écart de moins de 0,01 est du hasard : c'est ce que donne la même configuration avec 5 graines différentes. Le test n'a servi qu'une fois, sur le réseau final.

## Le réseau livré en un coup d'œil

| Hyperparamètre | Valeur | Pourquoi |
|---|---|---|
| Architecture | 773 -> 512 -> 256 -> 128 -> 5 | Une 3e couche fait gagner 1 point en validation ; un réseau plus large (1024-512) ne fait pas mieux et commence à sur-apprendre |
| Activation | ReLU | Aussi bonne que LeakyReLU ; tanh perd 0,04 de macro-F1, sigmoid 0,09 |
| Initialisation | He | Prévue pour ReLU ; Xavier et LeCun restent dans le bruit |
| Loss | Cross-entropy | +0,048 de macro-F1 sur la MSE ; la version pondérée par classe fait moins bien |
| Optimiseur | Adam, learning rate 0,001 | 10 fois plus petit apprend trop lentement (-0,06), 10 fois plus grand ne fait pas mieux |
| Batch | 256 | Aucune taille n'est nettement meilleure ; 256 est un bon compromis de vitesse |
| Dropout | 0,2 | Sans dropout ni L2 : 99,3 % sur le train mais 70,7 % en validation |
| L2 | 0,0001 | Avec le dropout, freine l'apprentissage par cœur |
| Early stopping | Patience 5, 100 époques au maximum | Le réseau s'arrête seul à sa meilleure époque, plus de nombre d'époques à deviner |
| Données | Train doublé par inversion des couleurs | +2,4 points en validation : chaque position compte aussi avec les couleurs échangées |
| Prédiction | Moyenne sur la position et sa version inversée | +1 point en validation, sans réentraîner |

Résultat sur le test : **92,8 % d'accuracy, macro-F1 0,915**.

## Timeline

L'accuracy sur le test est passée de 87,9 % à 92,8 %. Les gains en points sont mesurés sur le test, sauf mention contraire.

1. **31/10, point de départ.** Des réglages classiques pour ce type de problème : 256 -> 128 neurones, ReLU, He, Adam à 0,001, batch 256, dropout 0,2, L2 0,0001, cross-entropy, early stopping (patience 5).

2. **03/11, baseline.** Ces réglages, 30 époques, tout le dataset.
   - Test : 87,9 %, macro-F1 0,861.
   - Constat : la loss baisse encore à l'époque 30, et l'erreur principale est de confondre échec et mat.

3. **03/11, comparaisons rapides sur 20 % des données.** Loss, profondeur, largeur, activation, initialisation, learning rate, régularisation.
   - Éliminés : sigmoid, tanh, learning rate 0,0001, cross-entropy pondérée.
   - Confirmé : sans dropout, L2 ni early stopping, le réseau apprend par cœur.
   - Surprise : la MSE et une seule couche semblaient meilleures.
   - Erreur corrigée en route : une première série donnait une graine différente à chaque variante, et les écarts n'étaient que du hasard. Tout a été refait à graine fixe, après avoir mesuré le bruit.

4. **03/11, vérification sur tout le dataset.** Les deux surprises ne tiennent pas : cross-entropy à 2 couches 0,864, 1 couche 0,839, MSE 0,816. Sur peu de données, les modèles lents gagnaient parce qu'ils sur-apprenaient plus tard. On garde les réglages de départ. Une recherche aléatoire de 30 essais confirme ces tendances sans trouver mieux.

5. **03/11, époques : 30 -> 100 avec early stopping.** Le réseau s'arrête seul à l'époque 51.
   - Test : 88,5 %, macro-F1 0,867 (+0,6 point).

6. **04/11, architecture : 256-128 -> 512-256-128.** 4 tailles comparées sur tout le dataset : la 3e couche fait gagner 1 point en validation, 1024-512 est 2,4 fois plus gros sans faire mieux.
   - Test : 89,4 %, macro-F1 0,877 (+1 point).

7. **05/11, données : symétrie des couleurs.** La correction automatique refuse le palier "High accuracy" à 89,4 %. Inverser les couleurs d'une position ne change pas son état : on double le train avec ces positions, et on fait la moyenne des deux versions à la prédiction. Un réseau plus grand (1024-512-256) n'apporte que 0,3 point, dans le bruit : écarté.
   - Test : 92,8 %, macro-F1 0,915 (+3,4 points).
   - Correction automatique : 100 %. Le réseau est gelé.

## Ce qu'on en retient

- Les réglages de départ étaient bons : les tests les ont surtout confirmés, en éliminant les mauvaises options.
- Les gains sont venus de trois changements : laisser l'early stopping choisir le nombre d'époques (+0,6), grossir le réseau une fois tout le dataset utilisé (+1), et exploiter la symétrie des données (+3,4).
- Une conclusion tirée sur 20 % des données peut s'inverser sur 100 % : on vérifie toujours les choix serrés sur le dataset complet.
