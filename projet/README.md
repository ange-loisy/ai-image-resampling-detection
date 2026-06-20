# Détection de resampling (IRD) et trace spectrale des décodeurs VAE

Projet APM_4IM06 (Modèles génératifs). Implémentation du papier "Image Resampling
Detection via Spectral Correlation with False Alarm Control" (Li, Bammey et al.),
étendue à la détection de la trace laissée à la fréquence N/2 par le décodeur VAE des
modèles de diffusion latents.

## Fichiers

    pipeline.py             détecteur IRD : rank transform, DFT, corrélation de patches
                            décalés, NFA (a contrario), validation croisée
    peak_features.py        features aux positions du peigne JPEG (amp_N2, amp_excess,
                            isolation)
    validation_controls.py  contrôle de fausses alarmes + sensibilité (resampling ×1.3)
    jpeg_vae_confound.py    confond entre le peigne JPEG et la trace VAE à N/2
    batch_runner.py         évaluation 2×2 {réel, généré} × {PNG, JPEG} sur un dataset
    scripts/                génération des figures, comparaison au code officiel,
                            téléchargement de RAISE-1k
    dataset/mouton_png.png  image de test des scripts contrôlés
    figures/                sorties .png

## Utilisation

Les scripts se lancent depuis la racine du projet (les chemins dataset/ et figures/
sont relatifs) :

    py validation_controls.py
    py jpeg_vae_confound.py
    py peak_features.py

Dépendances : numpy, scipy, matplotlib, pillow.

## Données

Les expériences reproductibles ici n'utilisent que du bruit blanc (généré dans le code)
et l'image dataset/mouton_png.png. L'évaluation à grande échelle (batch_runner.py)
attend des images dans dataset_eval/reel et dataset_eval/genere (RAISE-1k et
Synthbuster, non inclus) ; scripts/download_raise1k.py récupère la partie réelle.
scripts/compare_implementations.py nécessite en plus un clone local du dépôt
li-yanhao/ird, dont le chemin se règle via la variable d'environnement IRD_REPO.
