# ai-image-resampling-detection

Implémentation du papier IRD (*Image Resampling Detection via Spectral Correlation with False
Alarm Control*) et extension à la détection de traces de VAE dans les images générées par des
modèles de diffusion latents.

## Pipeline (`pipeline.py`)

Résidu (rank transform) → DFT 2D → corrélation de patches spectraux décalés de `d` → NFA
(a contrario, contrôle de fausses alarmes) → cross-validation bidirectionnelle.
Distance de détection attendue : `d = M mod N` (repliement spectral).

## Scripts d'analyse

- **`validation_controls.py`** — validation de l'implémentation : contrôle négatif (0 fausse
  alarme sur images non resamplées) + sensibilité (détection aux distances prédites sur images
  resamplées ×1.3). → `validation_controls.png`.

- **`jpeg_vae_confound.py`** — caractérise le confond entre la grille JPEG (peigne `k·N/8`,
  dont `N/2`) et le resampling/VAE. Montre que le JPEG seul allume déjà `N/2`, qu'un upsampling
  ×2 propre donne un `N/2` isolé, et que l'ordre des opérations (resize/JPEG) déplace le peigne.
  → `jpeg_vae_confound.png`.

- **`peak_features.py`** — extracteur de features anti-confond évaluées aux positions du peigne
  `{N/8, N/4, 3N/8, N/2}` : amplitude de corrélation à `N/2` (`amp_N2`), excès au-dessus du
  peigne JPEG, flag d'isolation. `py peak_features.py` lance la validation sur cas contrôlés.

- **`batch_runner.py`** — évaluation 2×2 `{réel, généré} × {PNG, JPEG}` sur un dataset
  (compatible Synthbuster + RAISE-1k). Génère les variantes JPEG par recompression, sort un CSV
  et des boxplots d'amplitude. Voir `dataset_eval/README.txt` pour la structure des dossiers.

## Usage

```bash
py validation_controls.py
py jpeg_vae_confound.py
py peak_features.py
py batch_runner.py --genere <dossier> --reel <dossier> --size 256 --limit 10
```

Dépendances : `numpy`, `scipy`, `matplotlib`, `pillow`.
