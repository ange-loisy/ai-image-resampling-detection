# Resampling detection (IRD) and the spectral trace of VAE decoders

APM_4IM06 project (generative models). Implementation of the paper "Image Resampling
Detection via Spectral Correlation with False Alarm Control" (Li, Bammey et al.),
extended to detecting the trace left at frequency N/2 by the VAE decoder of latent
diffusion models.

## Files

    pipeline.py             IRD detector: rank transform, DFT, correlation of shifted
                            patches, NFA (a contrario), cross-validation
    peak_features.py        features at the JPEG comb positions (amp_N2, amp_excess,
                            isolation)
    validation_controls.py  false-alarm control and sensitivity (resampling ×1.3)
    jpeg_vae_confound.py    confound between the JPEG comb and the VAE trace at N/2
    batch_runner.py         2×2 evaluation {real, generated} × {PNG, JPEG} on a dataset
    scripts/                figure generation, comparison with the official code,
                            RAISE-1k download
    dataset/mouton_png.png  test image for the controlled scripts
    figures/                .png outputs

## Usage

Run the scripts from the project root (the dataset/ and figures/ paths are relative):

    py validation_controls.py
    py jpeg_vae_confound.py
    py peak_features.py

Dependencies: numpy, scipy, matplotlib, pillow.

## Data

The reproducible experiments here only use white noise (generated in the code) and the
image dataset/mouton_png.png. The large-scale evaluation (batch_runner.py) expects images
in dataset_eval/reel and dataset_eval/genere (RAISE-1k and Synthbuster, not included);
scripts/download_raise1k.py fetches the real part. scripts/compare_implementations.py also
needs a local clone of the li-yanhao/ird repository, whose path is set with the IRD_REPO
environment variable.
