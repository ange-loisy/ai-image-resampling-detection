Deposez vos images ici :
  dataset_eval/reel/     -> photos authentiques (jamais generees)
  dataset_eval/genere/   -> images generees par IA

Conseils protocole (cf. discussion confound JPEG / VAE) :
  - Privilegiez des sorties generateur en PNG (SD local, ou API en PNG).
    Sur PNG, le pic N/2 du VAE est isole (flag isolation=OUI) -> separation nette.
  - Si vous n'avez que du JPEG, c'est OK : les features amp_N2 / amp_excess
    restent discriminantes a JPEG egal. Variez les modeles (SD, DALL-E, Imagen...).
  - Visez ~15-20 images par classe minimum pour des boxplots lisibles.
  - Le format reel (PNG/JPEG) est auto-detecte : pas besoin de trier par format.

Puis relancez :  py batch_runner.py --size 512
