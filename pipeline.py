import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import generic_filter
from scipy.stats import binom, pearsonr
from PIL import Image


#etape 1 : résidu
def rank_transform(img, w=7):
    # compte combien de voisins sont plus petits que le pixel central
    def rank(v):
        return np.sum(v < v[len(v) // 2])
    return generic_filter(img.astype(float), rank, size=w, mode='reflect')
#generic_filter prends pour chaque pixel un patch de taille w*w, le transforme en vecteur v, et applique la fonction rank(v) pour calculer le rang du pixel central dans son voisinage. Le résultat est une image où chaque pixel contient son rang local, ce qui est plus robuste aux variations d'intensité que les valeurs brutes.


#étape 1 bis : variation totale locale
def total_variation(img):
    # |grad_x| + |grad_y| en chaque pixel : met en évidence les hautes fréquences
    # introduites par l'interpolation (alternative au rank_transform)
    f = img.astype(float)
    gx = np.diff(f, axis=1, prepend=f[:, :1])
    gy = np.diff(f, axis=0, prepend=f[:1, :])
    return np.abs(gx) + np.abs(gy)


#Étape 2 : spectre
def spectrum(residual):
    return np.fft.fft2(residual)


#étape 3 : corrélation de Pearson complexe entre deux patches

def pcc(a, b):
    # pearsonr sur les parties réelle+imaginaire concaténées
    x = np.concatenate([a.real.ravel(), a.imag.ravel()])
    y = np.concatenate([b.real.ravel(), b.imag.ravel()])
    r, _ = pearsonr(x, y)
    return abs(r)


#Étape 4 : NFA
def nfa(k, n, r, n_tests):
    # sous H0 : proba qu'un patch soit max local = 1/(2r+1)
    p0 = 1.0 / (2 * r + 1)
    return n_tests * binom.sf(k - 1, n, p0)


#Pipeline 
def detect(img, r=20, w=7, residual='rank'):
    N1, N2 = img.shape
    ph, pw = N1 // 10, N2 // 10

    if residual == 'rank':
        print("rank transform...")
        res = rank_transform(img, w)
    elif residual == 'tv':
        print("total variation...")
        res = total_variation(img)
    else:
        raise ValueError(f"residual inconnu : {residual}")

    print("fft2...")
    S = spectrum(res)

    n_patches = (N1 // ph) * (N2 // pw)
    n_tests = N1 - 2 * r - 1
    scores = {}

    print(f"corrélations sur {n_tests} distances...")
    for d in range(r + 1, N1 - r - 1):
        k = 0
        for i in range(0, N1 - ph + 1, ph):
            for j in range(0, N2 - pw + 1, pw):
                Pi = S[i:i+ph, j:j+pw]

                # corrélation de Pi avec son patch décalé de d
                if i + d + ph > N1:
                    continue
                rho_d = pcc(Pi, S[i+d:i+d+ph, j:j+pw])

                # est-ce le max dans le voisinage [-r, r] autour de d ?
                neighbors = []
                for delta in range(-r, r + 1):
                    if delta == 0:
                        continue
                    i2 = i + d + delta
                    if 0 <= i2 and i2 + ph <= N1:
                        neighbors.append(pcc(Pi, S[i2:i2+ph, j:j+pw]))

                if neighbors and rho_d >= max(neighbors):
                    k += 1

        scores[d] = nfa(k, n_patches, r, n_tests)

    return scores, res, S


# Debug / visualisation
def plot_nfa(scores, d_expected=None):
    ds = sorted(scores)
    plt.figure(figsize=(12, 4))
    plt.semilogy(ds, [scores[d] for d in ds], lw=0.8)
    plt.axhline(1.0, color='r', ls='--', label='ε=1')
    if d_expected:
        plt.axvline(d_expected, color='g', ls=':', label=f'd={d_expected}')
    plt.xlabel('d'); plt.ylabel('NFA'); plt.legend(); plt.tight_layout(); plt.show()


def plot_spectrum(S):
    plt.figure(figsize=(6, 6))
    plt.imshow(np.log1p(np.abs(np.fft.fftshift(S))), cmap='inferno')
    plt.colorbar(); plt.title('log|spectre|'); plt.tight_layout(); plt.show()


#test sur bruit blanc resamplé

if __name__ == '__main__':
    M, scale = 512, 1.3
    N = int(M * scale)  # 665
    d_exp = M % N       # 512 mod 665 = 512, ou N - 512 = 153

    rng = np.random.default_rng(42)
    """orig = rng.integers(0, 256, (M, M), dtype=np.uint8)
    resampled = np.array(Image.fromarray(orig).resize((N, N), Image.BICUBIC))

    print(f"image {orig.shape} -> {resampled.shape}, d attendu = {d_exp} ou {N - d_exp}")
"""
    resampled = np.array(Image.open('Images/sample_jpeg.jpeg').convert('L'))
    results = {}
    for method in ('rank', 'tv'):
        print(f"\n=== méthode : {method} ===")
        scores, res, S = detect(resampled, r=5, residual=method)
        results[method] = (scores, S)

    # comparaison côte à côte
    print(f"\n{'='*60}")
    print(f"Comparaison des détections (NFA < 1)")
    print(f"{'='*60}")
    for method, (scores, _) in results.items():
        detections = sorted(
            [(d, v) for d, v in scores.items() if v < 1.0],
            key=lambda x: x[1],
        )[:10]
        print(f"\n--- {method} ---")
        if not detections:
            print("  aucune détection")
        for d, v in detections:
            print(f"  d={d:4d}  NFA={v:.2e}")

    # NFA aux distances attendues, pour chaque méthode
    print(f"\n--- NFA aux distances attendues d={d_exp} et d={N - d_exp} ---")
    print(f"  {'méthode':<8} {'d='+str(d_exp):>15} {'d='+str(N - d_exp):>15}")
    for method, (scores, _) in results.items():
        v1 = scores.get(d_exp, float('nan'))
        v2 = scores.get(N - d_exp, float('nan'))
        print(f"  {method:<8} {v1:>15.2e} {v2:>15.2e}")

    # courbes NFA superposées
    plt.figure(figsize=(12, 4))
    for method, (scores, _) in results.items():
        ds = sorted(scores)
        plt.semilogy(ds, [scores[d] for d in ds], lw=0.8, label=method)
    plt.axhline(1.0, color='r', ls='--', label='ε=1')
    plt.axvline(N - d_exp, color='g', ls=':', label=f'd={N - d_exp}')
    plt.xlabel('d'); plt.ylabel('NFA'); plt.legend(); plt.tight_layout(); plt.show()

    # spectres côte à côte
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (method, (_, S)) in zip(axes, results.items()):
        im = ax.imshow(np.log1p(np.abs(np.fft.fftshift(S))), cmap='inferno')
        ax.set_title(f'log|spectre| - {method}')
        plt.colorbar(im, ax=ax)
    plt.tight_layout(); plt.show()
