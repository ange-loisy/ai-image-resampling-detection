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


#Étape 2 : spectre
def spectrum(residual):
    return np.fft.fft2(residual)


#étape 3 : corrélation de Pearson complexe entre deux patches

def pcc(a, b):
    # PCC hermitien sur vecteurs complexes (fidèle au papier)
    x = a.ravel() - np.mean(a)
    y = b.ravel() - np.mean(b)
    num = np.abs(np.dot(x, np.conj(y)))
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return num / den if den > 0 else 0.0


#Étape 4 : NFA
def nfa(k, n, r, n_tests):
    # sous H0 : proba qu'un patch soit max local = 1/(2r+1)
    p0 = 1.0 / (2 * r + 1)
    return n_tests * binom.sf(k - 1, n, p0)


#Pipeline 
def detect(img, r=20, w=7):
    N1, N2 = img.shape
    ph, pw = N1 // 10, N2 // 10

    print("rank transform...")
    res = rank_transform(img, w)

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
    orig = rng.integers(0, 256, (M, M), dtype=np.uint8) ### rechantillonage
    #orig = rng.integers(0, 256, (665, 665), dtype=np.uint8) ### non réchantilloné
    resampled = np.array(Image.fromarray(orig).resize((N, N), Image.BICUBIC))

    print(f"image {orig.shape} -> {resampled.shape}, d attendu = {d_exp} ou {N - d_exp}")

    scores, res, S = detect(resampled, r=5)  # r=5 pour aller vite sinon trop lent (10 minutes)

    detections = [(d, v) for d, v in scores.items() if v < 1.0]
    print(f"\nDétections (NFA < 1) :")
    for d, v in sorted(detections, key=lambda x: x[1])[:10]:
        print(f"  d={d:4d}  NFA={v:.2e}")

    plot_nfa(scores, d_expected=N - d_exp)
    plot_spectrum(S)
