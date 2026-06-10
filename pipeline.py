import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import generic_filter
from scipy.stats import binom
from PIL import Image


#etape 1 : résidu
def rank_transform(img, w=7):
    # les égaux comptent pour 0.5
    def rank(v):
        c = v[len(v) // 2]
        return np.sum(v < c) + 0.5 * np.sum(v == c)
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
    return np.fft.fft2(residual, norm='ortho')


#étape 3 : corrélation de Pearson complexe entre deux patches

def pcc(a, b):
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

def detect_axis(S, N1, N2, ph, pw, r, axis='vertical'):
    if axis == 'vertical':
        St = np.tile(S, (2, 1))
        n_tests = N1 - 2 * r
        d_range = range(r + 1, N1 - r)
    else:
        St = np.tile(S, (1, 2))
        n_tests = N2 - 2 * r
        d_range = range(r + 1, N2 - r)

    n_patches = ((N1 - ph) // ph + 1) * ((N2 - pw) // pw + 1)
    scores = {}

    t_pcc_total = 0.0
    t_nfa_total = 0.0

    for d in d_range:
        k = 0

        for i in range(0, N1 - ph + 1, ph):
            for j in range(0, N2 - pw + 1, pw):
                Pi = S[i:i+ph, j:j+pw]

                t0 = time.perf_counter()
                if axis == 'vertical':
                    Qd = St[i+d:i+d+ph, j:j+pw]
                    left = [pcc(Pi, St[i+d-delta:i+d-delta+ph, j:j+pw]) for delta in range(1, r+1)]
                    right = [pcc(Pi, St[i+d+delta:i+d+delta+ph, j:j+pw]) for delta in range(1, r+1)]
                else:
                    Qd = St[i:i+ph, j+d:j+d+pw]
                    left = [pcc(Pi, St[i:i+ph, j+d-delta:j+d-delta+pw]) for delta in range(1, r+1)]
                    right = [pcc(Pi, St[i:i+ph, j+d+delta:j+d+delta+pw]) for delta in range(1, r+1)]

                rho_d = pcc(Pi, Qd)
                t_pcc_total += time.perf_counter() - t0

                if rho_d > max(left) and rho_d > max(right):
                    k += 1

        t0 = time.perf_counter()
        scores[d] = nfa(k, n_patches, r, n_tests)
        t_nfa_total += time.perf_counter() - t0

    print(f"  [{axis}] pcc: {t_pcc_total:.2f}s  nfa: {t_nfa_total:.3f}s")
    return scores

def cross_validate(scores_v, scores_h, N1, N2, tol=0.005):
    delta = max(1, int(tol * max(N1, N2)))
    result = {}
    for d, nfa_v in scores_v.items():
        d_h = round(d * N2 / N1)
        best_h = float('inf')
        for dh in range(d_h - delta, d_h + delta + 1):
            if dh in scores_h and scores_h[dh] < best_h:
                best_h = scores_h[dh]
        result[d] = max(nfa_v, best_h)
    return result


#Pipeline

def detect(img, r=20, w=7, residual='rank'):
    N1, N2 = img.shape
    ph, pw = N1 // 10, N2 // 10
    t_total = time.perf_counter()

    if residual == 'rank':
        print("rank transform...")
        t0 = time.perf_counter()
        res = rank_transform(img, w)
        print(f"  -> {time.perf_counter() - t0:.2f}s")
    elif residual == 'tv':
        print("total variation...")
        t0 = time.perf_counter()
        res = total_variation(img)
        print(f"  -> {time.perf_counter() - t0:.2f}s")
    else:
        raise ValueError(f"residual inconnu : {residual}")

    print("fft2...")
    t0 = time.perf_counter()
    S = spectrum(res)
    print(f"  -> {time.perf_counter() - t0:.4f}s")

    print("détection axe vertical...")
    t0 = time.perf_counter()
    scores_v = detect_axis(S, N1, N2, ph, pw, r, axis='vertical')
    print(f"  -> {time.perf_counter() - t0:.2f}s")

    print("détection axe horizontal...")
    t0 = time.perf_counter()
    scores_h = detect_axis(S, N1, N2, ph, pw, r, axis='horizontal')
    print(f"  -> {time.perf_counter() - t0:.2f}s")

    print("validation croisée...")
    scores = cross_validate(scores_v, scores_h, N1, N2)

    print(f"total : {time.perf_counter() - t_total:.2f}s")
    return scores, scores_v, scores_h, res, S


# Debug / visualisation
def plot_nfa(scores, d_expected=None, title=''):
    ds = sorted(scores)
    plt.figure(figsize=(12, 4))
    plt.semilogy(ds, [scores[d] for d in ds], lw=0.8)
    plt.axhline(1.0, color='r', ls='--', label='ε=1')
    if d_expected:
        plt.axvline(d_expected, color='g', ls=':', label=f'd={d_expected}')
    plt.xlabel('d')
    plt.ylabel('NFA')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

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
    orig = rng.integers(0, 256, (M, M), dtype=np.uint8)  # rééchantillonné
    resampled = np.array(Image.fromarray(orig).resize((N, N), Image.BICUBIC))

    print(f"image {orig.shape} -> {resampled.shape}, d attendu = {d_exp} ou {N - d_exp}")

    results = {}
    for method in ('rank', 'tv'):
        print(f"\n=== méthode : {method} ===")
        scores, scores_v, scores_h, res, S = detect(resampled, r=5, residual=method)
        results[method] = (scores, scores_v, scores_h, S)

    # comparaison côte à côte
    print(f"\n{'='*60}")
    print(f"Comparaison des détections (NFA < 1)")
    print(f"{'='*60}")
    for method, (scores, scores_v, scores_h, _) in results.items():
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
    for method, (scores, _, __, ___) in results.items():
        v1 = scores.get(d_exp, float('nan'))
        v2 = scores.get(N - d_exp, float('nan'))
        print(f"  {method:<8} {v1:>15.2e} {v2:>15.2e}")

    # courbes NFA superposées
    plt.figure(figsize=(12, 4))
    for method, (scores, _, __, ___) in results.items():
        ds = sorted(scores)
        plt.semilogy(ds, [scores[d] for d in ds], lw=0.8, label=method)
    plt.axhline(1.0, color='r', ls='--', label='ε=1')
    plt.axvline(N - d_exp, color='g', ls=':', label=f'd={N - d_exp}')
    plt.xlabel('d'); plt.ylabel('NFA'); plt.legend(); plt.tight_layout(); plt.show()

    # spectres côte à côte
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (method, (_, __, ___, S)) in zip(axes, results.items()):
        im = ax.imshow(np.log1p(np.abs(np.fft.fftshift(S))), cmap='inferno')
        ax.set_title(f'log|spectre| - {method}')
        plt.colorbar(im, ax=ax)
    plt.tight_layout(); plt.show()
