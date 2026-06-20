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

def detect(img, r=20, w=7):
    N1, N2 = img.shape
    ph, pw = N1 // 10, N2 // 10
    t_total = time.perf_counter()

    print("rank transform...")
    t0 = time.perf_counter()
    res = rank_transform(img, w)
    print(f"  -> {time.perf_counter() - t0:.2f}s")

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

    scores, scores_v, scores_h, res, S = detect(resampled, r=5)

    print("\nDétections axe vertical (NFA < 1) :")
    detections_v = [(d, v) for d, v in scores_v.items() if v < 1.0]
    for d, v in sorted(detections_v, key=lambda x: x[1])[:10]:
        print(f"  d={d:4d}  NFA={v:.2e}")

    print("\nDétections axe horizontal (NFA < 1) :")
    detections_h = [(d, v) for d, v in scores_h.items() if v < 1.0]
    for d, v in sorted(detections_h, key=lambda x: x[1])[:10]:
        print(f"  d={d:4d}  NFA={v:.2e}")

    print("\nDétections après validation croisée (NFA < 1) :")
    detections = [(d, v) for d, v in scores.items() if v < 1.0]
    for d, v in sorted(detections, key=lambda x: x[1])[:10]:
        print(f"  d={d:4d}  NFA={v:.2e}")

    plot_nfa(scores_v, d_expected=N - d_exp, title='Axe vertical')
    plot_nfa(scores_h, d_expected=N - d_exp, title='Axe horizontal')
    plot_nfa(scores, d_expected=N - d_exp, title='Validation croisée')
    plot_spectrum(S)
