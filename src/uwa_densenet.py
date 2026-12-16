# %% [markdown]
# # DenseNet-Based Robust Channel Estimation in OFDM for UWA Communication: reimplementation + improvement
#
# Reimplementation of Liu, Adil, Ma, Mazhar & Qiao, *IEEE J. Oceanic Eng.* 50(2), 2025
# (doi:10.1109/JOE.2024.3510929) on the **real WATERMARK channels** (BCH1, KAU1, KAU2),
# plus a proposed improvement: **DA-DenseNet** (data-aided, noise-aware, model-driven residual DenseNet).
#
# **How to run on Kaggle**
# 1. Upload the `BCH1`, `KAU1`, `KAU2` folders (the `.mat` files from `Watermark/input/channels/<CH>/mat/`)
#    as a private Kaggle Dataset and attach it to this notebook ("+ Add Input").
# 2. Settings: Accelerator = GPU (T4 x2 or P100). Internet is not needed.
# 3. Run All. Results (figures, CSV/JSON tables) are written to `/kaggle/working/results/`.
#
# The data path is found automatically (any folder containing `BCH1_001.mat`).
# Set `CFG['SMOKE']=True` for a fast trial run.

# %% [markdown]
# ## 1. Configuration
# Every assumption the paper leaves unstated is collected here (see the "Assumptions" notes).

# %%
import os, glob, json, time, math, copy, zlib
from fractions import Fraction
import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CFG = dict(
    SMOKE=False,                 # True = quick functional test (few samples / epochs)
    DATA_DIR=None,               # None = auto-detect folder that contains BCH1_001.mat etc.
    OUT_DIR=None,                # None = /kaggle/working/results or ./results
    CHANNELS=["BCH1", "KAU1", "KAU2"],
    MODS=["BPSK", "QPSK"],
    # ---- Table III system parameters ----
    N_FFT=4096,                  # FFT size
    N_ACTIVE=1024,               # subcarriers (occupied band: 5 kHz BCH, 4 kHz KAU)
    N_PILOT=256,                 # comb pilots
    N_CP=256,                    # cyclic prefix (samples)
    # Baseband sample rate chosen so that subcarrier spacing matches Table III:
    # 20000/4096 = 4.88 Hz (BCH), 16000/4096 = 3.90 Hz (KAU)
    FS={"BCH1": 20000, "KAU1": 16000, "KAU2": 16000},
    SNRS=[-10, -5, 0, 5, 10, 15, 20],
    # ---- how the paper simulated the link (inferred, see notes) ----
    CONV="circular",            # "circular": Eq. 3 (ISI-free, as in the paper) | "linear": real ISI from taps beyond the CP
    SNR_REF="inband",           # "fs48k": SNR measured over the 48 kHz sampling band (Table III), so in-band SNR is
                                #          SNR + 10log10((48000/2)/B) | "inband": SNR per active subcarrier (matches paper LS/MMSE curves)
    FS_PASSBAND=48000,
    BANDWIDTH={"BCH1": 5000, "KAU1": 4000, "KAU2": 4000},
    # ---- data generation (Sec. III-B-3) ----
    N_ITER=10,                   # "num" = 10 iterations per TVIR snapshot -> 582x10 = 5820 samples (BCH)
    MAIN_FILE=1,                 # which channel file (hydrophone) is used for the main experiment
    TRAIN_FRAC=0.75,             # 75 % train / 25 % test
    VAL_FRAC=0.10,               # part of the training set held out for validation / early stopping
    # ---- Table II training options ----
    EPOCHS=120, BATCH=128, LR=1e-3,
    VAL_FREQ=30,                 # validate every 30 iterations (MATLAB "ValidationFrequency")
    PATIENCE=5,                  # stop after 5 validations without improvement
    # ---- extra experiments ----
    RUN_PILOT_SWEEP=True, PILOT_SWEEP=[16, 32, 256], PILOT_SWEEP_CH="BCH1", PILOT_SWEEP_MOD="BPSK",
    RUN_UNSEEN=True, UNSEEN_MOD="BPSK", UNSEEN_N_ITER=4,
    # Evaluation protocols. "paper": random 75/25 split over the 5820 (582x10) samples, as described in the paper;
    # the same channel snapshot then appears in train and test with different noise/data.
    # "strict": 75/25 split over channel snapshots, so test channels are never seen in training.
    PROTOCOLS=["paper", "strict"],
    SEED=0,
)

if CFG["SMOKE"]:
    CFG.update(N_ITER=2, EPOCHS=3, UNSEEN_N_ITER=1, PILOT_SWEEP=[32, 256])

def find_data_dir():
    if CFG["DATA_DIR"]:
        return CFG["DATA_DIR"]
    roots = ["/kaggle/input", os.getcwd(), os.path.expanduser("~")]
    for r in roots:
        hits = glob.glob(os.path.join(r, "**", "BCH1_001.mat"), recursive=True)
        if hits:
            # parent of the folder holding BCH1_*.mat files is the channel root if layout is <root>/BCH1/...
            return os.path.dirname(os.path.dirname(hits[0])) if os.path.basename(os.path.dirname(hits[0])) in ("BCH1", "mat") else os.path.dirname(hits[0])
    raise FileNotFoundError("Could not find BCH1_001.mat. Attach the WATERMARK channel files as a dataset.")

def channel_files(name):
    root = find_data_dir()
    files = sorted(glob.glob(os.path.join(root, "**", f"{name}_*.mat"), recursive=True))
    # de-duplicate by file name (a dataset may contain copies)
    seen, out = set(), []
    for f in files:
        b = os.path.basename(f)
        if b not in seen:
            seen.add(b); out.append(f)
    if not out:
        raise FileNotFoundError(f"No files for channel {name} under {root}")
    return out

OUT = CFG["OUT_DIR"] or ("/kaggle/working/results" if os.path.isdir("/kaggle/working") else os.path.abspath("results"))
os.makedirs(OUT, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(CFG["SEED"]); np.random.seed(CFG["SEED"])
print("device:", DEV, "| output:", OUT)
print("data dir:", find_data_dir())

# %% [markdown]
# ## 2. WATERMARK channels
# Each `.mat` file holds a measured time-varying impulse response `h(t, tau)` (complex baseband).
# BCH1: 582 snapshots x 2044 delay taps at 20 kHz (102 ms) -- this is the "582" in the paper's input shape.
# KAU1/KAU2: 258 snapshots x 1024 taps at 8 kHz (128 ms) -- the paper's "258".
#
# **Assumptions:** each TVIR snapshot is used as a block-static channel for one OFDM symbol;
# the CIR is resampled to the OFDM baseband rate; the receiver is synchronised to the first
# significant arrival (first tap within 10 dB of the strongest, minus 16 taps margin);
# each file is normalised to unit average channel energy. Taps beyond the CP are kept, so the
# simulation includes the inter-symbol interference that real long UWA delay spreads cause.

# %%
def load_tvir(name, path):
    d = sio.loadmat(path)
    h = d["h"].astype(np.complex128)            # (T, L)
    fs_tau = float(np.squeeze(d["fs_tau"]))
    fs = CFG["FS"][name]
    fr = Fraction(fs / fs_tau).limit_denominator(100)
    if fr != 1:
        h = resample_poly(h, fr.numerator, fr.denominator, axis=1)
    pdp = np.mean(np.abs(h) ** 2, axis=0)
    first = int(np.argmax(pdp >= 0.1 * pdp.max()))
    h = h[:, max(0, first - 16):]
    h = h[:, : CFG["N_FFT"]]                    # cannot exceed FFT length
    h = np.pad(h, ((0, 0), (0, CFG["N_FFT"] - h.shape[1])))   # fixed length so files can be stacked
    h /= np.sqrt(np.mean(np.sum(np.abs(h) ** 2, axis=1)))
    return h.astype(np.complex64)

def describe_channels():
    for ch in CFG["CHANNELS"]:
        fl = channel_files(ch)
        h = load_tvir(ch, fl[0])
        pdp = np.mean(np.abs(h) ** 2, 0); c = np.cumsum(pdp) / pdp.sum()
        beyond = 1 - c[min(CFG["N_CP"], len(c) - 1)]
        print(f"{ch}: {len(fl)} files, snapshots x taps = {h.shape}, "
              f"energy beyond CP = {100*beyond:.1f}% (-> ISI)")
describe_channels()

# %% [markdown]
# ## 3. UWA-OFDM link (Eqs. 1-6)
# IFFT -> CP -> channel (linear convolution, previous symbol included so ISI is real) -> AWGN -> FFT.
# SNR is defined per active subcarrier: mean |H X|^2 / sigma^2. Noise is added on all 4096 bins,
# so the empty (null) bins let a receiver measure the noise floor **blindly** (used only by the improved model).

# %%
class Layout:
    def __init__(self, n_fft, n_act, n_pil):
        self.n_fft, self.n_act, self.n_pil = n_fft, n_act, n_pil
        k = np.arange(-n_act // 2, n_act // 2)
        self.bins = k % n_fft
        step = n_act // n_pil
        self.pp = np.arange(0, n_act, step)                       # pilot positions (within active band)
        self.dp = np.setdiff1d(np.arange(n_act), self.pp)        # data positions
        self.null = np.arange(n_fft // 2 - n_act // 2, n_fft // 2 + n_act // 2)  # out-of-band bins
        # linear interpolation matrix (with linear edge extrapolation): H_ls = Hp @ W.T
        W = np.zeros((n_act, len(self.pp)))
        for i in range(n_act):
            j = np.searchsorted(self.pp, i, side="right") - 1
            j = min(max(j, 0), len(self.pp) - 2)
            x0, x1 = self.pp[j], self.pp[j + 1]
            t = (i - x0) / (x1 - x0)
            W[i, j] = 1 - t; W[i, j + 1] = t
        self.W = W.astype(np.float32)
        self.mask = np.zeros(n_act, np.float32); self.mask[self.pp] = 1

BITS = {"BPSK": 1, "QPSK": 2}

def modulate(bits, mod):
    if mod == "BPSK":
        return (1 - 2 * bits[..., 0]).astype(np.complex64)
    return (((1 - 2 * bits[..., 0]) + 1j * (1 - 2 * bits[..., 1])) / np.sqrt(2)).astype(np.complex64)

def pilot_symbols(lay, mod):
    rng = np.random.default_rng(1234)                            # fixed, known pilot sequence
    return modulate(rng.integers(0, 2, (len(lay.pp), BITS[mod])), mod)

def ofdm_frames(B, lay, mod, rng):
    X = modulate(rng.integers(0, 2, (B, lay.n_act, BITS[mod])), mod)
    X[:, lay.pp] = pilot_symbols(lay, mod)
    return X

def tx_time(X, lay):
    Fd = np.zeros((X.shape[0], lay.n_fft), np.complex64)
    Fd[:, lay.bins] = X
    x = np.fft.ifft(Fd, axis=1) * np.sqrt(lay.n_fft)
    return np.concatenate([x[:, -CFG["N_CP"]:], x], axis=1)     # add CP (Eq. 2)

def simulate(h_rows, snr_db, lay, mod, rng, ch=None):
    """h_rows: (B, L) channels; snr_db: (B,) -> dict of received pilots/data and ground truth."""
    B, L = h_rows.shape
    N, CP = lay.n_fft, CFG["N_CP"]
    Xc = ofdm_frames(B, lay, mod, rng)
    H = np.fft.fft(h_rows, N, axis=1)[:, lay.bins]               # true channel frequency response
    if CFG["CONV"] == "circular":                                # Eq. 3/6: Y = H X (ISI-free)
        Yfull = np.zeros((B, N), np.complex128)
        Yfull[:, lay.bins] = H * Xc
    else:                                                        # linear convolution incl. previous symbol
        Xp = ofdm_frames(B, lay, mod, rng)
        s = np.concatenate([tx_time(Xp, lay), tx_time(Xc, lay)], axis=1)
        nconv = 1 << int(np.ceil(np.log2(s.shape[1] + L - 1)))
        r = np.fft.ifft(np.fft.fft(s, nconv, axis=1) * np.fft.fft(h_rows, nconv, axis=1), axis=1)
        start = (N + CP) + CP                                    # remove CP of current symbol
        Yfull = np.fft.fft(r[:, start:start + N], axis=1) / np.sqrt(N)
    P = np.mean(np.abs(Yfull[:, lay.bins]) ** 2, axis=1)
    snr_in = np.asarray(snr_db, np.float64)
    if CFG["SNR_REF"] == "fs48k":
        snr_in = snr_in + 10 * np.log10(CFG["FS_PASSBAND"] / 2 / CFG["BANDWIDTH"][ch])
    sig2 = P / 10 ** (snr_in / 10)
    noise = (rng.standard_normal((B, N)) + 1j * rng.standard_normal((B, N))) * np.sqrt(sig2 / 2)[:, None]
    Yfull = Yfull + noise
    return dict(Y=Yfull[:, lay.bins].astype(np.complex64), H=H.astype(np.complex64), X=Xc,
                sig2=sig2.astype(np.float32),
                noise_est=np.mean(np.abs(Yfull[:, lay.null]) ** 2, axis=1).astype(np.float32),
                snr=np.asarray(snr_db, np.float32))

def build_set(h, snap_idx, n_iter, snrs, lay, mod, seed, ch, chunk=256):
    rng = np.random.default_rng(seed)
    jobs_s = np.repeat(np.asarray(snap_idx), n_iter * len(snrs))
    jobs_snr = np.tile(np.repeat(np.asarray(snrs, np.float32), 1), len(snap_idx) * n_iter)
    out = {k: [] for k in ["Y", "H", "X", "sig2", "noise_est", "snr"]}
    for i in range(0, len(jobs_s), chunk):
        d = simulate(h[jobs_s[i:i + chunk]], jobs_snr[i:i + chunk], lay, mod, rng, ch)
        for k in out: out[k].append(d[k])
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["snap"] = jobs_s
    return out

# %% [markdown]
# ## 4. Conventional estimators: LS (Eq. 20) and LMMSE (Eq. 31)
# LS: pilot estimates Y/X, linearly interpolated to all subcarriers.
# LMMSE: uses the channel correlation matrix R_HH estimated from the training channels and the true noise
# variance per SNR (i.e. it is given the prior knowledge the paper says it needs).

# %%
def ls_estimate(d, lay, mod):
    Hp = d["Y"][:, lay.pp] / pilot_symbols(lay, mod)[None]
    return (Hp @ lay.W.T).astype(np.complex64)

class LMMSE:
    def __init__(self, H_train, lay):
        R = (H_train.conj().T @ H_train) / len(H_train)          # R[i,j] = E[H_i^* H_j]
        self.R = R.T                                              # E[H_i H_j^*]
        self.lay = lay
    def __call__(self, d, mod):
        lay = self.lay
        Hp = d["Y"][:, lay.pp] / pilot_symbols(lay, mod)[None]
        Rhp = self.R[:, lay.pp]; Rpp = self.R[np.ix_(lay.pp, lay.pp)]
        out = np.zeros_like(d["Y"])
        for s in np.unique(d["snr"]):
            m = d["snr"] == s
            s2 = float(np.mean(d["sig2"][m]))
            Wm = Rhp @ np.linalg.inv(Rpp + s2 * np.eye(len(lay.pp)))
            out[m] = Hp[m] @ Wm.T
        return out.astype(np.complex64)

def ber(d, Hhat, lay, mod):
    """Per-sample bit errors on data subcarriers with LS/ZF equalisation (Eq. 14)."""
    Yeq = d["Y"][:, lay.dp] / (Hhat[:, lay.dp] + 1e-12)
    X = d["X"][:, lay.dp]
    if mod == "BPSK":
        err = (np.sign(Yeq.real) != np.sign(X.real)).sum(1)
    else:
        err = (np.sign(Yeq.real) != np.sign(X.real)).sum(1) + (np.sign(Yeq.imag) != np.sign(X.imag)).sum(1)
    return err, len(lay.dp) * BITS[mod]

# %% [markdown]
# ## 5. Neural estimators
# * **FC-NN** (Sec. IV-B-3): dense 64 -> dropout 0.1 -> dense 1024 -> ReLU -> output.
# * **DenseNet** (Sec. III-B, Algorithm 1): input = received symbols Y(k) and pilot symbols Xp(k) arranged as a
#   4 x 1024 "image" (Re Y, Im Y, Re Xp, Im Xp). Dense block 1 (3x3 conv, 32 filters, ReLU, dense concatenation) ->
#   transition 1 (average pooling) -> dense block 2 (3x3 conv, 32 filters, ReLU) -> transition 2 (average pooling over
#   block output + skip-concatenated input) -> fully connected output (Eq. 13): Re/Im of H on all 1024 subcarriers.
# * **DA-DenseNet (proposed improvement)**: see Section 7.

# %%
def paper_input(d, lay, mod):
    Xp = np.zeros_like(d["Y"]); Xp[:, lay.pp] = pilot_symbols(lay, mod)[None]
    return np.stack([d["Y"].real, d["Y"].imag, Xp.real, Xp.imag], axis=1).astype(np.float32)

def h_target(H):
    return np.concatenate([H.real, H.imag], axis=1).astype(np.float32)

def h_from_output(o):
    n = o.shape[1] // 2
    return (o[:, :n] + 1j * o[:, n:]).astype(np.complex64)

class FCNN(nn.Module):
    def __init__(self, n_act, n_in_ch=4):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(n_in_ch * n_act, 64), nn.Dropout(0.1),
                                 nn.Linear(64, 1024), nn.ReLU(), nn.Linear(1024, 2 * n_act))
    def forward(self, x):
        return self.net(x)

class PaperDenseNet(nn.Module):
    def __init__(self, n_act, g=32):
        super().__init__()
        self.c1 = nn.Conv2d(1, g, 3, padding=1)
        self.p1 = nn.AvgPool2d((2, 4))
        self.c2 = nn.Conv2d(1 + g, g, 3, padding=1)
        self.p2 = nn.AvgPool2d((2, 4))
        self.fc = nn.Linear((1 + 2 * g) * (n_act // 16), 2 * n_act)
    def forward(self, x):                       # x: (B, 4, n_act)
        x = x.unsqueeze(1)                      # (B, 1, 4, n_act)
        a1 = F.relu(self.c1(x))                 # Eq. 7-8
        t1 = self.p1(torch.cat([x, a1], 1))     # dense concat + transition 1 (Eq. 9)
        a2 = F.relu(self.c2(t1))                # Eq. 10-11
        t2 = self.p2(torch.cat([t1, a2], 1))    # transition 2 with skip (Eq. 12)
        return self.fc(t2.flatten(1))           # Eq. 13

# %% [markdown]
# ## 6. Training (Table II): Adam, lr 1e-3, batch 128, max 120 epochs, shuffle every epoch,
# validation every 30 iterations, early stopping after 5 validations without improvement (best weights restored).

# %%
def train_model(model, Xtr, Ytr, Xva, Yva, tag=""):
    model = model.to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["LR"])
    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    Xva_t, Yva_t = torch.from_numpy(Xva).to(DEV), torch.from_numpy(Yva).to(DEV)
    n = len(Xtr_t); best = float("inf"); best_state = None; bad = 0; it = 0
    hist = dict(it=[], train=[], val=[])
    t0 = time.time(); stop = False; run = []
    for ep in range(CFG["EPOCHS"]):
        perm = torch.randperm(n)
        model.train()
        for i in range(0, n, CFG["BATCH"]):
            idx = perm[i:i + CFG["BATCH"]]
            xb, yb = Xtr_t[idx].to(DEV, non_blocking=True), Ytr_t[idx].to(DEV, non_blocking=True)
            loss = F.mse_loss(model(xb), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            run.append(loss.item()); it += 1
            if it % CFG["VAL_FREQ"] == 0:
                model.eval()
                with torch.no_grad():
                    vl = sum(F.mse_loss(model(Xva_t[j:j + 1024]), Yva_t[j:j + 1024], reduction="sum").item()
                             for j in range(0, len(Xva_t), 1024)) / Yva_t.numel()
                hist["it"].append(it); hist["train"].append(float(np.mean(run))); hist["val"].append(vl); run = []
                if vl < best - 1e-7:
                    best, bad = vl, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    bad += 1
                    if bad >= CFG["PATIENCE"]:
                        stop = True
                model.train()
            if stop: break
        if stop: break
    if best_state is None:                       # very small runs: fewer iterations than VAL_FREQ
        model.eval()
        with torch.no_grad():
            best = sum(F.mse_loss(model(Xva_t[j:j + 1024]), Yva_t[j:j + 1024], reduction="sum").item()
                       for j in range(0, len(Xva_t), 1024)) / Yva_t.numel()
    else:
        model.load_state_dict(best_state)
    print(f"  [{tag}] epochs={ep+1} iters={it} best val MSE={best:.4f} ({time.time()-t0:.0f}s)")
    model.eval()
    return model, hist

def predict(model, X, bs=1024):
    model.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            outs.append(model(torch.from_numpy(X[i:i + bs]).to(DEV)).float().cpu().numpy())
    return np.concatenate(outs)

# %% [markdown]
# ## 7. Proposed improvement: DA-DenseNet (data-aided, noise-aware, model-driven residual DenseNet)
#
# **Diagnosis of the original framework.** (i) The paper's DenseNet only exploits the 256 pilots and must regress
# all 2048 outputs from scratch through an 8.5 M-parameter FC layer; (ii) it ignores the noise level, which the
# paper names as the reason for its weak low-SNR results; (iii) on the KAU channels the impulse response (~2000 taps)
# is longer than what pilots every 4th subcarrier can resolve (4096/4 = 1024 taps), so *any* pilot-only estimator,
# even LMMSE with exact statistics, hits an error floor.
#
# **DA-DenseNet** keeps the paper's premise (no prior SNR / channel statistics given at run time) and adds:
# 1. **Blind noise estimate** from the empty out-of-band FFT bins (no SNR knowledge needed).
# 2. **Model-driven initial estimate** H0 = LMMSE using the channel correlation *learned from the training data*
#    and the blind noise estimate (a learned linear layer with a closed-form solution).
# 3. **Data-aided refinement**: tentative decisions X^ = slicer(Y/H0) turn the 768 data subcarriers into
#    virtual pilots, H_dd = Y/X^, smoothed again with the learned correlation -> H1. This breaks the pilot-spacing
#    floor of single-symbol pilot-only estimators.
# 4. **Residual 1-D DenseNet** (BatchNorm-ReLU-dilated conv, dense concatenation, 2 dense blocks + transition)
#    that sees H0, H1, the received symbols, the pilot mask and the noise level, and only learns the correction
#    to H1 - e.g. it learns where decisions are unreliable (deep fades, low SNR) and falls back on H0 there.

# %%
def slicer(z, mod):
    # hard decisions; a value of exactly 0 (or NaN) maps to +1 so a decision is never zero
    re = np.where(z.real < 0, -1.0, 1.0)
    if mod == "BPSK":
        return (re + 0j).astype(np.complex64)
    im = np.where(z.imag < 0, -1.0, 1.0)
    return ((re + 1j * im) / np.sqrt(2)).astype(np.complex64)

class DAFrontEnd:
    """Learned-correlation LMMSE (pilots) + decision-directed LMMSE (all subcarriers), blind noise level."""
    def __init__(self, H_train, lay, mod, n_levels=41):
        self.lay, self.mod = lay, mod
        R = (H_train.T @ H_train.conj()) / len(H_train)          # R[i,j] = E[H_i H_j^*]
        self.levels = np.logspace(-3.5, 1.5, n_levels)            # noise-variance grid (covers -15..35 dB)
        pp = lay.pp
        Rhp, Rpp = R[:, pp], R[np.ix_(pp, pp)]
        I_p, I_f = np.eye(len(pp)), np.eye(lay.n_act)
        # pre-compute filters for each noise level (rows: output subcarriers)
        self.Wp = np.stack([(Rhp @ np.linalg.inv(Rpp + v * I_p)).T for v in self.levels]).astype(np.complex64)
        self.Wf = np.stack([(R @ np.linalg.inv(R + v * I_f)).T for v in self.levels]).astype(np.complex64)
    def __call__(self, d):
        lay, mod = self.lay, self.mod
        lvl = np.argmin(np.abs(np.log10(d["noise_est"][:, None] + 1e-12) - np.log10(self.levels)[None]), axis=1)
        Hp = d["Y"][:, lay.pp] / pilot_symbols(lay, mod)[None]
        H0 = np.zeros_like(d["Y"]); H1 = np.zeros_like(d["Y"])
        for l in np.unique(lvl):
            m = lvl == l
            H0[m] = Hp[m] @ self.Wp[l]
            Xh = slicer(d["Y"][m] / (H0[m] + 1e-12), mod); Xh[:, lay.pp] = pilot_symbols(lay, mod)
            H1[m] = (d["Y"][m] / Xh) @ self.Wf[l]
        # safety guard: never pass non-finite values on
        return np.nan_to_num(H0).astype(np.complex64), np.nan_to_num(H1).astype(np.complex64)

def da_input(d, lay, fe):
    H0, H1 = fe(d)
    B, n = d["Y"].shape
    nz = np.log10(d["noise_est"] + 1e-12)[:, None] * np.ones((1, n), np.float32)
    x = np.stack([H1.real, H1.imag, H0.real, H0.imag, d["Y"].real, d["Y"].imag,
                  np.broadcast_to(lay.mask, (B, n)), nz], axis=1).astype(np.float32)
    return x, H0, H1

class DenseLayer1d(nn.Module):
    def __init__(self, cin, g, dil):
        super().__init__()
        self.bn = nn.BatchNorm1d(cin)
        self.conv = nn.Conv1d(cin, g, 3, padding=dil, dilation=dil)
    def forward(self, x):
        return torch.cat([x, self.conv(F.relu(self.bn(x)))], 1)

class DADenseNet(nn.Module):
    def __init__(self, cin=8, w=32, g=12, dil1=(1, 2, 4, 8), dil2=(1, 2, 4, 8)):
        super().__init__()
        self.stem = nn.Conv1d(cin, w, 3, padding=1)
        layers, c = [], w
        for d_ in dil1: layers.append(DenseLayer1d(c, g, d_)); c += g
        self.block1 = nn.Sequential(*layers)
        self.trans1 = nn.Sequential(nn.BatchNorm1d(c), nn.ReLU(), nn.Conv1d(c, w, 1))
        layers, c = [], w
        for d_ in dil2: layers.append(DenseLayer1d(c, g, d_)); c += g
        self.block2 = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.BatchNorm1d(c), nn.ReLU(), nn.Conv1d(c, 2, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)   # start exactly at H1
    def forward(self, x):                       # x: (B, 8, n)
        z = self.head(self.block2(self.trans1(self.block1(self.stem(x)))))
        out = x[:, :2] + z                      # residual on top of the data-aided estimate H1
        return torch.cat([out[:, 0], out[:, 1]], 1)

# %% [markdown]
# ## 8. Experiment runner

# %%
import csv

def nparams(m): return sum(p.numel() for p in m.parameters())

OURS = "DA-DenseNet (ours)"
METHODS = ["LS", "MMSE", "FC-NN", "DenseNet", OURS, "Perfect CSI"]
STY = {"LS": ("tab:blue", "o"), "MMSE": ("tab:orange", "s"), "FC-NN": ("tab:green", "^"),
       "DenseNet": ("tab:red", "D"), OURS: ("tab:purple", "*"), "Perfect CSI": ("gray", "")}

def subset(d, idx): return {k: v[idx] for k, v in d.items()}

def make_splits(h, protocol, n_iter, lay, mod, ch, tag):
    """Returns (train, val, test) sample dictionaries for one channel file."""
    rng = np.random.default_rng(zlib.crc32(tag.encode()))
    if protocol == "paper":                                      # split over samples (as in the paper)
        dall = build_set(h, np.arange(len(h)), n_iter, CFG["SNRS"], lay, mod, zlib.crc32(f"{tag}-all".encode()), ch)
        perm = rng.permutation(len(dall["Y"]))
        ntr = int(round(CFG["TRAIN_FRAC"] * len(perm))); nva = int(round(CFG["VAL_FRAC"] * ntr))
        return subset(dall, perm[nva:ntr]), subset(dall, perm[:nva]), subset(dall, perm[ntr:])
    perm = rng.permutation(len(h))                               # split over channel snapshots (strict)
    ntr = int(round(CFG["TRAIN_FRAC"] * len(perm))); nva = int(round(CFG["VAL_FRAC"] * ntr))
    tr, va, te = np.sort(perm[nva:ntr]), np.sort(perm[:nva]), np.sort(perm[ntr:])
    return (build_set(h, tr, n_iter, CFG["SNRS"], lay, mod, zlib.crc32(f"{tag}-1".encode()), ch),
            build_set(h, va, n_iter, CFG["SNRS"], lay, mod, zlib.crc32(f"{tag}-2".encode()), ch),
            build_set(h, te, n_iter, CFG["SNRS"], lay, mod, zlib.crc32(f"{tag}-3".encode()), ch))

def evaluate(d, ests, lay, mod):
    res = {}
    for name, Hh in ests.items():
        err, nb = ber(d, Hh, lay, mod)
        mse = np.mean(np.abs(Hh - d["H"]) ** 2, axis=1)
        r = dict(BER={}, MSE={})
        for s in CFG["SNRS"]:
            m = d["snr"] == s
            if m.any():
                r["BER"][s] = float(err[m].sum() / (m.sum() * nb))
                r["MSE"][s] = float(mse[m].mean())
        y, yh = h_target(d["H"]), h_target(Hh)
        r["MSE_all"] = float(np.mean((y - yh) ** 2))             # real/imag MSE, as reported in the paper
        r["R2"] = float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
        r["ExplainedVar"] = float(1 - np.var(y - yh) / np.var(y))
        r["BER_avg"] = float(np.mean(list(r["BER"].values())))
        res[name] = r
    return res

def run_models(dtr, dva, dte, lay, mod, tag, nets=("FC-NN", "DenseNet", OURS)):
    print(f"[{tag}] train {len(dtr['Y'])} / val {len(dva['Y'])} / test {len(dte['Y'])} samples")
    ests = {"LS": ls_estimate(dte, lay, mod)}
    mm = LMMSE(dtr["H"], lay); ests["MMSE"] = mm(dte, mod)          # MMSE is given the true SNR (genie)
    models, hists = {}, {}
    if "FC-NN" in nets or "DenseNet" in nets:
        Xtr, Xva, Xte = paper_input(dtr, lay, mod), paper_input(dva, lay, mod), paper_input(dte, lay, mod)
        for name, ctor in [("FC-NN", lambda: FCNN(lay.n_act)), ("DenseNet", lambda: PaperDenseNet(lay.n_act))]:
            if name not in nets: continue
            torch.manual_seed(CFG["SEED"])
            m, hst = train_model(ctor(), Xtr, h_target(dtr["H"]), Xva, h_target(dva["H"]), f"{tag} {name}")
            ests[name] = h_from_output(predict(m, Xte)); models[name] = m; hists[name] = hst
        del Xtr, Xva, Xte
    fe = DAFrontEnd(dtr["H"], lay, mod)
    if OURS in nets:
        (Xtr, _, _), (Xva, _, _), (Xte, _, _) = da_input(dtr, lay, fe), da_input(dva, lay, fe), da_input(dte, lay, fe)
        torch.manual_seed(CFG["SEED"])
        m, hst = train_model(DADenseNet(), Xtr, h_target(dtr["H"]), Xva, h_target(dva["H"]), f"{tag} DA-DenseNet")
        ests[OURS] = h_from_output(predict(m, Xte)); models[OURS] = m; hists[OURS] = hst
        del Xtr, Xva
    ests["Perfect CSI"] = dte["H"]
    res = evaluate(dte, ests, lay, mod)
    # ablation of the improvement: its non-learned front-end stages alone
    H0, H1 = fe(dte)
    res_abl = evaluate(dte, {"LMMSE (learned R, blind noise)": H0, "DD-LMMSE (learned R, blind noise)": H1}, lay, mod)
    return dict(res=res, ablation=res_abl, models=models, hists=hists, dte=dte, ests=ests, mmse=mm, fe=fe)

def fmt(x): return "-" if x is None else (f"{x:.2e}" if x < 1e-2 else f"{x:.4f}")

def estimate_all(out, d, lay, mod):
    """Apply every trained estimator of a run to a new data set."""
    e = {"LS": ls_estimate(d, lay, mod), "MMSE": out["mmse"](d, mod)}
    for name in ("FC-NN", "DenseNet"):
        if name in out["models"]: e[name] = h_from_output(predict(out["models"][name], paper_input(d, lay, mod)))
    if OURS in out["models"]:
        e[OURS] = h_from_output(predict(out["models"][OURS], da_input(d, lay, out["fe"])[0]))
    e["Perfect CSI"] = d["H"]
    return e

def plot_ber_grid(results, fname, title):
    chs, mods = CFG["CHANNELS"], CFG["MODS"]
    fig, axs = plt.subplots(len(mods), len(chs), figsize=(5 * len(chs), 4 * len(mods)), squeeze=False)
    for i, mod in enumerate(mods):
        for j, ch in enumerate(chs):
            ax = axs[i, j]; r = results.get(f"{ch}-{mod}")
            if r is None: continue
            for name, v in r.items():
                s = sorted(v["BER"]); c, mk = STY[name]
                ax.semilogy(s, [max(v["BER"][k], 1e-6) for k in s], color=c, marker=mk,
                            ls="--" if name == "Perfect CSI" else "-", label=name)
            ax.set_title(f"{mod} - {ch}"); ax.set_xlabel("SNR (dB)"); ax.set_ylabel("BER"); ax.grid(True, which="both", alpha=.3)
    axs[0, 0].legend(fontsize=8); fig.suptitle(title); fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130); plt.close(fig)

# %% [markdown]
# ## 9. Experiment 1 - BER vs SNR on BCH1 / KAU1 / KAU2, BPSK and QPSK (paper Fig. 7, Table VIII)
# Run under both protocols. "paper" reproduces the paper's set-up; "strict" measures true generalisation.

# %%
lay = Layout(CFG["N_FFT"], CFG["N_ACTIVE"], CFG["N_PILOT"])
RES = {p: {} for p in CFG["PROTOCOLS"]}
ABL = {p: {} for p in CFG["PROTOCOLS"]}
KEEP = {}
for protocol in CFG["PROTOCOLS"]:
    for ch in CFG["CHANNELS"]:
        h = load_tvir(ch, channel_files(ch)[CFG["MAIN_FILE"] - 1])
        if CFG["SMOKE"]: h = h[::3]
        for mod in CFG["MODS"]:
            tag = f"{protocol}|{ch}-{mod}"
            dtr, dva, dte = make_splits(h, protocol, CFG["N_ITER"], lay, mod, ch, tag)
            out = run_models(dtr, dva, dte, lay, mod, tag)
            del dtr, dva
            RES[protocol][f"{ch}-{mod}"] = out["res"]; ABL[protocol][f"{ch}-{mod}"] = out["ablation"]
            KEEP[tag] = {k: out[k] for k in ("hists", "dte", "ests")}
            print("   BER@20dB: " + ", ".join(f"{k}={fmt(v['BER'][20])}" for k, v in out["res"].items()))
            del out
            if DEV.type == "cuda": torch.cuda.empty_cache()
            json.dump(dict(results=RES, ablation=ABL), open(os.path.join(OUT, "exp1_results.json"), "w"), indent=1)

for protocol in CFG["PROTOCOLS"]:
    plot_ber_grid(RES[protocol], f"fig7_ber_vs_snr_{protocol}.png",
                  f"BER vs SNR (cf. paper Fig. 7) - protocol: {protocol}")

# %% [markdown]
# ### Comparison with the paper's Fig. 7 (values read off the published curves) and Table VIII

# %%
# BER read off the paper's Fig. 7 at SNR = -10, -5, 0, 5, 10, 15, 20 dB (approximate, log-scale reading)
PAPER_FIG7 = {
 ("BCH1", "BPSK"): {"LS": [.45, .30, .20, .10, .055, .035, .025], "MMSE": [.50, .48, .25, .09, .023, .016, .015],
                    "FC-NN": [.12, .07, .035, .015, .0065, .0027, .0012], "DenseNet": [.20, .09, .033, .010, .0028, .00085, .00033]},
 ("KAU1", "BPSK"): {"LS": [.45, .38, .25, .15, .09, .06, .05], "MMSE": [.40, .33, .20, .11, .05, .03, .018],
                    "FC-NN": [.18, .13, .07, .037, .019, .0095, .0048], "DenseNet": [.25, .15, .07, .026, .0095, .0035, .0015]},
 ("KAU2", "BPSK"): {"LS": [.45, .40, .32, .21, .15, .12, .11], "MMSE": [.42, .37, .30, .19, .12, .085, .07],
                    "FC-NN": [.20, .14, .08, .045, .025, .013, .0075], "DenseNet": [.24, .14, .06, .022, .0078, .0028, .0011]},
 ("BCH1", "QPSK"): {"LS": [.37, .33, .22, .15, .09, .05, .03], "MMSE": [.45, .37, .25, .14, .065, .03, .018],
                    "FC-NN": [.19, .12, .065, .032, .014, .006, .0028], "DenseNet": [.26, .15, .065, .021, .0062, .0019, .00075]},
 ("KAU1", "QPSK"): {"LS": [.44, .38, .30, .22, .16, .11, .08], "MMSE": [.46, .38, .30, .20, .12, .07, .052],
                    "FC-NN": [.25, .19, .12, .07, .038, .019, .0098], "DenseNet": [.33, .22, .12, .05, .019, .007, .0031]},
 ("KAU2", "QPSK"): {"LS": [.45, .40, .33, .25, .19, .16, .145], "MMSE": [.45, .39, .31, .20, .11, .07, .053],
                    "FC-NN": [.27, .20, .13, .08, .047, .027, .016], "DenseNet": [.33, .23, .13, .06, .026, .012, .007]},
}
PAPER_T8 = {"BPSK": {"LS": [.0401, .0800, .0101], "MMSE": [.0301, .0800, .1001], "FC-NN": [.0010, .0070, .0091], "DenseNet": [.0006, .0040, .0011]},
            "QPSK": {"LS": [.0100, .1010, .3020], "MMSE": [.0401, .0902, .2010], "FC-NN": [.0052, .0101, .0401], "DenseNet": [.0011, .0050, .0080]}}

rows = []
for protocol in CFG["PROTOCOLS"]:
    for (ch, mod), pv in PAPER_FIG7.items():
        r = RES[protocol].get(f"{ch}-{mod}")
        if r is None: continue
        for meth in METHODS:
            if meth not in r: continue
            for k, s in enumerate(CFG["SNRS"]):
                rows.append(dict(protocol=protocol, channel=ch, mod=mod, method=meth, snr=s,
                                 paper=(pv[meth][k] if meth in pv else ""), ours=r[meth]["BER"].get(s)))
with open(os.path.join(OUT, "table_fig7_paper_vs_ours.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

with open(os.path.join(OUT, "table_metrics.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["protocol", "case", "method"] + [f"BER@{s}dB" for s in CFG["SNRS"]] + ["BER_avg", "MSE(re/im)", "R2", "ExplainedVar"])
    for protocol in CFG["PROTOCOLS"]:
        for tag, r in RES[protocol].items():
            for meth, v in list(r.items()) + list(ABL[protocol][tag].items()):
                w.writerow([protocol, tag, meth] + [v["BER"].get(s) for s in CFG["SNRS"]] + [v["BER_avg"], v["MSE_all"], v["R2"], v["ExplainedVar"]])

for protocol in CFG["PROTOCOLS"]:
    print(f"\n===== protocol: {protocol} =====")
    print(f"{'case':10s} {'method':34s} " + " ".join(f"{s:>8d}" for s in CFG["SNRS"]) + f" {'MSE':>7s} {'R2':>6s}")
    for tag, r in RES[protocol].items():
        ch, mod = tag.split("-")
        for meth, v in list(r.items()) + list(ABL[protocol][tag].items()):
            print(f"{tag:10s} {meth:34s} " + " ".join(f"{fmt(v['BER'][s]):>8s}" for s in CFG["SNRS"]) + f" {v['MSE_all']:7.4f} {v['R2']:6.3f}")
            pv = PAPER_FIG7.get((ch, mod), {}).get(meth)
            if pv: print(f"{'':10s} {'  paper Fig.7':34s} " + " ".join(f"{fmt(x):>8s}" for x in pv))

# %% [markdown]
# ### Improvement: BER reduction of DA-DenseNet vs the paper's DenseNet (same data, same test set)

# %%
imp = []
for protocol in CFG["PROTOCOLS"]:
    for tag, r in RES[protocol].items():
        for s in CFG["SNRS"]:
            a, b = r["DenseNet"]["BER"][s], r[OURS]["BER"][s]
            imp.append(dict(protocol=protocol, case=tag, snr=s, DenseNet=a, DA_DenseNet=b,
                            BER_reduction_pct=100 * (a - b) / a if a > 0 else 0.0))
        a, b = r["DenseNet"]["MSE_all"], r[OURS]["MSE_all"]
        imp.append(dict(protocol=protocol, case=tag, snr="MSE(all)", DenseNet=a, DA_DenseNet=b, BER_reduction_pct=100 * (a - b) / a))
with open(os.path.join(OUT, "table_improvement.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(imp[0].keys())); w.writeheader(); w.writerows(imp)
for protocol in CFG["PROTOCOLS"]:
    print(f"\n-- {protocol}: BER reduction of DA-DenseNet vs DenseNet (positive = better)")
    for tag, r in RES[protocol].items():
        print(f"{tag:10s} " + " ".join(f"{s}dB:{100*(r['DenseNet']['BER'][s]-r[OURS]['BER'][s])/max(r['DenseNet']['BER'][s],1e-12):+5.0f}%" for s in CFG["SNRS"])
              + f" | MSE {r['DenseNet']['MSE_all']:.4f} -> {r[OURS]['MSE_all']:.4f}")

# %% [markdown]
# ### Training curves (Fig. 4), amplitude/phase error (Fig. 6), TVIR estimate (Fig. 5)

# %%
P0 = CFG["PROTOCOLS"][0]
fig, axs = plt.subplots(1, len(CFG["CHANNELS"]), figsize=(5 * len(CFG["CHANNELS"]), 3.5), squeeze=False)
for j, ch in enumerate(CFG["CHANNELS"]):
    k = f"{P0}|{ch}-{CFG['MODS'][0]}"
    if k not in KEEP: continue
    for name, hst in KEEP[k]["hists"].items():
        axs[0, j].plot(hst["it"], hst["val"], label=f"{name} (val)", color=STY[name][0])
        axs[0, j].plot(hst["it"], hst["train"], ls=":", color=STY[name][0])
    axs[0, j].set_yscale("log"); axs[0, j].set_title(f"MSE loss - {k}"); axs[0, j].set_xlabel("iteration"); axs[0, j].grid(alpha=.3)
axs[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_training_loss.png"), dpi=130); plt.close(fig)

fig, axs = plt.subplots(2, len(CFG["CHANNELS"]), figsize=(5 * len(CFG["CHANNELS"]), 6), squeeze=False)
for j, ch in enumerate(CFG["CHANNELS"]):
    k = f"{P0}|{ch}-{CFG['MODS'][0]}"
    if k not in KEEP: continue
    dte, ests = KEEP[k]["dte"], KEEP[k]["ests"]
    m = dte["snr"] == 10
    for name in ["LS", "MMSE", "FC-NN", "DenseNet", OURS]:
        Hh, H = ests[name][m], dte["H"][m]
        axs[0, j].plot(np.mean(np.abs(np.abs(Hh) - np.abs(H)), 0)[:100], color=STY[name][0], lw=.9, label=name)
        axs[1, j].plot(np.mean(np.abs(np.angle(Hh * H.conj())), 0)[:100], color=STY[name][0], lw=.9, label=name)
    axs[0, j].set_title(f"{ch}: amplitude error @10 dB"); axs[1, j].set_title(f"{ch}: phase error (rad) @10 dB")
    axs[1, j].set_xlabel("subcarrier index")
axs[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig6_amp_phase_error.png"), dpi=130); plt.close(fig)

fig, axs = plt.subplots(3, len(CFG["CHANNELS"]), figsize=(5 * len(CFG["CHANNELS"]), 9), squeeze=False)
for j, ch in enumerate(CFG["CHANNELS"]):
    k = f"{P0}|{ch}-{CFG['MODS'][0]}"
    if k not in KEEP: continue
    dte, ests = KEEP[k]["dte"], KEEP[k]["ests"]
    m = np.where(dte["snr"] == 20)[0]
    m = m[np.argsort(dte["snap"][m], kind="stable")]
    _, first = np.unique(dte["snap"][m], return_index=True); m = m[first]
    for i, (name, Hh) in enumerate([("Actual", dte["H"]), ("DenseNet", ests["DenseNet"]), (OURS, ests[OURS])]):
        img = np.abs(np.fft.ifft(Hh[m], axis=1))[:, :256]
        axs[i, j].imshow(20 * np.log10(img.T / img.max() + 1e-5), aspect="auto", origin="lower", vmin=-40, vmax=0, cmap="jet")
        axs[i, j].set_title(f"{ch}: {name} TVIR (dB)"); axs[i, j].set_ylabel("delay bin"); axs[i, j].set_xlabel("test snapshot")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_tvir.png"), dpi=110); plt.close(fig)
del KEEP

# %% [markdown]
# ## 10. Experiment 2 - impact of the number of pilots (paper Fig. 8)

# %%
PILOT_RES = {}
if CFG["RUN_PILOT_SWEEP"]:
    ch, mod = CFG["PILOT_SWEEP_CH"], CFG["PILOT_SWEEP_MOD"]
    h = load_tvir(ch, channel_files(ch)[CFG["MAIN_FILE"] - 1])
    if CFG["SMOKE"]: h = h[::3]
    for protocol in CFG["PROTOCOLS"]:
        PILOT_RES[protocol] = {}
        for npil in CFG["PILOT_SWEEP"]:
            if npil == CFG["N_PILOT"] and f"{ch}-{mod}" in RES[protocol]:
                PILOT_RES[protocol][npil] = RES[protocol][f"{ch}-{mod}"]; continue
            lay_p = Layout(CFG["N_FFT"], CFG["N_ACTIVE"], npil)
            tag = f"{protocol}|{ch}-{mod}-P{npil}"
            PILOT_RES[protocol][npil] = run_models(*make_splits(h, protocol, CFG["N_ITER"], lay_p, mod, ch, tag), lay_p, mod, tag)["res"]
    json.dump({p: {str(k): v for k, v in r.items()} for p, r in PILOT_RES.items()}, open(os.path.join(OUT, "exp2_pilots.json"), "w"), indent=1)
    fig, axs = plt.subplots(1, len(PILOT_RES), figsize=(6 * len(PILOT_RES), 4), squeeze=False)
    for j, (protocol, rr) in enumerate(PILOT_RES.items()):
        npils = sorted(rr)
        for name in METHODS:
            axs[0, j].plot(npils, [rr[n][name]["BER_avg"] for n in npils], color=STY[name][0], marker=STY[name][1] or ".",
                           ls="--" if name == "Perfect CSI" else "-", label=name)
        axs[0, j].set_xlabel("number of pilots"); axs[0, j].set_ylabel("BER (averaged over SNR)")
        axs[0, j].set_title(f"{ch} {mod} - protocol: {protocol}"); axs[0, j].grid(alpha=.3)
    axs[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig8_pilots.png"), dpi=130); plt.close(fig)
    for protocol, rr in PILOT_RES.items():
        for npil in sorted(rr):
            print(f"{protocol} pilots={npil}: " + ", ".join(f"{k}={fmt(v['BER_avg'])}" for k, v in rr[npil].items()))

# %% [markdown]
# ## 11. Experiment 3 - robustness on unseen channel realisations (paper Sec. IV-E, Fig. 9)
# 50 % of the TVIRs of each channel (BCH1: 2 of 4, KAU1/KAU2: 8 of 16 hydrophones) are used for training,
# the other 50 % are never seen. The "training data" curve uses new noise/data on the training channels.

# %%
UNSEEN = {}
if CFG["RUN_UNSEEN"]:
    mod = CFG["UNSEEN_MOD"]
    for ch in CFG["CHANNELS"]:
        fl = channel_files(ch); half = len(fl) // 2
        htr = np.concatenate([load_tvir(ch, f) for f in fl[:half]])
        hte = np.concatenate([load_tvir(ch, f) for f in fl[half:]])
        if CFG["SMOKE"]: htr, hte = htr[::8], hte[::8]
        rng = np.random.default_rng(CFG["SEED"]); idx = rng.permutation(len(htr)); nva = int(0.1 * len(idx))
        nit, tag = CFG["UNSEEN_N_ITER"], f"unseen|{ch}-{mod}"
        dtr = build_set(htr, np.sort(idx[nva:]), nit, CFG["SNRS"], lay, mod, zlib.crc32(f"{tag}-1".encode()), ch)
        dva = build_set(htr, np.sort(idx[:nva]), nit, CFG["SNRS"], lay, mod, zlib.crc32(f"{tag}-2".encode()), ch)
        dte = build_set(hte, np.arange(len(hte)), nit, CFG["SNRS"], lay, mod, zlib.crc32(f"{tag}-3".encode()), ch)
        out = run_models(dtr, dva, dte, lay, mod, tag)
        sub = np.sort(idx[nva:])[:: max(1, (len(idx) - nva) // max(1, len(hte)))]
        dseen = build_set(htr, sub, nit, CFG["SNRS"], lay, mod, zlib.crc32(f"{tag}-4".encode()), ch)
        UNSEEN[ch] = dict(unseen=out["res"], seen=evaluate(dseen, estimate_all(out, dseen, lay, mod), lay, mod))
        del dtr, dva, dte, dseen, out
    json.dump(UNSEEN, open(os.path.join(OUT, "exp3_unseen.json"), "w"), indent=1)
    fig, axs = plt.subplots(1, len(UNSEEN), figsize=(5 * len(UNSEEN), 4), squeeze=False)
    for j, (ch, r) in enumerate(UNSEEN.items()):
        for name in ["DenseNet", OURS]:
            for part, ls_ in [("seen", "-"), ("unseen", "--")]:
                v = r[part][name]["BER"]; s = sorted(v)
                axs[0, j].semilogy(s, [max(v[k], 1e-6) for k in s], ls=ls_, color=STY[name][0], marker=STY[name][1],
                                   label=f"{name} - {'training' if part == 'seen' else 'unseen'} channels")
        axs[0, j].set_title(f"{ch} {mod}: training vs unseen"); axs[0, j].set_xlabel("SNR (dB)"); axs[0, j].grid(True, which="both", alpha=.3)
    axs[0, 0].set_ylabel("BER"); axs[0, 0].legend(fontsize=6); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig9_unseen.png"), dpi=130); plt.close(fig)
    for ch, r in UNSEEN.items():
        print(f"{ch}: " + " | ".join(f"{k}: seen {fmt(r['seen'][k]['BER'][10])} / unseen {fmt(r['unseen'][k]['BER'][10])} @10dB" for k in ["LS", "MMSE", "DenseNet", OURS]))

# %% [markdown]
# ## 12. Complexity (Tables VI/VII): parameters and inference time per OFDM symbol

# %%
cx = []
for name, m, cin in [("FC-NN", FCNN(lay.n_act), 4), ("DenseNet", PaperDenseNet(lay.n_act), 4), (OURS, DADenseNet(), 8)]:
    m = m.to(DEV).eval(); x = torch.randn(256, cin, lay.n_act, device=DEV)
    with torch.no_grad():
        for _ in range(3): m(x)
        if DEV.type == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10): m(x)
        if DEV.type == "cuda": torch.cuda.synchronize()
    cx.append(dict(model=name, params=nparams(m), us_per_symbol=round((time.time() - t0) / 2560 * 1e6, 2)))
print(cx, "\n(DA-DenseNet additionally applies two 1024-point linear filters per symbol in its front end)")
json.dump(cx, open(os.path.join(OUT, "table_complexity.json"), "w"), indent=1)
json.dump(CFG, open(os.path.join(OUT, "config_used.json"), "w"), indent=1)
print("All results written to", OUT)
