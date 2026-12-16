# DenseNet-based channel estimation for underwater acoustic OFDM: reproduction and improvement

This repository reimplements and critically evaluates the paper below on the real WATERMARK channels. It also proposes and tests an improved estimator, **DA-DenseNet**.

> J. Liu, M. Adil, L. Ma, S. Mazhar, G. Qiao, "DenseNet-Based Robust Channel Estimation in OFDM for Improving Underwater Acoustic Communication," *IEEE Journal of Oceanic Engineering*, vol. 50, no. 2, pp. 1518–1537, 2025. doi:10.1109/JOE.2024.3510929

The authors did not release code; their models were built in MATLAB. Everything here was written from scratch in Python/PyTorch, following the paper's equations, Tables II–IV and Algorithm 1. All experiments were run on a Kaggle T4 GPU, and the outputs in `results/` come from that run.

## Contents

1. [Repository layout](#repository-layout)
2. [How to run](#how-to-run)
3. [What was implemented](#what-was-implemented)
4. [Reproduction: how close are we to the paper?](#reproduction-how-close-are-we-to-the-paper)
5. [Proposed improvement: DA-DenseNet](#proposed-improvement-da-densenet)
6. [Results of the improvement](#results-of-the-improvement)
7. [Assumptions](#assumptions)
8. [Limitations](#limitations)

## Repository layout

```
DenseNet-UWA-OFDM-Channel-Estimation/
├── README.md
├── requirements.txt
├── notebooks/
│   └── uwa_densenet_kaggle.ipynb   # full pipeline, executed on Kaggle (outputs included)
├── src/
│   ├── uwa_densenet.py             # same code as a plain script (cells marked with "# %%")
│   └── make_notebook.py            # turns the script into the notebook
├── data/
│   └── README.md                   # how to obtain the WATERMARK channels (not redistributed)
└── results/
    ├── figures/                    # Fig. 4–9 equivalents
    ├── tables/                     # CSV tables (all metrics, paper vs ours, improvement)
    └── raw/                        # JSON with every number, plus the configuration used
```

## How to run

**On Kaggle (recommended; about 2 h on a T4 GPU)**
1. Download the channel files (see [`data/README.md`](data/README.md)). Zip the `BCH1`, `KAU1` and `KAU2` folders and upload the zip as a private Kaggle Dataset.
2. Import `notebooks/uwa_densenet_kaggle.ipynb`, attach the dataset (**Add Input**) and select a **GPU** accelerator.
3. Click **Run All**. Results are written to `/kaggle/working/results/`.

**Locally**

```bash
pip install -r requirements.txt
python src/uwa_densenet.py      # finds the .mat files automatically under the working directory
```

All settings are in the `CFG` dictionary at the top of the code. Setting `SMOKE=True` runs a fast functional test in a few minutes. `PROTOCOLS=["paper"]` halves the run time.

## What was implemented

| Component | Paper reference | Implementation |
|---|---|---|
| UWA-OFDM link | Eqs. 1–6, Table III | 4096-point FFT, 1024 active subcarriers, 256 comb pilots, CP 256, BPSK and QPSK, SNR −10 to 20 dB |
| Channels | Sec. IV-A, Table IV | Measured WATERMARK TVIRs: BCH1 (4 hydrophones × 582 snapshots), KAU1 and KAU2 (16 × 258 each) |
| LS estimator | Eqs. 15–20 | Pilot LS + linear interpolation |
| LMMSE estimator | Eqs. 21–31 | Channel correlation from training channels, true noise variance |
| FC-NN baseline | Sec. IV-B-3 | Dense 64 → dropout 0.1 → dense 1024 → ReLU → output |
| DenseNet | Sec. III-B, Alg. 1, Eqs. 7–13 | 2 dense blocks (3×3 conv, 32 filters, ReLU) + average-pooling transitions + FC output |
| Training | Table II | Adam, lr 1e-3, batch 128, ≤120 epochs, validation every 30 iterations, early stopping (patience 5) |
| Experiment 1 | Fig. 7, Table VIII, Sec. IV-D-1 | BER vs SNR, 3 channels × 2 modulations; MSE, R², explained variance |
| Experiment 2 | Fig. 8 | 16 / 32 / 256 pilots |
| Experiment 3 | Fig. 9, Sec. IV-E | Train on 50% of hydrophones, test on the unseen 50% |
| Complexity | Tables VI–VII | Parameter count and inference time per OFDM symbol |

**Two evaluation protocols.** The paper splits its 5820 samples (582 snapshots × 10 noise realisations) randomly 75/25. With that split, the same channel snapshot appears in both the training and the test set, only with different noise. Every experiment is therefore run twice:

- **`paper`** uses the paper's random sample-level split, to reproduce its setting.
- **`strict`** splits by channel snapshot, so the test channels are never seen during training. This measures real generalisation.

## Reproduction: how close are we to the paper?

### The link simulation matches the paper

LS and LMMSE involve no learning, so they test whether our simulation matches the authors'. The LS curves match the paper's Fig. 7 closely: on KAU1 and KAU2 our LS BER is within about 0–25 % of the paper's at most SNRs, and on BCH1 it matches up to 0 dB. Our LMMSE is somewhat better than the paper's at high SNR, because here it is given exact channel statistics.

BER at selected SNRs, read off the paper's Fig. 7 versus our result (BPSK, `paper` protocol; format: **paper / ours**):

| Channel | Method | −10 dB | 0 dB | 10 dB | 20 dB |
|---|---|---|---|---|---|
| BCH1 | LS | 0.45 / 0.445 | 0.20 / 0.216 | 0.055 / 0.035 | 0.025 / 0.0062 |
| BCH1 | LMMSE | 0.50 / 0.355 | 0.25 / 0.144 | 0.023 / 0.021 | 0.015 / 0.0024 |
| BCH1 | FC-NN | 0.12 / 0.356 | 0.035 / 0.142 | 0.0065 / 0.021 | 0.0012 / 0.0036 |
| BCH1 | DenseNet | 0.20 / 0.358 | 0.033 / 0.144 | 0.0028 / 0.022 | 0.00033 / 0.0039 |
| BCH1 | *Perfect CSI (ours)* | – / 0.346 | – / 0.137 | – / 0.018 | – / 0.0014 |
| KAU1 | LS | 0.45 / 0.454 | 0.25 / 0.265 | 0.09 / 0.091 | 0.05 / 0.059 |
| KAU1 | LMMSE | 0.40 / 0.386 | 0.20 / 0.183 | 0.05 / 0.038 | 0.018 / 0.0065 |
| KAU1 | FC-NN | 0.18 / 0.382 | 0.07 / 0.159 | 0.019 / 0.032 | 0.0048 / 0.010 |
| KAU1 | DenseNet | 0.25 / 0.405 | 0.07 / 0.179 | 0.0095 / 0.038 | 0.0015 / 0.014 |
| KAU1 | *Perfect CSI (ours)* | – / 0.350 | – / 0.148 | – / 0.024 | – / 0.0025 |
| KAU2 | LS | 0.45 / 0.465 | 0.32 / 0.321 | 0.15 / 0.188 | 0.11 / 0.159 |
| KAU2 | LMMSE | 0.42 / 0.403 | 0.30 / 0.211 | 0.12 / 0.056 | 0.07 / 0.012 |
| KAU2 | FC-NN | 0.20 / 0.396 | 0.08 / 0.174 | 0.025 / 0.044 | 0.0075 / 0.020 |
| KAU2 | DenseNet | 0.24 / 0.426 | 0.06 / 0.207 | 0.0078 / 0.053 | 0.0011 / 0.022 |
| KAU2 | *Perfect CSI (ours)* | – / 0.352 | – / 0.156 | – / 0.028 | – / 0.0033 |

The full per-SNR comparison for all six panels of Fig. 7 is in `results/tables/table_fig7_paper_vs_ours.csv`.

### The paper's neural-network results could not be reproduced

Averaged over SNR, our FC-NN BER is about 2× and our DenseNet BER about 4× higher (worse) than the paper's. At 20 dB the DenseNet gap widens to 8–20×. LS, by contrast, averages out at the same level as the paper's (ratio 1.0). Three observations suggest that the gap lies in the paper's reported numbers rather than in this implementation.

1. **The paper's results break a physical bound.** The "Perfect CSI" rows above use the exact channel, which is the best any estimator can do with the zero-forcing equaliser of Eq. 14. At −10 dB, the paper's DenseNet (0.20–0.33) and FC-NN (0.12–0.27) beat perfect CSI (0.35–0.39) in all six cases. At 20 dB, the paper's DenseNet beats it in five of six cases (e.g. 0.00033 vs 0.0014 on BCH1-BPSK). Our LS curves match the paper's, so the link is the same, and these points cannot be reached under the system the paper describes.
2. **The paper's data split leaks test channels into training.** Under the `strict` protocol, every pilot-based estimator on KAU levels off near BER ≈ 0.1. The KAU impulse responses are about 2000 taps long, longer than the 1024 taps that pilots on every 4th subcarrier can resolve. The paper's DenseNet BER of about 0.001 on KAU2 is only plausible if test channels were seen in training.
3. **In our reproduction, DenseNet is not better than FC-NN.** For example, on KAU2-QPSK at 20 dB DenseNet gets 0.058 against FC-NN's 0.035. The paper reports the opposite ranking. Our DenseNet's channel-estimation fit (MSE 0.153, R² 0.923 on BCH1-BPSK) is, however, reasonably close to the paper's reported MSE ≈ 0.10 and R² ≈ 0.97.

## Proposed improvement: DA-DenseNet

The paper itself points out two weaknesses: poor performance at low SNR, and a drop on the harder KAU channels and unseen data. Behind both is a structural limitation. The DenseNet uses only the 256 pilots, has no notion of the noise level, and regresses all 2048 outputs from scratch through an 8.5-million-parameter fully connected layer. On KAU, *any* estimator that uses pilots alone hits the resolution floor described above.

**DA-DenseNet** (data-aided, noise-aware, model-driven residual DenseNet) keeps the paper's premise: no SNR or channel statistics are supplied at run time. It adds four steps.

1. **Blind noise estimation.** The noise power is measured on the empty out-of-band FFT bins. This matched the true noise level almost exactly, so the receiver needs no prior SNR knowledge.
2. **Learned-correlation LMMSE.** The first estimate H₀ is an LMMSE filter whose channel correlation is learned from the training data. It acts as a linear layer with a closed-form solution.
3. **Data-aided refinement.** Tentative symbol decisions turn the 768 data subcarriers into "virtual pilots". These are smoothed with the learned correlation to give H₁. This is what breaks the pilot-spacing floor.
4. **Residual 1-D DenseNet.** A small network (BatchNorm–ReLU–dilated convolution, two dense blocks with dense concatenation) sees H₀, H₁, the received symbols, the pilot mask and the noise level. It learns only the correction to H₁, for example where decisions are unreliable in deep fades.

| Model | Parameters | Inference time per OFDM symbol (T4) |
|---|---|---|
| FC-NN | 2.43 M | 2.8 µs |
| DenseNet (paper) | 8.53 M | 55 µs |
| **DA-DenseNet (ours)** | **0.019 M** | 108 µs (+ two 1024-point linear filters) |

## Results of the improvement

All comparisons use the same data and the same test set.

**BER at 20 dB, paper's DenseNet → DA-DenseNet**

| Case | `paper` protocol | `strict` protocol |
|---|---|---|
| BCH1-BPSK | 0.0039 → **0.0022** (−45%) | 0.0041 → **0.0027** (−34%) |
| BCH1-QPSK | 0.0104 → **0.0047** (−55%) | 0.0136 → **0.0064** (−53%) |
| KAU1-BPSK | 0.0136 → **0.0042** (−69%) | 0.0639 → **0.0314** (−51%) |
| KAU1-QPSK | 0.0326 → **0.0086** (−74%) | 0.1142 → **0.0550** (−52%) |
| KAU2-BPSK | 0.0223 → **0.0056** (−75%) | 0.1237 → **0.0993** (−20%) |
| KAU2-QPSK | 0.0582 → **0.0123** (−79%) | 0.1760 → **0.1577** (−10%) |

DA-DenseNet has lower BER than the paper's DenseNet in all 12 cases, at every SNR. The gain grows with SNR: it is 1–10% at −10 to 0 dB, 5–37% at 10 dB, and 10–79% at 20 dB. Channel-estimation error falls by 33–51% in MSE, and R² rises in every case: from 0.92 to 0.95 on BCH1-BPSK, and from 0.48 to 0.68 on strict KAU2-BPSK.

**Generalisation to unseen hydrophones** (Experiment 3, BPSK, BER at 20 dB)

| Channel | LMMSE | FC-NN | DenseNet | DA-DenseNet |
|---|---|---|---|---|
| BCH1 | 0.042 | 0.099 | 0.097 | **0.038** |
| KAU1 | 0.078 | 0.282 | 0.215 | **0.060** |
| KAU2 | 0.103 | 0.319 | 0.222 | **0.033** |

On channels never seen in training, the paper's DenseNet falls behind plain LMMSE, while DA-DenseNet is the best method on all three channels.

**Pilot density** (Experiment 2, BCH1-BPSK, BER at 20 dB, `paper` protocol): DenseNet → DA-DenseNet is 0.0038 → 0.0034 with 16 pilots, 0.0037 → 0.0029 with 32, and 0.0039 → 0.0022 with 256.

**Ablation.** `results/tables/table_metrics.csv` also lists the non-learned front end on its own. Most of the BER gain comes from the data-aided step (DD-LMMSE), while the residual DenseNet mainly reduces the channel-estimation error: its MSE is 22–82% lower than that of the data-aided front end alone, and 12–27% lower than that of the learned LMMSE.

**Where it is not the best.** FC-NN slightly outperforms DA-DenseNet on strict KAU2-QPSK at 20 dB (0.153 vs 0.158). It also does so on a few `paper`-protocol KAU points at 10 dB, and its R² is marginally higher on KAU1-QPSK and KAU2-QPSK under the `paper` protocol.

### Figures

| | |
|---|---|
| ![BER vs SNR, paper protocol](results/figures/fig7_ber_vs_snr_paper.png) | ![BER vs SNR, strict protocol](results/figures/fig7_ber_vs_snr_strict.png) |
| BER vs SNR, `paper` protocol (cf. paper Fig. 7) | BER vs SNR, `strict` protocol |
| ![Unseen channels](results/figures/fig9_unseen.png) | ![Pilots](results/figures/fig8_pilots.png) |
| Training vs unseen hydrophones (cf. Fig. 9) | Effect of pilot count (cf. Fig. 8; BER averaged over SNR) |

Further figures: training curves (`fig4_training_loss.png`), estimated vs true TVIR (`fig5_tvir.png`) and amplitude/phase error per subcarrier (`fig6_amp_phase_error.png`).

## Assumptions

The paper leaves several details unstated. Each choice below is a field of `CFG` and can be changed.

- **Channel realisations.** Each TVIR snapshot is used as one block-static channel, with 10 data/noise realisations per snapshot. This reproduces the paper's input shapes (582 × 4096 × 10 for BCH, 258 × 4096 × 10 for KAU).
- **Sample rate.** The baseband sample rate is 20 kHz for BCH1 and 16 kHz for KAU, which gives exactly the paper's subcarrier spacings of 4.88 Hz and 3.90 Hz. KAU impulse responses are resampled from 8 kHz.
- **Synchronisation and normalisation.** The receiver synchronises to the first arrival within 10 dB of the strongest path. Each channel file is normalised to unit mean energy.
- **Convolution.** Circular convolution, i.e. no inter-symbol interference, as stated in Eq. 3. Taps beyond the CP hold 6% of the channel energy for BCH1 and 31–37% for KAU, and `CONV="linear"` simulates the resulting ISI.
- **SNR definition.** SNR is defined per active subcarrier. This definition reproduces the paper's LS and LMMSE curves.
- **DenseNet input.** The input is a 4 × 1024 array (real and imaginary parts of the received symbols and of the pilot symbols). One network is trained across all SNRs, with no SNR input.
- **Early stopping.** Early stopping follows MATLAB semantics (validation every 30 iterations, patience 5), and the best weights are restored.

## Limitations

- The paper's exact simulation code is unavailable, so remaining differences may also come from unstated details. The baselines matching the paper suggests the core setup is the same.
- The improvement's gain is small at very low SNR (−10 to 0 dB), where tentative decisions are unreliable.
- Inter-symbol interference and Doppler within a symbol are not modelled by default, following the paper. `CONV="linear"` adds ISI.
- Results come from one training seed. GPU non-determinism changes individual BER values by a few percent between runs, but no ranking changed between our two full runs.

## Data and acknowledgement

The channel data come from the WATERMARK benchmark: P. van Walree, F.-X. Socheleau, R. Otnes, T. Jenserud, "The Watermark Benchmark for Underwater Acoustic Modulation Schemes," *IEEE J. Oceanic Eng.*, 42(4), 2017. They are available from FFI (https://www.ffi.no/en/research/watermark) and are not redistributed here.
