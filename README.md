# Motor imagery BCI: cross-session, cross-subject and simulated real-time decoding

An end-to-end motor imagery brain–computer interface (BCI) pipeline for left- vs right-hand imagery, built on two public EEG datasets. It covers offline decoding, transfer across days and people, unsupervised Riemannian adaptation, control analyses for non-neural confounds, and simulated real-time decoding streamed through Lab Streaming Layer (LSL).

**Author:** Tanvir Hasib (Multimedia University, Malaysia)

## Key results

- **Cross-session decoding (BNCI2014-001, 9 subjects, train on day 1, test on day 2):** 80.2% mean accuracy with Riemannian tangent-space classification, against 77.5% for EEGNet and 77.1% for CSP+LDA. No pairwise difference survived Holm correction.
- **Unsupervised re-centering:** re-centering each session or person on its own mean covariance, without labels, improved accuracy across days (+1.8 to +2.6 points from 24 unlabelled trials, 6–7 of 9 subjects) and across people (+3.4 to +4.7 points for tangent-space decoding from 10 unlabelled trials, Holm-corrected p < 0.01 on every montage, 105 subjects).
- **A confound caught by control analyses:** on PhysioNet EEGMMIDB, EEGNet's cross-subject accuracy (73%) could be reproduced from six frontal channels alone (71%). Restricting the input to 8–30 Hz removed this (52% from frontal channels) while sensorimotor montages kept 62–65%. The left/right target cue most likely evoked eye movements, a low-frequency signal the network exploited. Tangent-space decoding at 8–30 Hz was largely unaffected.
- **Simulated real-time BCI:** causal filtering and decoding every 100 ms with online re-centering reached 80–82% at the standard decision point. Processing took 2.2 ms per 100 ms packet, and end-to-end latency through a real LSL outlet/inlet was 3.6 ms (median).

## Datasets

| Dataset | Subjects | Channels | Rate | Task used | Cue |
|---|---|---|---|---|---|
| [BNCI2014-001](https://www.bnci-horizon-2020.eu/database/data-sets) (BCI Competition IV 2a; Tangermann et al., 2012) | 9, two sessions on different days | 22 EEG + 3 EOG | 250 Hz | left vs right hand imagery, 144 trials per session | central arrow |
| [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk et al., 2004; Goldberger et al., 2000) | 109 (105 after excluding 88, 92, 100, 104) | 64 EEG | 160 Hz | imagined left vs right fist, runs 4, 8, 12 (~45 trials) | target on left or right of screen |

The data are not included in this repository. BNCI2014-001 is distributed under CC BY-ND 4.0; EEGMMIDB is available from PhysioNet (DOI [10.13026/C28G6P](https://doi.org/10.13026/C28G6P)). Download both from their sources.

## Methods

| Pipeline | Input | Model |
|---|---|---|
| CSP+LDA | 8–30 Hz, 0.5–2.5 s after cue | 6 common spatial pattern log-variance features → linear discriminant analysis |
| MDM | 8–30 Hz, 0.5–2.5 s | OAS covariance → minimum distance to Riemannian mean (Barachant et al., 2012) |
| TS+LR | 8–30 Hz, 0.5–2.5 s | OAS covariance → Riemannian tangent space → logistic regression |
| EEGNet-8,2 | 4–40 Hz (and 8–30 Hz as a control), 0.5–2.5 s | Lawhern et al. (2018), implemented directly in PyTorch with max-norm constraints |

- **Re-centering:** each session or subject is whitened by its own Riemannian mean covariance, X̃ = M^(−1/2) X (Zanini et al., 2018; signal-space form as in He & Wu, 2020). No target labels are used.
- **Statistics:** binomial chance bounds per subject (Combrisson & Jerbi, 2015), Wilcoxon signed-rank tests across subjects with Holm correction. With 9 BNCI subjects, comparisons are treated as descriptive.
- **No tuning on test data:** all hyperparameters were fixed in advance. The BNCI day-2 session was used only for final evaluation.

## Results

### 1. Data check and event-related desynchronisation (`01_data_check_and_erd.ipynb`)

All 18 BNCI sessions contain 72 left and 72 right trials. The grand-average ERD (band-pass + Hilbert envelope, Pfurtscheller & Lopes da Silva, 1999) shows the expected contralateral mu/beta desynchronisation, strongest at C3 for right-hand imagery.

![Grand-average ERD](figures/erd_grand_average.png)

### 2. Cross-session decoding on BNCI2014-001 (`02_bnci_cross_session_decoders.ipynb`)

Train on day 1 (144 trials), test once on day 2 (144 trials). Chance bound (p < 0.05): 56.9%.

| Pipeline | Mean accuracy ± SD | Mean κ |
|---|---|---|
| CSP+LDA | 77.1 ± 15.1% | 0.54 |
| MDM | 76.2 ± 17.6% | 0.52 |
| **TS+LR** | **80.2 ± 13.0%** | **0.61** |
| EEGNet (mean of 5 seeds) | 77.5 ± 14.4% | 0.55 |

![Cross-session accuracy per subject](figures/bnci_cross_session_accuracy.png)

- Differences between subjects (about 40 points) are far larger than differences between methods (about 4 points).
- With 144 training trials, EEGNet was unstable: on weak subjects, accuracy varied by up to 21 points across seeds, and early stopping on a 29-trial validation split sometimes chose an untrained model (epoch 0 or 5).

**Unsupervised re-centering across days** (evaluated on day-2 trials 25–144 so all variants are comparable):

| Pipeline | None | First 24 unlabelled day-2 trials | All day-2 trials (offline bound) |
|---|---|---|---|
| CSP+LDA | 75.7% | 78.3% | 78.1% |
| MDM | 75.9% | 78.0% | 79.2% |
| TS+LR | 79.2% | 80.9% | 81.1% |

Re-centering improved 6–7 of 9 subjects per pipeline, and 24 unlabelled trials gave nearly the full benefit. It was not significant after Holm correction (n = 9). The largest single gain was MDM for subject 7, from 55.0% (below chance) to 69.2%.

### 3. Unseen subjects and low-cost montages on PhysioNet (`03_physionet_cross_subject.ipynb`)

Cross-subject evaluation: 5 folds over 105 subjects (train on ~84, test on ~21 unseen), scored on each test subject's trials 11 onwards. Three montages were compared: all 64 channels, 16 sensorimotor channels (`motor16`), and a 16-channel OpenBCI layout (`openbci16`: AF3 F7 F3 FC5 T7 PO3 C3 CP5 AF4 F8 F4 FC6 T8 PO4 C4 CP6, resampled to 125 Hz).

![Montages](figures/physionet_montages.png)

**Re-centering across people (TS+LR, 8–30 Hz):**

| Montage | Within-subject 5-fold CV | Unseen, none | Unseen, re-centred on first 10 unlabelled trials | Gain (Holm p) |
|---|---|---|---|---|
| full64 | 59.7% | 60.1% | 63.5% | +3.4 (0.003) |
| motor16 | 62.3% | 62.9% | 66.7% | +3.9 (0.006) |
| openbci16 | 59.5% | 60.3% | 64.9% | +4.7 (< 0.001) |

**Eye-movement control.** In this dataset the target appears on the left or right of the screen, so participants may look towards it. Two control montages tested whether decoding relied on non-motor signals: `frontal6` (Fp1, Fp2, AF7, AF8, F7, F8; almost no motor cortex) and `openbci10` (the OpenBCI layout without its six frontal/anterior-temporal channels). EEGNet was trained with 3 seeds per fold.

| Montage | EEGNet 4–40 Hz | EEGNet 8–30 Hz | TS+LR (8–30 Hz) | TS+LR + re-centering |
|---|---|---|---|---|
| full64 | 73.2% | — | 60.1% | 63.5% |
| motor16 | 69.9% | 64.7% | 62.9% | 66.7% |
| openbci16 | 72.5% | 62.4% | 60.3% | 64.9% |
| openbci10 | 70.5% | 62.8% | 62.5% | 65.2% |
| **frontal6** | **71.2%** | **51.9%** | **52.0%** | **53.3%** |

![Eye-movement control](figures/physionet_eye_control.png)

![EEGNet band control](figures/physionet_eegnet_band_control.png)

- At 4–40 Hz, EEGNet decoded 100 of 105 unseen subjects above 50% from six frontal channels, nearly matching 64 channels.
- At 8–30 Hz, frontal decoding dropped to 51.9%, while sensorimotor montages stayed 10–13 points higher (Holm p < 10⁻⁹).
- The non-motor signal is therefore mostly below 8 Hz, consistent with eye movements towards the lateral target.
- The eye-zone channels of the OpenBCI layout added nothing in the mu/beta band (62.4% with them, 62.8% without).
- **Conclusion:** EEGNet numbers at 4–40 Hz on this dataset should not be reported as motor-imagery decoding. Under the cleaned 8–30 Hz analysis, EEGNet and tangent-space decoding perform similarly (about 62–67%).

### 4. Simulated real-time decoding with online adaptation (`04_pseudo_online_bnci.ipynb`)

BNCI2014-001 was used here because its central-arrow cue has no lateral eye-movement confound.

- Day 2 is streamed as continuous data in 100 ms packets (25 samples).
- A 4th-order causal Butterworth filter (8–30 Hz) keeps its state between packets; packet-wise filtering is verified identical to whole-run filtering.
- TS+LR outputs a probability every 100 ms from the last 2 s.
- Online re-centering updates the reference after each trial's prediction, without labels: either a running Riemannian mean (`RA cumulative`) or exponential forgetting (`RA exp`, weight 0.1).

| Condition | Accuracy at standard decision (window 0.5–2.5 s) | Best ITR |
|---|---|---|
| Static (day-1 model) | 80.1% | 10.1 bits/min |
| RA cumulative | **81.6%** (+1.5; better in 6/9, p = 0.14) | 10.8 bits/min |
| RA exp (α = 0.1) | 81.2% (+1.1; better in 5/9) | 10.3 bits/min |

![Accuracy over time after the cue](figures/online_time_resolved_accuracy.png)

![Continuous decoder output](figures/online_trace_example.png)

- **Validity:** the causal static model matched the offline zero-phase result (80.1% vs 80.2%). Accuracy from pre-cue data alone was 50.5–51.6%, so nothing leaks from the future.
- **Adaptation:** the adaptive decoders became accurate earlier after the cue (about 0.8–2.3 s), and helped weaker subjects most (subject 2: 56.9% to 65.3%).
- **Latency:** processing took a median of 2.2 ms per 100 ms packet (99th percentile 2.8 ms).
- **Real LSL stream:** one run streamed through a real LSL outlet and inlet at real-time speed gave a median end-to-end latency of 3.6 ms (max 5.8 ms), and its outputs matched the simulation to 10⁻¹⁴.
- **ITR caveat:** the Wolpaw ITR (Wolpaw et al., 2002) uses the time from cue to decision and ignores the inter-trial interval, so it is optimistic.

## Limitations

- **Simulated, not closed-loop:** the real-time analysis replays recorded data. No participant received feedback.
- **Small BNCI sample:** with 9 subjects, method comparisons there are descriptive.
- **OpenBCI montage simulated:** `openbci16` reproduces only channel positions and sampling rate, not OpenBCI amplifier noise, electrodes or reference. It is an upper bound for a real OpenBCI recording.
- **Decoder tuned to one window:** accuracy peaks for the 0.5–2.5 s training window and declines while imagery continues. Continuous control would need training on several overlapping windows.
- **No rest state:** the decoder gives confident outputs between trials. A self-paced BCI needs rest detection or a confidence threshold.
- **Confound mechanism inferred:** the low-frequency frontal signal is most likely ocular, but EOG was not analysed directly in EEGMMIDB.

## Reproducing the analysis

**Requirements:** Python 3.10+, an NVIDIA GPU for EEGNet (the notebooks use `cuda:1`; change `DEVICE` in each notebook's first cell if needed).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
# install the CUDA build of PyTorch for your system from https://pytorch.org
```

1. Download BNCI2014-001 (`A01T.mat` … `A09E.mat`) and EEGMMIDB (runs `R04`, `R08`, `R12` for each subject).
2. Edit the `DATA` and `PROJECT` paths in the first code cell of each notebook.
3. Run the notebooks in order:

| Notebook | What it does | Approximate runtime |
|---|---|---|
| `01_data_check_and_erd.ipynb` | Checks both datasets, saves BNCI epochs, plots ERD, writes the PhysioNet exclusion list | 5 min |
| `02_bnci_cross_session_decoders.ipynb` | Cross-session decoders, EEGNet seed stability, re-centering | 30 min |
| `03_physionet_cross_subject.ipynb` | Cross-subject decoding, montages, re-centering, eye-movement and band controls | 2.5 h (GPU) |
| `04_pseudo_online_bnci.ipynb` | Simulated real-time decoding, online adaptation, latency, LSL stream | 15 min |

## Repository structure

```
├── notebooks/        analysis notebooks 01–04, with outputs
├── figures/          figures used in this README
├── results/          CSV tables written by the notebooks
├── requirements.txt
├── LICENSE
└── README.md
```

## References

- Barachant A, Bonnet S, Congedo M, Jutten C (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Trans Biomed Eng* 59(4):920–928. doi:10.1109/TBME.2011.2172210
- Combrisson E, Jerbi K (2015). Exceeding chance level by chance: the caveat of theoretical chance levels in brain signal classification and statistical assessment of decoding accuracy. *J Neurosci Methods* 250:126–136. doi:10.1016/j.jneumeth.2015.01.010
- Goldberger AL, et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220.
- He H, Wu D (2020). Transfer learning for brain–computer interfaces: a Euclidean space data alignment approach. *IEEE Trans Biomed Eng* 67(2):399–410. doi:10.1109/TBME.2019.2913914
- Lawhern VJ, Solon AJ, Waytowich NR, Gordon SM, Hung CP, Lance BJ (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *J Neural Eng* 15(5):056013. doi:10.1088/1741-2552/aace8c
- Pfurtscheller G, Lopes da Silva FH (1999). Event-related EEG/MEG synchronization and desynchronization: basic principles. *Clin Neurophysiol* 110(11):1842–1857.
- Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR (2004). BCI2000: a general-purpose brain–computer interface (BCI) system. *IEEE Trans Biomed Eng* 51(6):1034–1043. doi:10.1109/TBME.2004.827072
- Tangermann M, et al. (2012). Review of the BCI Competition IV. *Front Neurosci* 6:55. doi:10.3389/fnins.2012.00055
- Wolpaw JR, Birbaumer N, McFarland DJ, Pfurtscheller G, Vaughan TM (2002). Brain–computer interfaces for communication and control. *Clin Neurophysiol* 113(6):767–791.
- Zanini P, Congedo M, Jutten C, Said S, Berthoumieu Y (2018). Transfer learning: a Riemannian geometry framework with applications to brain–computer interfaces. *IEEE Trans Biomed Eng* 65(5):1107–1116. doi:10.1109/TBME.2017.2742541

Software: [MNE-Python](https://mne.tools), [pyRiemann](https://pyriemann.readthedocs.io), [scikit-learn](https://scikit-learn.org), [PyTorch](https://pytorch.org), [Lab Streaming Layer](https://github.com/sccn/labstreaminglayer).

## License

Code: MIT (see `LICENSE`). The datasets keep their own licenses and are not redistributed here.
