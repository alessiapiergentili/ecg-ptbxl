# Multi-label ECG diagnosis on PTB-XL with a 1D ResNet (PyTorch)

Classification of 12-lead, 10-second ECGs into five diagnostic superclasses (normal, myocardial infarction, ST/T change, conduction disturbance, hypertrophy) with a 1D convolutional ResNet, following the PTB-XL benchmark protocol.

![ROC curves](figures/roc_curves.png)

## Results (official test fold 10)

| Class | Test positives | AUC | F1 |
|---|---|---|---|
| NORM – normal ECG | 963 | 0.94 | 0.86 |
| MI – myocardial infarction | 550 | 0.91 | 0.71 |
| STTC – ST/T change | 521 | 0.93 | 0.75 |
| CD – conduction disturbance | 496 | 0.91 | 0.75 |
| HYP – hypertrophy | 262 | 0.89 | 0.60 |
| **Macro average** | | **0.917 (95% CI 0.909–0.923)** | **0.73** |

Reference: in the PTB-XL benchmark (Strodthoff et al., 2020) the best convolutional models reach a macro AUC of about 0.93 on this task and split.

## Data

[PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/) (Wagner et al., 2020): 21,799 clinical 12-lead ECGs from 18,869 patients, annotated with SCP-ECG statements by cardiologists. The 100 Hz version is used (1,000 samples × 12 leads). The data is downloaded by the notebook and not included in this repository.

## Method

- **Labels:** SCP diagnostic statements mapped to the 5 superclasses with `scp_statements.csv`; an ECG can have several (multi-label). Records with no diagnostic superclass are removed, as in the benchmark.
- **Split:** the official `strat_fold` column, folds 1–8 train, 9 validation, 10 test. Folds are patient-wise and stratified.
- **Pre-processing:** per-lead standardisation with training-set mean and standard deviation.
- **Augmentation:** random time shift (±0.5 s) and amplitude scaling (±10%).
- **Model:** 1D ResNet, 8 residual blocks with kernel 7, channels 64→256, global average + max pooling, dropout, linear layer with 5 sigmoid outputs (~4 M parameters).
- **Loss:** binary cross-entropy with logits (five independent yes/no problems).
- **Training:** AdamW (lr 1e-3, weight decay 1e-2), one-cycle schedule, 30 epochs, batch 128; checkpoint chosen by validation macro AUC.
- **Evaluation:** ROC-AUC per class and macro average with a 1,000-sample bootstrap 95% confidence interval; F1 with per-class thresholds chosen on the validation fold.

## How to run

1. Open `ecg_ptbxl_resnet1d.ipynb` on Kaggle (GPU T4 and *Internet* on) or Colab (GPU runtime).
2. Run all cells. The first run downloads PTB-XL (~1.7 GB) and caches the signals to `X100.npy`.
3. Outputs: `results.json`, `training_curves.png`, `roc_curves.png`, `resnet1d_best.pt`.

Set `QUICK_RUN = True` in the first cell to check that everything runs quickly.

## Limitations

- Only the 100 Hz signals and the 5 superclasses are used; the finer diagnostic sub-classes are not.
- Single dataset from one institution; no external validation.
- Labels come from cardiologist reports and contain some noise, especially outside folds 9–10.

## References

- P. Wagner et al., "PTB-XL, a large publicly available electrocardiography dataset", *Scientific Data*, 2020.
- N. Strodthoff, P. Wagner, T. Schaeffter, W. Samek, "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL", *IEEE JBHI*, 2021. https://arxiv.org/abs/2004.13701
- K. He et al., "Deep Residual Learning for Image Recognition", CVPR 2016.
