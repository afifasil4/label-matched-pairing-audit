# Recorded software versions, by stage

This table separates versions that a run recorded from versions that were only fixed before a job. "Not recorded" means that we found no record. These are not install instructions; `requirements.txt` holds a proposal.

| Stage | Python | PyTorch, CUDA | Other | What the entry rests on |
|---|---|---|---|---|
| Six mammography models of earlier work, used in the submitted version | not recorded | 2.5.1, 12.1 | not recorded | description of the environment |
| Submitted BUS-BRA analysis (laptop) | 3.11.9 | 2.9.1, 13.0 | timm 1.0.24, scikit-learn 1.8.0 | run records |
| Submitted convolutional cross-evaluations (laptop) | not recorded | 2.9.1, 13.0 | not recorded | run records |
| Other submitted analyses (laptop) | not recorded with every run | not recorded with every run | not recorded with every run | the same project environment was used |
| Analyses of the revision with the original labels (second workstation) | 3.11.9 | 2.9.1, 13.0; cuDNN version code 91200 | timm 1.0.24 in a check before the training with corrected mass crops; timm 1.0.24 and scikit-learn 1.8.0 in the package list | run records, one environment check, and the list fixed before the two jobs |
| **Corrected analyses of the paper** (second workstation, NVIDIA GeForce RTX 4060) | 3.11.9 | 2.9.1, 13.0 | timm 1.0.24, scikit-learn 1.8.0 | **versions fixed before the job; not verified in the record of each run** |
| Preparation of the corrected analyses (second workstation, 25 December 2026, before the first step) | 3.11.9 | 2.9.1 (build cu130) | torchvision 0.24.1 (build cu130), pandas 3.0.0, Pillow 12.1.0 | record of the preparation program; it does not cover each run |
| 126 identity checks of the corrected analyses | not recorded | 2.9.1 (build cu130), 13.0; NVIDIA GeForce RTX 4060 | deterministic mode of cuDNN on in 120 checks, off in six | the record of each check |

- The programs that started the jobs of the revision compare the installed packages with the fixed list before the first step. We found no printed result of this comparison in the records that we examined.
- The laptop and the workstation give similar but not identical scores (Supplementary File 1, Note S3).
- We do not claim that a repeated training gives the same model.
