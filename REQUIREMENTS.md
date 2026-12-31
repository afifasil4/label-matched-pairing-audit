# Setting up an environment

From the main folder of the package, with Python 3.11 on Windows:

```
py -3.11 -m venv env
env\Scripts\python.exe -m pip install -r requirements.txt
```

- **GPU.** Before the second command, install PyTorch 2.9.1 in the build that fits your CUDA version (https://pytorch.org). `requirements.txt` asks for version 2.9.1, so the second command would replace another version. The versions fixed for the corrected analyses were PyTorch 2.9.1 with CUDA 13.0.
- **NumPy.** The code needs version 2.0 or later, because `src/evaluation/fusion_v2_metrics.py` uses `numpy.trapezoid`.
- **What `requirements.txt` is.** It is a proposal for a new environment, not a record of a run. `RECORDED_ENVIRONMENTS.md` lists the versions that the study recorded; some were not recorded.
- **Agreement with the paper.** Because some versions are unknown, exact agreement of new scores with the reported values is not expected. We have not set a tolerance. If you compare results, give your hardware, library versions and inputs with them.
- **The re-pairing tool** in `code/breast_fusion/tools/repairing_audit/` needs only NumPy.
