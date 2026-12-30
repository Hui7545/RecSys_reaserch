# DeSE-SID Beauty reproduction

This repository contains the DeSE-SID Beauty experiment prepared for a single Google Colab A100 GPU.

Open [DeSE-SID/DeSE-SID-Colab-A100.ipynb](DeSE-SID/DeSE-SID-Colab-A100.ipynb) in Google Colab, select an A100 runtime, and run the notebook cells in order. It reuses the checked-in Beauty cache, rebuilds the DeSE-SID codebook, trains TIGER on one GPU, then saves run artifacts to Google Drive.

See [DeSE-SID/README.md](DeSE-SID/README.md) for the experiment setup, configuration, outputs, tests, and data attribution.

## SID and CFID experiments on Colab A100

The Beauty 8:1:1 global time split supports four TIGER runs with a shared text RQ-VAE codebook, including the SID baseline and the raw, residual, and shuffled CFID variants. Each run has its own Colab notebook and uses the prepared dataset archive in Google Drive. [SID-CFID-Colab setup](SID-CFID-Colab/README.md)
