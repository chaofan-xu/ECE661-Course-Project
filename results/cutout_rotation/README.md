# Cutout + Rotation results

The Cutout-length-16, rotation-weight-0.5 model completed 160 epochs on Colab
TPU with PyTorch/XLA 2.9, training seed 42 and split seed 661. Its best full
5,000-image validation accuracy is 91.54%, versus 90.98% for Rotation alone.
The best checkpoints were independently loaded and their validation accuracies
reproduced. Clean test and FGSM results are in [the evaluation report](../fgsm_cpu_s42/README.md).

![Training curves](learning_curves.png)

`runs/` retains the original configs, metadata and all 160 epoch records for the
two selected own models. The PNG/SVG plots were generated from those records.
Checkpoints and the shared split remain in Drive rather than Git.

The original `*.selection.json` preserves what was known when training began:
Cutout16 came from the team's documented validation selection, before the raw
Cutout records had been independently obtained. The later audit confirmed
93.28% for Cutout16 versus 91.86% for Cutout8. Rotation weight 0.5 came from
the completed 0.1/0.5 validation sweep. No test results were used for selection.
Training started from scratch; it did not load a teammate's Cutout weights.

Use [the combination notebook](../../notebooks/Kaixiang_Cutout_Rotation.ipynb)
with the frozen source archive already used for training. It supports starting
a new run, resuming its own checkpoint and reading completed results. The
original selection JSON is historical evidence, not a claim that the later
audit had already happened at training time.
