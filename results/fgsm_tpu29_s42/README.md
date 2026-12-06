# Six-model TPU FGSM evaluation

Completed on TPU v5e-1 with Python 3.12.16, PyTorch 2.9.0+cpu,
torchvision 0.24.0+cpu and PyTorch/XLA 2.9.0; float32 and XLA matmul precision
`highest`. Each selected checkpoint was evaluated on all 10,000 test images.
No training or model selection was repeated.

| Method | Clean | 1/255 | 2/255 | 4/255 | 8/255 |
|---|---:|---:|---:|---:|---:|
| baseline | 90.79% | 42.47% | 27.66% | 19.26% | 15.43% |
| cutout | 92.51% | 42.86% | 26.48% | 18.14% | 13.86% |
| cutout_mixup | 90.97% | 54.15% | 43.24% | 35.90% | 25.33% |
| cutout_rotation | 91.14% | 43.76% | 26.81% | 17.19% | 12.16% |
| mixup | 91.69% | 55.75% | 45.82% | 39.73% | 32.56% |
| rotation | 90.23% | 41.56% | 25.01% | 16.53% | 12.52% |

![TPU FGSM accuracy](fgsm_curve.png)

## Evidence and comparison

- [Completed notebook](../../notebooks/Kaixiang_FGSM_TPU29_Completed.ipynb)
  is the user's saved Run all execution from December 6, 2026. All eight code
  cells executed in order without error outputs, including setup, model checks,
  gradient checks, evaluation, plotting and export. The result table and PNG
  curve are embedded. The helper-definition cell produces no output by design.
  This execution reused the six completed full-test evaluations; it did not
  repeat training or produce a new independent evaluation. Detailed subprocess
  logs remain in Drive. See `notebook_verification.json` for the file checksum
  and checks against the committed results.
- `report.json` and `conditions.csv` contain all 30 test conditions and counts.
  `code/` preserves the exact evaluation source bytes referenced by the report.
- `trained_model_gradient_check.json` compares CPU/TPU in the same PyTorch 2.9
  environment on 16 validation images per model. Relative gradient L2 differences
  are about 0.40-0.44%; clean prediction agreement is 100%. FGSM-8 prediction
  agreement is 93.75-100%, so the small check does not establish identical attacks.
- `cpu_tpu_comparison.csv` compares this run against the earlier CPU/PyTorch 2.11
  evaluation. Checkpoint hashes, dataset hashes, epsilon values and batch size
  match. Clean accuracies match exactly; the largest FGSM accuracy difference
  is 2.19 percentage points (Cutout, epsilon 2/255). Device and framework version
  both changed, so this comparison cannot isolate either cause.

Use this complete TPU table and curve together when reporting the TPU evaluation.
The [CPU results](../fgsm_cpu_s42/README.md) remain an explicitly labeled reference,
not an invalid experiment. Mixup has the highest measured accuracy at every
nonzero epsilon in both environments. These are single-seed, white-box,
single-step FGSM results, not a claim of general adversarial robustness.

## Storage and reproduction

Use [the TPU evaluation notebook](../../notebooks/Kaixiang_FGSM_TPU29.ipynb).
Shared training files are read through `ROOT`; new downloads and results go to
the runtime account's own `MyDrive/ECE661-FGSM`. The saved Run all execution
downloaded the four teammate model directories into that workspace, checked all
six selected model directories, and reused the completed evaluation report.
All model hashes are recorded. Checkpoints and the split remain outside Git.

The export cell checked ZIP integrity before saving
`MyDrive/ECE661-FGSM/handoff/kaixiang_fgsm_tpu29_results.zip`.
The completed notebook is the execution record; use the separate notebook
without outputs above when reproducing the workflow.

During recovery, the shared-path output folder did not remain available after
an immediate write/read probe. This was not evidence of a model or gradient
failure. Output was redirected to the runtime account's own Drive, the gradient
report was verified against the Drive API by file ID and content hash, and the
full test evaluation was then started. Do not treat a web shortcut or an immediate
mount read as proof that new files have persisted to Drive.
