# Regularization and Robustness of ResNet 20 on CIFAR 10

**ECE 661 Fall 2026 | Course Project Proposal | Topic 3**  
**Team members:** Chaofan Xu, Jianqi Feng, and Kaixiang Yao

## 1 What are we trying to do

We will compare Cutout, Mixup, and auxiliary rotation prediction on CIFAR-10 using ResNet-20. We will investigate whether their clean accuracy improvements carry over to corrupted and adversarial images, and how those benefits compare with training cost. The project covers all basic requirements of Topic 3 and the listed FGSM extension for a three-person team, using the course TPU allocation.

## 2 How is it done today

A standard ResNet-20 classifier [1] uses cross-entropy, random crops, and horizontal flips. Cutout [2] masks a square region, encouraging prediction from multiple visual cues. Mixup [3] interpolates images and labels, encouraging smoother predictions between examples. Hendrycks et al. [4] jointly train a classifier and a rotation head to improve representations. Our contribution will be a controlled comparison of these methods and their combinations, including cases where clean accuracy and robustness disagree.

## 3 What is our approach and why should it work

**Shared protocol.** We will use a CIFAR-style ResNet-20, a fixed stratified 45,000/5,000 training/validation split, and the untouched 10,000-image test set after model selection. All runs will share normalization, crop/flip augmentation, an effective total batch size of 128, and 160 epochs of SGD with momentum 0.9 and weight decay 0.0001. The learning rate will start at 0.1 and decrease tenfold at epochs 80 and 120. Training will use a single-chip v6e-1 TPU through the course ece661 CLI [7] and a compatible PyTorch TPU backend [8]. Baseline and rotation pilots will verify operation support, timing, and convergence before the shared protocol and software versions are frozen.

**Methods and bounded ablations.** We will first train nine configurations with one shared seed. Each standalone method has two settings; each combination uses the individually selected settings, without another parameter search.

| Configuration | Planned comparison |
|---|---|
| Cross-entropy baseline | Standard augmentation only |
| Cutout | One square mask filled with the channel mean; side length 8 or 16 pixels |
| Mixup | Mixing coefficient sampled from Beta(alpha, alpha); alpha 0.2 or 1.0 |
| Rotation auxiliary task | Rotation loss weight 0.1 or 0.5 |
| Cutout plus Mixup | Apply Cutout before image and label interpolation |
| Cutout plus rotation | Add the rotation objective to the Cutout classifier |

For Mixup, we will use the same sampled mixing coefficient in the input interpolation and the weighted cross-entropy for the two labels. For rotation training, a shared backbone will feed a 10-class classifier and a four-class head for 0, 90, 180, and 270 degrees. The objective will be classification cross-entropy on unrotated augmented images plus a weighted mean rotation loss over all four orientations. The rotation head will be discarded at classification time. Extra rotation passes will be included in reported training time.

**Robustness evaluation.** We will retain the baseline, the validation-selected configuration of each standalone method, and both combinations. Using the existing imagecorruptions implementation [5], we will apply Gaussian noise, shot noise, impulse noise, brightness, and contrast at severity levels 1 through 5. All six models will see identical corrupted test images and random seeds. For the FGSM extension [6], we will attack each model with its own white-box gradients at epsilon values 0, 1/255, 2/255, 4/255, and 8/255. Perturbations will be bounded in original [0,1] pixel space, with normalization inside the attacked model and final images clipped to [0,1]. Evaluation will use the classification head in evaluation mode.

## 4 What are the risks

**Resources and budget.** The group shares $250 credit, initially $100 Gemini and $150 TPU. Our experiments require no Gemini calls. We propose up to $250 TPU and $0 Gemini, subject to prior spending and portal confirmation; until then, the default $150 TPU ceiling applies. We will reserve 20% of confirmed TPU credit for evaluation and recovery.

**Cost control.** Pilots will estimate startup, compilation, training, and evaluation costs from CLI quotes and portal usage. The nine configurations and required evaluations take priority. If affordable, the baseline, best standalone method, and best combination receive two extra seeds each: at most 15 full runs. Any TA credit request will include measured needs. Short sessions will be stopped after use; checkpoints, configurations, and logs will persist in /mnt/group [7].

**Compatibility and scientific risks.** Pilots will check outputs and input gradients against CPU and resolve backend issues with TA support. We will keep batch shapes stable, generate corruptions on CPU, and use consistent precision across methods with float32 FGSM gradients. Negative results will be reported; test results will never guide model selection.

## 5 How long will it take

| Dates in 2026 | Milestone |
|---|---|
| Oct 27 to Nov 2 | Confirm credit split; benchmark baseline and rotation on TPU; freeze protocol |
| Nov 3 to Nov 9 | Implement and verify the three individual methods |
| Nov 10 to Nov 16 | Finish initial comparisons and combinations; prepare optional TA check-in |
| Nov 17 to Nov 23 | Run five-corruption evaluation and FGSM extension |
| Nov 24 to Nov 30 | Run affordable seed repeats; analyze accuracy, robustness, and TPU cost |
| Dec 1 to Dec 11 | Finalize poster and report; present Dec 9 and submit report Dec 11 |

## 6 What are the final exams to check for success

Success means completing all required comparisons reproducibly. We will report learning curves, hyperparameter effects, clean test accuracy, accuracy for each corruption and severity, the unweighted mean across 25 corruption conditions, and FGSM accuracy versus epsilon. Repeated comparisons will include mean and standard deviation; single-seed results will be labeled. Runtime and portal usage will document the accuracy versus cost tradeoff. Deliverables include code, configurations, seeds, split indices, checkpoints, results, the poster, and final report. FGSM findings will be limited to the tested single-step attack.

## Team responsibilities

| Member | Primary responsibilities |
|---|---|
| Chaofan Xu | TPU environment and shared pipeline; baseline and Cutout; corruption evaluation |
| Jianqi Feng | Mixup and Cutout plus Mixup; budget and run tracking; seed repeats and statistics |
| Kaixiang Yao | Rotation head and Cutout plus rotation; TPU gradient checks and FGSM evaluation |

All members will review implementations, interpret results, write their sections, and participate in the poster presentation and Q&A.

## AI Use Disclosure

We used generative AI to assist with planning, drafting, and revising this proposal, including the design of the project timeline. The authors take responsibility for the final submitted content.

## References

[1] K. He, X. Zhang, S. Ren, and J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016. https://arxiv.org/abs/1512.03385

[2] T. DeVries and G. W. Taylor. Improved Regularization of Convolutional Neural Networks with Cutout. 2017. https://arxiv.org/abs/1708.04552

[3] H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz. mixup: Beyond Empirical Risk Minimization. ICLR, 2018. https://arxiv.org/abs/1710.09412

[4] D. Hendrycks, M. Mazeika, S. Kadavath, and D. Song. Using Self-Supervised Learning Can Improve Model Robustness and Uncertainty. NeurIPS, 2019. https://arxiv.org/abs/1906.12340

[5] Imagecorruptions authors. imagecorruptions software repository. https://github.com/bethgelab/imagecorruptions

[6] I. J. Goodfellow, J. Shlens, and C. Szegedy. Explaining and Harnessing Adversarial Examples. ICLR, 2015. https://arxiv.org/abs/1412.6572

[7] ECE 661 Teaching Team. Course compute portal and TPU documentation. https://ece661-26fa-tpu.github.io/

[8] Google Cloud. PyTorch on Cloud TPU. https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu
