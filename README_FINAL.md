# Chest X-Ray AI Research System

## Final System

Frozen pipeline:

Chest X-ray -> ResNet50 -> Finding Scores -> Support Masks -> R4 Guided Transformer -> Generated Impression

Classifier:
models/research_v4/aligned_resnet50_weighted_bce_standard_seed42_ep5.pth

Caption model:
models/research_v4/caption/densenet_guided_transformer_seed42_ep5.pth

## Run

Activate:

.\.venv\Scripts\Activate.ps1

Start application:

python app.py

Open:
http://127.0.0.1:7860

## Environments

Main:
- Python 3.14.7
- requirements_final.txt

Clinical evaluation:
- Python 3.12.10
- requirements_clinical_final.txt
- CheXbert
- RadGraph

## Final Internal Test

Classifier:
- 388 images / 203 studies
- Macro AUROC: 0.708146
- 95% CI: 0.654684 - 0.765882
- Macro AP: 0.255281
- 95% CI: 0.218446 - 0.329666

R4 Guided Transformer:
- 736 images / 382 studies
- Corpus BLEU-4: 0.070578
- ROUGE-L: 0.386421

## NIH External Validation

Full external test:
- 25,596 images
- 2,797 patients
- Macro AUROC: 0.616835
- 95% CI: 0.605907 - 0.627858
- Macro AP: 0.139527
- 95% CI: 0.132710 - 0.147715

No NIH training or threshold optimization was performed.

## Results

Authoritative results:

research_v4/results/FINAL_RESULTS/

## Important Limitations

- Internal patient-level independence could not be verified because patient IDs were unavailable.
- Pneumothorax and nodule use abstention in the final guidance pipeline.
- Generated reports can contain repetition and <unk> tokens.
- External NIH results demonstrate domain shift.
- CheXbert and RadGraph are automated clinical proxies.
- This system is a research prototype, not a medical diagnostic system.

## Freeze Policy

The final configuration is frozen.

Final test and NIH results must not be used for model retraining, threshold optimization, checkpoint selection, or hyperparameter tuning.
