# Individual Contribution Statement

Yan Yan

I was responsible for the random forest analysis. I followed the proposal and used the team’s shared data, outer folds, and evaluation rules so the RF results could be compared directly with the other models.

The analysis used 500 trees and compared 16 hyperparameter settings. For each outer split, the setting with the highest mean AUROC across five inner folds was selected. Its inner out-of-fold predictions determined the highest threshold that reached at least 95% sensitivity. After refitting, the model used that threshold on the held-out fold. Predictions from all five outer folds were pooled before calculating metrics for each of the ten repeats.

I prepared the RF section of the group report. I described how well the model distinguished malignant from benign cases, how well its probabilities were calibrated, and how many cases it missed or flagged incorrectly. I also discussed why related image features made individual importance scores harder to interpret.

I organized the RF outputs for the group report and requested changes to connect the module to the shared training script. I also prepared and presented the Methods slide, using a diagram to explain how the team kept tuning separate from evaluation.

See my [AI use statement](YAN_YAN_AI_USE.md).
