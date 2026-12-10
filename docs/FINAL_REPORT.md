# Breast Mass Classification Model Comparison

BIOSTAT 707 Final Project Report

Tianyi Lu, Haiyi Xiong, Asher Xu, Yan Yan, and Wenqing Zhao

## Abstract

We compared linear and nonlinear models for classifying breast masses as benign or malignant using 569 records from the Wisconsin Diagnostic Breast Cancer dataset. We evaluated eight models on the same outer folds in ten repeats of nested cross-validation. The radial basis function (RBF) SVM had the highest mean AUROC (0.9943), followed closely by ridge logistic regression (0.9936). The difference varied across repeats. At thresholds chosen to reach 95% sensitivity on training data, the RBF SVM averaged 11.7 missed malignant cases per repeat and ridge averaged 10.7. The secondary analyses showed larger differences. The decision tree improved substantially as training size increased, and an Elastic Net model using only the ten worst-value features came close to the performance of the model using all 30 features. These results helped us see when the choice of model, training size, or feature set made a practical difference within this dataset.

## Research questions and data

We started with two questions. Do nonlinear models classify these breast masses better than a regularized logistic model? And does the model with the best AUROC miss fewer malignant cases at a threshold chosen for high sensitivity? We also looked at two factors that the overall ranking could hide: how the models behave with less training data and whether all 30 features are needed for good performance.

We used the UCI Wisconsin Diagnostic Breast Cancer dataset. It contains 212 malignant and 357 benign records. The features come from images of fine-needle aspirates and describe ten properties of cell nuclei, including radius, texture, perimeter, and area. Each property has a mean, standard error (SE), and worst-value summary. The dataset defines the worst value as the average of the three largest measurements. A possible use for predictions based on these features would be to help prioritize review after an aspirate has already been collected and analyzed. Our study evaluates how the models distinguish existing diagnoses in this dataset. [Cohort documentation](data_and_cohort.md) · [Original feature definitions](../data/raw/wdbc.names)

We coded malignant as 1. The data check found 569 unique record IDs and no exact duplicate records, missing predictors, or nonfinite values. We kept all records and used the IDs only to match predictions. The unit of analysis is the record because patient, site, and time identifiers are unavailable. Radius, area, and perimeter are related measurements, and the mean and worst summaries for a given feature can also be strongly correlated. We kept all 30 features for the main comparison and examined the summary groups in a separate analysis.

## Methods

### Models

Our baseline gave every record in a validation fold the malignant fraction in the corresponding training fold. We compared it with unpenalized logistic regression, ridge logistic regression with `C=1`, Elastic Net logistic regression, a decision tree, a random forest, and linear and RBF support vector machines (SVMs). We standardized the predictors within each training split for logistic regression and SVMs. The tree and forest used the original feature scale.

| Model with tuning | Candidate settings |
| --- | --- |
| Elastic Net | `C` of 0.01, 0.1, 1, or 10; L1 ratio of 0.1, 0.5, 0.9, or 1.0 |
| Decision tree | Maximum depth of 3, 5, 7, or unrestricted; minimum leaf size of 5, 10, or 20 |
| Random forest | 500 trees; maximum depth of 3 or unrestricted; minimum leaf size of 1, 3, 5, or 10; maximum features set to square root or half of the predictors |
| Linear SVM | `C` of 0.01, 0.1, 1, or 10 |
| RBF SVM | Same four `C` values; gamma of 0.001, 0.01, 0.1, or 1 |

The SVMs used three-fold sigmoid calibration to convert scores to probabilities. Calibration was done within the training data, with the scaler fitted inside the calibration procedure.

### Cross-validation and thresholds

We switched from a single train/test split to repeated nested cross-validation after feedback on the proposal. Each of ten repeats split all 569 records into five stratified outer folds. Within each outer training set, we used five-fold inner CV to choose settings by mean AUROC. We then refitted the selected model on the full outer training set and evaluated it on the remaining fold. All models shared the same outer folds, which let us compare their results on the same records. The SVM implementation used its own inner split seeds, documented in the [SVM reproduction guide](ASHER_SVM_REPRODUCIBILITY.md).

For each fitted model, we used its inner out-of-fold probabilities to find the highest threshold that reached at least 95% sensitivity. We applied that threshold to its outer validation fold. Because the inner predictions also helped select settings, the outer fold was where we assessed the full procedure. We chose 95% as an exploratory training target. For the constant baseline, the threshold was the training prevalence, so every record was classified as positive.

### Metrics

We pooled the five outer folds within each repeat and computed one set of metrics from the resulting 569 predictions. AUROC was our primary measure of how well the models ranked malignant records above benign records. We also recorded average precision, Brier score, log loss, and calibration using up to five quantile bins. At the selected thresholds we recorded sensitivity, specificity, positive and negative predictive values (PPV and NPV), and error counts. An undefined predictive value stayed undefined.

For the main comparison we report the mean and, for AUROC, the standard deviation (SD) across the ten repeats. We also compared each model with ridge within the same repeat. The repeats share records, so the SDs and ranges describe how results changed with the splits. They are not confidence intervals.

## Main results

### Discrimination and probability estimates

Table 1. AUROC is mean ± SD across repeats. The other metrics are repeat means.

| Model | AUROC mean ± SD | Average precision | Brier score | Log loss |
| --- | --- | --- | --- | --- |
| Constant baseline | 0.4955 ± 0.0000 | 0.3703 | 0.2338 | 0.6603 |
| Unpenalized logistic | 0.9624 ± 0.0037 | 0.9174 | 0.0486 | 1.5896 |
| Ridge logistic | 0.9936 ± 0.0006 | 0.9924 | 0.0214 | 0.0829 |
| Elastic Net | 0.9919 ± 0.0025 | 0.9911 | 0.0241 | 0.0968 |
| Decision tree | 0.9644 ± 0.0037 | 0.9341 | 0.0582 | 0.7549 |
| Random forest | 0.9887 ± 0.0008 | 0.9867 | 0.0332 | 0.1400 |
| Linear SVM | 0.9930 ± 0.0011 | 0.9918 | 0.0225 | 0.0881 |
| RBF SVM | 0.9943 ± 0.0009 | 0.9935 | 0.0205 | 0.0780 |

RBF SVM had the highest mean AUROC and average precision and the lowest mean Brier score and log loss. Ridge was close on all four measures. RBF's mean AUROC lead over ridge was 0.000725, and some repeats favored ridge. The forest and single tree ranked below ridge in all ten repeats. The baseline had AUROC of 0.5 within each fold. Its pooled AUROC was slightly lower because training prevalence varied a little across folds.

Table 2. Paired AUROC differences from ridge within each repeat.

| Model minus ridge | Mean AUROC difference | Repeat minimum | Repeat maximum |
| --- | --- | --- | --- |
| Elastic Net | -0.001669 | -0.004730 | +0.001216 |
| Linear SVM | -0.000596 | -0.002788 | +0.001031 |
| RBF SVM | +0.000725 | -0.000264 | +0.001414 |
| Random forest | -0.004872 | -0.006626 | -0.003376 |
| Decision tree | -0.029218 | -0.034915 | -0.024549 |

### Errors at the selected thresholds

Table 3. Repeat means at the thresholds selected in training. Each repeat contains 569 held-out predictions. FN and FP are false negatives and false positives.

| Model | Sensitivity | Specificity | PPV | NPV | FN | FP |
| --- | --- | --- | --- | --- | --- | --- |
| Constant baseline | 100.00% | 0.00% | 37.26% | Undefined | 0.0 | 357.0 |
| Unpenalized logistic | 94.10% | 95.55% | 92.64% | 96.47% | 12.5 | 15.9 |
| Ridge logistic | 94.95% | 98.88% | 98.05% | 97.06% | 10.7 | 4.0 |
| Elastic Net | 95.00% | 99.02% | 98.29% | 97.09% | 10.6 | 3.5 |
| Decision tree | 95.19% | 89.22% | 84.05% | 96.91% | 10.2 | 38.5 |
| Random forest | 95.14% | 96.22% | 93.73% | 97.09% | 10.3 | 13.5 |
| Linear SVM | 94.95% | 98.71% | 97.77% | 97.06% | 10.7 | 4.6 |
| RBF SVM | 94.48% | 98.94% | 98.14% | 96.80% | 11.7 | 3.8 |

The ranking by AUROC did not carry over to the error counts. RBF SVM averaged 11.7 missed malignant cases, compared with 10.7 for ridge and linear SVM. The decision tree missed slightly fewer cases than ridge but averaged 38.5 false positives versus 4.0. Elastic Net had the fewest false positives among the fitted classifiers in this comparison. Although thresholds aimed for 95% sensitivity in training, achieved sensitivity varied on the outer folds. Both SVMs fell below 95% in six repeats, and ridge in seven. The error counts describe the tradeoffs at the thresholds each model actually used.

RBF had the lowest Brier score, while ridge had the lowest mean five-bin expected calibration error (0.0038 versus 0.0079 for RBF). Brier score measures overall probability accuracy, so the two measures can tell different stories. Figure 1 shows one repeat as an example. Most of the plotted bin means are near 0 or 1, so the figure tells us less about calibration in the middle of the probability range.

![Figure 1. Calibration in outer repeat 1](figures/final_calibration.png)

Figure 1. Mean predicted probability and observed malignant fraction within each bin. The diagonal represents agreement. Ties can reduce the number of bins or change their sizes.

## Learning curves

We wanted to see whether model differences would be easier to spot with less training data. We used the five outer splits from the first repeat and trained on 50, 100, 200, and 455 records from each outer training set. We sampled smaller subsets by diagnosis and used the same outer validation fold at each size. One original training fold had 456 records, so we removed one deterministically at size 455. The subsets at different sizes could contain different records. We fixed the model settings to the most frequently selected settings in the main analysis and estimated a new threshold from five-fold out-of-fold predictions inside each subset. Since the settings came from the main analysis across all repeats, we treated these curves as exploratory.

Table 4. Mean AUROC across the five validation folds in repeat 1. Table 1 instead pools predictions within each repeat before computing AUROC.

| Model | N=50 | N=100 | N=200 | N=455 |
| --- | --- | --- | --- | --- |
| Unpenalized logistic | 0.9865 | 0.9867 | 0.9849 | 0.9579 |
| Ridge logistic | 0.9911 | 0.9920 | 0.9942 | 0.9932 |
| Elastic Net | 0.9893 | 0.9923 | 0.9924 | 0.9938 |
| Decision tree | 0.8877 | 0.9290 | 0.9608 | 0.9688 |
| Random forest | 0.9851 | 0.9886 | 0.9885 | 0.9907 |
| Linear SVM | 0.9884 | 0.9924 | 0.9920 | 0.9928 |
| RBF SVM | 0.9886 | 0.9922 | 0.9924 | 0.9941 |

The single tree changed the most. Its mean AUROC rose from 0.8877 at 50 records to 0.9688 at 455. Ridge was already at 0.9911 with 50 records and finished at 0.9932. The forest, Elastic Net, and both SVMs also started near 0.99. The curves were sometimes uneven. Ridge peaked at 200 records, and the unpenalized logistic model's AUROC dropped to 0.9579 at 455. Different sampled records and unstable unpenalized fits are possible reasons. We would need repeated subset sampling to tell how typical those patterns are.

Table 5. Mean Brier score, sensitivity, and specificity across the five validation folds at the smallest and largest training sizes.

| Model | Brier at 50 | Brier at 455 | Sensitivity at 50 | Sensitivity at 455 | Specificity at 50 | Specificity at 455 |
| --- | --- | --- | --- | --- | --- | --- |
| Unpenalized logistic | 0.0380 | 0.0554 | 93.48% | 92.97% | 90.77% | 94.95% |
| Ridge logistic | 0.0340 | 0.0216 | 92.99% | 93.88% | 90.17% | 99.16% |
| Elastic Net | 0.0537 | 0.0262 | 90.61% | 94.35% | 89.89% | 99.44% |
| Decision tree | 0.1036 | 0.0600 | 95.35% | 96.70% | 19.15% | 87.67% |
| Random forest | 0.0512 | 0.0322 | 96.73% | 95.77% | 73.04% | 96.36% |
| Linear SVM | 0.0439 | 0.0221 | 94.88% | 94.35% | 83.22% | 99.16% |
| RBF SVM | 0.0461 | 0.0218 | 92.54% | 93.88% | 88.23% | 98.89% |

We saw changes in the predicted probabilities even when AUROC barely moved. From 50 to 455 training records, the RBF SVM's Brier score fell from 0.0461 to 0.0218, and linear SVM's from 0.0439 to 0.0221. The operating point mattered for the tree in particular. With 50 training records, it reached 95.35% sensitivity but had only 19.15% specificity. At 100 records its specificity was 14.37%, and at 455 it rose to 87.67%. Nearly all malignant records could be flagged at the smaller sizes at the cost of flagging many benign ones too. The forest had a smaller but similar gap in specificity between the two endpoints.

![Figure 2. Learning curves for seven fitted models](figures/final_learning_curves.png)

Figure 2. Five-fold averages within repeat 1. The dotted line marks the 95% sensitivity target used in training.

## Comparing feature groups

We used Elastic Net to compare four sets of inputs: the ten means, the ten SEs, the ten worst values, and all 30 features. We tuned Elastic Net and picked thresholds separately for each set, using the same outer splits. This let us look at the effect of changing the inputs while keeping the model family and validation records fixed.

Table 6. Elastic Net results by feature group. AUROC is mean ± SD across repeats. Other metrics are repeat means.

| Feature group | Predictors | AUROC mean ± SD | Average precision | Brier score | Log loss |
| --- | --- | --- | --- | --- | --- |
| Mean | 10 | 0.9806 ± 0.0031 | 0.9717 | 0.0492 | 0.1710 |
| SE | 10 | 0.9503 ± 0.0034 | 0.9360 | 0.0803 | 0.2713 |
| Worst | 10 | 0.9906 ± 0.0009 | 0.9910 | 0.0224 | 0.0993 |
| All | 30 | 0.9910 ± 0.0029 | 0.9903 | 0.0243 | 0.0988 |

The ten worst-value features nearly matched the AUROC of all 30 (0.9906 versus 0.9910). The paired all-minus-worst difference averaged +0.000377 and ranged from −0.004889 to +0.003488. Worst-only also had lower mean Brier score (0.0224 versus 0.0243) and higher average precision, while all 30 features gave a slightly lower log loss. The all-feature AUROC here differs from Table 1 because this analysis used different inner and model-fitting seeds.

Mean-only features had a lower AUROC of 0.9806, and SE-only had the lowest at 0.9503. SE-only reached 95.14% sensitivity but only 74.96% specificity. Worst-only reached 94.53% sensitivity with 98.82% specificity. The mean and SE summaries may repeat some information already captured by the worst measurements. Since we only tried this comparison with Elastic Net, we would test the smaller feature set on independent data and with other models before using it more broadly.

![Figure 3. Elastic Net performance by feature group](figures/final_feature_groups.png)

Figure 3. Points are repeat means and bars are one SD on each side.

## What we learned from the model diagnostics

### Logistic regression

The unpenalized model often gave probabilities close to 0 or 1. In fact, 99.46% of its held-out probabilities fell within 10⁻⁶ of either endpoint. Its coefficients were also much larger and less stable across folds. The median of the largest absolute standardized coefficient in each fold was about 1,425, compared with 1.29 for ridge and 1.30 for Elastic Net. Signs changed across folds for 25 of 30 features in the unpenalized model, versus 9 for ridge and 6 for Elastic Net. Along with the high log loss, this pattern is consistent with separation or near separation, even though the solver reported no convergence warnings. The regression replay matched both penalized models to within 10⁻⁷, while three unpenalized probabilities differed beyond that tolerance. The main tables use the saved predictions from the original comparison.

Worst texture, worst radius, and worst area had positive coefficients in all 50 training fits of both penalized models. In Elastic Net, their median standardized coefficients were about 0.98, 0.94, and 0.87. These coefficients describe associations within the fitted model, conditional on the other inputs. Related measurements can share or trade off weight across fits. [Logistic regression report and diagnostics](HAIYI_XIONG_REPORT_SECTION.md)

### Tree and forest

In Yan's separate forest run, across the 50 random forest fits, mean AUROC was 0.9996 on the training records and 0.9895 on the corresponding held-out folds. The primary AUROC of 0.9887 was calculated by pooling the five held-out folds within each repeat before averaging across repeats. The roughly 0.010 gap gives some idea of how much better the forest can look on data it has already seen. Worst perimeter, worst concave points, worst area, worst radius, and mean concave points were the top five importance features in all 50 training fits, with some variation in order.Mean predicted malignancy probability was close to the observed proportion (37.43% versus 37.26%). In all ten repeats, the forest overpredicted malignancy in the third probability group and underpredicted it in the fourth. Groups were formed separately within each repeat. [Random forest report](../results/yan/random_forest/report_section.md)

In Wenqing's separate tree run, the training-to-validation AUROC gap averaged 0.0269. This positive gap may suggest overfitting, because the model performed better on the training data than on the validation data. Worst perimeter and worst concave points were again among the highest importance features. The separate tree run had pooled-repeat AUROC of 0.9652 and mean FN and FP counts of 11.5 and 40.7. The main tables use the shared comparison's predictions, where those values were 0.9644, 10.2, and 38.5. The individual runs add context on how the tree models behave, and the shared folds provide the main paired comparisons. [Decision tree analysis](../wenqing_decision_tree/README.md)

### SVMs

Asher measured permutation importance in analysis subsets drawn from the outer training sets of repeat 1. Shuffling a feature and measuring the drop in AUROC shows how much the fitted model relied on that feature while the others were available. Worst texture, radius SE, and worst radius were among the leading features for both SVMs. Importance varied across folds, and related variables could fill in for each other when one was shuffled. The subsets were part of the data used to select model settings, so these diagnostics are descriptive. Standardized coefficients from the linear SVM describe its margin, and the RBF SVM has no single coefficient per input feature. Separately, rerunning the full SVM training workflow reproduced 11,380 saved probabilities and thresholds at the exported precision. [SVM report](ASHER_SVM_REPORT_SECTION.md) · [Reproduction check](../results/asher/svm_reproduction/archive_reproduction_check.csv)

## Discussion

The main comparison provided little evidence that nonlinear models offered a substantial advantage over regularized logistic regression in this dataset. RBF SVM had the highest mean AUROC (0.9943), but its paired lead over ridge was only 0.000725 and reversed in some repeats. RBF also had the lowest mean Brier score and log loss, while ridge had the lowest mean five-bin calibration error. These measures assess different aspects of probability estimates, so they do not identify one model as best for every purpose. Ridge's strong performance makes it a useful, simpler reference model; the small AUROC difference does not establish either clear superiority or equivalence.

The threshold results answered our second research question: the model with the highest AUROC did not miss the fewest malignant cases. RBF averaged 11.7 false negatives per repeat, compared with 10.7 for ridge, with similar false-positive counts (3.8 versus 4.0). The tree and forest averaged slightly fewer false negatives than ridge (10.2 and 10.3), but substantially more false positives (38.5 and 13.5). Elastic Net averaged 10.6 false negatives and the fewest false positives among the fitted classifiers (3.5). These are descriptive comparisons at each model's training-selected threshold, rather than comparisons at exactly equal held-out sensitivity. A 95% training sensitivity target did not guarantee 95% sensitivity on new records. Model selection would therefore need to consider the costs of both error types and the reliability of threshold selection, alongside AUROC.

The learning curves revealed differences that the overall ranking obscured. The decision tree's mean AUROC increased from 0.8877 with 50 training records to 0.9688 with 455, and its specificity rose from 19.15% to 87.67%. High sensitivity at the smallest size came with many benign records being flagged. Ridge already had high AUROC in the 50-record subsets, while both SVMs showed larger changes in probability accuracy than in ranking as training size increased. This suggests that additional training data can improve the usefulness of probability estimates even when AUROC changes little. However, the curves used only one outer repeat, different sampled subsets, and settings selected from the main analysis across repeats. They are exploratory and cannot establish that 50 records are sufficient or that the observed trends would recur under independent sampling.

The feature-group comparison suggested that much of Elastic Net's predictive information was retained in the ten worst-value summaries. Worst-only nearly matched all 30 features in AUROC (0.9906 versus 0.9910), with a lower mean Brier score but a slightly higher log loss. This supports further evaluation of a smaller input set, without establishing that the mean and SE features add no information. The result is specific to Elastic Net and the feature groups tested. Correlated measurements may share predictive information, which also limits interpretation of the coefficient, tree-importance, and permutation-importance rankings. Their recurring size, shape, and texture features describe model behavior and do not establish causal effects.

The model diagnostics also showed why regularization mattered. Extreme probabilities, large and unstable coefficients, and high log loss in unpenalized logistic regression were consistent with separation or near separation. Ridge and Elastic Net produced more stable fits and better probability estimates. The training-to-validation gaps in the separate tree and forest analyses likewise reinforced the need to evaluate performance on held-out records. Those diagnostic runs provide context; the shared comparison remains the basis for the main model rankings and error counts.

Repeated nested cross-validation allowed paired comparisons on common outer folds while keeping model fitting and threshold selection within training data. Its limits remain important: all repeats reused the same 569 historical records, so their SDs and ranges describe split variability rather than independent-sample confidence intervals. Patient, site, and time identifiers were unavailable, preventing assessment of possible clustering or changes across settings. Predictive values may also change in populations with different malignant prevalence. Next steps would include independent-cohort validation, repeated learning-curve sampling with tuning inside each subset, and evaluation of thresholds chosen for explicit error costs. The present study measured prediction performance, not downstream clinical benefit.

## Conclusion

In this dataset, RBF SVM had the highest mean AUROC and the lowest mean Brier score and log loss, but its small AUROC advantage over ridge did not translate into fewer missed malignant cases at the selected thresholds. Ridge was a strong, simpler comparator, and the results did not establish a clear overall winner. The secondary analyses showed that training size affected the decision tree particularly strongly and that ten worst-value features retained nearly all of the all-feature Elastic Net AUROC. These findings support further evaluation of regularized models and smaller feature sets, with independent validation and explicit assessment of threshold tradeoffs before any practical use.

## AI use and individual assessments

Team members used AI for tasks including code, debugging, method explanations, analysis checks, figures, and writing. We also used Codex to combine the member sections and edit and draft the final report. Team members reviewed the results and revised the report based on their understanding. The personal statements below come from the individual members' existing disclosures.

### Tianyi Lu

I used OpenAI Codex for coding support in data preparation, the constant baseline, common evaluation, and the final analysis workflow. I also used it to help debug code and organize draft documentation. The resulting code was revised after preliminary instructor feedback. The repository includes tests, documented validation rules, and saved outputs used to check the analysis.

**My own assessment**

> AI提高了效率，帮助coding。
>
> 不足之处是如果出现了问题要找到会很难。

The two sentences above are my own words. They describe both the benefit and the drawback of AI use in this project.

English translation of the original personal assessment: "AI improved efficiency and helped with coding. A drawback is that when a problem occurs, it can be difficult to find it."

Source: [Tianyi AI statement](Tianyi_Lu_AI_Use.md).

### Haiyi Xiong

I used Codex to run model checks, verify the team's saved logistic predictions against the supplied outer-fold file, and prepare the figures and report text. Automated checks matched all 17,070 prediction rows by repeat, fold, and record ID. Codex also refitted the 150 outer-training models with the team's pinned scientific libraries and checked their predictions against the archived values. Both penalized models reproduced all archived probabilities within a tolerance of 10⁻⁷. Three unpenalized probabilities exceeded that tolerance, so the primary performance estimates in my chapter use the team's archived outputs.

**Personal assessment of benefits and limitations, and effects on workload and understanding:**

One major advantage of AI was that it reduced my workload by improving the efficiency of coding, debugging, visualization, and result verification. It also helped me better understand statistical concepts such as regularization, model calibration, and coefficient stability.

However, AI-generated code can be difficult to debug, and its explanations may sound convincing even when they are incomplete or incorrect. I still needed to spend time reviewing the code, checking the results against the original outputs, and understanding the statistical reasoning behind the analysis. Overall, AI reduced my workload and supported my learning, but it could not replace independent statistical thinking and critical evaluation.

&nbsp;

Source: [Haiyi contribution and AI-use facts](HAIYI_XIONG_CONTRIBUTION.md).

### Asher Xu

I used AI to help choose models and understand how they work, including their basic ideas and mechanisms. I also used Codex to apply the models to our dataset. I described the figures I wanted and used Codex to create them and help write the final report.

One advantage was efficiency. AI helped me complete coding, visualization, and reporting work faster than I could have done by myself in the same amount of time. I found its summaries of figures and results clearer. It also helped explain possible reasons for the results and express the analysis using appropriate statistical terms. In this project, I found AI reliable for applying standard models when we provide clear workflow, although the code and outputs still needed checking. Its explanations also helped me understand the models and their results.

One disadvantage was that AI sometimes did extra work that I had not requested, which used additional time and computing resources. Its figures also did not always match what I had in mind. Titles and labels could sound mechanical, be difficult to understand, or contain too much text. I therefore needed to give more specific instructions and review the figures and wording to make them clear and suitable for our presentation.

Source: [Asher AI reflection](ASHER_AI_REFLECTION.md).

### Yan Yan

I used AI to explain Random Forest concepts, debug Python code, and organize report drafts. It saved time on routine coding, but clear answers sometimes made me feel more confident than my understanding justified. I therefore checked the data splits and threshold procedure myself and practiced explaining the main steps without AI. This revealed gaps in my understanding. AI supported the work, while I remained responsible for the methods and conclusions.

Source: [Yan AI statement](YAN_YAN_AI_USE.md).

### Wenqing Zhao

- **What I used AI for:** I used Codex and ChatGPT to help me understand the dataset, my assigned tasks, and the different steps of the analysis. I also used Codex to help write and debug Python code. I used the existing group documentation template, which was generated by ChatGPT, as a reference. ChatGPT also helped me draft my individual contribution statement.
- **What it helped me do:** AI helped me organize data and gave me ideas for the format of the report or statement.
- **What did not work or needed correction:** Sometimes AI did not fully understand the report requirements or my assigned tasks. I still needed to review its work and add missing details myself.
- **How I verified the work:** I reran the code myself and reviewed the generated figures and results.
- **Effect on my workload:** AI saved me a lot of time, especially when organizing data.
- **Effect on my understanding:** AI improved my efficiency and helped me understand statistical methods. However, I still needed to check whether it understood the requirements correctly; otherwise, the results could be biased.

Source: [Wenqing AI statement](WENQING_AI_USE.md).

## Contributions

Tianyi prepared the data and baseline and coordinated shared evaluation. Haiyi compared the logistic models and checked coefficient stability and reproducibility. Yan led the random forest analysis and integration. Wenqing developed and evaluated the decision tree. Asher ran and interpreted the linear and RBF SVMs and coordinated meetings and presentation planning. [Tianyi](Tianyi_Lu_Contribution.md) · [Haiyi](HAIYI_XIONG_CONTRIBUTION.md) · [Yan](YAN_YAN_CONTRIBUTION.md) · [Wenqing](WENQING_CONTRIBUTION.md) · [Asher](ASHER_CONTRIBUTION.md)

## Reproducing the analysis

The tables draw on the shared [results archive](../results/final_nested). The learning-curve and feature-group figures summarize the saved secondary analyses. The individual analysis links above document the separate diagnostic runs and their settings.

From the repository root, use a fresh output directory for a full rerun.

```bash
python3 -m pip install -r requirements.txt -r src/yan/random_forest/requirements.txt
python3 src/final_analysis.py nested --output results/reproduction_complete --no-resume --no-import-svm
```

The learning-curve analysis uses the model settings recorded in the saved primary folds. Copy those files into a separate output directory to reproduce the secondary analyses.

```bash
mkdir -p results/reproduction_secondary
cp results/final_nested/outer_fold_metrics_*.csv results/reproduction_secondary/
python3 src/final_analysis.py learning-curves --output results/reproduction_secondary
python3 src/final_analysis.py feature-sets --output results/reproduction_secondary
```

The following runs the SVM replay against the shared archive and runs the tests.

```bash
python3 scripts/asher/run.py --output results/reproduction_svm --repeats 10 --verify-against results/final_nested
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

See the [setup instructions](../README.md) and [SVM reproduction guide](ASHER_SVM_REPRODUCIBILITY.md) for software versions and additional details.

## Data citation

Wolberg, W., Mangasarian, O., Street, N., and Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

We recoded the outcome, sorted by record ID, standardized predictors within the relevant training sets for linear models and SVMs, and derived model predictions, tables, and figures. The original files are in [data/raw](../data/raw).
