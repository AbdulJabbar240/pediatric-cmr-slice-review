# Detecting simulated motion in short-axis cardiac MR phantoms

## Question and design

Can a classifier that sees the spatial arrangement of pixels distinguish reference slices from their motion-corrupted partners more accurately than a classifier using global gradient summaries?

We generated 160 synthetic subjects with a smooth torso boundary and two simplified ventricular regions on a 32 × 32 grid. Subject-specific radius, position and blood-pool intensity are shared across three slice levels. Each level contributes one reference and one corrupted slice. The generator shifts the reference by one to four pixels horizontally, replaces its odd Fourier rows with those of the shifted image, then reconstructs the magnitude. Both images receive the same sampled noise field. Each label describes the applied operation. The shapes, parameter ranges and class prevalence are simulation choices.

## Protocol

Seed 41 assigns 100 subjects to training (600 images), 30 to validation (180) and 30 to testing (180). All levels and both members of a pair stay together. The logistic model uses the mean and standard deviation of absolute differences along each image axis. The MLP uses 1,024 pixel intensities, ReLU hidden layers of 64 and 16 units, Adam and L2 regularization (alpha 0.01). Both models standardize features using training data. The validation threshold maximizes accuracy, with ties resolved in favor of the lowest threshold. Classes are balanced in each split. Training and evaluation use one computational thread.

## Findings

| Model | Threshold | Sensitivity | Specificity | AUROC | Average precision |
|---|---:|---:|---:|---:|---:|
| Gradient texture + logistic regression | 0.4225 | 82/90 (91.1%) | 66/90 (73.3%) | 0.9122 | 0.9049 |
| Pixel MLP | 0.9114 | 84/90 (93.3%) | 89/90 (98.9%) | 0.9983 | 0.9983 |

At their validation-selected thresholds, the MLP missed six corrupted slices and flagged one reference slice. The texture baseline missed eight and flagged 24 reference slices. Two runs with seed 41 produced identical metrics and per-slice prediction files in the tested environment. The four unit tests passed.

## Interpretation and limits

The pixel model can use the location of displaced signal, which the gradient summaries discard. This experiment does not isolate which pixels drove its decisions. Both training and test data share centered geometry, image dimensions, acquisition direction and a single corruption mechanism. Repeated slices within a subject are correlated. A different simulator, scanner protocol or class prevalence could change the results. No pediatric scans, clinical review decisions, age-specific anatomy or disease labels were used. Testing pediatric use would require independent scans and reader-defined quality labels.

## Data, terms and implementation sources

The original phantom generator is the data source. Running it creates all images locally, with no third-party dataset or patient records. The released CSV contains only generated subject indices, levels, simulated labels and predictions. The accompanying source code and generated outputs are available under the MIT license.

* [NumPy two-dimensional FFT](https://numpy.org/doc/stable/reference/generated/numpy.fft.fft2.html)
* [scikit-learn MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
* [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
