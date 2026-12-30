# Microplastic Raman classification

Compares preprocessing methods and machine learning models for naming the polymer in a microplastic Raman spectrum.

**Status:** work in progress.

## Data
The spectra come from the public SLoPP and SLoPP-E Raman libraries of microplastics (Munno et al., 2020, *Analytical Chemistry*, doi:10.1021/acs.analchem.9b03626). They are not included here. Download them and place them in `datasets/`:

```
datasets/SLoPP/
datasets/SLoPP-E/
datasets/SLoPP and SLoPP-E Spectra Itemized_Public.xlsx
```

After removing classes with fewer than 5 spectra, 233 spectra from 14 classes are used.

## Run
```
pip install -r requirements.txt
python src/prepare_slopp.py                      # put all spectra on one Raman grid
python src/train_raman_models.py                 # compare 7 models
python src/experiment_raman_preprocessing.py     # compare preprocessing methods
```

## Results so far
Seven models, one fixed split (47 test spectra). Full table: `results/model_comparison.csv`.

| Model | Test balanced accuracy | Test macro F1 | Cross-validated balanced accuracy |
|---|---|---|---|
| Logistic regression | 0.865 | 0.821 | 0.806 ± 0.079 |
| Linear SVM | 0.820 | 0.808 | 0.755 ± 0.082 |
| Histogram gradient boosting | 0.702 | 0.686 | 0.625 ± 0.062 |
| Random forest | 0.644 | 0.660 | 0.680 ± 0.049 |

In the preprocessing comparison, a Savitzky-Golay first derivative with SNV and logistic regression did best, with a cross-validated balanced accuracy of 0.874 ± 0.050.

## Limits
- The test set is small, so differences of a few points between models are not reliable.
- Spectra of the same item may appear in both training and test sets. A split by item would be stricter.
- The best preprocessing was chosen by cross-validation on the same data, so 0.874 is probably a little optimistic.

## Author
John Paul S. AI coding assistance (Claude) was used while preparing this repository.
