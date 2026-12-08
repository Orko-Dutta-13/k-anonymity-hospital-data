# k-anonymity and re-identification risk on hospital data (Diabetes 130-US Hospitals)

A short experiment: if a hospital table were released with only a few attributes an outsider might know (age band, gender, race, admission type/source, length of stay, main diagnosis, payer), how many patients would be unique or nearly unique, and what does it cost in data quality to make the table k-anonymous?

## Data

- UCI Machine Learning Repository, "Diabetes 130-US Hospitals for Years 1999-2008": <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008>
- 101,766 hospital encounters, 47 attributes, 130 US hospitals. The dataset is licensed under CC BY 4.0. Citation: Clore, Cios, DeShazo and Strack (2014), Diabetes 130-US Hospitals for Years 1999-2008, UCI Machine Learning Repository, DOI 10.24432/C5230J. The data is not included in this repository.
- Original study: Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates*, BioMed Research International.
- The dataset is already de-identified (no names, no ZIP codes, no exact dates; age is in 10-year bands). **"Original values" below therefore means the values as published, not truly raw data.** This experiment does not link the data to any outside source and does not try to identify anyone; it measures uniqueness only.

## Method

1. Keep one row per patient (first encounter of each `patient_nbr`): 71,518 patients from 101,766 encounters.
2. Define six nested quasi-identifier (QI) sets, adding one group of attributes at a time:
   Q1 age + gender, Q2 + race, Q3 + admission type/source, Q4 + length of stay, Q5 + main diagnosis (3-digit ICD-9), Q6 + payer.
3. For each set, compute the equivalence classes (patients sharing the same QI values) and the share of patients who are unique (k = 1) and the average re-identification risk. Average risk is the mean of 1/k over patients: the chance of a correct match if the attacker knows the target is in the table and knows all QI values.
4. Generalise the QIs (age into 4 bands, rare races merged, admission codes grouped, length of stay into 3 bins, diagnosis into ICD-9 chapters, payer into 5 groups) and repeat.
5. Reach k = 5 and k = 10 by suppressing records in classes smaller than k; report the share of records removed.
6. Check what k-anonymity does not protect: classes where every patient has the same outcome (readmitted within 30 days or not).
7. Utility check: 3-fold cross-validated AUC of a logistic-regression model for "readmitted within 30 days", using the QIs plus 7 numeric clinical attributes, on the original versus the generalised and suppressed table.

## Results

### Re-identification risk (`results/risk_by_qi_set.csv`)

| QI set | Unique, original values | Unique, generalised | Avg. risk, original values | Avg. risk, generalised |
|---|---|---|---|---|
| Q1 age+gender | 0.00% | 0.00% | 0.03% | 0.01% |
| Q2 +race | 0.01% | 0.00% | 0.17% | 0.03% |
| Q3 +admission | 0.71% | 0.01% | 2.46% | 0.30% |
| Q4 +length of stay | 5.15% | 0.07% | 11.31% | 0.83% |
| Q5 +main diagnosis | 44.75% | 2.09% | 57.70% | 7.10% |
| Q6 +payer | 62.59% | 6.26% | 73.67% | 15.18% |

Risk stays low while only demographic and admission attributes are known. It rises sharply once the main diagnosis is added (Q4 to Q5: 5.15% to 44.75% of patients unique). Generalisation removes most of this (Q5: 2.09% unique).

![Share of unique patients by QI set](results/unique_share_by_qi_set.png)

### Cost of reaching k = 5 and k = 10 (`results/k5_suppression.csv`, `results_k10/k10_suppression.csv`)

| QI set | Suppressed, k=5 | Suppressed, k=10 | Avg. risk after, k=5 | Avg. risk after, k=10 |
|---|---|---|---|---|
| Q1 age+gender | 0.00% | 0.00% | 0.01% | 0.01% |
| Q2 +race | 0.00% | 0.00% | 0.03% | 0.03% |
| Q3 +admission | 0.09% | 0.27% | 0.26% | 0.24% |
| Q4 +length of stay | 0.40% | 1.15% | 0.65% | 0.54% |
| Q5 +main diagnosis | 7.80% | 15.00% | 3.15% | 2.13% |
| Q6 +payer | 18.95% | 32.54% | 5.18% | 3.13% |

Doubling k from 5 to 10 roughly doubles the records lost at Q5 and Q6 (7.80% to 15.00%, and 18.95% to 32.54%), while the average risk falls by only about a third to 40% (Q5: 3.15% to 2.13%; Q6: 5.18% to 3.13%). The worst case for any single record is 1/k (20% at k = 5, 10% at k = 10); the averages are lower because most classes are larger than k.

### Homogeneity: records in classes where nobody was readmitted within 30 days (`k5_homogeneity.csv`, `k10_homogeneity.csv`)

| QI set | k=5 | k=10 |
|---|---|---|
| Q1 age+gender | 0.00% | 0.00% |
| Q2 +race | 0.00% | 0.00% |
| Q3 +admission | 0.44% | 0.34% |
| Q4 +length of stay | 1.11% | 0.69% |
| Q5 +main diagnosis | 9.72% | 5.86% |
| Q6 +payer | 17.77% | 10.01% |

In no class was every patient readmitted within 30 days (0.0% at every level). But for a share of records the class has no readmission at all, so an attacker who knows a target's QI values learns "not readmitted within 30 days" with certainty even though the class has at least k members. Larger k mixes the classes more (Q6: 17.77% to 10.01%). Because readmission within 30 days is a minority outcome, many of these classes arise by chance, so this is a weak form of disclosure; the choice of sensitive attribute matters.

### Utility: 3-fold cross-validated AUC for "readmitted within 30 days" (`k5_utility_auc.csv`, `k10_utility_auc.csv`)

| QI set | AUC original (n=71,518) | AUC k=5 (n kept) | AUC k=10 (n kept) |
|---|---|---|---|
| Q3 +admission | 0.5782 | 0.5820 (71,452) | 0.5818 (71,324) |
| Q5 +main diagnosis | 0.5995 | 0.5963 (65,939) | 0.5940 (60,789) |
| Q6 +payer | 0.6044 | 0.6000 (57,963) | 0.6005 (48,243) |

The differences between the original and the anonymised tables are small (at most about 0.006 AUC), which is within what 3-fold cross-validation on different sample sizes can produce, so I do not read a trend into them. The baseline model itself is weak (AUC about 0.58 to 0.60), so there is little predictive value to lose in this test.

## What I take from it

- For this dataset, demographic and admission attributes alone give little re-identification risk; the main diagnosis is the attribute that makes patients unique.
- Generalisation plus suppression to k = 5 removes most of the risk, but at the full set of attributes (Q6) it costs about 19% of the records (33% at k = 10), with diminishing returns for the larger k.
- k-anonymity alone still leaves attribute disclosure in homogeneous classes, so it is not a complete protection.
- Suppression is not random: the records removed are unusual combinations (for example rare diagnoses), so the remaining table under-represents atypical patients.

## Limitations

- One dataset, one set of attributes; the QI choices are assumptions about what an outsider might know. The Q6 risk assumes an attacker who knows all eight attributes, including the main diagnosis code and the payer, which is a strong assumption.
- The data is already coarsened by its publishers (see Data), so the "original values" are not raw.
- The generalisation rules are hand-chosen and not optimal; dedicated tools (for example ARX) search for better hierarchies.
- Suppression is not random, and the utility test is on a smaller, more typical subset.
- k-anonymity does not protect against homogeneity or background-knowledge attacks; l-diversity or differential privacy would be the next step.
- The utility test uses one simple model and metric, and the baseline is weak.
- "Unknown" values are treated as an ordinary category. Patients are taken from their first encounter only.
- US data from 1999 to 2008.

## How to run

```
pip install -r requirements.txt
python kanon_experiment.py diabetic_data.csv --k 5
python kanon_experiment.py diabetic_data.csv --k 10 --outdir results_k10
```

Download the data from the UCI page above and pass the path to `diabetic_data.csv`. Each run takes a minute or two and writes CSV files and a chart to the output folder.


