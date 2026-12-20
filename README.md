# ML IDS: Machine-Learning Intrusion Detection System

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AubreyFry/ml-intrusion-detection/blob/main/ML_IDS_Project.ipynb)

A Python intrusion detection system that learns what normal and malicious network traffic look like from six public datasets, then flags attacks in new traffic. Random Forest is the main model. A neural network, a linear SVM and a set of signature rules are tested against it.

- **Detection:** Random Forest caught 92.2% to 99.8% of attacks on five of the six datasets, and 80% on the sixth.
- **Accuracy:** 90% or higher on five of the six datasets, scored on 1,045,535 test records in all.
- **Model comparison:** Random Forest had a higher ROC AUC than the neural network and the linear SVM on all six datasets. Signature rules caught at most 22% of attacks.
- **Security:** 18 vulnerabilities found and fixed. Bandit and pip-audit scans come back clean.
- **Easy to run:** one Python file and a Colab notebook that installs, self-tests, trains and reports in about 35 minutes.

## Results

Version 1.4.0, Random Forest, scored on each dataset's own test records. Datasets that come with official test files are scored on those, and the other two use a random 80/20 split.

| Dataset | Test records | Accuracy | Detection rate | False-positive rate |
|---|---:|---:|---:|---:|
| CIC-IDS2017 | 321,429 | 99.8% | 99.8% | 0.1% |
| CIC-DDoS2019 | 306,201 | 98.6% | 99.4% | 5.5% |
| KDD Cup 1999 | 311,029 | 94.2% | 93.7% | 3.8% |
| NSL-KDD | 22,544 | 90.7% | 92.2% | 11.1% |
| Cybersecurity Threat Detection | 2,000 | 90.0% | 80.0% | 9.6% |
| UNSW-NB15 | 82,332 | 86.2% | 97.5% | 27.7% |

All three numbers are for attack vs. benign, at the alert threshold the tool picked for each dataset. Detection rate is the share of attack records flagged, and false-positive rate is the share of benign records flagged. The goals were 90% accuracy, 90% detection and false positives at or under 10%. Random Forest met all three on CIC-IDS2017, CIC-DDoS2019 and KDD Cup 1999. See [Limitations](#limitations) for the other three.

### Random Forest vs. the other approaches

ROC AUC on the same test records (1.0 is perfect, 0.5 is guessing):

| Dataset | Random Forest | Neural network | Linear SVM |
|---|---:|---:|---:|
| CIC-IDS2017 | 0.9999 | 0.9994 | 0.9915 |
| CIC-DDoS2019 | 0.9987 | 0.9870 | 0.9490 |
| KDD Cup 1999 | 0.9766 | 0.9764 | 0.9763 |
| NSL-KDD | 0.9602 | 0.9424 | 0.9348 |
| Cybersecurity Threat Detection | 0.8916 | 0.8565 | 0.8492 |
| UNSW-NB15 | 0.9757 | 0.9721 | 0.8596 |

The tool also runs 18 hand-written signature rules as a stand-in for a traditional signature-based IDS. They caught 0.8% to 22.1% of attacks, against 80.0% to 99.8% for Random Forest, because a rule only catches an attack someone has already written a rule for.

### Same datasets, random split

Official test files are harder: several include attack types that never appear in the training files. When every dataset is split at random instead (the notebook's `SAME_DISTRIBUTION` option), Random Forest scores:

| Dataset | Accuracy | Detection rate | False-positive rate |
|---|---:|---:|---:|
| CIC-IDS2017 | 99.8% | 99.7% | 0.1% |
| CIC-DDoS2019 | 99.8% | 99.8% | 0.1% |
| KDD Cup 1999 | 99.9% | 99.8% | 0.1% |
| NSL-KDD | 99.6% | 99.5% | 0.4% |
| Cybersecurity Threat Detection | 90.0% | 80.0% | 9.6% |
| UNSW-NB15 | 90.8% | 90.8% | 9.2% |

CIC-IDS2017 and Cybersecurity Threat Detection have no official test files, so they use a random split in both runs.

### Charts

**Accuracy and detection across versions.** Each point is a full training run, from version 1.1.0 to 1.4.0.

![Line charts of Random Forest accuracy and detection rate for each dataset, version 1.1.0 to 1.4.0](charts/accuracy_trend.png)

**Confusion matrix, CIC-IDS2017.** Between 97.7% and 99.9% of each class is labeled correctly, except malware at 91.5%.

![Random Forest confusion matrix for CIC-IDS2017, as counts and as shares of each class](charts/confusion_matrix_cic_ids2017.png)

**ROC curves, NSL-KDD.** Every model on the same test records. The dot marks Random Forest's alert threshold.

![ROC curves for every model on NSL-KDD](charts/roc_curves_nsl_kdd.png)

## How it works

`python ml_ids.py train` runs the whole pipeline in one pass:

1. **Read:** finds every data file in the data folder, including inside zip and gzip archives, and works out its layout and which column holds the labels.
2. **Clean:** standardizes column names (`Destination Port`, `Dst Port` and `dport` all become `dst_port`), maps 114 raw attack labels to 8 categories, removes exact duplicates, fills missing and infinite values with training medians, and drops identifiers such as IP addresses and timestamps.
3. **Split:** uses each dataset's official test files when it has them, and a stratified 80/20 split otherwise. A leakage guard removes training rows that repeat another dataset's test records. Datasets with matching columns share one model.
4. **Train:** Random Forest (tuned automatically), a linear SVM, a neural network, Isolation Forest, Random Forest + Isolation Forest, 18 signature rules and a majority-class baseline. Models are compared on validation data, then Random Forest, the neural network and Isolation Forest are retrained on training plus validation data.
5. **Set alert thresholds:** picks a threshold for each dataset on held-out data, aiming for 90% detection while keeping false positives at or under 10%. When both can't be met, the 10% cap wins.
6. **Report:** writes an HTML report, metrics as JSON and CSV, every chart as a PNG, a run log, and the saved models.

## Security

Every input file, archive and saved model is treated as untrusted.

- **Archives:** read with limits on size, member count and compression ratio, which guard against decompression bombs.
- **Saved models:** stored with skops instead of pickle, and loaded only after a SHA-256 check and only with an allowlist of types.
- **Outputs:** CSV files are protected against spreadsheet formula injection. HTML reports escape all text that comes from input files and block scripts with a Content-Security-Policy.

A dedicated security review found 18 vulnerabilities, 13 in `ml_ids.py` and 5 in the notebook, each mapped to a CWE and an OWASP Top 10:2025 category. All 18 are fixed, and the self-test checks each fix. The most common category was A10 Mishandling of Exceptional Conditions: 7 ways crafted input could crash or stall a run. On version 1.4.0, Bandit (static analysis) reports no issues and pip-audit (dependency scan) reports no known vulnerabilities.

## Run it

### In Google Colab

1. Download the datasets below and put each one in its own folder under `MyDrive/ML_IDS/data/` in Google Drive, for example `data/NSL-KDD/`. Zip and `.gz` files can stay compressed.
2. Open `ML_IDS_Project.ipynb` in Colab with the badge at the top of this page.
3. Choose **Runtime > Run all** and let Colab mount your Google Drive.

The notebook installs anything missing, writes `ml_ids.py`, runs the 46-check self-test, trains on every dataset and shows the results. A full run on all six datasets takes about 35 minutes. Each run's report, metrics, charts and log are saved in `MyDrive/ML_IDS/results/`, and the models in `MyDrive/ML_IDS/models/`.

### From the command line

Requires Python 3.11 or newer.

```bash
pip install pandas numpy scikit-learn scipy matplotlib joblib pyarrow skops
python ml_ids.py selftest                         # 46 checks on generated data
python ml_ids.py inspect --data ML_IDS/data       # show how each file will be read
python ml_ids.py train --data ML_IDS/data         # train, test and write the report
python ml_ids.py evaluate --file new_labeled.csv  # score the saved models on another labeled file
python ml_ids.py predict --file new_traffic.csv   # flag records and recommend an alert or a block
```

Run `python ml_ids.py <command> -h` to see a command's options.

### Datasets

| Dataset | Test set | Test records |
|---|---|---:|
| [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) | Random 80/20 split | 321,429 |
| [CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html) | Official test files | 306,201 |
| [KDD Cup 1999](https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html) | Official test file | 311,029 |
| [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) | Official test file | 22,544 |
| [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | Official test file | 82,332 |
| [Cybersecurity Threat Detection](https://www.kaggle.com/datasets/dhrubangtalukdar/cybersecurity-threat-detection-dataset) | Random 80/20 split | 2,000 |

The links go to each dataset's original source. I downloaded my copies from Kaggle. The datasets are not included in this repo, and each one has its own terms of use.

## How I built it

I built this for CSIT 2033 Programming for Cybersecurity at Trine University. The project called for building the IDS with an AI tool, then finding and fixing its errors and vulnerabilities. Claude (Anthropic) wrote the code from my prompts, and Microsoft Copilot reviewed it independently. I tested every version on the real datasets in Colab and fed the results back to Claude as follow-up notes.

1. **Build:** one Python file and a Colab notebook, with the datasets, models, outputs and security rules spelled out.
2. **Error review:** Claude found and fixed its own errors. This review and my notes from test runs produced versions 1.1.0 to 1.2.2.
3. **Vulnerability review:** Claude audited its own code, fixed the 18 vulnerabilities and gave me Bandit and pip-audit cells to run.
4. **Independent error review:** Copilot looked for bugs, crash paths and mistakes in how the models were tested.
5. **Independent vulnerability review:** Copilot reviewed the code assuming an attacker controls the input files, archives and saved models.

Copilot raised 17 possible problems. I checked each one against the code: 3 were fixed in version 1.4.0, 2 were deliberate design choices that the report now shows, 4 were already handled, 1 I kept on purpose, and 7 did not apply.

| Version | First run (2026) | What changed |
|---|---|---|
| 1.4.0 | Dec 3 | 80/20 split for datasets without official test files; final Random Forest retrained on training plus validation data; fixes from Copilot's review |
| 1.3.0–1.3.1 | Nov 20 | Security review: 18 vulnerabilities fixed; Pillow upgraded after pip-audit |
| 1.2.2 | Nov 18 | Fewer false positives, a data cleaning table, signature rules for the new datasets |
| 1.2.1 | Nov 14 | An alert threshold for each dataset, Random Forest + Isolation Forest, the accuracy trend chart; CIC-DDoS2019 and UNSW-NB15 added |
| 1.0.0–1.2.0 | Late Oct–Nov 5 | First build and the first rounds of error fixes |

## Limitations

- **UNSW-NB15 false positives:** 27.7% of benign test records are flagged, against 9.2% on a random split. Its official test file looks quite different from its training file.
- **NSL-KDD false positives:** 11.1%, just over the 10% goal. The low alert threshold that lets the model catch attack types it never trained on also flags more benign traffic.
- **Small dataset:** Cybersecurity Threat Detection has only 400 attacks in 10,000 records, so its test set holds 80 attacks. Random Forest catches 64 of them.
- **Models don't transfer:** trained on CIC-IDS2017 alone, the model caught 0.6% of CIC-DDoS2019's attacks. Each model learns its own dataset's traffic, not attacks in general.
- **Recorded data only:** the tool scores flow and connection records from files. It does not capture live traffic.

## What's in this repo

| File | What it is |
|---|---|
| `ml_ids.py` | The IDS, in one Python file (version 1.4.0) |
| `ML_IDS_Project.ipynb` | The Colab notebook: setup, self-test, training and results |
| `charts/` | The charts in this README, from the official 1.4.0 run |

## Credits

Built as a two-person group project for CSIT 2033 Programming for Cybersecurity, Trine University, fall 2026. This repository is maintained by Aubrey Freiburger.

## License

Apache License 2.0. See LICENSE.

The licence covers the code in this repository. Datasets and other third-party material keep their own terms.
