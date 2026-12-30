# Privacy-Preserving Federated Learning for Phishing Detection

A reproducible research experiment on training a phishing-detection model across
simulated clients without centralizing their raw records.

This project connects my research interests in privacy-preserving machine
learning, federated learning, AI-driven cybersecurity, and secure cloud systems.

## Research question

Can several organizations collaboratively train a useful phishing detector when
each organization keeps its raw website records local and shares only model
parameters?

## Dataset

- **Dataset:** [OpenML PhishingWebsites](https://www.openml.org/d/4534)
- **Records:** 11,055
- **Features:** 30 website and URL characteristics
- **Task:** legitimate website (0) versus suspicious/phishing website (1)
- **Phishing/suspicious fraction:** 44.3%
- **Split:** 8,844 training and 2,211 test records for each seed

The dataset is downloaded by scikit-learn on the first run and cached under
`data/`, which is excluded from Git.

## Method

The experiment compares three settings using logistic regression:

1. **Centralized:** training rows are pooled, as in a conventional system.
2. **FedAvg:** training rows are split across five simulated clients with a
   non-IID Dirichlet partition (`alpha=0.5`). Each client trains locally for
   three epochs per round. The server combines client parameters using
   sample-weighted federated averaging for 20 communication rounds.
3. **FedAvg + clipping/noise:** each client update is clipped to L2 norm 1.0
   and Gaussian noise (`sigma=0.02`) is added before aggregation.

Results are averaged over three random seeds: 7, 21, and 42. In the federated
settings, raw training rows remain in the simulated client partitions; only
model coefficients and intercepts are exchanged.

## Results

Mean test performance across three seeds:

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Centralized | 0.9183 | 0.9202 | 0.8932 | 0.9064 | 0.9743 |
| FedAvg | 0.9248 | 0.9319 | 0.8959 | 0.9134 | 0.9788 |
| FedAvg + clipping/noise | 0.9273 | 0.9337 | 0.9000 | 0.9165 | 0.9790 |

In this small experiment, FedAvg remained competitive with centralized
training while avoiding a pooled raw training set. The clipping/noise setting
did not reduce F1 in these three runs; that should be interpreted cautiously
because the dataset is small, the model is linear, and the noise level is low.

![F1 score by communication round](results/f1_by_round.svg)

Estimated federated parameter traffic is 49,600 bytes for five clients, 20
rounds, 31 float64 parameters, counting one upload and one download per client
per round. This excludes protocol, encryption, and metadata overhead.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run_experiment.py
```

Optional settings:

```bash
python src/run_experiment.py --clients 10 --rounds 30 --local-epochs 2 --noise-sigma 0.05
```

The original minimal averaging example is still available:

```bash
python src/federated_average.py
```

## Outputs

- `results/metrics_summary.csv` - mean and standard deviation by method
- `results/metrics_by_seed.csv` - result for every seed
- `results/round_history.csv` - federated metrics after every round
- `results/f1_by_round.svg` - F1 progression chart
- `results/experiment_metadata.json` - dataset, configuration, and assumptions

## Limitations and next steps

- Clients are simulated on one machine; this is not a deployed distributed
  system.
- Feature scaling currently uses training-set statistics. A production
  federated system should use fixed public scaling or privacy-preserving
  statistics.
- Clipping plus Gaussian noise is evaluated empirically. No formal
  differential-privacy epsilon is claimed because privacy accounting across
  rounds is not implemented.
- Model updates can still leak information. Secure aggregation, client
  authentication, robust aggregation, and attack evaluation remain future work.
- Next experiments: stronger non-IID partitions, client dropout, poisoning
  attacks, secure aggregation simulation, and a neural network model.

## Research connection

Related areas: privacy-preserving ML, federated learning, homomorphic
encryption, secure aggregation, AI cybersecurity, and resilient cloud systems.

Author: Mohammad Somon Sikder  
Website: https://somonsikder.netlify.app/  
Google Scholar: https://scholar.google.com/citations?user=ejviBUgAAAAJ&hl=en  
ORCID: https://orcid.org/0009-0000-8428-3025
