# Research Notes

## Current experiment

The repository now contains a reproducible phishing-detection experiment using
the OpenML PhishingWebsites dataset. Five simulated clients receive non-IID
partitions of the training data, train logistic-regression models locally, and
send parameters to a FedAvg server. Raw rows are not pooled in the federated
settings.

The comparison includes centralized training, FedAvg, and FedAvg with update
clipping plus Gaussian noise. See the README and `results/` directory for the
configuration and measured metrics.

## Privacy interpretation

Federated learning reduces raw data exposure, but it is not automatically
private. Model updates may support membership inference, property inference,
or reconstruction attacks, especially when clients are few or updates are
observed repeatedly.

The clipping/noise setting in this repository is an empirical privacy-utility
test. It does not claim a formal differential-privacy guarantee because the
experiment does not yet implement sampling assumptions or privacy accounting
across communication rounds.

## Risks to study

- Gradient or model-update inversion
- Membership and property inference
- Malicious client poisoning and backdoor attacks
- Uneven client data distribution and client drift
- Client dropout and unreliable participation
- Server-side observation of individual updates

## Defenses and next experiments

- Secure aggregation so the server sees only combined updates
- Formal differential privacy with clipping, sampling, and epsilon accounting
- Robust aggregation against poisoning clients
- Client authentication and anomaly detection
- Homomorphic encryption or secure multiparty computation for aggregation
- Stronger non-IID partitions and client-dropout simulations
- Neural network models and communication-compression methods
