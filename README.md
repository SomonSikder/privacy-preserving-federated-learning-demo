# Privacy-Preserving Federated Learning Demo

A small research-oriented demo showing how federated learning can train a shared model without centralizing raw client data.

This project connects to my research interests in privacy-preserving machine learning, federated learning, AI-driven cybersecurity, and secure cloud systems.

## Why this matters

Many AI systems need sensitive data from hospitals, banks, phones, and organizations. Centralizing that data creates privacy and security risk. Federated learning keeps raw data on client devices and shares only model updates.

## What this demo shows

- Multiple simulated clients with separate local datasets
- Local training on each client
- Federated averaging of model updates
- Privacy discussion: what is shared, what is not shared, and remaining risks
- Security discussion: poisoning, inference attacks, secure aggregation, differential privacy

## Project structure

```text
src/
  federated_average.py   Simple federated averaging simulation
docs/
  research-notes.md      Privacy and security notes
```

## Run

```bash
python3 src/federated_average.py
```

## Research connection

Related research areas: privacy-preserving ML, federated learning, homomorphic encryption, secure aggregation, AI cybersecurity, and resilient cloud systems.

Author: Mohammad Somon Sikder  
Website: https://somonsikder.netlify.app/  
Google Scholar: https://scholar.google.com/citations?user=ejviBUgAAAAJ&hl=en
