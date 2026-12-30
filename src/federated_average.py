"""Simple federated averaging simulation.

Each client keeps raw data locally and sends only model weights.
The server averages client weights to produce a global model.
"""

clients = {
    "hospital_a": [0.82, 0.41, 0.67],
    "bank_b": [0.76, 0.52, 0.61],
    "phone_group_c": [0.88, 0.37, 0.72],
}

def federated_average(client_weights):
    totals = [0.0] * len(next(iter(client_weights.values())))
    for weights in client_weights.values():
        for i, value in enumerate(weights):
            totals[i] += value
    return [round(value / len(client_weights), 4) for value in totals]

if __name__ == "__main__":
    print("Client model updates received. Raw data stays local.")
    for name, weights in clients.items():
        print(name, weights)
    print("Global model after federated averaging:", federated_average(clients))
