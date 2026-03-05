from preprocessing.data_preprocessing import load_dataset, split_features_labels, normalize_features
from models.heart_models import HeartDiseaseModel

from clients.hospital1_client import train_local_model
from clients.hospital2_client import hospital2_train
from clients.hospital3_client import hospital3_train

from server.federated_server import aggregate_models
from evaluation.metrics import evaluate_model

from security.digital_signature import generate_keys, sign_message, verify_message

import torch
data1 = load_dataset("dataset/heart_disease1.csv")
data2 = load_dataset("dataset/heart_disease2.csv")
data3 = load_dataset("dataset/heart_disease3.csv")

X1, y1 = split_features_labels(data1)
X2, y2 = split_features_labels(data2)
X3, y3 = split_features_labels(data3)

X1 = normalize_features(X1)
X2 = normalize_features(X2)
X3 = normalize_features(X3)

print("Hospital 1 data:", X1.shape)
print("Hospital 2 data:", X2.shape)
print("Hospital 3 data:", X3.shape)

input_size = X1.shape[1]

model = HeartDiseaseModel(input_size)
sample = torch.tensor(X1, dtype=torch.float32)
output = model(sample)
print("Model output shape:", output.shape)

private1, public1 = generate_keys()
private2, public2 = generate_keys()
private3, public3 = generate_keys()


print("\n----- Federated Training Round -----")


# Hospital 1 Training
weights1 = train_local_model(model, X1, y1)

# Hospital 2 Training
weights2 = hospital2_train(model, X2, y2)

# Hospital 3 Training
weights3 = hospital3_train(model, X3, y3)

print("\nAll hospitals completed local training.")


msg1 = b"hospital1_update"
msg2 = b"hospital2_update"
msg3 = b"hospital3_update"

sig1 = sign_message(private1, msg1)
sig2 = sign_message(private2, msg2)
sig3 = sign_message(private3, msg3)

print("\nVerifying hospital signatures...")

if verify_message(public1, msg1, sig1):
    print("Hospital 1 verified")

if verify_message(public2, msg2, sig2):
    print("Hospital 2 verified")

if verify_message(public3, msg3, sig3):
    print("Hospital 3 verified")


print("\nSending model updates to server...")

global_weights = aggregate_models(weights1, weights2, weights3)
model.load_state_dict(global_weights)
print("Global model updated.")

acc, prec, rec, f1 = evaluate_model(model, X1, y1)

print("\nEvaluation Results")

print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1 Score:", f1)