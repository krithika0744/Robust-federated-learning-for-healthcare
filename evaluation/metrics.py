from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate_model(model, X, y):

    import torch

    X_tensor = torch.tensor(X, dtype=torch.float32)

    outputs = model(X_tensor).detach().numpy()

    predictions = (outputs > 0.5).astype(int)

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions)
    recall = recall_score(y, predictions)
    f1 = f1_score(y, predictions)

    return accuracy, precision, recall, f1