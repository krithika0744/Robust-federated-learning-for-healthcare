from clients.hospital1_client import train_local_model


def hospital3_train(model, X, y):

    print("\nTraining model at Hospital 3...")

    weights = train_local_model(model, X, y)

    print("Hospital 3 training completed.")

    return weights