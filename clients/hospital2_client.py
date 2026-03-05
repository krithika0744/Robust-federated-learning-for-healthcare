from clients.hospital1_client import train_local_model


def hospital2_train(model, X, y):

    print("\nTraining model at Hospital 2...")

    weights = train_local_model(model, X, y)

    print("Hospital 2 training completed.")

    return weights