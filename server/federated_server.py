from aggregation.multikrum import multi_krum


def aggregate_models(weights1, weights2, weights3):

    weight_list = [weights1, weights2, weights3]

    print("\nServer aggregating models using Multi-Krum...")

    aggregated_weights = multi_krum(weight_list)

    print("Aggregation completed.")

    return aggregated_weights