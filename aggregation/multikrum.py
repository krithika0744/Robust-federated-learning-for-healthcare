import numpy as np


def flatten_weights(weights):
    
    flat = []

    for key in weights:
        flat.extend(weights[key].cpu().numpy().flatten())

    return np.array(flat)


def multi_krum(weight_list, f=1):

    n = len(weight_list)

    flat_weights = [flatten_weights(w) for w in weight_list]

    scores = []

    for i in range(n):

        distances = []

        for j in range(n):

            if i != j:
                dist = np.linalg.norm(flat_weights[i] - flat_weights[j])
                distances.append(dist)

        distances.sort()

        score = sum(distances[:n - f - 2])

        scores.append(score)

    selected_index = np.argmin(scores)

    return weight_list[selected_index]