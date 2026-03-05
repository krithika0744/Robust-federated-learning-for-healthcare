import torch


def add_dp_noise(model, noise_scale=0.01):

    for param in model.parameters():

        noise = torch.normal(mean=0, std=noise_scale, size=param.data.size())

        param.data += noise

    return model