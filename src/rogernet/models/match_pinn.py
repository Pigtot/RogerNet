# Fit image-coordinate adapters around the frozen free-flight field from RogerNet's M3 PINN.
from __future__ import annotations

import torch
from torch import nn


class MatchPINN(nn.Module):
    """Transfer the physics-trained state field into a supervised broadcast forecast.

    Neither image axis is a calibrated world coordinate. A trainable adapter maps the eight
    past marks into the field's latent context. Its only route to the endpoint head is through
    the frozen PINN's position/velocity features queried at 0, 0.125, 0.25 and 0.5 s. A separate
    learned readout estimates the seven image endpoints, including after possible contacts.
    """

    def __init__(self, prior):
        super().__init__()
        context_size = prior.context.out_features
        self.image_context = nn.Sequential(
            nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, context_size), nn.Tanh()
        )
        self.field_in = prior.field_in.requires_grad_(False)
        self.field_hidden = prior.field_hidden.requires_grad_(False)
        self.field_out = prior.field_out.requires_grad_(False)
        self.register_buffer("tau", torch.tensor([0, 0.25, 0.5, 1.0]).view(1, 4, 1))
        self.endpoints = nn.Linear(4 * 6, 7 * 2)

    def forward(self, observations):
        context = self.image_context(observations.flatten(1))
        # Same smooth field and weights as ConditionalPINN.field; inference needs only its value.
        w = self.field_in.weight
        encoded = nn.functional.linear(context, w[:, :-1], self.field_in.bias)
        field = torch.tanh(encoded[:, None, :] + self.tau * w[:, -1])
        for layer in self.field_hidden:
            field = torch.tanh(layer(field))
        states = self.field_out(field)
        return self.endpoints(states.flatten(1)).reshape(-1, 7, 2)
