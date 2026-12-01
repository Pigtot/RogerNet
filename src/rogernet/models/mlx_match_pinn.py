# MLX twin of the match adapter, including the original frozen PINN field weights.
import mlx.core as mx
from mlx import nn


class MLXMatchPINN(nn.Module):
    def __init__(self, torch_model):
        super().__init__()

        def linear_copy(layer):
            result = nn.Linear(layer.in_features, layer.out_features)
            result.weight = mx.array(layer.weight.detach().numpy())
            result.bias = mx.array(layer.bias.detach().numpy())
            return result

        self.context_in = linear_copy(torch_model.image_context[0])
        self.context_out = linear_copy(torch_model.image_context[2])
        self.field_in = linear_copy(torch_model.field_in)
        self.hidden = [linear_copy(layer) for layer in torch_model.field_hidden]
        self.field_out = linear_copy(torch_model.field_out)
        self.endpoints = linear_copy(torch_model.endpoints)
        self.freeze(keys=["field_in", "hidden", "field_out"])

    def __call__(self, observations):
        batch = observations.shape[0]
        context = mx.tanh(
            self.context_out(mx.tanh(self.context_in(observations.reshape(batch, 32))))
        )
        tau = mx.broadcast_to(mx.array([0, 0.25, 0.5, 1.0])[None, :, None], (batch, 4, 1))
        coords = mx.broadcast_to(context[:, None, :], (batch, 4, context.shape[-1]))
        field = mx.tanh(self.field_in(mx.concatenate((coords, tau), axis=-1)))
        for layer in self.hidden:
            field = mx.tanh(layer(field))
        return self.endpoints(self.field_out(field).reshape(batch, 24)).reshape(batch, 7, 2)
