"""Model adapters; importing the domain never imports torch."""
from __future__ import annotations
import numpy as np


class TorchModelBackend:
    def __init__(self, model, device=None, output_adapter=None):
        import torch
        self._model = model
        if device is None:
            tensors = list(model.parameters()) + list(model.buffers())
            device = tensors[0].device if tensors else torch.device("cpu")
        self._device = device
        self._output_adapter = output_adapter or (lambda output: output)

    def _forward(self, tensor):
        return self._output_adapter(self._model(tensor))

    def predict(self, images):
        import torch
        with torch.no_grad():
            tensor = torch.as_tensor(np.array(images, copy=True), device=self._device)
            return self._forward(tensor).detach().cpu().numpy()


class DifferentiableModelBackend(TorchModelBackend):
    def differentiate(self, images, objective=None):
        import torch
        batch = torch.tensor(images, device=self._device, requires_grad=True)
        scores = self._forward(batch)
        if scores.ndim != 2 or scores.shape[0] != len(images) or not torch.isfinite(scores).all():
            raise ValueError("invalid differentiable model output")
        if objective is not None:
            loss = objective.tensor_loss(scores)
            gradient = torch.autograd.grad(loss.sum(), batch)[0]
            value = (loss.detach().cpu().numpy(), gradient.detach().cpu().numpy().reshape(len(batch), -1))
        else:
            rows = [torch.autograd.grad(scores[:, k].sum(), batch,
                                       retain_graph=k+1 < scores.shape[1])[0].reshape(len(batch), -1)
                    for k in range(scores.shape[1])]
            value = torch.stack(rows, 1).detach().cpu().numpy()
        return scores.detach().cpu().numpy(), value


"""Remote transport adapter; validation and accounting stay in QueryService."""


class RemoteModelBackend:
    def __init__(self, request_channel, model_id, timeout=120.):
        self._request_channel = request_channel
        self._model_id = model_id
        self._timeout = timeout

    def predict(self, images):
        return self._request_channel.predict(
            images, model_id=self._model_id, timeout=self._timeout)
