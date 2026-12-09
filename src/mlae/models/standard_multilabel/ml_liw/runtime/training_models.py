"""Training uses logits; inference uses probabilities from the same architecture."""
from .models import Inceptionv3Rank as _Inceptionv3Rank

class Inceptionv3Rank(_Inceptionv3Rank):

    def forward(self, images):
        x = (images.permute(0, 2, 3, 1) - self.mean) / self.std
        return self.model(x.permute(0, 3, 1, 2))
