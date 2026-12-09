"""Metadata-preserving subset used by the unified evaluator."""
from torch.utils.data import Subset
from mlae.datasets.training_base import TrainingClassificationDataset

class DatasetView(Subset, TrainingClassificationDataset):
    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def imageName(self, index):
        return self.dataset.imageName(self.indices[index])

    def get_number_classes(self):
        return self.dataset.get_number_classes()

    def name(self):
        return self.dataset.name()

    def adj_filepath(self):
        return self.dataset.adj_filepath()

    def inp_filepath(self):
        return self.dataset.inp_filepath()
