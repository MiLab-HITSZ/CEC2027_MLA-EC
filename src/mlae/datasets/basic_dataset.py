import os
from torch.utils import data
from abc import ABC, abstractmethod
from pathlib import Path

class BaseClassificationDataset(data.Dataset, ABC):
    """A base class for multi-label classification datasets."""

    def __init__(self, transform=None, phase='train', generated_root=None):
        """Initialize the dataset, optionally overriding the generated-split root."""
        super().__init__()
        self.transform = transform
        self.phase = phase
        self.generated_root = (
            Path(generated_root).expanduser().resolve()
            if generated_root is not None else None
        )
        if self.judgeOriginPhase(phase):
            self.image_dir = self.originImageDir()
        else:
            self.image_dir = self.imageDir(phase)

    @abstractmethod
    def get_number_classes(self):
        """Return the number of classes in the dataset. This method must be implemented by the subclass."""
        pass

    @abstractmethod
    def adj_filepath(self):
        pass

    @abstractmethod
    def inp_filepath(self):
        pass

    @abstractmethod
    def name(self):
        pass

    @abstractmethod
    def outputFileter(self, filterIds, phase):
        pass

    @abstractmethod
    def instanceDir(self, phase):
        pass

    def instanceGenerateDir(self, phase):
        if self.generated_root is not None:
            return str(self.generated_root / self.name() / phase)
        dir_path = Path(__file__).resolve().parent
        path = dir_path.parent
        path_csv = path / 'project' / 'adv_filter_data' / self.name() / phase
        return str(path_csv)

    @abstractmethod
    def originImageDir(self):
        pass

    @abstractmethod
    def imageName(self, index):
        pass

    def imageDir(self, phase):
        path_csv = self.instanceGenerateDir(phase)
        return os.path.join(path_csv, 'images')

    @abstractmethod
    def judgeOriginPhase(self, phase):
        pass
