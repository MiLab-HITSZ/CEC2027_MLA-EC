"""Common metadata for historical training datasets; sample/label formats stay unchanged."""
from pathlib import Path
from mlae.datasets.basic_dataset import BaseClassificationDataset

class TrainingClassificationDataset(BaseClassificationDataset):
    """Compatibility base for training readers with different constructor signatures.

    Existing readers initialize their own transforms, roots and splits. Unsupported
    export/metadata operations raise explicitly rather than inventing information.
    """
    def __init__(self, *args, transform=None, phase='train', **kwargs):
        self.transform = transform
        self.phase = phase

    def get_number_classes(self):
        for name in ('num_classes', 'n_classes', 'num_labels'):
            value = getattr(self, name, None)
            if value is not None: return int(value)
        for name in ('dataset', 'base', 'voc'):
            value = getattr(self, name, None)
            if hasattr(value, 'get_number_classes'): return value.get_number_classes()
        for name in ('class_names', 'classes', 'categories', 'cat2idx'):
            value = getattr(self, name, None)
            if value is not None: return len(value)
        for name in ('targets', 'labels', 'Y', 'y'):
            value = getattr(self, name, None)
            if getattr(value, 'ndim', 0) == 2: return value.shape[1]
            if isinstance(value, (list, tuple)) and value and getattr(value[0], 'ndim', 0) == 1: return len(value[0])
        raise NotImplementedError('This reader does not expose class-count metadata')

    def name(self):
        name = type(self).__name__.lower()
        for key in ('coco2017', 'coco2014', 'voc2007', 'voc2012', 'nuswide', 'scene', 'msrc', 'awa'):
            if key in name.replace('_', ''): return key
        return name

    def adj_filepath(self):
        value = getattr(self, 'adj_path', None)
        if value is None: raise NotImplementedError('No label graph configured for this reader')
        return str(value)

    def inp_filepath(self):
        value = getattr(self, 'inp_name', None)
        if value is None: raise NotImplementedError('No word vectors configured for this reader')
        return str(value)

    def outputFileter(self, filterIds, phase):
        raise NotImplementedError('Filtered exports are supported by the platform dataset readers')

    def instanceDir(self, phase):
        return str(getattr(self, 'root', getattr(self, 'image_dir', '.')))

    def originImageDir(self):
        return str(getattr(self, 'image_dir', getattr(self, 'root', '.')))

    def imageName(self, index):
        for name in ('image_names', 'image_paths', 'filenames', 'paths', 'images', 'img_list'):
            value = getattr(self, name, None)
            if value is not None:
                item = value[index]
                if isinstance(item, dict): return item.get('file_name', item.get('name'))
                if isinstance(item, (tuple, list)): item = item[0]
                return str(item)
        raise NotImplementedError('This reader does not expose image filenames')

    def judgeOriginPhase(self, phase):
        return phase in ('train', 'val', 'test', 'trainval')
