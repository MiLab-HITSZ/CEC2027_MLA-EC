"""COCO2017 classification reader with platform metadata and stable sample identity."""
import json
import pickle
from pathlib import Path
import numpy as np
from PIL import Image
from mlae.datasets.training_base import TrainingClassificationDataset

class COCO2017(TrainingClassificationDataset):
    def __init__(self, root, transform=None, phase='train'):
        self.root = Path(root)
        self.phase = phase
        self.transform = transform
        self.image_dir = str(self.root / f'{phase}2017')
        self.img_list = json.loads((self.root / f'{phase}_anno.json').read_text())
        self.cat2idx = json.loads((self.root / 'category.json').read_text())
        self.num_classes = len(self.cat2idx)
        self.inp_name = str(self.root / 'glove_word2vec.pkl')
        self.adj_path = str(self.root / 'coco_adj.pkl')
        with open(self.inp_name, 'rb') as stream:
            self.inp = pickle.load(stream)

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        item = self.img_list[index]
        filename = item['file_name']
        with Image.open(Path(self.image_dir) / filename) as source:
            image = source.convert('RGB')
        if self.transform:
            image = self.transform(image)
        target = np.full(self.num_classes, -1, dtype=np.float32)
        target[item['labels']] = 1
        return (image, filename, self.inp), target

    def name(self):
        return 'coco2017'
