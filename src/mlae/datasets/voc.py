import csv
import os
import os.path
import tarfile
from urllib.parse import urlparse
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image
import pickle
from mlae.datasets.basic_dataset import BaseClassificationDataset
from pathlib import Path
object_categories = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']

def read_image_label(file):
    data = dict()
    with open(file, 'r') as f:
        for line in f:
            tmp = line.split(' ')
            name = tmp[0]
            label = int(tmp[-1])
            data[name] = label
    return data

def read_object_labels(root, dataset, set):
    path_labels = os.path.join(root, 'VOCdevkit', dataset, 'ImageSets', 'Main')
    labeled_data = dict()
    num_classes = len(object_categories)
    for i in range(num_classes):
        file = os.path.join(path_labels, object_categories[i] + '_' + set + '.txt')
        data = read_image_label(file)
        if i == 0:
            for (name, label) in data.items():
                labels = np.zeros(num_classes)
                labels[i] = label
                labeled_data[name] = labels
        else:
            for (name, label) in data.items():
                labeled_data[name][i] = label
    return labeled_data

def write_object_labels_csv(file, labeled_data):
    print('[dataset] write file %s' % file)
    with open(file, 'w', newline='') as csvfile:
        fieldnames = ['name']
        fieldnames.extend(object_categories)
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for (name, labels) in labeled_data.items():
            example = {'name': name}
            for i in range(20):
                example[fieldnames[i + 1]] = int(labels[i])
            writer.writerow(example)
    csvfile.close()

def read_object_labels_csv(file, header=True):
    images = []
    num_categories = 0
    with open(file, 'r') as f:
        reader = csv.reader(f)
        rownum = 0
        for row in reader:
            if header and rownum == 0:
                header = row
            else:
                if num_categories == 0:
                    num_categories = len(row) - 1
                name = row[0]
                labels = np.asarray(row[1:num_categories + 1]).astype(np.float32)
                labels = torch.from_numpy(labels)
                item = (name, labels)
                images.append(item)
            rownum += 1
    return images

def write_object_labels_csv_cat(file, images, object_categories):
    """
    将 images 写入 CSV 文件，保证 read_object_labels_csv 可以读取
    Args:
        file (str or Path): 输出 CSV 文件路径
        images (list of tuples): 每个元素是 (name, labels)，labels 是 torch.Tensor 或 list/numpy
        object_categories (list of str): 类别名称列表
    """
    print('[dataset] write file', file)
    with open(file, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['name'] + object_categories
        writer.writerow(header)
        for (name, labels) in images:
            if isinstance(labels, torch.Tensor):
                labels = labels.tolist()
            writer.writerow([name] + labels)
    print(f'[dataset] saved {len(images)} items to {file}')

def find_images_classification(root, dataset, set):
    path_labels = os.path.join(root, 'VOCdevkit', dataset, 'ImageSets', 'Main')
    images = []
    file = os.path.join(path_labels, set + '.txt')
    with open(file, 'r') as f:
        for line in f:
            images.append(line)
    return images

class Voc2007Classification(BaseClassificationDataset):

    def __init__(
        self, root, transform=None, phase='train', inp_name=None, generated_root=None
    ):
        self.root = root
        self.path_devkit = os.path.join(root, 'VOCdevkit')
        self.path_images = os.path.join(root, 'VOCdevkit', 'VOC2007', 'JPEGImages')
        super().__init__(
            transform=transform, phase=phase, generated_root=generated_root
        )
        path_csv = self.instanceDir(phase)
        file_csv = os.path.join(path_csv, 'classification_' + self.phase + '.csv')
        dir_path = os.path.dirname(os.path.abspath(__file__))
        inp_name = dir_path + '/files/voc2007/voc_glove_word2vec.pkl'
        self.adj_path = dir_path + '/files/voc2007/voc_adj.pkl'
        if not os.path.exists(file_csv):
            if not os.path.exists(path_csv):
                os.makedirs(path_csv)
            labeled_data = read_object_labels(self.root, 'VOC2007', self.phase)
            write_object_labels_csv(file_csv, labeled_data)
        self.classes = object_categories
        self.images = read_object_labels_csv(file_csv)
        if inp_name is not None:
            with open(inp_name, 'rb') as f:
                self.inp = pickle.load(f)
            self.inp_name = inp_name
        else:
            self.inp = None
            self.inp_name = None
        print('[dataset] VOC 2007 classification set=%s number of classes=%d  number of images=%d' % (set, len(self.classes), len(self.images)))

    def __getitem__(self, index):
        (path, target) = self.images[index]
        img = Image.open(os.path.join(self.image_dir, path + '.jpg')).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        if self.inp is None:
            return ((img, path), target)
        else:
            return ((img, path, self.inp), target)

    def __len__(self):
        return len(self.images)

    def get_number_classes(self):
        return len(self.classes)

    def adj_filepath(self):
        return self.adj_path

    def inp_filepath(self):
        return self.inp_name

    def name(self):
        return 'voc2007'

    def judgeOriginPhase(self, phase):
        if phase in ['train', 'trainval', 'val', 'test']:
            return True
        else:
            return False

    def instanceDir(self, phase):
        if self.judgeOriginPhase(phase):
            path_csv = Path(self.root) / 'files' / 'VOC2007'
            return str(path_csv)
        else:
            return self.instanceGenerateDir(phase)

    def outputFileter(self, filterIds, phase):
        if self.judgeOriginPhase(phase):
            raise 'outputFileter failed: phase already in the dataset!'
        path_csv = self.instanceDir(phase)
        file_csv = os.path.join(path_csv, 'classification_' + phase + '.csv')
        new_images = [self.images[i] for i in filterIds]
        if not os.path.exists(file_csv):
            if not os.path.exists(path_csv):
                os.makedirs(path_csv)
            write_object_labels_csv_cat(file_csv, new_images, self.classes)
        return new_images

    def originImageDir(self):
        return self.path_images

    def imageName(self, index):
        (path, target) = self.images[index]
        return path + '.jpg'

class Voc2012Classification(BaseClassificationDataset):

    def __init__(
        self, root, transform=None, phase='train', inp_name=None, generated_root=None
    ):
        self.root = root
        self.path_devkit = os.path.join(root, 'VOCdevkit')
        self.path_images = os.path.join(root, 'VOCdevkit', 'VOC2012', 'JPEGImages')
        super().__init__(
            transform=transform, phase=phase, generated_root=generated_root
        )
        path_csv = self.instanceDir(phase)
        file_csv = os.path.join(path_csv, 'classification_' + self.phase + '.csv')
        if not os.path.exists(file_csv):
            if not os.path.exists(path_csv):
                os.makedirs(path_csv)
            labeled_data = read_object_labels(self.root, 'VOC2012', self.phase)
            write_object_labels_csv(file_csv, labeled_data)
        self.classes = object_categories
        self.images = read_object_labels_csv(file_csv)
        dir_path = os.path.dirname(os.path.abspath(__file__))
        inp_name = dir_path + '/files/voc2012/voc_glove_word2vec.pkl'
        self.adj_path = dir_path + '/files/voc2012/voc_adj.pkl'
        if inp_name is not None:
            with open(inp_name, 'rb') as f:
                self.inp = pickle.load(f)
            self.inp_name = inp_name
        else:
            self.inp = None
            self.inp_name = None
        print('[dataset] VOC 2012 classification set=%s number of classes=%d  number of images=%d' % (set, len(self.classes), len(self.images)))

    def __getitem__(self, index):
        (path, target) = self.images[index]
        img = Image.open(os.path.join(self.image_dir, path + '.jpg')).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        if self.inp is None:
            return ((img, path), target)
        else:
            return ((img, path, self.inp), target)

    def __len__(self):
        return len(self.images)

    def get_number_classes(self):
        return len(self.classes)

    def adj_filepath(self):
        return self.adj_path

    def inp_filepath(self):
        return self.inp_name

    def name(self):
        return 'voc2012'

    def outputFileter(self, filterIds, phase):
        if self.judgeOriginPhase(phase):
            raise 'outputFileter failed: phase already in the dataset!'
        path_csv = self.instanceDir(phase)
        file_csv = os.path.join(path_csv, 'classification_' + phase + '.csv')
        new_images = [self.images[i] for i in filterIds]
        if not os.path.exists(file_csv):
            if not os.path.exists(path_csv):
                os.makedirs(path_csv)
            write_object_labels_csv_cat(file_csv, new_images, self.classes)
        return new_images

    def judgeOriginPhase(self, phase):
        if phase in ['train', 'trainval', 'val']:
            return True
        else:
            return False

    def instanceDir(self, phase):
        if self.judgeOriginPhase(phase):
            path_csv = Path(self.root) / 'files' / 'VOC2012'
            return str(path_csv)
        else:
            return self.instanceGenerateDir(phase)

    def originImageDir(self):
        return self.path_images

    def imageName(self, index):
        (path, target) = self.images[index]
        return path + '.jpg'
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import random
import shutil
