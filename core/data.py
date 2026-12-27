
import os
import sys
import glob
import hashlib
import json
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


# change this to your data root
DATA_DIR = '../data/'

def download_modelnet40():
    if not os.path.exists(DATA_DIR):
        os.mkdir(DATA_DIR)
    if not os.path.exists(os.path.join(DATA_DIR, 'modelnet40_ply_hdf5_2048')):
        os.mkdir(os.path.join(DATA_DIR, 'modelnet40_ply_hdf5_2048'))
        www = 'https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip'
        zipfile = os.path.basename(www)
        os.system('wget %s --no-check-certificate; unzip %s' % (www, zipfile))
        os.system('mv %s %s' % (zipfile[:-4], DATA_DIR))
        os.system('rm %s' % (zipfile))


def download_shapenetpart():
    if not os.path.exists(DATA_DIR):
        os.mkdir(DATA_DIR)
    if not os.path.exists(os.path.join(DATA_DIR, 'shapenet_part_seg_hdf5_data')):
        os.mkdir(os.path.join(DATA_DIR, 'shapenet_part_seg_hdf5_data'))
        www = 'https://shapenet.cs.stanford.edu/media/shapenet_part_seg_hdf5_data.zip'
        zipfile = os.path.basename(www)
        os.system('wget %s --no-check-certificate; unzip %s' % (www, zipfile))
        os.system('mv %s %s' % (zipfile[:-4], os.path.join(DATA_DIR, 'shapenet_part_seg_hdf5_data')))
        os.system('rm %s' % (zipfile))


def load_data_normal(partition):
    f = h5py.File(os.path.join(DATA_DIR, 'modelnet40_normal', 'normal_%s.h5'%partition), 'r+')
    data = f['xyz'][:].astype('float32')
    label = f['normal'][:].astype('float32')
    f.close()
    return data, label


def load_data_cls(partition, sort_files=False):
    download_modelnet40()
    all_data = []
    all_label = []
    files = glob.glob(os.path.join(DATA_DIR, 'modelnet40*hdf5_2048', '*%s*.h5'%partition))
    if sort_files:
        files = sorted(files)
    for h5_name in files:
        f = h5py.File(h5_name, 'r+')
        data = f['data'][:].astype('float32')
        label = f['label'][:].astype('int64')
        f.close()
        all_data.append(data)
        all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_data, all_label


def load_data_partseg(partition):
    download_shapenetpart()
    all_data = []
    all_label = []
    all_seg = []
    if partition == 'trainval':
        file = glob.glob(os.path.join(DATA_DIR, 'shapenet_part_seg_hdf5_data', 'hdf5_data', '*train*.h5')) \
               + glob.glob(os.path.join(DATA_DIR, 'shapenet_part_seg_hdf5_data', 'hdf5_data', '*val*.h5'))
    else:
        file = glob.glob(os.path.join(DATA_DIR, 'shapenet_part_seg_hdf5_data', 'hdf5_data', '*%s*.h5'%partition))
    for h5_name in file:
        f = h5py.File(h5_name, 'r+')
        data = f['data'][:].astype('float32')
        label = f['label'][:].astype('int64')
        seg = f['pid'][:].astype('int64')
        f.close()
        all_data.append(data)
        all_label.append(label)
        all_seg.append(seg)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    all_seg = np.concatenate(all_seg, axis=0)
    return all_data, all_label, all_seg


def translate_pointcloud(pointcloud):
    xyz1 = np.random.uniform(low=2./3., high=3./2., size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])
       
    translated_pointcloud = np.add(np.multiply(pointcloud, xyz1), xyz2).astype('float32')
    return translated_pointcloud


def jitter_pointcloud(pointcloud, sigma=0.01, clip=0.02):
    N, C = pointcloud.shape
    pointcloud += np.clip(sigma * np.random.randn(N, C), -1*clip, clip)
    return pointcloud


def rotate_pointcloud(pointcloud):
    theta = np.pi*2 * np.random.uniform()
    rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)],[np.sin(theta), np.cos(theta)]])
    pointcloud[:,[0,2]] = pointcloud[:,[0,2]].dot(rotation_matrix) # random rotation (x,z)
    return pointcloud


class ModelNet40(Dataset):
    def __init__(self, num_points, partition='train'):
        self.data, self.label = load_data_cls(partition)
        self.num_points = num_points
        self.partition = partition        

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        if self.partition == 'train':
            pointcloud = translate_pointcloud(pointcloud)
            #pointcloud = rotate_pointcloud(pointcloud)
            np.random.shuffle(pointcloud)
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]

def stratified_holdout_indices(data, labels, partition, split_path, split_seed,
                               dataset, num_classes, source_order):
    """Persist and verify a sample-level 90/10 split of official training data."""
    fingerprint = hashlib.sha256()
    fingerprint.update(memoryview(data))
    fingerprint.update(memoryview(labels))
    digest = fingerprint.hexdigest()
    if not os.path.exists(split_path):
        if partition != 'train':
            raise FileNotFoundError('Create the split using the training partition first')
        from sklearn.model_selection import train_test_split
        train_idx, val_idx = train_test_split(
            np.arange(len(data)), test_size=0.1, random_state=split_seed,
            stratify=labels.reshape(-1))
        manifest = {
            'dataset': dataset, 'source_partition': 'train',
            'source_order': source_order,
            'source_sha256': digest, 'source_count': len(data),
            'split_seed': split_seed, 'val_fraction': 0.1,
            'train_indices': sorted(train_idx.tolist()),
            'val_indices': sorted(val_idx.tolist()),
            'train_class_counts': np.bincount(labels[train_idx].reshape(-1), minlength=num_classes).tolist(),
            'val_class_counts': np.bincount(labels[val_idx].reshape(-1), minlength=num_classes).tolist(),
        }
        os.makedirs(os.path.dirname(os.path.abspath(split_path)), exist_ok=True)
        with open(split_path, 'x') as f:
            json.dump(manifest, f, indent=2)
            f.write('\n')
    with open(split_path) as f:
        manifest = json.load(f)
    if (manifest.get('dataset') != dataset or manifest['source_sha256'] != digest or manifest['source_count'] != len(data)
            or manifest['split_seed'] != split_seed or manifest['val_fraction'] != 0.1):
        raise ValueError('Split manifest does not match the training data or split settings')
    train_idx = np.asarray(manifest['train_indices'], dtype=np.int64)
    val_idx = np.asarray(manifest['val_indices'], dtype=np.int64)
    combined = np.concatenate([train_idx, val_idx])
    if (not np.array_equal(np.sort(combined), np.arange(len(data)))
            or len(val_idx) != int(np.ceil(len(data) * 0.1))):
        raise ValueError('Invalid split: indices must be disjoint and cover the training set')
    return train_idx if partition == 'train' else val_idx


class ModelNet40Holdout(ModelNet40):
    """A persisted, stratified 90/10 split of the official training set only."""
    def __init__(self, num_points, partition, split_path, split_seed=2026):
        if partition not in ('train', 'val', 'test'):
            raise ValueError('partition must be train, val or test')
        self.num_points = num_points
        self.partition = partition
        if partition == 'test':
            self.data, self.label = load_data_cls('test', sort_files=True)
            return

        data, labels = load_data_cls('train', sort_files=True)
        self.indices = stratified_holdout_indices(
            data, labels, partition, split_path, split_seed, 'modelnet40', 40,
            'sorted HDF5 paths, then within-file row order')
        self.data, self.label = data[self.indices], labels[self.indices]


class ScanObjectNN(Dataset):
    def __init__(self, num_points, partition='train'):
        if partition not in ('train', 'test'):
            raise ValueError('ScanObjectNN partition must be train or test')
        prefix = 'training' if partition == 'train' else 'test'
        path = os.path.join(DATA_DIR, 'scanobjectnn', 'main_split',
                            prefix + '_objectdataset_augmentedrot_scale75.h5')
        with h5py.File(path, 'r') as f:
            self.data = f['data'][:].astype('float32')
            self.label = f['label'][:].astype('int64').reshape(-1, 1)
        self.num_points = num_points
        self.partition = partition

    def __getitem__(self, item):
        # Keep the same sampling and augmentation as ModelNet40.
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        if self.partition == 'train':
            pointcloud = translate_pointcloud(pointcloud)
            np.random.shuffle(pointcloud)
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]


class ScanObjectNNHoldout(ScanObjectNN):
    """Stratified sample-level holdout within PB_T50_RS official training data."""
    def __init__(self, num_points, partition, split_path, split_seed=2026):
        if partition not in ('train', 'val', 'test'):
            raise ValueError('partition must be train, val or test')
        super().__init__(num_points, 'test' if partition == 'test' else 'train')
        self.partition = partition
        if partition == 'test':
            return
        self.indices = stratified_holdout_indices(
            self.data, self.label, partition, split_path, split_seed, 'scanobjectnn', 15,
            'PB_T50_RS main_split/training_objectdataset_augmentedrot_scale75.h5 row order')
        self.data = self.data[self.indices]
        self.label = self.label[self.indices]


class ModelNetNormal(Dataset):
    def __init__(self, num_points, partition='train'):
        self.data, self.label = load_data_normal(partition)
        self.num_points = num_points
        self.partition = partition

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item][:self.num_points]
        if self.partition == 'train':
            #pointcloud = translate_pointcloud(pointcloud)
            idx = np.arange(0, pointcloud.shape[0], dtype=np.int64)
            np.random.shuffle(idx)
            pointcloud = self.data[item][idx]
            label = self.label[item][idx]
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]

class ShapeNetPart(Dataset):
    def __init__(self, num_points=2048, partition='train', class_choice=None):
        self.data, self.label, self.seg = load_data_partseg(partition)
        self.cat2id = {'airplane': 0, 'bag': 1, 'cap': 2, 'car': 3, 'chair': 4, 
                       'earphone': 5, 'guitar': 6, 'knife': 7, 'lamp': 8, 'laptop': 9, 
                       'motor': 10, 'mug': 11, 'pistol': 12, 'rocket': 13, 'skateboard': 14, 'table': 15}
        self.seg_num = [4, 2, 2, 4, 4, 3, 3, 2, 4, 2, 6, 2, 3, 3, 3, 3]
        self.index_start = [0, 4, 6, 8, 12, 16, 19, 22, 24, 28, 30, 36, 38, 41, 44, 47]
        self.num_points = num_points
        self.partition = partition        
        self.class_choice = class_choice

        if self.class_choice != None:
            id_choice = self.cat2id[self.class_choice]
            indices = (self.label == id_choice).squeeze()
            self.data = self.data[indices]
            self.label = self.label[indices]
            self.seg = self.seg[indices]
            self.seg_num_all = self.seg_num[id_choice]
            self.seg_start_index = self.index_start[id_choice]
        else:
            self.seg_num_all = 50
            self.seg_start_index = 0

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        seg = self.seg[item][:self.num_points]
        if self.partition == 'trainval':
            pointcloud = translate_pointcloud(pointcloud)
            indices = list(range(pointcloud.shape[0]))
            np.random.shuffle(indices)
            pointcloud = pointcloud[indices]
            seg = seg[indices]
        return pointcloud, label, seg

    def __len__(self):
        return self.data.shape[0]
