# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
import hashlib
import re
import numpy as np
import argparse
import random

from blueprint.ml import Dataset, TRAIN, TEST, VAL, freeze, storage
from blueprint.ml import augmenters as aug

from .lapa import LaPa
from .celebamask_hq import CelebAMaskHQ
from .aflw import AFLW_19
from .ibug300w import IBUG300W
from .wflw import WFLW


class _IndexedDataset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def sample_name(self, index):
        return self.dataset.sample_name(self.indices[index])


def _split_grouped_indices(indices, group_names, rng, val_ratio):
    groups = {}
    group_order = []
    for index, group_name in zip(indices, group_names):
        if group_name not in groups:
            groups[group_name] = []
            group_order.append(group_name)
        groups[group_name].append(index)

    val_size = max(1, round(len(indices) * val_ratio))
    val_groups = set()
    selected_size = 0
    rng.shuffle(group_order)
    for group_name in group_order:
        val_groups.add(group_name)
        selected_size += len(groups[group_name])
        if selected_size >= val_size:
            break

    val_indices = [
        index for index, group_name in zip(indices, group_names)
        if group_name in val_groups
    ]
    train_indices = [
        index for index, group_name in zip(indices, group_names)
        if group_name not in val_groups
    ]
    return train_indices, val_indices


def _split_partitioned_indices(
        indices, group_names, rng, partition_names, val_ratio):
    partitions = {}
    partition_order = []
    for index, group_name, partition_name in zip(
            indices, group_names, partition_names):
        if partition_name not in partitions:
            partitions[partition_name] = []
            partition_order.append(partition_name)
        partitions[partition_name].append((index, group_name))

    val_indices = []
    train_indices = []
    for partition_name in partition_order:
        partition_samples = partitions[partition_name]
        partition_indices, partition_groups = zip(*partition_samples)
        partition_train, partition_val = _split_grouped_indices(
            list(partition_indices), list(partition_groups), rng, val_ratio)
        train_indices.extend(partition_train)
        val_indices.extend(partition_val)
    return train_indices, val_indices


def _split_dataset(
        dataset, group_names, val_ratio, partition_names=None):
    """Split a dataset into reproducible training and validation subsets.

    In grouped mode (default), each value in ``group_names`` identifies
    a group that must remain entirely in one subset (i.e. multiple faces from
    the same image).

    If ``partition_names`` is supplied, each value in ``group_names``
    identifies a group within the corresponding partition, and each
    partition contributes its own approximately ``val_ratio`` validation
    subset. Complete groups are selected, rather than individual samples,
    so multiple crops of one source image remain in the same subset.
    """
    indices = list(range(len(dataset)))
    seed_source = (
        f'{dataset.__class__.__module__}.{dataset.__class__.__qualname__}'
    ).encode()
    seed = int.from_bytes(hashlib.sha256(seed_source).digest()[:8], 'big')
    rng = random.Random(seed)
    if partition_names is not None:
        train_indices, val_indices = _split_partitioned_indices(
            indices, group_names, rng, partition_names, val_ratio)
    else:
        train_indices, val_indices = _split_grouped_indices(
            indices, group_names, rng, val_ratio)
    return _IndexedDataset(dataset, train_indices), _IndexedDataset(
        dataset, val_indices)


def freeze_lapa(data_root):
    print('Freezing LaPa ...')
    ds_train = LaPa(os.path.join(data_root, 'LaPa'), TRAIN)
    ds_val = LaPa(os.path.join(data_root, 'LaPa'), VAL)
    ds_test = LaPa(os.path.join(data_root, 'LaPa'), TEST)
    print(f'train: {len(ds_train)}, val: {len(ds_val)}, '
          f'test: {len(ds_test)}')

    aug_512 = [
        aug.With('landmarks', 'face_align_pts',
                 lambda landmarks:landmarks[[104, 105, 54, 84, 90], :]),
        aug.With('face_align_pts', 'align_matrix',
                 aug.GetFaceAlignMatrix(target_shape=(512, 512))),
        aug.Filter(['image', 'label', 'align_matrix'])
    ]

    ds_train_aug = ds_train.augment(aug_512)
    ds_val_aug = ds_val.augment(aug_512)
    ds_test_aug = ds_test.augment(aug_512)

    freeze(ds_val_aug, os.path.join(data_root, 'LaPa.val.zip'),
           {'image': storage.IMAGE_JPG,
            'label': storage.IMAGE_LABEL}, with_prog=True)
    freeze(ds_test_aug, os.path.join(data_root, 'LaPa.test.zip'),
           {'image': storage.IMAGE_JPG,
            'label': storage.IMAGE_LABEL}, with_prog=True)
    freeze(ds_train_aug, os.path.join(data_root, 'LaPa.train.zip'),
           {'image': storage.IMAGE_JPG,
            'label': storage.IMAGE_LABEL}, with_prog=True)


def freeze_celebamaskhq(data_root):
    print('Freezing CelebAMaskHQ ...')
    ds_train = CelebAMaskHQ(os.path.join(data_root, 'CelebAMask-HQ'), TRAIN)
    ds_val = CelebAMaskHQ(os.path.join(data_root, 'CelebAMask-HQ'), VAL)
    ds_test = CelebAMaskHQ(os.path.join(data_root, 'CelebAMask-HQ'), TEST)
    print(f'train: {len(ds_train)}, val: {len(ds_val)}, '
          f'test: {len(ds_test)}')

    aug_512 = [
        aug.AttachConstData('align_matrix', np.eye(3, dtype=np.float32)),
        aug.Filter(['image', 'label', 'align_matrix'])
    ]

    ds_train_aug = ds_train.augment(aug_512)
    ds_val_aug = ds_val.augment(aug_512)
    ds_test_aug = ds_test.augment(aug_512)

    freeze(ds_val_aug, os.path.join(data_root, 'CelebAMaskHQ.val.zip'),
           {'image': storage.IMAGE_JPG,
            'label': storage.IMAGE_LABEL}, with_prog=True)
    freeze(ds_test_aug, os.path.join(data_root, 'CelebAMaskHQ.test.zip'),
           {'image': storage.IMAGE_JPG,
            'label': storage.IMAGE_LABEL}, with_prog=True)
    freeze(ds_train_aug, os.path.join(data_root, 'CelebAMaskHQ.train.zip'),
           {'image': storage.IMAGE_JPG,
            'label': storage.IMAGE_LABEL}, with_prog=True)


def _ibug300w_image_group(im_path):
    filename = os.path.basename(im_path)
    stem, extension = os.path.splitext(filename)
    if extension.lower() == '.jpg' and re.fullmatch(r'\d+_\d+', stem):
        stem = stem.rsplit('_', 1)[0]
        filename = stem + extension
    return os.path.dirname(im_path), filename


def freeze_aflw19(data_root, val_ratio):
    print('Freezing AFLW19 ...')
    ds_train = AFLW_19(os.path.join(data_root, 'AFLW-19'), split=TRAIN)
    ds_test = AFLW_19(os.path.join(data_root, 'AFLW-19'), split=TEST)
    ds_test_frontal = AFLW_19(os.path.join(
        data_root, 'AFLW-19'), split=TEST, subset='frontal')
    ds_train_split, ds_val_from_train = _split_dataset(
        ds_train,
        [ds_train.name_list[ds_train.indices[index]]
         for index in range(len(ds_train))],
        val_ratio)

    print(f'train: {len(ds_train)}, test: {len(ds_test)}, '
          f'test_frontal: {len(ds_test_frontal)}, '
          f'train_from_train: {len(ds_train_split)}, '
          f'val_from_train: {len(ds_val_from_train)}')

    aug_512 = [
        aug.With(('box', None), 'crop_matrix', aug.UpdateCropAndResizeMatrix(
            (512, 512), align_corners=False)),
        aug.Filter(['image', 'label', 'landmarks', 'crop_matrix', 'box'])
    ]

    ds_train_aug = ds_train.augment(aug_512)
    ds_train_split_aug = ds_train_split.augment(aug_512)
    ds_val_from_train_aug = ds_val_from_train.augment(aug_512)
    ds_test_aug = ds_test.augment(aug_512)
    ds_test_frontal_aug = ds_test_frontal.augment(aug_512)

    freeze(ds_test_aug, os.path.join(data_root, 'AFLW-19.test.zip'),
           {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_train_aug, os.path.join(data_root, 'AFLW-19.train.zip'),
           {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_train_split_aug, os.path.join(
        data_root, 'AFLW-19.train_from_train.zip'),
        {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_val_from_train_aug, os.path.join(
        data_root, 'AFLW-19.val_from_train.zip'),
        {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_test_frontal_aug, os.path.join(data_root, 'AFLW-19.test_frontal.zip'),
           {'image': storage.IMAGE_JPG}, with_prog=True)


def freeze_ibug300w(data_root, val_ratio):
    print('Freezing IBUG300W ...')
    ds_train = IBUG300W(os.path.join(data_root, 'IBUG300W'), split=TRAIN)
    ds_test_common = IBUG300W(os.path.join(
        data_root, 'IBUG300W'), split=TEST, subset='Common')
    ds_test_challenging = IBUG300W(os.path.join(
        data_root, 'IBUG300W'), split=TEST, subset='Challenging')
    train_image_groups = [
        _ibug300w_image_group(info['im_path'])
        for info in ds_train.info_list
    ]
    train_partitions = [
        os.path.dirname(info['im_path'])
        for info in ds_train.info_list
    ]
    ds_train_split, ds_val_from_train = _split_dataset(
        ds_train, train_image_groups, val_ratio,
        partition_names=train_partitions)

    print(f'train: {len(ds_train)}, test_common: {len(ds_test_common)}, '
          f'test_challenging: {len(ds_test_challenging)}, '
          f'train_from_train: {len(ds_train_split)}, '
          f'val_from_train: {len(ds_val_from_train)}')

    aug_512 = [
        aug.With(('box', None), 'crop_matrix', aug.UpdateCropAndResizeMatrix(
            (512, 512), align_corners=False)),
        aug.Filter(['image', 'label', 'landmarks', 'crop_matrix'])
    ]

    ds_train_aug = ds_train.augment(aug_512)
    ds_train_split_aug = ds_train_split.augment(aug_512)
    ds_val_from_train_aug = ds_val_from_train.augment(aug_512)
    ds_test_common_aug = ds_test_common.augment(aug_512)
    ds_test_challenging_aug = ds_test_challenging.augment(aug_512)

    freeze(ds_test_common_aug, os.path.join(data_root, 'IBUG300W.test_common.zip'),
           {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_test_challenging_aug, os.path.join(data_root, 'IBUG300W.test_challenging.zip'),
           {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_train_aug, os.path.join(data_root, 'IBUG300W.train.zip'),
           {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_train_split_aug, os.path.join(
        data_root, 'IBUG300W.train_from_train.zip'),
        {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_val_from_train_aug, os.path.join(
        data_root, 'IBUG300W.val_from_train.zip'),
        {'image': storage.IMAGE_JPG}, with_prog=True)


def freeze_wflw(data_root, val_ratio):
    print('Freezing WFLW ...')
    ds_train = WFLW(os.path.join(data_root, 'WFLW'), split=TRAIN)
    print(f'train: {len(ds_train)}')
    ds_train_split, ds_val_from_train = _split_dataset(
        ds_train, [info['im_path'] for info in ds_train.info_list],
        val_ratio)
    print(f'train_from_train: {len(ds_train_split)}, '
          f'val_from_train: {len(ds_val_from_train)}')
    ds_tests = dict()
    for subset in ['all', 'blur', 'expression', 'illumination', 'largepose', 'makeup', 'occlusion']:
        ds_tests[subset] = WFLW(os.path.join(
            data_root, 'WFLW'), split=TEST, subset=subset)
        print(f'test_{subset}: {len(ds_tests[subset])}')

    aug_512 = [
        aug.With(('box', None), 'crop_matrix', aug.UpdateCropAndResizeMatrix(
            (512, 512), align_corners=False)),
        aug.Filter(['image', 'label', 'landmarks', 'crop_matrix'])
    ]

    ds_train_aug = ds_train.augment(aug_512)
    ds_train_split_aug = ds_train_split.augment(aug_512)
    ds_val_from_train_aug = ds_val_from_train.augment(aug_512)
    ds_tests_aug = {subset: ds_test.augment(
        aug_512) for subset, ds_test in ds_tests.items()}

    freeze(ds_train_aug, os.path.join(data_root, 'WFLW.train.zip'),
           {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_train_split_aug, os.path.join(
        data_root, 'WFLW.train_from_train.zip'),
        {'image': storage.IMAGE_JPG}, with_prog=True)
    freeze(ds_val_from_train_aug, os.path.join(
        data_root, 'WFLW.val_from_train.zip'),
        {'image': storage.IMAGE_JPG}, with_prog=True)
    for subset, ds_test_aug in ds_tests_aug.items():
        freeze(ds_test_aug, os.path.join(data_root, f'WFLW.test_{subset}.zip'),
               {'image': storage.IMAGE_JPG}, with_prog=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data_root', type=str)
    parser.add_argument('--dataset', default='all', type=str)
    parser.add_argument('--val-from-train-ratio', default=0.1, type=float)

    args = parser.parse_args()

    if args.dataset in {'all', 'lapa'}:
        freeze_lapa(args.data_root)
    if args.dataset in {'all', 'celebamaskhq'}:
        freeze_celebamaskhq(args.data_root)
    if args.dataset in {'all', 'aflw19'}:
        freeze_aflw19(args.data_root, args.val_from_train_ratio)
    if args.dataset in {'all', 'ibug300w'}:
        freeze_ibug300w(args.data_root, args.val_from_train_ratio)
    if args.dataset in {'all', 'wflw'}:
        freeze_wflw(args.data_root, args.val_from_train_ratio)
