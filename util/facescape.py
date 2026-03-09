import os, sys
from collections import defaultdict

import torch
import torchvision.transforms as transforms
import numpy as np
import cv2
import scipy
from skimage.io import imread, imsave,imshow
from skimage.transform import estimate_transform, warp, resize, rescale
from glob import glob
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from util.detector import FAN
import matplotlib.pyplot as plt
class facescape(Dataset):
    def __init__(self,crop_size=224, type='wild_img', scale=1.6):
        self.root = './eval_dataset/data/'
        self.foler_path = os.path.join(self.root,type)
        self.file = os.listdir(self.foler_path)
        self.crop_size = crop_size
        self.scale = scale
        if type == 'lab_img':
            self.lmk_list = self.default_flist_reader(os.path.join(self.root,'lab_lmk_list.txt'))
        else:
            self.lmk_list = self.default_flist_reader(os.path.join(self.root, 'wild_lmk_list.txt'))
    def __len__(self):
        return len(self.file)

    def __getitem__(self,index):
        self.file.sort()
        imagename = self.file[index]

        img_path = os.path.join(self.foler_path,self.file[index])
        img = imread(img_path)
        h, w, _ = img.shape
        kpt = np.loadtxt(self.lmk_list[index])

        left = np.min(kpt[:, 0])
        right = np.max(kpt[:, 0])
        top = np.min(kpt[:, 1])
        bottom = np.max(kpt[:, 1])

        old_size = (right - left + bottom - top) / 2
        center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])
        size = int(old_size * self.scale)

        # crop image
        src_pts = np.array([[center[0] - size / 2, center[1] - size / 2], [center[0] - size / 2, center[1] + size / 2],
                            [center[0] + size / 2, center[1] - size / 2]])
        DST_PTS = np.array([[0, 0], [0, self.crop_size - 1], [self.crop_size - 1, 0]])
        tform = estimate_transform('similarity', src_pts, DST_PTS)

        image = img / 255.
        dst_image = warp(image, tform.inverse, output_shape=(self.crop_size, self.crop_size))
        dst_image = dst_image.transpose(2, 0, 1)

        #save crop image
        savefolder = './eval_dataset/crop_image'
        savepath = os.path.join(savefolder,imagename)
        imsave(savepath, (dst_image.transpose(1,2,0) * 255.).astype(np.uint8))

        return {'image': torch.tensor(dst_image).float(),
                'imagename': imagename,
                'tform': torch.tensor(tform.params).float(),
                'original_image': torch.tensor(img.transpose(2, 0, 1)).float(),
                }

    def default_flist_reader(self,flist):
        """
        flist format: impath label\nimpath label\n ...(same to caffe's filelist)
        """
        imlist = []
        with open(flist, 'r') as rf:
            for line in rf.readlines():
                impath = line.strip()
                imlist.append(impath)

        return imlist



