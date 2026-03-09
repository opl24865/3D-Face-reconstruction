import os.path

import numpy as np
import torchvision.transforms as transforms
import cv2 as cv
from torch.utils.data import Dataset
from skimage.io import imread,imshow
from skimage.transform import estimate_transform, warp
import torch
from matplotlib import pyplot as plt
from PIL import Image
from PIL.Image import Resampling

RESAMPLING_METHOD = Resampling.BICUBIC
def default_flist_reader(flist):
    """
    flist format: impath label\nimpath label\n ...(same to caffe's filelist)
    """
    imlist = []
    with open(flist, 'r') as rf:
        for line in rf.readlines():
            impath = line.strip().replace('/home/opl24865/dataset/','/mnt/c/Users/p0535/OneDrive/桌面/dataset/')
            imlist.append(impath)

    return imlist

def calculate_average_rgb(image_paths):
    total_sum_rgb = np.array([0, 0, 0], dtype=np.float64)
    total_pixels = 0

    for path in image_paths:
        with Image.open(path) as img:
            # 确保图像是RGB格式
            img = img.convert('RGB')
            np_img = np.array(img)

            # 累加RGB值和像素总数
            total_sum_rgb += np.sum(np_img, axis=(0, 1))
            total_pixels += np_img.shape[0] * np_img.shape[1]

    # 计算每个通道的平均值
    average_rgb = total_sum_rgb / total_pixels
    return average_rgb


class Vggface2(Dataset):
    def __init__(self,image_size,scale,trans_scale = 0,list_type='train'):
        self.vgg_root = '/mnt/c/Users/p0535/OneDrive/桌面/dataset/vgg/datalist'
        self.Equal_root = '/mnt/c/Users/p0535/OneDrive/桌面/dataset/Equalizedface/datalist'

        self.list_type = list_type
        if self.list_type == 'train':
            #root
            self.vgg_train_root = os.path.join(self.vgg_root,list_type)
            self.equal_train_African_root = os.path.join(self.Equal_root,'African')
            self.equal_train_Caucasian_root = os.path.join(self.Equal_root,'Caucasian')

            #image
            vgg_img = default_flist_reader(os.path.join(self.vgg_train_root,'image.txt'))
            African_img = default_flist_reader(os.path.join(self.equal_train_African_root,'image.txt'))
            Caucasian_img =default_flist_reader(os.path.join(self.equal_train_Caucasian_root,'image.txt'))

            #lmk
            vgg_lmk = default_flist_reader(os.path.join(self.vgg_train_root, 'lmk.txt'))
            African_lmk = default_flist_reader(os.path.join(self.equal_train_African_root, 'lmk.txt'))
            Caucasian_lmk = default_flist_reader(os.path.join(self.equal_train_Caucasian_root, 'lmk.txt'))

            #masks
            vgg_masks = default_flist_reader(os.path.join(self.vgg_train_root, 'masks.txt'))
            African_masks = default_flist_reader(os.path.join(self.equal_train_African_root, 'masks.txt'))
            Caucasian_masks = default_flist_reader(os.path.join(self.equal_train_Caucasian_root, 'masks.txt'))


            self.img_list = African_img + vgg_img + Caucasian_img
            self.lmk_list = African_lmk + vgg_lmk + Caucasian_lmk
            self.masks = African_masks + vgg_masks + Caucasian_masks

        else:
            self.val_root = os.path.join(self.vgg_root,list_type)
            self.img_list = default_flist_reader(os.path.join(self.val_root,'image.txt'))[:1000]
            self.lmk_list = default_flist_reader(os.path.join(self.val_root,'lmk.txt'))[:1000]
            self.masks = default_flist_reader(os.path.join(self.val_root, 'masks.txt'))[:1000]

        self.image_size = image_size
        self.scale = scale #[scale_min, scale_max]
        self.trans_scale = 0 #[dx, dy]
        self.K = 2

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, item):
        images_list=[];mask_list=[];kpt_list=[]

        #name
        image_name = self.img_list[item].split('/')[-1]
        lmk_name = self.lmk_list[item].split('/')[-1]
        mask_name = self.masks[item].split('/')[-1]

        #path
        img_path = self.img_list[item].split(image_name)[0]
        lmk_path = self.lmk_list[item].split(lmk_name)[0]
        mask_path = self.masks[item].split(mask_name)[0]

        #list all image and choose random_id
        file = os.listdir(img_path)
        indx = len(file)
        random_ind = np.random.permutation(indx)[:self.K]
        name_id = file.index(image_name)
        random_ind = np.insert(random_ind,0,[name_id])

        for i in random_ind:
            if self.list_type == 'train':
                id_img_name = file[i]
                id_lmk_name = id_img_name.replace('.jpg','.txt')
                img = imread(os.path.join(img_path,id_img_name))
                lmk = np.loadtxt(os.path.join(lmk_path,id_lmk_name))
                seg_path = os.path.join(mask_path,id_img_name)
            else:
                id_img_name = file[i]
                id_lmk_name = id_img_name.replace('.jpg', '.txt')
                img = imread(os.path.join(img_path, id_img_name))
                lmk = np.loadtxt(os.path.join(lmk_path, id_lmk_name))
                seg_path = os.path.join(mask_path, id_img_name)


            img = img/255.

            mask = Image.open(seg_path).convert("RGB")
            mask = mask.resize((img.shape[1], img.shape[0]))
            mask = np.mean(mask, axis=-1)
            mask = self.load_mask(mask, True,img.shape[0], img.shape[1])

            ### crop information
            tform = self.crop(img, lmk)

            ## crop
            cropped_image = warp(img, tform.inverse, output_shape=(self.image_size, self.image_size))
            cropped_mask = warp(mask, tform.inverse, output_shape=(self.image_size, self.image_size))
            cropped_kpt = np.dot(tform.params,np.hstack([lmk, np.ones([lmk.shape[0], 1])]).T).T  # np.linalg.inv(tform.params)

            # normalized kpt
            cropped_kpt[:, :2] = cropped_kpt[:, :2] / self.image_size * 2 - 1

            # images_file.append(self.img_list[item])
            images_list.append(cropped_image.transpose(2, 0, 1))
            mask_list.append(cropped_mask)
            kpt_list.append(cropped_kpt)

        images_array = torch.from_numpy(np.array(images_list)).type(dtype=torch.float32)
        mask_array = torch.from_numpy(np.array(mask_list)).type(dtype=torch.float32)
        kpt_array = torch.from_numpy(np.array(kpt_list)).type(dtype=torch.float32)
        data_dict = {
            'image': images_array,
            'landmark': kpt_array,
            'mask': mask_array
        }

        return data_dict

    def crop(self, image, kpt):
        left = np.min(kpt[:, 0])
        right = np.max(kpt[:, 0])
        top = np.min(kpt[:, 1])
        bottom = np.max(kpt[:, 1])

        h, w, _ = image.shape
        old_size = (right - left + bottom - top) / 2
        center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])  # + old_size*0.1])
        # translate center
        trans_scale = (np.random.rand(2) * 2 - 1) * self.trans_scale
        center = center + trans_scale * old_size  # 0.5

        scale = np.random.rand() * (self.scale[1] - self.scale[0]) + self.scale[0]
        size = int(old_size * scale)

        # crop image
        src_pts = np.array([[center[0] - size / 2, center[1] - size / 2], [center[0] - size / 2, center[1] + size / 2],
                            [center[0] + size / 2, center[1] - size / 2]])
        DST_PTS = np.array([[0, 0], [0, self.image_size - 1], [self.image_size - 1, 0]])
        tform = estimate_transform('similarity', src_pts, DST_PTS)

        # cropped_image = warp(image, tform.inverse, output_shape=(self.image_size, self.image_size))
        # # change kpt accordingly
        # cropped_kpt = np.dot(tform.params, np.hstack([kpt, np.ones([kpt.shape[0],1])]).T).T # np.linalg.inv(tform.params)
        return tform



# test  = Vggface2(image_size=224,scale=[1.4,1.8],trans_scale=0.,list_type='val')
# dataload = torch.utils.data.DataLoader(dataset=test,batch_size=1,shuffle=False)
# for idx,data in enumerate(dataload):
#     if idx == 0:

    def load_mask(self, maskpath,bol, h, w):
        # print(maskpath)
        if bol:
            vis_parsing_anno = maskpath/255.
            # vis_parsing_anno = maskpath
            # vis_parsing_anno = np.load(maskpath)
            # atts = ['skin', 'l_brow', 'r_brow', 'l_eye', 'r_eye', 'eye_g', 'l_ear', 'r_ear', 'ear_r',
            #     'nose', 'mouth', 'u_lip', 'l_lip', 'neck', 'neck_l', 'cloth', 'hair', 'hat']
            mask = np.zeros_like(vis_parsing_anno)
            # for i in range(1, 16):
            mask[vis_parsing_anno>0.5] = 1.
        else:
            mask = np.ones((h, w))
        return mask

class cls_data(Dataset):
    def __init__(self, verts, faces, file):
        self.verts = verts
        self.faces = faces
        self.file = file

    def __getitem__(self, index):
        verts = self.verts[index]
        faces = self.faces[index]
        file = self.file[index]

        return {'verts': verts, 'faces': faces, 'file': file}

    def __len__(self):
        return len(self.verts)

