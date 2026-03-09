from util.detector import FAN
from skimage.io import imread,imsave
import matplotlib.pyplot as plt
import os
import numpy as np
import cv2
from skimage.transform import estimate_transform, warp
import torch
from ceit import CeiT
from utils import HParam
import argparse
from util import util_deca


#列出所有圖片
file_list = os.listdir("./demo_data")

#人臉關鍵點偵測模型
fan = FAN()

#prepare model
parser = argparse.ArgumentParser()
parser.add_argument('-c', '--config', type=str, required=False,
                        help="yaml file for configuration")
parser.add_argument("--name", required=False,
                        help="Name of this run. Used for monitoring.")
args = parser.parse_args()
args.config = './configs/default.yaml'
args.name = 'face_reconstruction'
device = torch.device('cuda:{:d}'.format(0))


hp = HParam(args.config)
model = CeiT(image_size=hp.data.image_size, patch_size=hp.model.patch_size, num_classes=hp.model.num_classes,
                 dim=hp.model.dim, depth=hp.model.depth, heads=hp.model.heads, pool=hp.model.pool,
                 in_channels=hp.model.in_channels, out_channels=hp.model.out_channels, with_lca=hp.model.with_lca)


checkpoint = './output/checkpoint/10/face_reconstruction_checkpoint.pyt'
if checkpoint:
    print('loading checkpoint')
    state_dict = torch.load(checkpoint)
    model.load_state_dict(state_dict['model_state_dict'])
else:
    print("not have checkpoint file")


model.cuda()
model.eval()


for file_name in file_list:
    img = imread('./demo_data/' + file_name)
    #偵測人臉並且處理
    kpt = fan.run(img,file_name)


    left = np.min(kpt[:, 0])
    right = np.max(kpt[:, 0])
    top = np.min(kpt[:, 1])
    bottom = np.max(kpt[:, 1])
    old_size = (right - left + bottom - top) / 2
    center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])
    size = int(old_size * 1.6)

    # crop image
    src_pts = np.array([[center[0] - size / 2, center[1] - size / 2], [center[0] - size / 2, center[1] + size / 2],
                        [center[0] + size / 2, center[1] - size / 2]])
    DST_PTS = np.array([[0, 0], [0, 224 - 1], [224 - 1, 0]])
    tform = estimate_transform('similarity', src_pts, DST_PTS)
    image = img / 255.
    dst_image = warp(image, tform.inverse, output_shape=(224, 224))
    dst_image = dst_image.transpose(2, 0, 1)
    dst_image = torch.tensor(dst_image).float()
    dst_image = dst_image.view(1,3,224,224)

    #run
    images = dst_image.to(device)
    with torch.no_grad():
        codedict = model(images)
        optdict = model.decoder(codedict, True)

    # save images result
    # dir_root = '/mnt/c/Users/p0535/OneDrive/桌面/fs_eval_output/'
    dir_root = './output'
    savefolder = os.path.join(dir_root, 'demo_output')
    verts = optdict['verts'].detach().cpu().numpy()
    faces = model.flame_model.faces_tensor.cpu().numpy()
    util_deca.write_obj(os.path.join(savefolder, f'{file_name}.obj'), vertices=verts[0], faces=faces,
                        inverse_face_order=True)
    util_deca.vis_result(images, optdict['shape_images'][0], os.path.join(savefolder, file_name), file_name)

    util_deca.vis_demo_lmk(dst_image[0].detach().cpu().numpy().transpose(1, 2, 0),optdict['lmk2d'][0])
    dst_image = dst_image.cpu().numpy().transpose(0,2,3,1)
    imsave(os.path.join(savefolder,'crop_images', f'{file_name}'),(dst_image[0] * 255).astype(np.uint8))


