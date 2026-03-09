import numpy as np
import torch
import face_alignment
import cv2
from skimage.io import imread, imsave,imshow
import matplotlib.pyplot as plt
class FAN(object):
    def __init__(self):

        self.model = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False,device='cuda', face_detector='blazeface')

    def run(self, image, name):
        '''
        image: 0-255, uint8, rgb, [h, w, 3]
        return: detected box list
        '''
        lmk68 = self.model.get_landmarks(image)
        if lmk68 is None:
            return [0]
        else:
            lmk68 = np.array(lmk68)
            try:
                lmk68 = lmk68.reshape(68,2)
            except:
                if lmk68.shape[0]>1:
                    return lmk68[0]
                # c = (255, 0, 0)
                # radius = 1
                # image_list = []
                # for i in range(lmk68.shape[0]):
                #     img = torch.as_tensor(image).clone().numpy()
                #     for j in lmk68[i]:
                #         img = cv2.circle(img, (int(j[0]), int(j[1])), radius, c, radius * 2)
                #
                #     image_list.append(img)
                #
                # if len(image_list) == 2:
                #     out_img = np.concatenate((np.array(image_list[0]),np.array(image_list[1])),axis=1)
                # elif len(image_list) == 3:
                #     out_img = np.concatenate((np.array(image_list[0]), np.array(image_list[1])),axis=1)
                #     out_img = np.concatenate((out_img,np.array(image_list[2])),axis=1)
                # else:
                #     out_img_1 = np.concatenate((np.array(image_list[0]), np.array(image_list[1])), axis=1)
                #     out_img_2 = np.concatenate((np.array(image_list[2]), np.array(image_list[3])), axis=1)
                #     out_img = np.concatenate((out_img_1,out_img_2),axis=1)
                #
                # imsave(f'/mnt/c/Users/p0535/OneDrive/桌面/{name}', out_img)
                #
                # lmk68 = lmk68[0].reshape(68,2)

            return lmk68

