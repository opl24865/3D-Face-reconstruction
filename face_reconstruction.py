# coding=utf-8
from __future__ import absolute_import, division, print_function
import logging
import argparse
import os
import random
import numpy as np
import torch
import torch.distributed as dist

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F
from utils import HParam
from ceit import CeiT
from utils import WarmupLinearSchedule, WarmupCosineSchedule
from util import lossfunc,util_deca
from util.load_data_class import Vggface2
from util.config_parser import parse_args as parse
import warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)



class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def save_model(name, outdir, model,epoch,optimizer,scheduler):
    model_to_save = model.module if hasattr(model, 'module') else model
    outdir = outdir + '/' + str(epoch)
    if not os.path.exists(outdir):
        os.mkdir(outdir)
    model_checkpoint = os.path.join(outdir, "%s_checkpoint.pyt" % name)
    state_dict = {
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict()
    }
    torch.save(state_dict, model_checkpoint)
    logger.info("Saved model checkpoint to [DIR: %s]", outdir)

def set_seed(hp):
    random.seed(hp.train.seed)
    np.random.seed(hp.train.seed)
    torch.manual_seed(hp.train.seed)
    if hp.train.ngpu > 0:
        torch.cuda.manual_seed_all(hp.train.seed)


def valid(device, local_rank, hp, cfg, model, writer, global_step, id_loss, epoch):
    # Validation!
    test_data = Vggface2(image_size=cfg.dataset.image_size, scale=[cfg.dataset.scale_min, cfg.dataset.scale_max],
                         trans_scale=0., list_type='test')
    test_loader = torch.utils.data.DataLoader(dataset=test_data, batch_size=1,shuffle=False,num_workers=16, pin_memory=True)
    eval_losses = AverageMeter()

    model.eval()

    total_loss = 0

    with torch.no_grad():
        for step, data in enumerate(test_loader):
            # ground true
            batch_size = data['image'].size(0)
            gt_img = data['image'].view(-1, 3, 224, 224).cuda()
            gt_masks = data['mask'].view(-1, 224, 224).cuda()
            gt_lmk = data['landmark'].view(-1, 68, 3).cuda()

            codedict = model(gt_img)

            if cfg.loss.shape_consistency or cfg.loss.detail_consistency:
                '''
                make sure s0, s1 is something to make shape close
                the difference from ||so - s1|| is 
                the later encourage s0, s1 is close in l2 space, but not really ensure shape will be close
                '''
                new_order = np.array([np.random.permutation(3) + i * 3 for i in range(batch_size)])
                new_order = new_order.flatten()
                shapecode = codedict['shape']

                shapecode_new = shapecode[new_order]
                codedict['shape'] = torch.cat([shapecode, shapecode_new], dim=0)

                for key in ['tex', 'exp', 'pose', 'cam', 'light']:
                    code = codedict[key]
                    codedict[key] = torch.cat([code, code], dim=0)
                ## append gt
                images = torch.cat([gt_img, gt_img], dim=0)
                lmk = torch.cat([gt_lmk, gt_lmk], dim=0)
                masks = torch.cat([gt_masks, gt_masks], dim=0)

            batch_size = images.shape[0]

            optdict = model.decoder(codedict, True)
            # mask
            mask_face_eye = F.grid_sample(model.uv_face_eye_mask.expand(batch_size, -1, -1, -1),
                                          optdict['grid'].detach(), align_corners=False)
            predicted_images = optdict['rendered_images'] * mask_face_eye * optdict['alpha_images']

            # loss
            pred_lmk2d = optdict['lmk2d']
            loss_lmk = lossfunc.weighted_landmark_loss(pred_lmk2d, lmk) * cfg.loss.lmk
            eye_distance = lossfunc.eyed_loss(pred_lmk2d, lmk) * cfg.loss.eyed
            lip_distance = lossfunc.lipd_loss(pred_lmk2d, lmk) * cfg.loss.lipd

            # photometric loss
            masks = masks[:, None, :, :]
            photometric_texture = (masks * (predicted_images - images).abs()).mean() * cfg.loss.photo

            if cfg.loss.id > 0.:
                shading_images = model.render.add_SHlight(optdict['normal_images'], codedict['light'].detach())
                albedo_images = F.grid_sample(optdict['albedo'].detach(), optdict['grid'], align_corners=False)
                overlay = albedo_images * shading_images * mask_face_eye + images * (1 - mask_face_eye)
                identity = id_loss(overlay, images) * cfg.loss.id

            reg_shape = (torch.sum(codedict['shape'] ** 2) / 2) * cfg.loss.reg_shape
            reg_exp = (torch.sum(codedict['exp'] ** 2) / 2) * cfg.loss.reg_exp
            reg_tex = (torch.sum(codedict['tex'] ** 2) / 2) * cfg.loss.reg_tex
            reg_light = ((torch.mean(codedict['light'], dim=2)[:, :, None] - codedict['light']) ** 2).mean() * cfg.loss.reg_light

            loss = loss_lmk + eye_distance + reg_shape + reg_exp + reg_tex + reg_light + photometric_texture + identity + lip_distance
            total_loss = total_loss + loss.item()


            if step % 10 == 0:
                # save obj
                verts = optdict['verts'][0]
                faces = model.flame_model.faces_tensor
                util_deca.saveobj(verts, faces, epoch, step,is_Train=False)
                # save image compare
                util_deca.save_predimage(predicted_images, gt_img, epoch, step, is_Train=False)
                # util_deca.save_overlayimage(overlay, images, epoch, step, is_Train=False)
                # util_deca.vis_result(images, optdict['albedo'], optdict['shape_images'], albedo_images, epoch, step,
                #                      is_Train=False)
                # save vislmk
                util_deca.vis_lmk(predicted_images, images, pred_lmk2d, lmk, 0, epoch, step, False)


    return total_loss / len(test_loader)



def now_evaluate(local_rank, model):

    checkpoint = './output/checkpoint/10/face_reconstruction_checkpoint.pyt'
    if checkpoint:
        print('loading checkpoint')
        state_dict = torch.load(checkpoint)
        model.load_state_dict(state_dict['model_state_dict'])
        epoch = 11
    else:
        epoch = 0
    ''' NOW validation '''
    print('NOW evaluate')
    device = torch.device('cuda:{:d}'.format(local_rank))
    # dir_root = os.getcwd()
    # dir_root = '/home/opl24865/out'
    dir_root = '/mnt/c/Users/p0535/OneDrive/桌面/NoW_vaild_output/'
    # os.makedirs(os.path.join(dir_root,'NOW_validation'),exist_ok=True)
    savefolder = os.path.join(dir_root,'predicted_meshes_v24_8')
    os.makedirs(savefolder,exist_ok=True)

    from util.now import NoWDataset

    dataset = NoWDataset(scale=(1.4 + 1.8) / 2)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=6, shuffle=False,
                            num_workers=8,
                            pin_memory=True,
                            drop_last=False)
    faces = model.flame_model.faces_tensor.cpu().numpy()
    model.cuda()
    model.eval()
    for i, batch in enumerate(tqdm(dataloader, desc='now evaluation')):
        images = batch['image'].to(device)
        batch_size = images.shape[0]
        imagename = batch['imagename']
        with torch.no_grad():
            codedict = model(images)
            codedict['exp'][:] = 0.
            codedict['pose'][:] = 0.
            optdict = model.decoder(codedict, True,False)
        verts = optdict['verts'].cpu().numpy()
        landmark_51 = optdict['lmk3d_world'][:, 17:]
        landmark_7 = landmark_51[:,[19, 22, 25, 28, 16, 31, 37]]
        landmark_7 = landmark_7.cpu().numpy()
        mask_face_eye = F.grid_sample(model.uv_face_eye_mask.expand(batch_size, -1, -1, -1),
                                          optdict['grid'].detach(), align_corners=False)
        predicted_images = optdict['rendered_images'] * mask_face_eye * optdict['alpha_images']
        pred_lmk2d = optdict['lmk2d']
        for k in range(images.shape[0]):
            # currentfolder = os.path.join(savefolder,imagename[k])
            # os.makedirs(currentfolder,exist_ok=True)
            name = imagename[k].split('/')[-1]
            folder = imagename[k].split(name)[0]
            os.makedirs(os.path.join(savefolder, folder), exist_ok=True)
            # save mesh
            util_deca.write_obj(os.path.join(savefolder, f'{imagename[k]}.obj'), vertices=verts[k], faces=faces,inverse_face_order=True)
            # util_deca.save_NoWimage(predicted_images[k], images[k], imagename[k])
            np.save(os.path.join(savefolder, f'{imagename[k]}.npy'), landmark_7[k])
            # save shape image
            util_deca.vis_result(images, optdict['shape_images'][k], os.path.join(savefolder,folder), name)




def fs_eval(local_rank, model):

    checkpoint = ''
    if checkpoint:
        print('loading checkpoint')
        state_dict = torch.load(checkpoint)
        model.load_state_dict(state_dict['model_state_dict'])
        epoch = 11
    else:
        epoch = 0
    ''' fs validation '''
    print('fs evaluate')
    device = torch.device('cuda:{:d}'.format(local_rank))
    dir_root = '/mnt/c/Users/p0535/OneDrive/桌面/fs_eval_output/'
    savefolder = os.path.join(dir_root, 'predicted_wild_meshes_v23_10')
    os.makedirs(savefolder, exist_ok=True)

    from util.facescape import facescape
    testdataset = facescape()
    dataloader = torch.utils.data.DataLoader(testdataset, batch_size=1, shuffle=False,
                                             num_workers=1,
                                             pin_memory=True,
                                             drop_last=False)

    faces = model.flame_model.faces_tensor.cpu().numpy()
    dense_template = model.dense_template
    model.cuda()
    model.eval()
    for i, batch in enumerate(tqdm(dataloader, desc='fs evaluation')):
        images = batch['image'].to(device)
        batch_size = images.shape[0]
        imagename = batch['imagename']
        with torch.no_grad():
            codedict = model(images)
            optdict = model.decoder(codedict, True)
        verts = optdict['verts'].cpu().numpy()
        for k in range(images.shape[0]):
            name = imagename[k].split('.')[0]
            # save mesh
            # dense_vert, dense_face = util_deca.upsample_mesh(vertices=verts[k], dense_template=dense_template)
            util_deca.write_obj(os.path.join(savefolder, f'{name}_detail.obj'), vertices=verts[k], faces=faces,inverse_face_order=True)

            #save tform
            tform = batch['tform'][k]
            tform = np.array(tform)
            np.save(os.path.join(savefolder, f'{name}_tform.npy'), tform)

            #save cam
            cam = codedict['cam'][k].detach().cpu().numpy()
            np.save(os.path.join(savefolder, f'{name}_cam.npy'),cam)

            #save shape image
            util_deca.vis_result(images, optdict['shape_images'][k],savefolder,name)



def train(local_rank, args, cfg, hp, model,id_loss):
    if hp.train.ngpu > 1:
        dist.init_process_group(backend="nccl", init_method="tcp://localhost:54321",
                                world_size=hp.train.ngpu, rank=local_rank)

    torch.cuda.manual_seed(hp.train.seed)
    device = torch.device('cuda:{:d}'.format(0))
    model = model.to(device)


    """ Train the model """
    if local_rank in [-1, 0]:
        os.makedirs(hp.data.outdir, exist_ok=True)
        writer = SummaryWriter(log_dir=os.path.join("logs", args.name))
        print("Loading dataset")

    hp.train.batch = hp.train.batch // hp.train.accum_grad


    # Prepare dataset
    train_data = Vggface2(image_size=cfg.dataset.image_size, scale=[cfg.dataset.scale_min, cfg.dataset.scale_max],
                          trans_scale=0., list_type='train')
    train_loader = torch.utils.data.DataLoader(dataset=train_data, batch_size=6, num_workers=8,shuffle=True)

    # Prepare optimizer and scheduler
    # optimizer = torch.optim.AdamW(model.parameters(), hp.train.lr, betas=[0.8, 0.99], weight_decay=0.05)
    optimizer = torch.optim.Adam(model.parameters(),lr=hp.train.lr,amsgrad=False)
    t_total = hp.train.num_steps
    if hp.train.decay_type == "cosine":
        scheduler = WarmupCosineSchedule(optimizer, warmup_steps=hp.train.warmup_steps, t_total=t_total)
    else:
        scheduler = WarmupLinearSchedule(optimizer, warmup_steps=hp.train.warmup_steps, t_total=t_total)

    #load checkpoint
    checkpoint = ''
    if checkpoint:
        print('loading checkpoint')
        state_dict = torch.load(checkpoint)
        model.load_state_dict(state_dict['model_state_dict'])
        optimizer.load_state_dict(state_dict['optimizer_state_dict'])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        scheduler.load_state_dict(state_dict['scheduler_state_dict'])
        epoch = 0
    else:
        epoch = 0

    # Distributed training
    if hp.train.ngpu > 1:
        model = DDP(model, device_ids=[local_rank])

    # Train!
    model.zero_grad()
    set_seed(hp)  # Added here for reproducibility (even between python 2 and 3)
    losses = AverageMeter()

    global_step = 0
    while True:
        model.train()
        total_loss = 0
        epoch_iterator = tqdm(train_loader,
                              desc="Training (X / X Steps) (loss=X.X)",
                              bar_format="{l_bar}{r_bar}",
                              dynamic_ncols=True,
                              disable=local_rank not in [-1, 0])

        for step, data in enumerate(epoch_iterator):
            # ground true
            batch_size = data['image'].size(0)
            gt_img = data['image'].view(-1, 3, 224, 224).cuda()
            gt_masks = data['mask'].view(-1, 224, 224).cuda()
            gt_lmk = data['landmark'].view(-1, 68, 3).cuda()

            codedict = model(gt_img)

            if cfg.loss.shape_consistency or cfg.loss.detail_consistency:
                '''
                make sure s0, s1 is something to make shape close
                the difference from ||so - s1|| is 
                the later encourage s0, s1 is close in l2 space, but not really ensure shape will be close
                '''
                new_order = np.array([np.random.permutation(3) + i * 3 for i in range(batch_size)])
                new_order = new_order.flatten()
                shapecode = codedict['shape']
                train_detail = False
                if train_detail:
                    detailcode = codedict['detail']
                    detailcode_new = detailcode[new_order]
                    codedict['detail'] = torch.cat([detailcode, detailcode_new], dim=0)
                    codedict['shape'] = torch.cat([shapecode, shapecode], dim=0)
                else:
                    shapecode_new = shapecode[new_order]
                    codedict['shape'] = torch.cat([shapecode, shapecode_new], dim=0)
                for key in ['tex', 'exp', 'pose', 'cam', 'light']:
                    code = codedict[key]
                    codedict[key] = torch.cat([code, code], dim=0)
                ## append gt
                images = torch.cat([gt_img, gt_img],dim=0)
                lmk = torch.cat([gt_lmk, gt_lmk], dim=0)
                masks = torch.cat([gt_masks, gt_masks], dim=0)

            batch_size = images.shape[0]

            optdict = model.decoder(codedict, rendering=True)
            # mask
            mask_face_eye = F.grid_sample(model.uv_face_eye_mask.expand(batch_size, -1, -1, -1),optdict['grid'].detach(), align_corners=False)
            predicted_images = optdict['rendered_images'] * mask_face_eye * optdict['alpha_images']

            # loss
            pred_lmk2d = optdict['lmk2d']
            loss_lmk = lossfunc.weighted_landmark_loss(pred_lmk2d, lmk) * cfg.loss.lmk
            eye_distance = lossfunc.eyed_loss(pred_lmk2d, lmk) * cfg.loss.eyed
            lip_distance = lossfunc.lipd_loss(pred_lmk2d, lmk) * cfg.loss.lipd

            # photometric loss
            masks = masks[:, None, :, :]
            photometric_texture = (masks * (predicted_images - images).abs()).mean() * cfg.loss.photo

            #identity loss
            if cfg.loss.id > 0.:
                shading_images = model.render.add_SHlight(optdict['normal_images'], codedict['light'].detach())
                albedo_images = F.grid_sample(optdict['albedo'].detach(), optdict['grid'], align_corners=False)
                overlay = albedo_images * shading_images * mask_face_eye + images * (1 - mask_face_eye)
                identity = id_loss(overlay, images) * cfg.loss.id

            reg_shape = (torch.sum(codedict['shape'] ** 2) / 2) * cfg.loss.reg_shape
            reg_exp = (torch.sum(codedict['exp'] ** 2) / 2) * cfg.loss.reg_exp
            reg_tex = (torch.sum(codedict['tex'] ** 2) / 2) * cfg.loss.reg_tex
            reg_light = ((torch.mean(codedict['light'], dim=2)[:, :, None] - codedict['light']) ** 2).mean() * cfg.loss.reg_light

            loss = loss_lmk + eye_distance + reg_shape + reg_exp + reg_tex + reg_light + photometric_texture + identity + lip_distance
            total_loss = total_loss + loss.item()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp.train.grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1


            if (step + 1) % hp.train.accum_grad == 0:
                losses.update(loss.item() * hp.train.accum_grad)
                epoch_iterator.set_description(
                    "Training (%d / %d Steps) (loss=%2.5f)" % (global_step, t_total, losses.val)
                )
                if local_rank in [-1, 0]:
                    writer.add_scalar("train/loss", scalar_value=losses.val, global_step=global_step)
                    writer.add_scalar("train/lr", scalar_value=scheduler.get_last_lr()[0], global_step=global_step)


                if step % 100 == 0:
                    # save obj
                    verts = optdict['verts'][0]
                    faces = model.flame_model.faces_tensor
                    util_deca.saveobj(verts, faces, epoch, step)
                    # save image
                    util_deca.save_predimage(predicted_images, images, epoch, step, is_Train=True)
                    util_deca.save_overlayimage(overlay, images, epoch, step, is_Train=True)
                    # util_deca.vis_result(images, optdict['albedo'], optdict['shape_images'], albedo_images, epoch, step,
                    #                      is_Train=True)
                    # save vislmk
                    util_deca.vis_lmk(predicted_images, images, pred_lmk2d, lmk, 0, epoch, step, True)

                if global_step % hp.train.valid_step == 0 and local_rank in [-1, 0]:
                    val_loss = valid(device, local_rank, hp, cfg, model, writer, global_step, id_loss, epoch)
                    print('val_loss:', val_loss)
                    model.train()

                if global_step % t_total == 0:
                    break
        print('train_loss: ', total_loss / len(epoch_iterator))
        print('lmk_loss:',loss_lmk,', photometric_texture:',photometric_texture,', identity_loss:',identity,', lip_distance:',lip_distance,', eye_distance:',eye_distance,', reg_shape:',reg_shape,', reg_texture:',reg_tex,', reg_exp:',reg_exp,', reg_light:',reg_light)
        save_model(args.name, hp.data.outdir, model,epoch,optimizer,scheduler)
        epoch = epoch + 1
        losses.reset()

        if global_step % t_total == 0:
            break

    if local_rank in [-1, 0]:
        writer.close()
    logger.info("End Training!")


def main():

    parser = argparse.ArgumentParser()
    # Required parameters
    parser.add_argument('-c', '--config', type=str, required=False,
                        help="yaml file for configuration")
    parser.add_argument("--name", required=False,
                        help="Name of this run. Used for monitoring.")
    args = parser.parse_args()
    args.config = './configs/default.yaml'
    args.name = 'face_reconstruction'
    hp = HParam(args.config)

    # Model & Tokenizer Setup
    model = CeiT(image_size=hp.data.image_size, patch_size=hp.model.patch_size, num_classes=hp.model.num_classes,
                 dim=hp.model.dim, depth=hp.model.depth, heads=hp.model.heads, pool=hp.model.pool,
                 in_channels=hp.model.in_channels, out_channels=hp.model.out_channels, with_lca=hp.model.with_lca)


    # Training
    if hp.train.ngpu > 1:
        mp.spawn(train, nprocs=hp.train.ngpu, args=(args, hp, model))
    else:
        cfg = parse()
        id_loss = lossfunc.VGGFace2Loss(pretrained_model=cfg.model.fr_model_path)

        eval_now = ''
        facescape = ''
        Stirling = ''

        # facescape = True
        eval_now = True
        # Stirling = True

        if eval_now:
            now_evaluate(0, model)
        elif facescape:
            fs_eval(0,model)
        else:
            train(0, args, cfg, hp, model,id_loss)


if __name__ == "__main__":
    main()
