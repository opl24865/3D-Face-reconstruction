import torch
from torch import nn, einsum
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from module import Residual, Attention, PreNorm, LeFF, FeedForward, LCAttention
import numpy as np
from util.renderer_deca import SRenderY, set_rasterizer
from skimage.io import imread,imshow
from lib.FLAME import FLAME,FLAMETex
from util.config_parser import cfg
class TransformerLeFF(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, scale=4, depth_kernel=3, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout))),
                Residual(PreNorm(dim, LeFF(dim, scale, depth_kernel)))
            ]))
    def forward(self, x):
        # c = list()
        p = list()
        for attn, leff in self.layers:
            x = attn(x)
            cls_tokens = x[:, 0]
            '''modify'''
            p.append(x[:, 1:])
            '''modify'''
            # c.append(cls_tokens)
            x = leff(x[:, 1:])
            x = torch.cat((cls_tokens.unsqueeze(1), x), dim=1)
        return x, torch.stack(p).transpose(0, 1)



class LCA(nn.Module):
    # I remove Residual connection from here, in paper author didn't explicitly mentioned to use Residual connection, 
    # so I removed it, althougth with Residual connection also this code will work.
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.layers.append(nn.ModuleList([
                PreNorm(dim, LCAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            # x = attn(x) + x[:, -1].unsqueeze(1)
            # x = x[:, -1].unsqueeze(1) + ff(x)
            '''modify'''
            x = attn(x) + x
            x = ff(x) + x
            '''modify'''
        return x
        

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = strid

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out
  
class CeiT(nn.Module):
    def __init__(self, image_size, patch_size, num_classes, dim=192, depth=12, heads=3, pool='cls', in_channels=3, out_channels=32, dim_head=64, dropout=0.,
                 emb_dropout=0., conv_kernel=7, stride=2, depth_kernel=3, pool_kernel=3, scale_dim=4, with_lca=True, lca_heads=4, lca_dim_head=48, lca_mlp_dim=384):
        super().__init__()
        
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
        self.image_size = image_size

        # IoT
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 7, stride, 7//2,bias=False),
            nn.BatchNorm2d(out_channels),
            nn.MaxPool2d(pool_kernel, stride, padding=1),
        )

        feature_size = image_size // 4

        assert feature_size % patch_size == 0, 'Image dimensions must be divisible by the patch size.'
        num_patches = (feature_size // patch_size) ** 2
        patch_dim = out_channels * patch_size ** 2
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_size, p2=patch_size),
            nn.Linear(patch_dim, dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = TransformerLeFF(dim, depth, heads, dim_head, scale_dim, depth_kernel, dropout)
        
        self.with_lca = with_lca
        if with_lca:
            self.LCA = LCA(dim, lca_heads, lca_dim_head, lca_mlp_dim)
            self.LPA = LCA(dim, lca_heads, lca_dim_head, lca_mlp_dim)

        self.pool = pool
        self.to_latent = nn.Identity()

        '''modify'''
        self.shape_cls = nn.Parameter(torch.randn(1,1,100))
        self.exp_cls = nn.Parameter(torch.randn(1,1,50))
        self.tex_cls = nn.Parameter(torch.randn(1,1, 50))
        self.pose_cls = nn.Parameter(torch.randn(1,1,6))
        self.cam_cls = nn.Parameter(torch.randn(1,1,3))
        self.light_cls = nn.Parameter(torch.randn(1,1,27))

        self.fc_shape = nn.Linear(100, 1024)
        self.fc_expression = nn.Linear(50, 1024)
        self.fc_texture = nn.Linear(50, 1024)
        self.fc_pose = nn.Linear(6, 1024)
        self.fc_cam = nn.Linear(3, 1024)
        self.fc_light = nn.Linear(27, 1024)
        '''modify'''

        self.shape = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim,100)
        )
        self.texure = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim,50)
        )
        self.exp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim,50)
        )

        self.pose = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim,6)
        )

        self.cam = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 3)
        )

        self.light = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 27)
        )

        #flame model
        self.flame_model = FLAME(cfg.model).cuda()
        if cfg.model.use_tex:
            self.flametex = FLAMETex(cfg.model).cuda()

        # setup renderer
        set_rasterizer(cfg.rasterizer_type)
        self.render = SRenderY(self.image_size, obj_filename=cfg.model.topology_path,
                               uv_size=cfg.model.uv_size,
                               rasterizer_type=cfg.rasterizer_type).cuda()
        mask = imread(cfg.model.face_eye_mask_path).astype(np.float32) / 255.
        mask = torch.from_numpy(mask[:, :, 0])[None, None, :, :].contiguous()
        self.uv_face_eye_mask = F.interpolate(mask, [cfg.model.uv_size, cfg.model.uv_size]).cuda()
        mask = imread(cfg.model.face_mask_path).astype(np.float32) / 255.
        mask = torch.from_numpy(mask[:, :, 0])[None, None, :, :].contiguous()
        self.uv_face_mask = F.interpolate(mask, [cfg.model.uv_size, cfg.model.uv_size]).cuda()
        mean_texture = imread(cfg.model.mean_tex_path).astype(np.float32) / 255.
        mean_texture = torch.from_numpy(mean_texture.transpose(2, 0, 1))[None, :, :, :].contiguous()
        self.mean_texture = F.interpolate(mean_texture, [cfg.model.uv_size, cfg.model.uv_size]).cuda()
        # dense mesh template, for save detail mesh
        self.dense_template = np.load(cfg.model.dense_template_path, allow_pickle=True, encoding='latin1').item()
    def forward(self, img):
        batch_size = img.shape[0]
        rendering = True
        x = self.conv(img)
        x = self.to_patch_embedding(x)
        b, n, _ = x.shape

        '''modify'''
        shape_token = self.fc_shape(self.shape_cls)
        expression_token = self.fc_expression(self.exp_cls)
        texture_token = self.fc_texture(self.tex_cls)
        pose_token = self.fc_pose(self.pose_cls)
        cam_token = self.fc_cam(self.cam_cls)
        light_token = self.fc_light(self.light_cls)

        shape_token = repeat(shape_token, '() n d -> b n d', b=b)
        expression_token = repeat(expression_token, '() n d -> b n d', b=b)
        texture_token = repeat(texture_token, '() n d -> b n d',b=b)
        pose_token = repeat(pose_token, '() n d -> b n d', b=b)
        cam_token = repeat(cam_token, '() n d -> b n d', b=b)
        light_token = repeat(light_token, '() n d -> b n d',b=b)

        combined_token = torch.cat((shape_token, expression_token, texture_token, pose_token, cam_token, light_token),dim=1)
        '''modify'''

        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)
        
        x, p = self.transformer(x)

        if self.with_lca:
            p = p.reshape(batch_size, -1, 1024)
            '''modify'''
            token_embed = torch.cat((combined_token, p), dim=1)
            x = self.LCA(token_embed)
            x = self.LPA(x)[:,:6]
            '''modify'''
            # x = self.LCA(p)[:, 0]
        else:
            x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]

        # x = x[:, 1:]
        # x = x.mean(dim=1)
        x = self.to_latent(x)

        '''modify'''
        shape = self.shape(x[:,0])
        exp = self.exp(x[:, 1])
        tex = self.texure(x[:,2])
        pose = self.pose(x[:,3])
        cam = self.cam(x[:,4])
        light = self.light(x[:,5])
        light = light.reshape(batch_size, 9, 3)
        '''modify'''

        codedict = {
            'shape': shape,
            'tex': tex,
            'exp': exp,
            'light': light,
            'pose': pose,
            'cam': cam
        }
        return codedict

    def decoder(self, codedict, rendering,now = False):
        shape = codedict['shape']
        exp = codedict['exp']
        pose = codedict['pose']
        tex = codedict['tex']
        cam = codedict['cam']

        verts, landmarks2d, landmarks3d = self.flame_model(shape_params=shape, expression_params=exp, pose_params=pose)

        if cfg.model.use_tex:
            albedo = self.flametex(tex)
        landmarks3d_world = landmarks3d.clone()
        pred_landmarks2d = self.batch_orth_proj(landmarks2d, cam)[:, :, :2];
        pred_landmarks2d[:, :, 1:] = -pred_landmarks2d[:, :, 1:]
        pred_landmarks3d = self.batch_orth_proj(landmarks3d, cam);
        pred_landmarks3d[:, :, 1:] = -pred_landmarks3d[:, :, 1:]
        trans_verts = self.batch_orth_proj(verts, cam);
        trans_verts[:, :, 1:] = -trans_verts[:, :, 1:]
        optdict={
            'verts':verts,
            'tras_verts':trans_verts,
            'lmk2d': pred_landmarks2d,
            'lmk3d':pred_landmarks3d,
            'lmk3d_world':landmarks3d_world
        }

        if rendering:
            h, w = self.image_size, self.image_size
            background = None

            if now:
                cam[:,1] = cam[:,1]*0.
                cam[:,2] = cam[:,2]*0.
                trans_verts = self.batch_orth_proj(verts, cam);
                trans_verts[:, :, 1:] = -trans_verts[:, :, 1:]
                shape_images, _, grid, alpha_images = self.render.render_shape(verts, trans_verts, h=h, w=w,
                                                                           images=background, return_grid=True)
            else:
                shape_images, _, grid, alpha_images = self.render.render_shape(verts, trans_verts, h=h, w=w,
                                                                               images=background, return_grid=True)
            ops = self.render(verts, trans_verts, albedo, lights=codedict['light'], h=h, w=w, background=background)
            # ops = self.render(verts, trans_verts, albedo, h=h, w=w, background=background)
            ## output
            optdict['grid'] = ops['grid']
            optdict['rendered_images'] = ops['images']
            optdict['alpha_images'] = ops['alpha_images']
            optdict['normal_images'] = ops['normal_images']
            optdict['albedo'] = albedo
            optdict['shape_images'] = shape_images
        return optdict

    def param_parser(self, pred_param, with_lca=False):
        shape = pred_param[:, :100]
        tex = pred_param[:, 100:150]
        exp = pred_param[:, 150:200]
        pose = pred_param[:, 200:206]
        cam = pred_param[:, 206:209]
        light = pred_param[:, 209:].reshape(pred_param.shape[0], 9, 3)

        return shape, tex, exp, pose, cam, light

    def batch_orth_proj(self, X, camera):
        ''' orthgraphic projection
            X:  3d vertices, [bz, n_point, 3]
            camera: scale and translation, [bz, 3], [scale, tx, ty]
        '''
        camera = camera.clone().view(-1, 1, 3)
        X_trans = X[:, :, :2] + camera[:, :, 1:]
        X_trans = torch.cat([X_trans, X[:, :, 2:]], 2)
        shape = X_trans.shape
        Xn = (camera[:, :, 0:1] * X_trans)
        return Xn


    
    
    

