
import torch
import numpy as np
class BoxSampler():
    """
    Sample patches from an image
    """
    def __init__(self, cfg):
        self.patch_size = cfg.get('patch_size',16)
        # self.stride = self.patch_size # default stride is patch size
        self.stride = cfg.get('patch_stride',16)  # default stride is patch size
        self.grid_size = cfg.get('grid_size', 16)
        self.overlap = cfg.get('overlap',False) # default is no overlap

        assert self.patch_size % self.grid_size == 0, "p must be divisible by r"
        assert self.stride % self.grid_size == 0, "s must be divisible by r"
    
    

    def sample_single_box(self, image):
        """
        sample a random bounding box from an image
        Args:
            image (torch.tensor): 2D image of shape [batch, channel, height, width]
        Returns:
            bounding box (torch.tensor): bounding box of shape [batch, x_min, x_max, y_min, y_max]
        """
        # get image size
        batch_size, channel, height, width = image.shape

        # checks
        if isinstance(self.patch_size, int):
            self.patch_size = [self.patch_size, self.patch_size]
        if self.patch_size[1] > height or self.patch_size[0] > width:
            raise ValueError('Patch size is larger than image size')
        # sample random box
        x_min = torch.randint(0, width , (batch_size, 1))
        y_min = torch.randint(0, height , (batch_size, 1))
        x_max = x_min + self.patch_size[0]
        y_max = y_min + self.patch_size[1]
        
        # create bounding box
        box = torch.stack((x_min,y_min,x_max,y_max),dim=1)
        return box
    
    def sample_grid(self, image):
        """
        sample a grid of bounding boxes from an image
        Args:
            image (torch.tensor): 2D image of shape [batch, channel, height, width]
        Returns:
            bounding box (torch.tensor): bounding box of shape [batch, num_boxes, x_min, x_max, y_min, y_max]
        """
        # get image size
        batch_size, channel, height, width = image.shape

        # checks
        if isinstance(self.patch_size, int):
            self.patch_size = [self.patch_size, self.patch_size]
        if self.patch_size[1] > height or self.patch_size[0] > width:
            raise ValueError('Patch size is larger than image size')

        # sample random box
        x_min = torch.arange(0, width, self.stride).repeat(batch_size,1)
        y_min = torch.arange(0, height, self.stride).repeat(batch_size,1)

        if self.overlap : # adjust the grid to equally distribute the patches
            n_y = len(y_min[0,:])
            n_x = len(x_min[0,:])
            for i in range(n_y):
                y_min[:,i] = (i*((height-self.patch_size[1])/(np.int32(n_y-1))))
            for i in range(n_x):
                x_min[:,i] = (i*((width-self.patch_size[0])/(np.int32(n_x-1))))

        x_max = x_min + self.patch_size[0]
        y_max = y_min + self.patch_size[1]
        box = [] # list of boxes
        for i in range(y_min.shape[1]):
            for j in range(x_min.shape[1]):
                box.append(torch.stack((x_min[:,j],y_min[:,i],x_max[:,j],y_max[:,i]),dim=1))

        # create bounding box
        box = torch.stack((box),dim=1)
        return box

    def sample_grid_new(self, image):
        """
        sample a grid of bounding boxes from an image
        Args:
            image (torch.tensor): 2D image of shape [batch, channel, height, width]
        Returns:
            bounding box (torch.tensor): bounding box of shape [batch, num_boxes, x_min, x_max, y_min, y_max]
        """
        # get image size
        batch_size, channel, height, width = image.shape

        # checks
        # if isinstance(self.patch_size, int):
        #     self.patch_size = [self.patch_size, self.patch_size]
        if self.patch_size > height or self.patch_size > width:
            raise ValueError('Patch size is larger than image size')

        # sample random box
        x_min = torch.arange(0, width-self.patch_size+self.stride, self.stride).repeat(batch_size,1)
        y_min = torch.arange(0, height-self.patch_size+self.stride, self.stride).repeat(batch_size,1)

        if self.overlap : # adjust the grid to equally distribute the patches
            n_y = len(y_min[0,:])
            n_x = len(x_min[0,:])
            for i in range(n_y):
                y_min[:,i] = (i*((height-self.patch_size)/(np.int32(n_y-1))))
            for i in range(n_x):
                x_min[:,i] = (i*((width-self.patch_size)/(np.int32(n_x-1))))

        x_max = x_min + self.patch_size
        y_max = y_min + self.patch_size
        box = [] # list of boxes
        for i in range(y_min.shape[1]):
            for j in range(x_min.shape[1]):
                box.append(torch.stack((x_min[:,j],y_min[:,i],x_max[:,j],y_max[:,i]),dim=1))

        # create bounding box
        box = torch.stack((box),dim=1)
        return box

    def sample_grid_id(self, image):
        """
        sample a grid of bounding boxes from an image
        Args:
            image (torch.tensor): 2D image of shape [batch, channel, height, width]
        Returns:
            bounding box (torch.tensor): bounding box of shape [batch, num_boxes, 9]
        """
        # get image size
        batch_size, channel, height, width = image.shape

        # checks
        # if isinstance(self.patch_size, int):
        #     self.patch_size = [self.patch_size, self.patch_size]
        if self.patch_size > height or self.patch_size > width:
            raise ValueError('Patch size is larger than image size')

        # 计算上层和下层的分割数
        num_rows_upper = (height - self.patch_size) // self.stride + 1
        num_cols_upper = (width - self.patch_size) // self.stride + 1
        num_rows_lower = self.patch_size // self.grid_size
        num_cols_lower = self.patch_size // self.grid_size

        # 用来存储每个 patch 对应的 grid 编号
        batch_indices = []

        # 遍历上层 patch
        for row in range(0, num_rows_upper):
            for col in range(0, num_cols_upper):
                patch_indices = []

                # 遍历下层的每个 grid
                for i in range(num_rows_lower):
                    for j in range(num_cols_lower):
                        grid_x = row * (self.stride // self.grid_size) + i
                        grid_y = col * (self.stride // self.grid_size) + j

                        # 计算每个 grid 在整张图中的编号
                        grid_idx = grid_x * (width // self.grid_size) + grid_y
                        patch_indices.append(grid_idx)

                # 存储当前上层 patch 的 grid 编号
                batch_indices.append(patch_indices)

        # 将当前图像的 patch grid 编号扩展到所有 batch
        patch_grid_indices = torch.tensor(batch_indices).unsqueeze(0).repeat(batch_size, 1, 1)

        return patch_grid_indices

        # num_rows = int(height / self.stride)
        # num_cols = int(width / self.stride)
        # for j in range(num_rows - 2):  # Loop through rows, leaving out the last two rows
        #     for i in range(num_cols - 2):  # Loop through columns, leaving out the last two columns
        #         # Starting index for each row
        #         start_idx = j * num_cols
        #
        #         # Indices of the 9 adjacent patches forming a square
        #         square_indices = [
        #             start_idx + i,
        #             start_idx + i + 1,
        #             start_idx + i + 2,
        #             start_idx + num_cols + i,
        #             start_idx + num_cols + i + 1,
        #             start_idx + num_cols + i + 2,
        #             start_idx + 2 * num_cols + i,
        #             start_idx + 2 * num_cols + i + 1,
        #             start_idx + 2 * num_cols + i + 2
        #         ]
        #
        #         selected_indices.append(torch.tensor(square_indices))
        #
        # selected_indices = torch.stack(selected_indices, dim=0).repeat(batch_size, 1, 1).view(batch_size, (num_rows-2)*(num_cols-2), 9)
        #
        # # # sample random box
        # # x_min = torch.arange(0, width, self.stride).repeat(batch_size,1)
        # # y_min = torch.arange(0, height, self.stride).repeat(batch_size,1)
        # #
        # # if self.overlap : # adjust the grid to equally distribute the patches
        # #     n_y = len(y_min[0,:])
        # #     n_x = len(x_min[0,:])
        # #     for i in range(n_y):
        # #         y_min[:,i] = (i*((height-self.patch_size[1])/(np.int32(n_y-1))))
        # #     for i in range(n_x):
        # #         x_min[:,i] = (i*((width-self.patch_size[0])/(np.int32(n_x-1))))
        # #
        # # x_max = x_min + self.patch_size[0]
        # # y_max = y_min + self.patch_size[1]
        # # box = [] # list of boxes
        # # for i in range(y_min.shape[1]):
        # #     for j in range(x_min.shape[1]):
        # #         box.append(torch.stack((x_min[:,j],y_min[:,i],x_max[:,j],y_max[:,i]),dim=1))
        # #
        # # # create bounding box
        # # box = torch.stack((box),dim=1)
        # return patch_grid_indices


    def sample_grid_cut(self, image): # get grid without overlap..
        """
        sample a grid of bounding boxes from an image
        Args:
            image (torch.tensor): 2D image of shape [batch, channel, height, width]
        Returns:
            bounding box (torch.tensor): bounding box of shape [batch, num_boxes, x_min, x_max, y_min, y_max]
        """
        # get image size
        batch_size, channel, height, width = image.shape

        # checks
        if isinstance(self.patch_size, int):
            self.patch_size = [self.patch_size, self.patch_size]
        if self.patch_size[1] > height or self.patch_size[0] > width:
            raise ValueError('Patch size is larger than image size')

        # sample random box
        x_min = torch.arange(0, width, self.stride).repeat(batch_size,1)
        y_min = torch.arange(0, height, self.stride).repeat(batch_size,1)

        x_max = x_min + self.patch_size[0]
        y_max = y_min + self.patch_size[1]
        box = [] # list of boxes
        for i in range(y_min.shape[1]):
            for j in range(x_min.shape[1]):
                box.append(torch.stack((x_min[:,j],y_min[:,i],x_max[:,j],y_max[:,i]),dim=1))

        # create bounding box
        box = torch.stack((box),dim=1)
        return box

def patchify(imgs, cfg):
    """
    imgs: (N, C, H, W)
    x: (N, L, patch_size**2 *C)
    """
    b, c, *_spatial = imgs.shape
    p = cfg.patch_size
    assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

    h = w = imgs.shape[2] // p
    x = imgs.reshape(shape=(imgs.shape[0], c, h, p, w, p))
    x = torch.einsum('nchpwq->nhwpqc', x)
    x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * c))
    return x

def patchify_stride(imgs, cfg):
    """
    imgs: (N, C, H, W)
    x: (N, L, patch_size**2 *C)
    """
    b, c, *_spatial = imgs.shape
    p = cfg.patch_stride
    assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

    h = w = imgs.shape[2] // p
    x = imgs.reshape(shape=(imgs.shape[0], c, h, p, w, p))
    x = torch.einsum('nchpwq->nhwpqc', x)
    x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * c))
    return x

def patch_sample(input, mask_ratio, cfg):
    x = patchify(input, cfg)
    N, L, D = x.shape  # batch, length, dim
    len_keep = int(L * (1 - mask_ratio))

    noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

    # sort noise for each sample
    ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    return ids_shuffle, ids_restore, len_keep

def patch_sample_box(input, bbox, mask_ratio, cfg):
    x = patchify_stride(input, cfg)
    N, L, D = x.shape  # batch, length, dim
    len_keep = int(L * (1 - mask_ratio))

    bbox = bbox.to(x.device)
    # noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
    full_list = torch.arange(0, L, device=x.device).repeat(N,1)

    masks = [torch.isin(full_list[i], bbox[i]) for i in range(N)]
    result_tensors = [torch.cat((full_list[i][~mask], full_list[i][mask])) for i, mask in enumerate(masks)]
    ids_shuffle = torch.stack(result_tensors, dim=0)

    # sort noise for each sample
    # ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    return ids_shuffle, ids_restore, len_keep

def patch_sample2(input, mask_ratio, din, cfg):
    x = patchify(input, cfg)
    N, L, D = x.shape  # batch, length, dim
    len_keep = int(L * (1 - mask_ratio))

    # noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
    noise = din.to(x.device)

    # sort noise for each sample
    ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    return ids_shuffle, ids_restore, len_keep
    
    
    
    
    
    
    
