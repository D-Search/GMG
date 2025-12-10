import os
import torch
from PIL import Image
import torch.utils.data as data
import torchvision.transforms as transforms

import argparse
# from boundary_loss_tools.sometool import one_hot2dist
# from boundary_loss_tools.get_dist import dist_map_transform
import numpy as np
class MyDataset(data.Dataset):
    """
    dataloader for polyp segmentation tasks
    """
    def __init__(self, image_root, gt_root, gt_boundary=None, trainsize=384):
        '''
        trainsize: resize
        gt_boundary: 边界图路径，如果为None则不加载边界图
        '''
        self.trainsize = trainsize
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.jpg') or f.endswith('.png')]
        
        # 只有当提供了边界图路径时才加载边界图
        if gt_boundary is not None:
            self.boundarys = [gt_boundary + f for f in os.listdir(gt_boundary) if f.endswith('.jpg') or f.endswith('.png')]
            self.boundarys = sorted(self.boundarys)
            self.has_boundary = True
        else:
            self.boundarys = []
            self.has_boundary = False

        self.images = sorted(self.images)
        self.gts = sorted(self.gts)

        self.filter_files()
        self.size = len(self.images)

        # img数据处理：归一化
        self.img_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
        # gt数据处理
        self.gt_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])
        # 边界图
        self.boundary_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])

    def __getitem__(self, index):
       image = self.rgb_loader(self.images[index])
       gt = self.binary_loader(self.gts[index])
    
        # 先进行transform转换
       image = self.img_transform(image)
       gt = self.gt_transform(gt)
        
        # 只有当有边界图时才加载边界图
       if self.has_boundary:
            boundary = self.binary_loader(self.boundarys[index])
            boundary = self.boundary_transform(boundary)
       else:
            # 在gt转换为tensor后创建相同形状的零张量
            boundary = torch.zeros_like(gt)
            # 或者返回图像名称
            # image_name = os.path.basename(self.images[index])
            # return image, gt, image_name

       return image, gt, boundary


    def filter_files(self):
        assert len(self.images) == len(self.gts)
        # print(f"原始图像数量: {len(self.images)}")
        images = []
        gts = []

        for img_path, gt_path in zip(self.images, self.gts):
            img = Image.open(img_path)
            gt = Image.open(gt_path)
            if img.size == gt.size:
                images.append(img_path)
                gts.append(gt_path)
        self.images = images
        self.gts = gts
        # print(f"过滤后图像数量: {len(self.images)}")

    def rgb_loader(self, path):
        with open(path, 'rb') as f:#以二进制形式读取
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            # return img.convert('1')
            return img.convert('L')

    #?没有用过
    def resize(self, img, gt):
        assert img.size == gt.size
        w, h = img.size
        if h < self.trainsize or w < self.trainsize:
            h = max(h, self.trainsize)
            w = max(w, self.trainsize)
            return img.resize((w, h), Image.BILINEAR), gt.resize((w, h), Image.NEAREST)
        else:
            return img, gt

    def __len__(self):
        return self.size


def get_loader(image_root, gt_root, gt_boundary, batchsize, trainsize, shuffle=True, num_workers=4, pin_memory=True):

    dataset = MyDataset(image_root, gt_root, gt_boundary, trainsize)
    # print(len(dataset))
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batchsize,
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory)
    return data_loader


class test_dataset:
    def __init__(self, image_root, gt_root, testsize):
        self.testsize = testsize
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.tif') or f.endswith('.png') or f.endswith('.jpg')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.ToTensor()
        self.size = len(self.images)
        self.index = 0

    def load_data(self):
        # image = self.rgb_loader(self.images[self.index])
        # gt = self.binary_loader(self.gts[self.index])
        # img = self.transform(image).unsqueeze(0)
        # name = self.images[self.index].split('/')[-1]
        # if name.endswith('.jpg'):
        #     name = name.split('.jpg')[0] + '.png'
        # self.index += 1
        # img = np.array(img)
        # msk = np.expand_dims(np.array(gt), axis=2) / 255
        # return img, msk, name
        # 原始
        image = self.rgb_loader(self.images[self.index])
        image = self.transform(image).unsqueeze(0)
        gt = self.binary_loader(self.gts[self.index])
        name = self.images[self.index].split('/')[-1]
        if name.endswith('.jpg'):
            name = name.split('.jpg')[0] + '.png'
        self.index += 1
        return image, gt, name
    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--train_path', type=str,
                        default='./data/train', help='path to train dataset')
    # TODO
    parser.add_argument('--train_save', type=str,
                        default='UNet')
    # parser.add_argument('--train_save', type=str,
    #                     default='UNet++')
    # parser.add_argument('--train_save', type=str,
    #                     default='AtUNet')
    opt = parser.parse_args()

    image_root = '{}/images/'.format(opt.train_path)
    gt_root = '{}/masks/'.format(opt.train_path)

    train_loader = get_loader(image_root, gt_root, batchsize=4, trainsize=384)
    #检查 train_loader 是否成功加载了数据
    # print("Checking train_loader length: ", len(train_loader))
    # print("First batch data: ", next(iter(train_loader), "No data loaded"))