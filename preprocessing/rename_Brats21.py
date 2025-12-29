import os
import pandas as pd
import numpy as np

dirpath = r'/data0_1/brain_MR/BraTS21v2/seg'
datapath = r'/data0_1/brain_MR/BraTS21/BraTS2023_2017_GLI_Mapping.csv'

data = pd.read_csv(datapath)

idlist = data['BraTS2023'].values
xylist = data['BraTS2021'].values

filenames = os.listdir(dirpath)

for i in idlist:
    for j in filenames:
        if i == j.replace('-seg.nii.gz',''):
            xy = '{}-seg.nii.gz'.format(xylist[np.where(idlist==i)[0]][0])
            print(xy)
            os.renames(os.path.join(dirpath, '{}-seg.nii.gz'.format(i)), os.path.join(dirpath, xy))