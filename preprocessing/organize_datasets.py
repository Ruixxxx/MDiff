import os
from shutil import copy

# file_path = r'/data0_1/brain_MR/MSLUB'
# save_dir = r'/data0_1/brain_MR/MSLUBv2'
# dir1_name = 't2'
# dir2_name = 'seg'
#
# if not os.path.isdir(os.path.join(save_dir, dir1_name)):
#     os.makedirs(os.path.join(save_dir, dir1_name))
# if not os.path.isdir(os.path.join(save_dir, dir2_name)):
#     os.makedirs(os.path.join(save_dir, dir2_name))
#
# for root, dirs, files in os.walk(file_path):
#     if len(dirs) == 1:
#         for file in files:
#             from_path = os.path.join(root, file)
#             if 'T2W.nii.gz' in file:
#                 to_path = os.path.join(save_dir, dir1_name, file)
#                 copy(from_path, to_path)
#             if 'gt.nii.gz' in file:
#                 to_path = os.path.join(save_dir, dir2_name, file)
#                 copy(from_path, to_path)

file_path = r'/data0_1/brain_MR/BraTS21/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData'
save_dir = r'/data0_1/brain_MR/BraTS21v2'
dir1_name = 't2'
dir2_name = 'seg'

if not os.path.isdir(os.path.join(save_dir, dir1_name)):
    os.makedirs(os.path.join(save_dir, dir1_name))
if not os.path.isdir(os.path.join(save_dir, dir2_name)):
    os.makedirs(os.path.join(save_dir, dir2_name))

for root, dirs, files in os.walk(file_path):
    if len(dirs) == 0:
        for file in files:
            from_path = os.path.join(root, file)
            if 't2w.nii.gz' in file:
                to_path = os.path.join(save_dir, dir1_name, file)
                copy(from_path, to_path)
            if 'seg.nii.gz' in file:
                to_path = os.path.join(save_dir, dir2_name, file)
                copy(from_path, to_path)
