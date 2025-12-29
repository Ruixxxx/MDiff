#!/bin/bash
# cli arguments: 
# 1. path to data directory
# 2. path to output directory
INPUT_DIR=/data0_1/brain_MR
DATA_DIR=/data0_1/brain_MR/Data/Test/Brats21/t2

for file in $DATA_DIR/*
  do
    awk -F, '{
    printf($2,"\t")
    }' $INPUT_DIR/BraTS21/BraTS2023_2017_GLI_Mapping.csv
  done
#'{if $1=="${file%_t2.nii.gz}"
#mv "$file" "${$2%}_t2.nii.gz"}