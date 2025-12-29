## MDiff

This repository provides the implementation for our paper: "[_Masked Diffusion Models for Unsupervised Anomaly Detection in Brain Images_](https://arxiv.org/abs/2401.10561)", __BIBM 2025__.

### 🧩 Method

<p align="center">
  <img src="figures/MDiff_pipeline_01.png" width="600">
</p>

<p align="center">
  <em>Overview of MDiff.</em>
</p>

<p align="center">
  <img src="figures/U-Net_wt_MAE_v2_01.png" width="600">
</p>

<p align="center">
  <em>The generator architecture of MDiff.</em>
</p>

### 🗂️ Data

We use the IXI dataset to learn the healthy reference distribution. Evaluation is conducted on the BraTS21 and MSLUB datasets. 
You can download/request the datasets here:

* IXI: https://brain-development.org/ixi-dataset/
* BraTS21: http://braintumorsegmentation.org/
* MSLUB: https://lit.fe.uni-lj.si/en/research/resources/3D-MR-MS/

### ⚙️ Data Preprocessing

Before processing, you need to extract the downloaded zip files and organize them as follows:

    ├── IXI
    │   ├── t2 
    │   │   ├── IXI1.nii.gz
    │   │   ├── IXI2.nii.gz
    │   │   └── ... 
    │   └── ...
    ├── MSLUB
    │   ├── t2 
    │   │   ├── MSLUB1.nii.gz
    │   │   ├── MSLUB2.nii.gz
    │   │   └── ...
    │   ├── seg
    │   │   ├── MSLUB1_seg.nii.gz
    │   │   ├── MSLUB2_seg.nii.gz
    │   │   └── ...
    │   └── ...
    ├── Brats21
    │   ├── t2 
    │   │   ├── Brats1.nii.gz
    │   │   ├── Brats2.nii.gz
    │   │   └── ...
    │   ├── seg
    │   │   ├── Brats1_seg.nii.gz
    │   │   ├── Brats2_seg.nii.gz
    │   │   └── ...
    │   └── ...
    └── ...

We follow the preprocessing pipeline used in [pDDPM/preprocessing](https://github.com/FinnBehrendt/patched-Diffusion-Models-UAD/tree/main/preprocessing).
The pipeline includes resampling to 1.0 mm, skull-stripping with HD-BET, registration to the SRI Atlas, cutting black boarders, and N4 Bias correction. 
To run the preprocessing, you need to clone and setup the [HD-BET](https://github.com/MIC-DKFZ/HD-BET) tool for skull-stripping.
For each dataset, an individual bash script is provided in the original [pDDPM/preprocessing](https://github.com/FinnBehrendt/patched-Diffusion-Models-UAD/tree/main/preprocessing) repository. Please follow the instructions there to preprocess the raw data.

```Shell
cd preprocessing
```
execute the bash script:

```Shell
bash prepare_IXI.sh <input_dir> <output_dir>
```

the <input_dir> refers to the directory where the downloaded, raw data is stored. 

Note, that you need to provide absolute paths and this script will use a GPU for skull-stripping.

Example for the IXI data set:

```Shell
bash prepare_IXI.sh /raw_data/IXI/ $(pwd)
```

This will create 4 different folders with the results of the intermediate preprocessing steps. The final scans are located in /processed_data/v4correctedN4_non_iso_cut

After preprocessing, place the data (the folder v4correctedN4_non_iso_cut) in your DATA_DIR.

```Shell
cp -r <output_dir>/IXI <DATA_DIR>/Train/ixi
cp -r <output_dir>/MSLUB <DATA_DIR>/Test/MSLUB
cp -r <output_dir>/Brats21 <DATA_DIR>/Test/Brats21
```

The directory structure of <DATA_DIR> should look like this: 

    <DATA_DIR>
    ├── Train
    │   ├── ixi
    │   │   ├── mask
    │   │   ├── t2
    ├── Test
    │   ├── Brats21
    │   │   ├── mask
    │   │   ├── t2
    │   │   ├── seg
    │   ├── MSLUB
    │   │   ├── mask
    │   │   ├── t2
    │   │   ├── seg
    ├── splits
    │   ├──  Brats21_test.csv        
    │   ├──  Brats21_val.csv   
    │   ├──  MSLUB_val.csv 
    │   ├──  MSLUB_test.csv
    │   ├──  IXI_train_fold0.csv
    │   ├──  IXI_train_fold1.csv 
    │   └── ...                
    └── ...

You should then specify the location of <DATA_DIR> in the pc_environment.env file. Additionally, specify the <LOG_DIR>, where runs will be saved. 

### 📦 Environment Setup

1. Clone this repository and navigate to the MDiff folder. 

```Shell
git clone git@github.com:Ruixxxx/MDiff.git
cd MDiff
```

2. Install necessary packages.

```Shell
conda env create -f environment.yml -n mdiff
conda activate mdiff

pip install -r requirements.txt
```

### 🚀 Run Experiments

We provide released checkpoints for reproducible evaluation.
By default, the code runs in **evaluation-only mode** (`onlyEval=True`).

| Model Version | Modules                                      | Checkpoint                                              | Run Command                                        |
|---------------|----------------------------------------------|---------------------------------------------------------|----------------------------------------------------|
| **MDiff v1**  | w/o learnable embeddings (+A+MM in Table 2)  | [HuggingFace](https://huggingface.co/Ruixxxx7943/MDiff) | `python run.py experiment=MDiff/MDiff_patched_v1`  |
| **MDiff v2**  | w/ learnable embeddings (+A+MM+E in Table 2) | [HuggingFace](https://huggingface.co/Ruixxxx7943/MDiff) | `python run.py experiment=MDiff/MDiff_patched`     |

To train the model from scratch (optional) instead of evaluation-only mode, please modify the configs/config.yaml as follows:

```yaml
onlyEval: False
test_after_training: True
```
This will enable training and automatically evaluate the best checkpoint on the test set after training.

### 🔗 Citation

If you find this project useful in your research, please consider citing:

    @inproceedings{xu2025mdiff,
        author    = {Rui Xu and Yunke Wang and Lihua Zhang and Yong Luo and Shu Yang and Yihui Wang and Bo Du and Hao Chen},
        title     = {Masked Diffusion Models for Unsupervised Anomaly Detection in Brain Images},
        booktitle = {Proceedings of the IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
        year      = {2025},
    }

### ❤️ Acknowledgments

This work builds upon several excellent open-source projects including:
- [pDDPM](https://github.com/FinnBehrendt/patched-Diffusion-Models-UAD)
- [MDT](https://github.com/sail-sg/MDT)
- [MemAE](https://github.com/donggong1/memae-anomaly-detection)

Thanks for the original authors for their contributions to the community.


