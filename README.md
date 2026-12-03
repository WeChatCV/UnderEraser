<div align="center">

<div class="logo">
</div>

<h1>From Understanding to Erasing: Towards Complete and Stable Video Object Removal</h1>

This repository is the official implementation of our work accepted by AAAI 2027.
<div>
    <a href='' target='_blank'>Dingming Liu<sup>1</sup></a>&emsp;
    <a href='' target='_blank'>Wenjing Wang<sup>2</sup></a>&emsp;
    <a href='' target='_blank'>Chen Li<sup>2</sup></a>&emsp;    
    <a href='' target='_blank'>Jing LYU<sup>2</sup></a>&emsp;  
    <a href='' target='_blank'>Haotian Dong<sup>2</sup></a>&emsp; 
</div>
<div>
    <sup>1</sup>Peking University&emsp; 
    <sup>2</sup>WeChat Vision, Tencent Inc.&emsp; 
</div>

<h4 align="center">
    <a href="https://arxiv.org/pdf/2604.01693"><img src='https://img.shields.io/badge/arXiv-Under_Eraser-red' alt='Paper PDF'></a>
</h4>



---

</div>

  
## Results

<video src="./asset/demo_video.mp4" controls playsinline preload="metadata" width="800"></video>

[Open demo video](./asset/demo_video.mp4)

<table>
  <thead>
    <tr>
      <th>Video &amp; Mask</th>
      <th>Output</th>
      <th>Video &amp; Mask</th>
      <th>Output</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="./asset/WILD_ENV001_00039_input.gif"><img src="./asset/WILD_ENV001_00039_input.gif" width="180" height="120" alt="WILD_ENV001_00039 input with mask"></a></td>
      <td align="center"><a href="./asset/WILD_ENV001_00039_output.gif"><img src="./asset/WILD_ENV001_00039_output.gif" width="180" height="120" alt="WILD_ENV001_00039 output"></a></td>
      <td align="center"><a href="./asset/WILD_ENV001_00060_input.gif"><img src="./asset/WILD_ENV001_00060_input.gif" width="180" height="120" alt="WILD_ENV001_00060 input with mask"></a></td>
      <td align="center"><a href="./asset/WILD_ENV001_00060_output.gif"><img src="./asset/WILD_ENV001_00060_output.gif" width="180" height="120" alt="WILD_ENV001_00060 output"></a></td>
    </tr>
    <tr>
      <td align="center"><a href="./asset/WILD_ENV002_00008_input.gif"><img src="./asset/WILD_ENV002_00008_input.gif" width="180" height="120" alt="WILD_ENV002_00008 input with mask"></a></td>
      <td align="center"><a href="./asset/WILD_ENV002_00008_output.gif"><img src="./asset/WILD_ENV002_00008_output.gif" width="180" height="120" alt="WILD_ENV002_00008 output"></a></td>
      <td align="center"><a href="./asset/WILD_ENV002_00046_input.gif"><img src="./asset/WILD_ENV002_00046_input.gif" width="180" height="120" alt="WILD_ENV002_00046 input with mask"></a></td>
      <td align="center"><a href="./asset/WILD_ENV002_00046_output.gif"><img src="./asset/WILD_ENV002_00046_output.gif" width="180" height="120" alt="WILD_ENV002_00046 output"></a></td>
    </tr>
    <tr>
      <td align="center"><a href="./asset/WILD_ENV002_00063_input.gif"><img src="./asset/WILD_ENV002_00063_input.gif" width="180" height="120" alt="WILD_ENV002_00063 input with mask"></a></td>
      <td align="center"><a href="./asset/WILD_ENV002_00063_output.gif"><img src="./asset/WILD_ENV002_00063_output.gif" width="180" height="120" alt="WILD_ENV002_00063 output"></a></td>
      <td align="center"><a href="./asset/REAL_ENV900_00002_002_05_input.gif"><img src="./asset/REAL_ENV900_00002_002_05_input.gif" width="180" height="120" alt="REAL_ENV900_00002_002_05 input with mask"></a></td>
      <td align="center"><a href="./asset/REAL_ENV900_00002_002_05_output.gif"><img src="./asset/REAL_ENV900_00002_002_05_output.gif" width="180" height="120" alt="REAL_ENV900_00002_002_05 output"></a></td>
    </tr>
    <tr>
      <td align="center"><a href="./asset/REAL_ENV900_00053_001_01_input.gif"><img src="./asset/REAL_ENV900_00053_001_01_input.gif" width="180" height="120" alt="REAL_ENV900_00053_001_01 input with mask"></a></td>
      <td align="center"><a href="./asset/REAL_ENV900_00053_001_01_output.gif"><img src="./asset/REAL_ENV900_00053_001_01_output.gif" width="180" height="120" alt="REAL_ENV900_00053_001_01 output"></a></td>
      <td align="center"><a href="./asset/REAL_ENV900_00021_004_03_input.gif"><img src="./asset/REAL_ENV900_00021_004_03_input.gif" width="180" height="120" alt="REAL_ENV900_00021_004_03 input with mask"></a></td>
      <td align="center"><a href="./asset/REAL_ENV900_00021_004_03_output.gif"><img src="./asset/REAL_ENV900_00021_004_03_output.gif" width="180" height="120" alt="REAL_ENV900_00021_004_03 output"></a></td>
    </tr>
  </tbody>
</table>

## Dependencies

Create Conda Environment and Install Dependencies

   ```bash
   conda create -n undereraser python=3.12 -y
   conda activate undereraser

   pip3 install -r requirements.txt
   ```


## Get Started
### Models

Download the UnderEraser checkpoint (`checkpoint.safetensors`) and the LightX2V LoRA (`lightx2v.safetensors`). Save both files in `weight/`. [Google Drive weights](https://drive.google.com/drive/folders/1R3DqCmYJ_NqCjl2I8iU4H0WM2C2PWMca)

Download the complete Wan2.1-Fun-V1.1-14B-InP base model into `models/Wan2.1-Fun-V1.1-14B-InP/`. [Hugging Face model files](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-14B-InP/tree/main)

After downloading the models and weights, arrange the files as shown below.

```text
weight/
├── checkpoint.safetensors
├── lightx2v.safetensors
└── put weight here.txt

models/
├── put models here.txt
└── Wan2.1-Fun-V1.1-14B-InP/
    ├── google/
    │   └── umt5-xxl/
    │       ├── spiece.model
    │       └── ...
    ├── xlm-roberta-large/
    │   ├── sentencepiece.bpe.model
    │   └── ...
    ├── config.json
    ├── configuration.json
    ├── diffusion_pytorch_model.safetensors
    ├── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
    ├── models_t5_umt5-xxl-enc-bf16.pth
    └── Wan2.1_VAE.pth
```



### Inference
The `data` folder contains one example. The input video and its mask share the same `.mp4` filename. [Example video](./data/video/WILD_ENV002_00056.mp4) · [Example mask](./data/mask/WILD_ENV002_00056.mp4)

Run the example from the project directory.

```shell
UNDERERASER_OUTPUT_DIR=./results_examples python predict.py
```
You can also prepare and test your own data following the same format.


### Dataset
Our constructed Camera-Bench is available at this [`link`](https://drive.google.com/drive/folders/1tqBY5QxatE8FrE7NkXnIxOwJlIftUBN_?usp=drive_link). 




## Citation

   If you find our repo useful for your research, please consider citing our paper:

   ```bibtex
    @inproceedings{liu2027understanding,
    title={From understanding to erasing: Towards complete and stable video object removal},
    author={Liu, Dingming and Wang, Wenjing and Li, Chen and Lyu, Jing and Dong, Haotian},
    booktitle={Proceedings of the AAAI conference on artificial intelligence},
    year={2027}
    }

   ```



## Acknowledgement

This code is based on [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) and [LightX2V](https://github.com/ModelTC/LightX2V). Thanks for their awesome works！
