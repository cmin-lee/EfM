# EfM

## EfM: Simulation-Free Elastic Parameter Estimation from Observed Motion (ICLR 2027) ##

[Changmin Lee](https://cmin-lee.github.io/)<sup>1</sup>, [Taein Kwon](https://taeinkwon.com/)<sup>2*</sup>, [Tae-Kyun (T-K) Kim](https://sites.google.com/view/tkkim/home)<sup>1*</sup>

<sup>1</sup>KAIST, <sup>2</sup>University of Oxford<br>
<sup>*</sup>Corresponding authors

**[\[Project Page\]](https://cmin-lee.github.io/EfM/) [\[Paper\]](https://openreview.net/forum?id=VYHWC8PalE) [\[Supplementary Video\]](https://youtu.be/tO-xpODt9e0)**

<p align="center">
  <img src="assets/teaser.png" alt="teaser" width="100%"/>
</p>

> We present **EfM** (Elasticity from Motion), which directly recovers the elastic parameters of freely moving objects from multi-view video without running a simulator. An F-GNN infers the unobserved volumetric deformation from the visible surface motion, and a space-time weak formulation avoids explicit acceleration estimation, so that Young's modulus and Poisson's ratio follow from a single linear solve.

&nbsp;

## Environment Setup

1. Clone this repository

<pre><code> $ git clone https://github.com/cmin-lee/EfM.git
 $ cd EfM </pre></code>

2. Create conda environment and install required pip packages

<pre><code> $ conda create -n efm python=3.10
 $ conda activate efm
 $ pip install torch==2.4.1+cu118 -f https://download.pytorch.org/whl/torch_stable.html
 $ pip install -r ./requirements.txt </pre></code>

3. (Optional) To re-run the tracking front ends, install [MV-TAP](https://github.com/cvlab-kaist/MV-TAP) (set `MVTAP_DIR`) and [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization).

&nbsp;

## Data Preparation

### Checkpoints and preprocessed data
Download the [checkpoints](https://drive.google.com/drive/folders/1-zdw0E9AZ7KNaC_xepUgGxBiM4NOZW5A) into `./checkpoints` and the [preprocessed data](https://drive.google.com/drive/folders/1A8t3d-06rRTr2JMiI6K4TKmQv0vdC1Zp) into `./data`.

### PAC-NeRF data
Download `data.zip`, `simulation_data.zip` and `GT_table2.zip` from the [PAC-NeRF dataset link](https://ucla.box.com/s/039jwttn9ibac73h3kit5vsuiepy7j4y) and unzip them into `./data/PAC-NeRF`.

### Spring-Gaus data
Download `mpm_synthetic.zip` and `real_capture.zip` from the [Spring-Gaus data link](https://drive.google.com/drive/folders/1SN4vrPZSuBnbkDTLl0nu9g-boVUr5yO1) and unzip them into `./data/Spring-Gaus`.

In the end your `./checkpoints` and `./data` folders should look like this:
```
checkpoints
    |-- efm_fgnn.pt
    |-- efm_transformer.pt
data
    |-- PAC-NeRF
    |-- Spring-Gaus
    |-- benchmarks
        |-- pacnerf
        |-- sgdiverse
    |-- tracked
        |-- pacnerf
        |-- sgdiverse
    |-- real_captures
        |-- burger, pig, bun, dog, potato
        |-- dense_tracks
```

&nbsp;

## Preprocessing

<pre><code> $ bash ./scripts/preprocess/pacnerf.sh
 $ bash ./scripts/preprocess/sgdiverse.sh
 $ bash ./scripts/preprocess/real_captures_data.sh </pre></code>

## Material Estimation

<pre><code> $ bash ./scripts/estimate/pacnerf.sh </pre></code>

Replace `pacnerf` with `sgdiverse`, `pacnerf_tracked`, `sgdiverse_tracked` or `real_captures` for the other settings, here and below.

## Simulation

<pre><code> $ bash ./scripts/sim/pacnerf.sh </pre></code>

## Evaluation

<pre><code> $ bash ./scripts/eval/pacnerf.sh </pre></code>

## Run Demo

<pre><code> $ python estimate_material.py --data_dir ./data/benchmarks/pacnerf --sequences elastic_0 --output_dir ./output/demo </pre></code>

&nbsp;

## License

The code is released under the [MIT license](LICENSE). It includes the MPM simulator of [PAC-NeRF](https://github.com/xuan-li/PAC-NeRF) and modules of [WorldParticle](https://github.com/WorldParticle/WorldParticle), both MIT-licensed. The PAC-NeRF and Spring-Gaus datasets belong to their authors and are not redistributed here.
