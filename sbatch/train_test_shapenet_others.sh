#!/bin/bash
#SBATCH --job-name=train_vessel_pre_ske
#SBATCH -w inspur1
#SBATCH --gres=shard:2
#SBATCH -c 8
#SBATCH -t 144000

## gen
# train_meshage --config /home/guoqingzhang/meshage/resources/shapenet/train_pvd_condition_config.yaml
# train_meshage --config /home/guoqingzhang/meshage/resources/shapenet/train_edm_none_condition_config.yaml
## recon
# train_flemme --config /home/guoqingzhang/meshage/resources/shapenet/train_dgcnn_condition_config.yaml
# train_flemme --config /home/guoqingzhang/meshage/resources/shapenet/train_pointnet2_condition_config.yaml
# train_flemme --config /home/guoqingzhang/meshage/resources/shapenet/train_pct2_condition_config.yaml
train_flemme --config /home/guoqingzhang/meshage/resources/shapenet/train_pointmamba2_condition_config.yaml