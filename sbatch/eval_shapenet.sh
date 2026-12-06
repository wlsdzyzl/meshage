#!/bin/bash
#SBATCH --job-name=eval_vessel
#SBATCH -w inspur1
#SBATCH --gres=shard:1
#SBATCH -c 8
#SBATCH -t 144000

echo '## Recon'
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_pointnet2_pcd_condition_config.yaml
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_dgcnn_pcd_condition_config.yaml
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_pct2_pcd_condition_config.yaml
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_pointmamba2_pcd_condition_config.yaml
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_diffpcd_recon_pcd_condition_config.yaml
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_skae_cnn_condition_config_with_la.yaml
