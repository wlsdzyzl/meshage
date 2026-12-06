#!/bin/bash
#SBATCH --job-name=eval_vessel
#SBATCH -w inspur1
#SBATCH --gres=shard:1
#SBATCH -c 8
#SBATCH -t 144000

echo '## Gen'
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_diffpcd_gen_pcd_condition_config.yaml
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_edm_condition_config.yaml
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_pvd_condition_config.yaml
eval_flemme --config /home/guoqingzhang/meshage/resources/shapenet/eval_ldm_skcnn_condition_config_with_la.yaml
