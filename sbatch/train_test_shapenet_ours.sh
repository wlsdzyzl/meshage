#!/bin/bash
#SBATCH --job-name=train_vessel_pre_ske
#SBATCH -w inspur1
#SBATCH --gres=shard:2
#SBATCH -c 8
#SBATCH -t 144000

# train_meshage --config /home/guoqingzhang/meshage/resources/shapenet/train_skae_cnn_condition_config_with_latent_atten.yaml
test_meshage --config /home/guoqingzhang/meshage/resources/shapenet/test_skae_cnn_condition_config_with_la_for_train.yaml
test_meshage --config /home/guoqingzhang/meshage/resources/shapenet/test_skae_cnn_condition_config_with_la.yaml
test_meshage --config /home/guoqingzhang/meshage/resources/shapenet/test_skae_cnn_condition_config_with_repul_la_for_train.yaml
test_meshage --config /home/guoqingzhang/meshage/resources/shapenet/test_skae_cnn_condition_config_with_repul_la.yaml
train_meshage --config /home/guoqingzhang/meshage/resources/shapenet/train_edm_skcnn_condition_config_with_la.yaml
train_meshage --config /home/guoqingzhang/meshage/resources/shapenet/train_edm_skcnn_condition_config_with_repul_la.yaml