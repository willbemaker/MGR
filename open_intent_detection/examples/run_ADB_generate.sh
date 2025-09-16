#!/usr/bin bash

export CUDA_VISIBLE_DEVICES="0, 1, 2, 3"
for dataset in 'banking' #'stackoverflow' 'oos' 
do
    for known_cls_ratio in 0.25 0.5 0.75
    do
        for labeled_ratio in 1.0
        do
            for seed in 0 1 2 
            do
                python run.py \
                --dataset $dataset \
                --method 'ADB_generate' \
                --known_cls_ratio $known_cls_ratio \
                --labeled_ratio $labeled_ratio \
                --seed $seed \
                --backbone 'bert' \
                --config_file_name 'ADB_generate' \
                --loss_fct 'CrossEntropyLoss' \
                --gpu_id '2' \
                --train \
                --results_file_name 'results_ADB_generate.csv' \
                --save_results \
                --save_model
            done
        done
    done
done
