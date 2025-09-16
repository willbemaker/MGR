#!/usr/bin bash

export CUDA_VISIBLE_DEVICES="3"
for dataset in 'banking' #'stackoverflow' #'oos' 
do
    for known_cls_ratio in 0.25 0.5 0.75
    do
        for labeled_ratio in 1.0
        do
            for seed in 0 #1 2 3 4
            do
                python run.py \
                --dataset $dataset \
                --method 'ADB_llama' \
                --known_cls_ratio $known_cls_ratio \
                --labeled_ratio $labeled_ratio \
                --seed $seed \
                --backbone 'llama3' \
                --config_file_name 'ADB_llama' \
                --loss_fct 'CrossEntropyLoss' \
                --train \
                --results_file_name 'results_ADB_llama.csv' \
                --save_results \
                --pretrain \
                --save_model
            done
        done
    done
done
