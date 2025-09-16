#!/usr/bin bash

export CUDA_VISIBLE_DEVICES="0, 3"

for dataset in 'banking' 'stackoverflow' #'banking' 'oos' 
do
    for known_cls_ratio in 0.25 0.5 0.75
    do
        for labeled_ratio in 1.0
        do
            for seed in 0 #1 2 
            do
                python run.py \
                --dataset $dataset \
                --method 'bare_llama' \
                --backbone 'llama3' \
                --known_cls_ratio $known_cls_ratio \
                --labeled_ratio $labeled_ratio \
                --seed $seed \
                --config_file_name 'bare_llama' \
                --loss_fct 'CrossEntropyLoss' \
                --results_file_name 'results_bare_llama.csv' \
                --save_results \
                --save_model
            done
        done
    done
done
