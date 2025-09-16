#!/usr/bin bash

for dataset in 'ch' #'stackoverflow' 'oos' 'banking' 
do
    for known_cls_ratio in  0.5 0.75 1
    do
        for labeled_ratio in 1.0
        do
            for seed in 3 #0 1 2 3 4 #5 6 7 8 9
            do
                python /home/lisongze/TEXTOIR_z/open_intent_detection/run.py \
                --dataset $dataset \
                --method 'KNNCL' \
                --known_cls_ratio $known_cls_ratio \
                --labeled_ratio $labeled_ratio \
                --seed $seed \
                --backbone 'bert_knncl' \
                --config_file_name 'KNNCL' \
                --loss_fct 'KNNCLoss' \
                --gpu_id '1' \
                --train \
                --results_file_name 'results_KNNCL.csv' \
                --save_results \
                --pretrain \
                --save_model
            done
        done
    done
done
