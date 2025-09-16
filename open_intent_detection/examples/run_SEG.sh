#!/usr/bin bash

for dataset in  'stackoverflow' #'banking' 'oos' 'stackoverflow'
do
    for known_cls_ratio in 0.25 #0.5 0.75
    do
        for labeled_ratio in 1.0
        do
            for seed in 0 #1 2 3 4 5 6 7 8 9
            do 
                python /home/lisongze/TEXTOIR_z/open_intent_detection/run.py \
                --dataset $dataset \
                --method SEG \
                --known_cls_ratio $known_cls_ratio \
                --labeled_ratio $labeled_ratio \
                --seed $seed \
                --gpu_id '2' \
                --train \
                --save_results \
                --config_file_name 'SEG' \
                --loss_fct 'SEGLoss' \
                --backbone 'bert_seg' \
                --results_file_name 'results_SEG.csv'
            done
        done
    done
done
