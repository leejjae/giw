#!/bin/bash

# 실험할 데이터셋 쌍 (train_dataset, test_dataset)
declare -a experiments=(
    "comp_rec comp_rec"
    "comp_sci comp_sci"
    "comp_talk comp_talk"
)

# 사용할 시드 목록
seeds=(1111 2222 3333 4444 5555)

# 실험 루프
for experiment in "${experiments[@]}"
do
    read train_dataset test_dataset <<< "$experiment"

    for seed in "${seeds[@]}"
    do
        echo "Running experiment with train_dataset=${train_dataset}, test_dataset=${test_dataset}, seed=${seed}"

        python giw_bert.py \
            --train_dataset "$train_dataset" \
            --test_dataset "$test_dataset" \
            --seed "$seed"
    done
done
