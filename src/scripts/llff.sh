
scenes=(trex)


for scene in "${scenes[@]}"
do
    echo ========================= LLFF Train: $scene ========================= 
    python train.py -s /root/autodl-tmp/SC_mask_fenkai_2000/data/nerf_llff_data/$scene \
    -m /root/autodl-tmp/SC_mask_fenkai_2000/output/$scene \
    --mvs_config ./mvs_modules/configs/config_mvsformer.json \
    -r 8 --eval

    echo ========================= LLFF Render: $scene =========================
    python render.py -s /root/autodl-tmp/SC_mask_fenkai_2000/data/nerf_llff_data/$scene -m /root/autodl-tmp/SC_mask_fenkai_2000/output/$scene
    
    echo ========================= LLFF Metric: $scene =========================
    python metrics.py -m /root/autodl-tmp/SC_mask_fenkai_2000/output/$scene

    echo ========================= LLFF Finish: $scene =========================
done

