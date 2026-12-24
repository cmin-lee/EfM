DATADIR="./data/real_captures"
OUTPUTDIR="./output/sim"

########## Silhouette IoU of the re-simulations against the real object masks (frames 0-11 rec, 12-19 pred) ##########
python eval.py \
--dataset real_captures \
--data_dir ${DATADIR} \
--output_path ${OUTPUTDIR}/real_captures
