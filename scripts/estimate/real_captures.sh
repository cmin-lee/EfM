DATADIR="./data/real_captures"
TRACKSDIR=${TRACKSDIR:-"./data/real_captures/dense_tracks"}     # tracks of the paper, or ./output/tracking/real_captures
CKPT="./checkpoints/efm_fgnn.pt"
OUTPUTDIR="./output/estimate"

########## E and nu of every object from frames 0-11: F-GNN and the space-time weak-form solve ##########
python estimate_material.py \
--dataset real_captures \
--data_dir ${DATADIR} \
--tracks_dir ${TRACKSDIR} \
--checkpoint ${CKPT} \
--output_dir ${OUTPUTDIR}/real_captures \
"$@"
