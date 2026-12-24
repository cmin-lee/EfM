BENCHMARK="sgdiverse"
DATADIR="./data/benchmarks"
TRACKSDIR=${TRACKSDIR:-"./data/tracked/${BENCHMARK}"}     # tracks of the paper, or ./output/tracking/${BENCHMARK}
CKPT="./checkpoints/efm_transformer.pt"
OUTPUTDIR="./output/estimate"

########## E and nu of every sequence: Transformer backbone on the tracked trajectories and the space-time weak-form solve ##########
python estimate_material.py \
--data_dir ${DATADIR}/${BENCHMARK} \
--backbone transformer \
--tracks_dir ${TRACKSDIR} \
--checkpoint ${CKPT} \
--output_dir ${OUTPUTDIR}/${BENCHMARK}_tracked \
"$@"
