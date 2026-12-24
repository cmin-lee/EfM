BENCHMARK="sgdiverse"
DATADIR="./data/benchmarks"
CKPT="./checkpoints/efm_fgnn.pt"
OUTPUTDIR="./output/estimate"

########## E and nu of every sequence: F-GNN on the visible surface and the space-time weak-form solve ##########
python estimate_material.py \
--data_dir ${DATADIR}/${BENCHMARK} \
--checkpoint ${CKPT} \
--output_dir ${OUTPUTDIR}/${BENCHMARK} \
"$@"
