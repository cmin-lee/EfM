BENCHMARK="sgdiverse"
DATADIR="./data/benchmarks"
ESTIMATEDIR="./output/estimate"
OUTPUTDIR="./output/sim"

########## Re-simulation of every sequence with its estimated E and nu, from the ground-truth initial state ##########
python simulate.py \
--data_dir ${DATADIR}/${BENCHMARK} \
--estimates ${ESTIMATEDIR}/${BENCHMARK}_tracked/estimates.tsv \
--output_dir ${OUTPUTDIR}/${BENCHMARK}_tracked \
"$@"
