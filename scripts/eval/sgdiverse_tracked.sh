BENCHMARK="sgdiverse"
DATADIR="./data/benchmarks"
ESTIMATEDIR="./output/estimate"
SIMDIR="./output/sim"

########## Material errors, and the Chamfer distance of the re-simulations on the observed and future frames ##########
python eval.py \
--data_dir ${DATADIR}/${BENCHMARK} \
--output_path ${ESTIMATEDIR}/${BENCHMARK}_tracked \
--sim_dir ${SIMDIR}/${BENCHMARK}_tracked
