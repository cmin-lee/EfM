DATADIR="./data/real_captures"
ESTIMATEDIR="./output/estimate"
OUTPUTDIR="./output/sim"

########## Re-simulation of frames 0-19 with the estimated, 10x stiffer and 10x softer Young's modulus ##########
python simulate.py \
--dataset real_captures \
--data_dir ${DATADIR} \
--estimates ${ESTIMATEDIR}/real_captures/estimates.tsv \
--output_dir ${OUTPUTDIR}/real_captures \
"$@"
