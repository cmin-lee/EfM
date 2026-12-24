RAWDIR="./data/Spring-Gaus/mpm_synthetic"
DATADIR="./data/benchmarks"

########## Spring-Gaus-Diverse meshes, cameras and re-simulation inputs from the Spring-Gaus mpm_synthetic.zip ##########
########## (add --simulate to regenerate the ground-truth trajectories instead of using the downloaded ones) ##########
python -m preprocess.prepare_sgdiverse \
--data_dir ${RAWDIR} \
--config ./configs/sgdiverse.json \
--output_dir ${DATADIR}/sgdiverse \
"$@"
