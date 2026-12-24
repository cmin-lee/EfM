RAWDIR="./data/PAC-NeRF"
DATADIR="./data/benchmarks"

########## PAC-NeRF benchmark from the authors' data.zip, simulation_data.zip and GT_table2.zip ##########
python -m preprocess.prepare_pacnerf \
--data_dir ${RAWDIR}/data \
--simulation_dir ${RAWDIR}/simulation_data \
--gt_table ${RAWDIR}/elastic.json \
--output_dir ${DATADIR}/pacnerf \
"$@"
