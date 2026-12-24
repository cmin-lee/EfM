RAWDIR="./data/Spring-Gaus/real_capture"
DATADIR="./data/real_captures"

########## Undistorted video of frames 0-11 and object masks of frames 0-19 from the authors' real_capture.zip ##########
python -m preprocess.prepare_real_captures \
--data_dir ${RAWDIR} \
--output_dir ${DATADIR} \
"$@"
