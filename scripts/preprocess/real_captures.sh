# Optional: re-runs the dense tracking whose output for the paper is in ./data/real_captures/dense_tracks
DATADIR="./data/real_captures"
OUTPUTDIR="./output/tracking"

########## Dense multi-view tracking of frames 0-11 and the registered mesh trajectory (needs diff-gaussian-rasterization) ##########
python -m preprocess.track_real_capture \
--data_dir ${DATADIR} \
--output_dir ${OUTPUTDIR}/real_captures \
--n_frames 12 \
"$@"
