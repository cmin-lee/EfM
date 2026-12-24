# Optional: re-runs the front end whose output for the paper is in ./data/tracked/pacnerf
BENCHMARK="pacnerf"
DATADIR="./data"
MVTAP_DIR=${MVTAP_DIR:-"./third_party/MV-TAP"}
MVTAP_CKPT=${MVTAP_CKPT:-"${MVTAP_DIR}/ckpt/mvtap.ckpt"}
OUTPUTDIR="./output/tracking"

########## MV-TAP tracks of the frame-0 surface points and registration of the frame-0 points ##########
python -m preprocess.track_benchmark_video \
--data_dir ${DATADIR}/benchmarks/${BENCHMARK} \
--video_dir ${DATADIR}/videos/${BENCHMARK} \
--output_dir ${OUTPUTDIR}/${BENCHMARK} \
--mvtap_dir ${MVTAP_DIR} \
--mvtap_checkpoint ${MVTAP_CKPT} \
"$@"
