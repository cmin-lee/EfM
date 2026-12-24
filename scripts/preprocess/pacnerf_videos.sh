# Optional: multi-view videos for re-running the MV-TAP front end (scripts/preprocess/pacnerf_tracked.sh)
RAWDIR="./data/PAC-NeRF"
DATADIR="./data/videos"

########## Multi-view RGBA videos of the ten elastic sequences from the authors' data.zip ##########
python -m preprocess.prepare_pacnerf_videos \
--data_dir ${RAWDIR}/data \
--output_dir ${DATADIR}/pacnerf \
"$@"
