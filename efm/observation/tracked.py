"""Observation from trajectories tracked in the benchmark videos (preprocess/track_benchmark_video.py)."""
import numpy as np


def tracked_observation(tracks, traj0, n_frames):
    """Observed positions [T, N, 3] and flags [T, N] from a track file (fit [T, N, 3], agree [T, M], surf_nodes [M]).

    A point counts as observed at a frame if its track agrees in at least two views. The frame-0 points of the
    benchmark are the known initial state.
    """
    fit, agree, sn = tracks["fit"][:n_frames], tracks["agree"][:n_frames], tracks["surf_nodes"]
    vis = np.zeros((n_frames, len(traj0)), bool)
    for t in range(1, n_frames):
        vis[t, sn[agree[t]]] = True
    obs = np.where(vis[..., None], fit, traj0[None])
    obs[0] = traj0
    return obs, vis
