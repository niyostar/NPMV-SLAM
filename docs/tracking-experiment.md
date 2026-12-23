# Replica room0 tracking experiment

Run from the project root with the Windows environment and Replica mounted at the path in configs/Replica/room0.yaml.

```bat
run_windows.cmd configs/experiments/room0_track_control.yaml --frames 60 --no-refine --no-mesh
run_windows.cmd configs/experiments/room0_track_adaptive.yaml --frames 60 --no-refine --no-mesh
```

Both configs inherit the two-block, 150-step mapping experiment. The default scene config is unchanged. To test the stopping rule on another map configuration, set tracking.early_step to 20 and keep tracking.iters at 40. Use zero to disable. The thresholds assume metric poses and a smooth motion prediction. Evaluate again on other camera motions.

At step 20 the tracker compares the mean poses of steps 11–15 and 16–20. It accepts their combined mean when the two windows differ by at most 2.5 mm and 0.07 degrees and the combined correction from the initial estimate is at most 5 mm and 0.16 degrees. Otherwise the original lowest-loss selection over all 40 iterations is used. Quaternion signs are aligned before averaging. No ground truth enters the stopping decision.

With tracking.trace_pose enabled, pose_steps.csv contains frame index, iterations used, and elapsed seconds without a header. The measurement includes synchronization at the end of the optimization loop. It excludes input loading, radius computation, optimizer construction, map updates and final rendering. The first two poses are initialized directly and do not appear. Changing the number of sampled batches can change subsequent random samples in the coupled SLAM run.

The independent tracking.lr_decay_final flag scales the pose learning rates linearly. The default value of 1 keeps them constant. The room0_2block_decay config is an ablation for small vs large initial errors.
