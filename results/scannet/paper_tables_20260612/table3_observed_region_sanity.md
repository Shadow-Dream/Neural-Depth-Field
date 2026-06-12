### Observed-region sanity metrics on ScanNet partial-view scenes.

Source: `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_observed_partial2d_s20_m2frames_compare/summary.csv`

Note: All methods are evaluated on the same 979 frames and 298,282,115 observed valid pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained | 979 | 298282115 | 0.01698 | 0.06681 | 0.00803 | 0.98693 | 0.99080 | 0.99507 |
| M1 Birmingham D2 | 979 | 298282115 | 0.01920 | 0.06939 | 0.00893 | 0.98217 | 0.98860 | 0.99439 |
| M2 ScanNet adapt | 979 | 298282115 | 0.01466 | 0.05350 | 0.00666 | 0.99019 | 0.99364 | 0.99688 |
