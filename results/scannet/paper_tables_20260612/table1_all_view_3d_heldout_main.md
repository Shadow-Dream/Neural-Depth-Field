### ScanNet all-view 3D heldout generalization.

Source: `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_clean_m2frames_compare/summary.csv`

Note: All methods are evaluated on the same 348 frames and 2,132,435 heldout pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained | 348 | 2132435 | 0.01196 | 0.04322 | 0.00757 | 0.98895 | 0.99159 | 0.99478 |
| M1 Birmingham D2 | 348 | 2132435 | 0.01265 | 0.04208 | 0.00804 | 0.98555 | 0.99053 | 0.99465 |
| M2 ScanNet adapt | 348 | 2132435 | 0.00993 | 0.03510 | 0.00609 | 0.99216 | 0.99456 | 0.99706 |
