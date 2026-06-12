### ScanNet all-view 3D heldout consistency ablation.

Source: `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_consistency_w005_compare/summary.csv`

Note: Both variants use the same 348 frames and 2,132,435 heldout pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ScanNet finetuned with random-mask supervision | 348 | 2132435 | 0.00993 | 0.03510 | 0.00609 | 0.99216 | 0.99456 | 0.99706 |
| ScanNet finetuned + multiview consistency | 348 | 2132435 | 0.00998 | 0.03496 | 0.00607 | 0.99181 | 0.99444 | 0.99697 |
