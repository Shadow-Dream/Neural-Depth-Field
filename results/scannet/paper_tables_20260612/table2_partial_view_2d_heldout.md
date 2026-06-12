### ScanNet partial-view fixed 2D heldout generalization.

Source: `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_partial2d_s20_m2frames_compare/summary.csv`

Note: All methods are evaluated on the same 499 frames and 11,148,771 heldout pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained | 499 | 11148771 | 0.02837 | 0.07186 | 0.01274 | 0.97331 | 0.98349 | 0.99131 |
| M1 Birmingham D2 | 499 | 11148771 | 0.03650 | 0.07625 | 0.01623 | 0.95094 | 0.97703 | 0.99074 |
| M2 ScanNet adapt | 499 | 11148771 | 0.02489 | 0.05982 | 0.01085 | 0.97692 | 0.98682 | 0.99428 |
