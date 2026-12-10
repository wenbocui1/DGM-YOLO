# Architecture

Where each block and each numbered equation lives.

## Forward pass

```
x (1,3,640,640)
 └─ backbone            P3 (64) / P4 (128) / P5 (256)
     └─ neck            PAN, all three levels at 64 channels
         ├─ dyn.stem    shared stem for the dynamic head and the prior head
         ├─ prior       cls (1x1) + box (1x1)
         ├─ routing     top 100 boxes by max_c sigmoid(score)
         ├─ dcbg.refine four deterministic DDIM steps (100, 75, 50, 25)
         └─ _rescore    bilinear read of the DCNv3-DH map at the refined centres
```

The dynamic head scores *after* refinement, and a refined box carries the score
sampled at its new centre rather than its first-pass score.

## Equations

| Eq. | Content | Implementation |
| --- | --- | --- |
| (1) | forward noising q(x_t \| x_0) | `dcbg.py: DCBG.q_sample` |
| (2) | closed-form marginal | same, `sqrt_abar` buffer |
| (3) | reverse DDIM step | `dcbg.py: DCBG.refine` |
| (4) | wavelet analysis, LL/LH/HL/HH | `common.py: WaveletPool.analysis` |
| (5) | subband fusion, 4C concat + 1x1 | `common.py: WaveletPool.forward` |
| (6) | synthesis / reconstruction | `common.py: WaveletPool.reconstruct` |
| (7)(8) | box noise model, linear beta schedule | `dcbg.py: DCBG.__init__` |
| (9) | denoising objective | `dcbg.py: DCBG.training_loss` |
| (10) | refinement loss, smooth L1 | same |
| (11) | scale / spatial / channel branches | `dcnv3dh.py: ScaleAttention, SpatialDCN, ChannelAttention` |
| (12) | IoU term, 1 − IoU | `sadf.py: SADFLoss.forward` |
| (13) | adaptive coefficient gamma(beta) | same |
| (14) | shape weights h_w, w_w | `sadf.py: shape_weights` |
| (15) | position-sensitive term R_pos | `sadf.py: SADFLoss.forward` |

## Conventions

1. Boxes are normalised centres `(cx, cy, w, h)`; pixel form appears only in data
   loading and visualisation.
2. Classification uses sigmoid focal loss (γ = 2.0, α = 0.25), one-hot at matched
   predictions and zeros elsewhere.
3. Assignment is a minimum-cost one-to-one matching (Hungarian), cost = class cost
   + 1 − IoU, over the top 20 predictions of an image.
4. In SADF, `h_w` multiplies the horizontal offset and `w_w` the vertical one;
   `shape_weights` is exported separately so the orientation can be tested.

## Baseline

`models/baseline.py` instantiates the upstream YOLO26-N detector, so parameters
and FLOPs include the head it ships with. `profile.py --what baseline` and
`--what full` measure two different models; no module is switched off.
