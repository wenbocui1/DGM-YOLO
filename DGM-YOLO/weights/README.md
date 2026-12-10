# weights

Released checkpoints use

```
{dataset}_{split}_{shot}shot_seed{seed}.pt
```

with `dataset` in `pku` / `deeppcb`, `split` in 1–3, `shot` in 1, 2, 3, 5, 10, 30
and `seed` in 0–4, e.g. `pku_s3_10shot_seed0.pt`. Each file has a training record
of the same name under `runs/`, holding seed, split, shot, support set, loss trace
and final metrics.

```bash
python eval.py --data pku --root /path/PCB_DATASET --split 3 --shot 10 \
               --seed 0 --ckpt weights/pku_s3_10shot_seed0.pt
```

Pre-trained weights are `{dataset}_pretrain_seed{seed}.pt` and feed
`train.py --init`.
