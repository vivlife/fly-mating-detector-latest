# Model checkpoints

The live program uses one mating-pair detector. It does not need `green_courtship.pt`.

## `NEWEST.pt`

`NEWEST.pt` is the current source checkpoint. It was fine-tuned from `UPDATED.pt` using the
2,044-frame dataset that produced `WITHOUT.pt` plus 57 reviewed frames from nine mid-mating blind
windows.

Same validation split:

| Model | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| `NEWEST.pt` | 0.8730 | 0.9307 | 0.9595 | 0.4709 |
| deployed `WITHOUT.pt` | 0.8633 | 0.9158 | 0.9396 | 0.3863 |

The saved fine-tuning arguments, metrics table, and plot remain available in
[the pre-cleanup training record](https://github.com/vivlife/fly-mating-detector-latest/tree/47e3334f24737cfa57394a95e7f06ee34c39b17a/analysis/ov_vibration/finetune_updated_run).

`NEWEST.pt` removed the 1:46 detector blackout that split true mating 5 in the full ov7 replay. It
produced five valid records for five true matings with no spurious record in that three-hour
segment.

SHA-256:

```text
54737e4acf9250fca1280053dfecab521084a6c8e8edb146a8abbd4faed1b317
```

The same value is stored in [`NEWEST.pt.sha256`](NEWEST.pt.sha256) for transfer verification.

The source launchers now prefer this checkpoint. It is newer than the current GitHub release and the
older `b_mate` folders already copied to the Jetsons. Those folders still use `WITHOUT.pt` until
`NEWEST.pt` and the updated launcher are copied deliberately. The checkpoint has strong targeted
evidence, but it still needs continued held-out and live monitoring.

## Other checkpoints

- `WITHOUT.pt` is the model bundled with `c_mate` and local `b_mate`. Its known SHA-256 is
  `d0c7e238a7969d6b189de17a255063a38459175d0e6c0da48057a0ab4f925e38`.
- `UPDATED.pt` is the earlier accumulated checkpoint used as the starting point for the successful
  July 28 fine-tune. It is kept locally but ignored by git. Its known SHA-256 is
  `22aae1a1b4f48d7117aadb1d6f60c9d64d892ea64d1e57842331bae886edaa84`.

## TensorRT

Do not move a Windows RTX 5070 `.engine` to a Jetson. Build an FP16 engine on each target Jetson
from the chosen `.pt` file, then validate it against the same `.pt` on at least one representative
video. TensorRT engines are tied to the hardware and installed TensorRT/CUDA stack.
