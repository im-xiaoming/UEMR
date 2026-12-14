# run12

So với: **run11**

## Thay đổi

- Augmentation cắt video khi train: `trunc_thresh` 0,5 → 0,25, `crop_ratio` [0,9, 1,0] → [0,95, 1,0].

## File code khác run11

- [libs/core/config.py](libs/core/config.py): [L23](libs/core/config.py#L23)
- [libs/modeling/losses.py](libs/modeling/losses.py): [L113](libs/modeling/losses.py#L113), [L144](libs/modeling/losses.py#L144), [L181](libs/modeling/losses.py#L181)
