# run12

So với: **run11**

## Thay đổi

- Augmentation cắt video khi train: `trunc_thresh` 0,5 → 0,25, `crop_ratio` [0,9, 1,0] → [0,95, 1,0].

## File code khác run11

```
 libs/core/config.py     |  4 ++--
 libs/modeling/losses.py | 33 +--------------------------------
 2 files changed, 3 insertions(+), 34 deletions(-)
```
