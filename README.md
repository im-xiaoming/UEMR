# run15

So với: **run14**

## Thay đổi

- **Tắt InfoNCE omni** (cả point head và span head, không dùng hàng đợi): thêm tuỳ chọn `model.train_cfg.use_omni_nce`, đặt `False`.

## File code khác run14

```
 libs/core/config.py        |  1 +
 libs/modeling/criterion.py |  5 +++--
 libs/modeling/losses.py    | 12 ++++++++++--
 3 files changed, 14 insertions(+), 4 deletions(-)
```
