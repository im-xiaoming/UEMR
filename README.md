# run15

So với: **run14**

## Thay đổi

- **Tắt InfoNCE omni** (cả point head và span head, không dùng hàng đợi): thêm tuỳ chọn `model.train_cfg.use_omni_nce`, đặt `False`.

## File code khác run14

- [libs/core/config.py](libs/core/config.py): [L66](libs/core/config.py#L66)
- [libs/modeling/criterion.py](libs/modeling/criterion.py): [L61](libs/modeling/criterion.py#L61), [L79](libs/modeling/criterion.py#L79)
- [libs/modeling/losses.py](libs/modeling/losses.py): [L144](libs/modeling/losses.py#L144), [L160](libs/modeling/losses.py#L160), [L185](libs/modeling/losses.py#L185), [L202](libs/modeling/losses.py#L202), [L205](libs/modeling/losses.py#L205), [L218](libs/modeling/losses.py#L218)
