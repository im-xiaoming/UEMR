# run3

So với: **run2**

## Thay đổi

- Thêm **InfoNCE cho omni**: hàng đợi 8.192 teacher làm negative (`loss_weight_omni_nce` 0,5, `omni_queue_size` 8192).

## File code khác run2

- [libs/core/config.py](libs/core/config.py): [L64](libs/core/config.py#L64)
- [libs/modeling/criterion.py](libs/modeling/criterion.py): [L57](libs/modeling/criterion.py#L57), [L82](libs/modeling/criterion.py#L82), [L88](libs/modeling/criterion.py#L88)
- [libs/modeling/event_archs.py](libs/modeling/event_archs.py): [L7](libs/modeling/event_archs.py#L7), [L28](libs/modeling/event_archs.py#L28), [L75](libs/modeling/event_archs.py#L75)
- [libs/modeling/losses.py](libs/modeling/losses.py): [L110](libs/modeling/losses.py#L110), [L144](libs/modeling/losses.py#L144), [L148](libs/modeling/losses.py#L148), [L156](libs/modeling/losses.py#L156), [L163](libs/modeling/losses.py#L163), [L172](libs/modeling/losses.py#L172), [L174](libs/modeling/losses.py#L174), [L193](libs/modeling/losses.py#L193) …
