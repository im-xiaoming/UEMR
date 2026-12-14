# run6

So với: **run4**

## Thay đổi

- Gộp tính các span head theo batch (cùng phép tính, nhanh hơn).
- Article head lấy mean/max trên **cả 6 tầng**.
- `batch_size` 32 → 64.

## File code khác run4

- [libs/core/config.py](libs/core/config.py): [L8](libs/core/config.py#L8)
- [libs/modeling/criterion.py](libs/modeling/criterion.py): [L5](libs/modeling/criterion.py#L5), [L63](libs/modeling/criterion.py#L63)
- [libs/modeling/event_archs.py](libs/modeling/event_archs.py): [L117](libs/modeling/event_archs.py#L117)
- [libs/modeling/heads.py](libs/modeling/heads.py): [L114](libs/modeling/heads.py#L114), [L129](libs/modeling/heads.py#L129), [L133](libs/modeling/heads.py#L133), [L139](libs/modeling/heads.py#L139), [L170](libs/modeling/heads.py#L170), [L173](libs/modeling/heads.py#L173), [L178](libs/modeling/heads.py#L178), [L183](libs/modeling/heads.py#L183) …
- [libs/modeling/losses.py](libs/modeling/losses.py): [L5](libs/modeling/losses.py#L5), [L228](libs/modeling/losses.py#L228), [L232](libs/modeling/losses.py#L232), [L234](libs/modeling/losses.py#L234)
- [libs/modeling/postprocess.py](libs/modeling/postprocess.py): [L12](libs/modeling/postprocess.py#L12), [L18](libs/modeling/postprocess.py#L18), [L69](libs/modeling/postprocess.py#L69), [L91](libs/modeling/postprocess.py#L91)
- [libs/utils/train_utils.py](libs/utils/train_utils.py): [L8](libs/utils/train_utils.py#L8), [L106](libs/utils/train_utils.py#L106)
