# run14

So với: **run12**

## Thay đổi

- `max_seq_len` về 256 (như run12).
- **Giữ ridge regression** của run13.

## File code khác run12

- [benchmark/validate.py](benchmark/validate.py): [L38](benchmark/validate.py#L38), [L63](benchmark/validate.py#L63), [L72](benchmark/validate.py#L72), [L87](benchmark/validate.py#L87)
- [libs/modeling/event_archs.py](libs/modeling/event_archs.py): [L77](libs/modeling/event_archs.py#L77)
- [libs/modeling/omni_ridge.py](libs/modeling/omni_ridge.py): [L1](libs/modeling/omni_ridge.py#L1)
- [libs/modeling/postprocess.py](libs/modeling/postprocess.py): [L6](libs/modeling/postprocess.py#L6), [L17](libs/modeling/postprocess.py#L17), [L24](libs/modeling/postprocess.py#L24), [L41](libs/modeling/postprocess.py#L41), [L120](libs/modeling/postprocess.py#L120), [L126](libs/modeling/postprocess.py#L126)
- [train.py](train.py): [L17](train.py#L17), [L61](train.py#L61), [L112](train.py#L112), [L140](train.py#L140)
