# run2

So với: **run1**

## Thay đổi

- SegmentContext dùng **AttentionPool** (4 query) thay cho lấy trung bình.

## File code khác run1

- [benchmark/eval_htstep.py](benchmark/eval_htstep.py): [L4](benchmark/eval_htstep.py#L4), [L34](benchmark/eval_htstep.py#L34)
- [libs/datasets/htstep.py](libs/datasets/htstep.py): [L111](libs/datasets/htstep.py#L111)
- [libs/modeling/event_archs.py](libs/modeling/event_archs.py): [L46](libs/modeling/event_archs.py#L46), [L78](libs/modeling/event_archs.py#L78), [L85](libs/modeling/event_archs.py#L85), [L90](libs/modeling/event_archs.py#L90)
- [libs/modeling/heads.py](libs/modeling/heads.py): [L117](libs/modeling/heads.py#L117), [L119](libs/modeling/heads.py#L119), [L129](libs/modeling/heads.py#L129), [L177](libs/modeling/heads.py#L177), [L201](libs/modeling/heads.py#L201), [L208](libs/modeling/heads.py#L208), [L223](libs/modeling/heads.py#L223), [L270](libs/modeling/heads.py#L270) …
