# run9

So với: **run8**

## Thay đổi

- Thêm **skip connection** cho omni (point head: conv 1×1 1024→3584; span head: linear trên trung bình đoạn).
- Khởi tạo **Xavier** cho mọi head.

## File code khác run8

- [libs/core/config.py](libs/core/config.py): [L30](libs/core/config.py#L30)
- [libs/modeling/event_archs.py](libs/modeling/event_archs.py): [L10](libs/modeling/event_archs.py#L10), [L74](libs/modeling/event_archs.py#L74)
- [libs/modeling/heads.py](libs/modeling/heads.py): [L82](libs/modeling/heads.py#L82), [L98](libs/modeling/heads.py#L98), [L107](libs/modeling/heads.py#L107), [L217](libs/modeling/heads.py#L217), [L219](libs/modeling/heads.py#L219), [L234](libs/modeling/heads.py#L234), [L255](libs/modeling/heads.py#L255), [L282](libs/modeling/heads.py#L282) …
