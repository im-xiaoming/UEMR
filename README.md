# run9

So với: **run8**

## Thay đổi

- Thêm **skip connection** cho omni (point head: conv 1×1 1024→3584; span head: linear trên trung bình đoạn).
- Khởi tạo **Xavier** cho mọi head.

## File code khác run8

```
 libs/core/config.py          |  2 +-
 libs/modeling/event_archs.py |  4 +++-
 libs/modeling/heads.py       | 42 +++++++++++++++++++++++++++++++++---------
 3 files changed, 37 insertions(+), 11 deletions(-)
```
