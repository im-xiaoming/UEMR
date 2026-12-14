# run6

So với: **run4**

## Thay đổi

- Gộp tính các span head theo batch (cùng phép tính, nhanh hơn).
- Article head lấy mean/max trên **cả 6 tầng**.
- `batch_size` 32 → 64.

## File code khác run4

```
 libs/core/config.py          |   2 +-
 libs/modeling/criterion.py   |  19 ++++-------
 libs/modeling/event_archs.py |   2 +-
 libs/modeling/heads.py       | 114 +++++++++++++++++++++++++++++++++++++--------------------------
 libs/modeling/losses.py      |  11 +++---
 libs/modeling/postprocess.py |  10 +++---
 libs/utils/train_utils.py    |   3 +-
 7 files changed, 90 insertions(+), 71 deletions(-)
```
