# run2

So với: **run1**

## Thay đổi

- SegmentContext dùng **AttentionPool** (4 query) thay cho lấy trung bình.

## File code khác run1

```
 benchmark/eval_htstep.py     | 10 ++++++----
 libs/datasets/htstep.py      |  2 +-
 libs/modeling/event_archs.py | 11 ++++-------
 libs/modeling/heads.py       | 44 +++++++++++++++++++-------------------------
 4 files changed, 30 insertions(+), 37 deletions(-)
```
