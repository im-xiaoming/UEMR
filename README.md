# run4

So với: **run3**

## Thay đổi

- Omni span head lấy **cả 6 tầng** (504 điểm): thêm level embedding và AttentionPool trên mọi tầng.

## File code khác run3

```
 libs/modeling/criterion.py   |  5 +++--
 libs/modeling/event_archs.py |  8 +++++---
 libs/modeling/heads.py       | 24 ++++++++++++++++++------
 libs/modeling/losses.py      |  6 +++---
 libs/modeling/postprocess.py | 13 +++++++------
 5 files changed, 36 insertions(+), 20 deletions(-)
```
