# run7

So với: **run6**

## Thay đổi

- Article head dùng **AttentionPool trên cả 6 tầng**.
- `batch_size` 64.

## File code khác run6

```
 libs/core/config.py          |  2 +-
 libs/modeling/event_archs.py |  2 +-
 libs/modeling/heads.py       | 34 ++++++++++++++--------------------
 3 files changed, 16 insertions(+), 22 deletions(-)
```
