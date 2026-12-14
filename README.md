# run13

So với: **run12**

## Thay đổi

- `max_seq_len` 256 → 320.
- Lúc suy luận **ghép ridge regression** (x 4.608 chiều, λ = 3000) với omni head.

## File code khác run12

```
 benchmark/validate.py        | 18 ++++++++++-------
 libs/core/config.py          |  4 ++--
 libs/modeling/event_archs.py |  3 +++
 libs/modeling/omni_ridge.py  | 67 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 libs/modeling/postprocess.py | 29 +++++++++++++++++++---------
 train.py                     | 13 ++++++++++---
 6 files changed, 113 insertions(+), 21 deletions(-)
```
