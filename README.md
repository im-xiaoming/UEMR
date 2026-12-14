# run14

So với: **run12**

## Thay đổi

- `max_seq_len` về 256 (như run12).
- **Giữ ridge regression** của run13.

## File code khác run12

```
 benchmark/validate.py        | 18 ++++++++++-------
 libs/modeling/event_archs.py |  3 +++
 libs/modeling/omni_ridge.py  | 67 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 libs/modeling/postprocess.py | 29 +++++++++++++++++++---------
 train.py                     | 13 ++++++++++---
 5 files changed, 111 insertions(+), 19 deletions(-)
```
