# run20

So với: **run14**

## Thay đổi

- `iou_target='all'` trên **dữ liệu 5.826 video**: `feat_folder`/`omni_emb_folder` = `datasets_old/...`.

## File code khác run14

```
 benchmark/validate.py        |  7 +++++++
 libs/core/config.py          | 14 ++++++++++++--
 libs/modeling/criterion.py   | 56 ++++++++++++++++++++++++++++++++++++++++++++++++++++----
 libs/modeling/event_archs.py | 10 +++++++++-
 libs/modeling/heads.py       |  4 ++--
 libs/modeling/losses.py      | 12 ++++++++++--
 libs/modeling/postprocess.py | 56 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 train.py                     | 15 ++++++++-------
 8 files changed, 156 insertions(+), 18 deletions(-)
```
