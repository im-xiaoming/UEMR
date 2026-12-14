# run16

So với: **run14**

## Thay đổi

- Cấu hình run14, **dữ liệu 7.149 video** (thay cho 5.826).
- Code thêm các tuỳ chọn `iou_target`, `iou_detach`, `step_scoring` (đều để mặc định, tắt).

## File code khác run14

```
 benchmark/validate.py        |  7 +++++++
 libs/core/config.py          | 10 ++++++++++
 libs/modeling/criterion.py   | 56 ++++++++++++++++++++++++++++++++++++++++++++++++++++----
 libs/modeling/event_archs.py | 10 +++++++++-
 libs/modeling/heads.py       |  4 ++--
 libs/modeling/losses.py      | 12 ++++++++++--
 libs/modeling/postprocess.py | 56 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 train.py                     | 15 ++++++++-------
 8 files changed, 154 insertions(+), 16 deletions(-)
```
