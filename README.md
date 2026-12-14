# run10

So với: **run9**

## Thay đổi

- Cos loss omni **trừ tâm μ** (trung bình teacher tập train).
- Omni head dự đoán **phần lệch quanh μ** (đầu ra × `omni_dev_scale` + μ).
- Lúc suy luận **ghép point head và span head**.

## File code khác run9

```
 benchmark/validate.py        |  9 ++++++++-
 libs/modeling/criterion.py   |  3 ++-
 libs/modeling/event_archs.py | 16 ++++++++++++++--
 libs/modeling/heads.py       | 20 +++++++++++++++++++-
 libs/modeling/losses.py      | 14 +++++++++-----
 libs/modeling/postprocess.py | 37 +++++++++++++++++++++++++++++--------
 train.py                     |  5 ++++-
 7 files changed, 85 insertions(+), 19 deletions(-)
```
