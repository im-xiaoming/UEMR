# run19

So với: **run17**

## Thay đổi

- `iou_target='all'` + **step scoring** (`step_scoring=True`): chấm điểm mọi cặp (điểm, bước của recipe), focal loss trên các bước; suy luận xếp hạng cặp (đoạn, bước).

## File code khác run17

```
 libs/core/config.py | 2 +-
 1 file changed, 1 insertion(+), 1 deletion(-)
```
