# run17

So với: **run16**

## Thay đổi

- Quality head dùng **`iou_target='all'`**: mọi điểm thật đều có target, target = IoU của đoạn dự đoán với GT gần nhất (đã detach).

## File code khác run16

```
 libs/core/config.py | 2 +-
 1 file changed, 1 insertion(+), 1 deletion(-)
```
