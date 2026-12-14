# run3

So với: **run2**

## Thay đổi

- Thêm **InfoNCE cho omni**: hàng đợi 8.192 teacher làm negative (`loss_weight_omni_nce` 0,5, `omni_queue_size` 8192).

## File code khác run2

```
 libs/core/config.py          |  5 +++++
 libs/modeling/criterion.py   |  7 +++++--
 libs/modeling/event_archs.py |  4 +++-
 libs/modeling/losses.py      | 63 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++-------
 4 files changed, 69 insertions(+), 10 deletions(-)
```
