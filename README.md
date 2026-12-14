# run20

So với: **run14**

## Thay đổi

- `iou_target='all'` trên **dữ liệu 5.826 video**: `feat_folder`/`omni_emb_folder` = `datasets_old/...`.

## File code khác run14

- [benchmark/validate.py](benchmark/validate.py): [L36](benchmark/validate.py#L36), [L60](benchmark/validate.py#L60), [L75](benchmark/validate.py#L75)
- [libs/core/config.py](libs/core/config.py): [L18](libs/core/config.py#L18), [L20](libs/core/config.py#L20), [L56](libs/core/config.py#L56), [L74](libs/core/config.py#L74), [L89](libs/core/config.py#L89)
- [libs/modeling/criterion.py](libs/modeling/criterion.py): [L9](libs/modeling/criterion.py#L9), [L67](libs/modeling/criterion.py#L67), [L88](libs/modeling/criterion.py#L88), [L102](libs/modeling/criterion.py#L102), [L122](libs/modeling/criterion.py#L122), [L126](libs/modeling/criterion.py#L126), [L135](libs/modeling/criterion.py#L135)
- [libs/modeling/event_archs.py](libs/modeling/event_archs.py): [L1](libs/modeling/event_archs.py#L1), [L84](libs/modeling/event_archs.py#L84), [L176](libs/modeling/event_archs.py#L176)
- [libs/modeling/heads.py](libs/modeling/heads.py): [L320](libs/modeling/heads.py#L320)
- [libs/modeling/losses.py](libs/modeling/losses.py): [L144](libs/modeling/losses.py#L144), [L160](libs/modeling/losses.py#L160), [L185](libs/modeling/losses.py#L185), [L202](libs/modeling/losses.py#L202), [L205](libs/modeling/losses.py#L205), [L218](libs/modeling/losses.py#L218)
- [libs/modeling/postprocess.py](libs/modeling/postprocess.py): [L51](libs/modeling/postprocess.py#L51), [L103](libs/modeling/postprocess.py#L103), [L115](libs/modeling/postprocess.py#L115), [L118](libs/modeling/postprocess.py#L118), [L179](libs/modeling/postprocess.py#L179)
- [train.py](train.py): [L151](train.py#L151), [L169](train.py#L169), [L190](train.py#L190)
