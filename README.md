# run4

So với: **run3**

## Thay đổi

- Omni span head lấy **cả 6 tầng** (504 điểm): thêm level embedding và AttentionPool trên mọi tầng.

## File code khác run3

- [libs/modeling/criterion.py](libs/modeling/criterion.py): [L20](libs/modeling/criterion.py#L20), [L58](libs/modeling/criterion.py#L58)
- [libs/modeling/event_archs.py](libs/modeling/event_archs.py): [L29](libs/modeling/event_archs.py#L29), [L73](libs/modeling/event_archs.py#L73), [L147](libs/modeling/event_archs.py#L147), [L152](libs/modeling/event_archs.py#L152)
- [libs/modeling/heads.py](libs/modeling/heads.py): [L178](libs/modeling/heads.py#L178), [L187](libs/modeling/heads.py#L187), [L191](libs/modeling/heads.py#L191), [L194](libs/modeling/heads.py#L194), [L200](libs/modeling/heads.py#L200), [L204](libs/modeling/heads.py#L204)
- [libs/modeling/losses.py](libs/modeling/losses.py): [L190](libs/modeling/losses.py#L190), [L231](libs/modeling/losses.py#L231)
- [libs/modeling/postprocess.py](libs/modeling/postprocess.py): [L12](libs/modeling/postprocess.py#L12), [L17](libs/modeling/postprocess.py#L17), [L35](libs/modeling/postprocess.py#L35), [L91](libs/modeling/postprocess.py#L91)
