# run10

So với: **run9**

## Thay đổi

- Cos loss omni **trừ tâm μ** (trung bình teacher tập train).
- Omni head dự đoán **phần lệch quanh μ** (đầu ra × `omni_dev_scale` + μ).
- Lúc suy luận **ghép point head và span head**.

## File code khác run9

- [benchmark/validate.py](benchmark/validate.py): [L38](benchmark/validate.py#L38), [L63](benchmark/validate.py#L63), [L69](benchmark/validate.py#L69), [L81](benchmark/validate.py#L81)
- [libs/modeling/criterion.py](libs/modeling/criterion.py): [L60](libs/modeling/criterion.py#L60)
- [libs/modeling/event_archs.py](libs/modeling/event_archs.py): [L76](libs/modeling/event_archs.py#L76), [L100](libs/modeling/event_archs.py#L100), [L166](libs/modeling/event_archs.py#L166)
- [libs/modeling/heads.py](libs/modeling/heads.py): [L85](libs/modeling/heads.py#L85), [L114](libs/modeling/heads.py#L114), [L231](libs/modeling/heads.py#L231), [L252](libs/modeling/heads.py#L252)
- [libs/modeling/losses.py](libs/modeling/losses.py): [L149](libs/modeling/losses.py#L149), [L157](libs/modeling/losses.py#L157), [L176](libs/modeling/losses.py#L176), [L200](libs/modeling/losses.py#L200), [L229](libs/modeling/losses.py#L229), [L241](libs/modeling/losses.py#L241)
- [libs/modeling/postprocess.py](libs/modeling/postprocess.py): [L14](libs/modeling/postprocess.py#L14), [L17](libs/modeling/postprocess.py#L17), [L55](libs/modeling/postprocess.py#L55), [L109](libs/modeling/postprocess.py#L109), [L117](libs/modeling/postprocess.py#L117)
- [train.py](train.py): [L59](train.py#L59)
