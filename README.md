# run1

So với: – (mốc)

## Thay đổi

- Mốc so sánh.
- SegmentContext lấy **trung bình** các điểm trong đoạn.
- Omni span head chỉ dùng **tầng 0** của pyramid.
- Loss omni gồm **KD (KL) + cos**.
- Article head dùng mean/max của tầng 0 (feat0).

## File code chính

- [libs/core/config.py](libs/core/config.py)
- [libs/modeling/event_archs.py](libs/modeling/event_archs.py)
- [libs/modeling/heads.py](libs/modeling/heads.py)
- [libs/modeling/criterion.py](libs/modeling/criterion.py)
- [libs/modeling/losses.py](libs/modeling/losses.py)
- [libs/modeling/postprocess.py](libs/modeling/postprocess.py)
- [train.py](train.py)
