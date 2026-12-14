"""Demo: upload a video (or its feature .npz), get the step segments and the steps of the likely recipes.

    venv/Scripts/python.exe -m pip install fastapi uvicorn python-multipart
    venv/Scripts/python.exe -m uvicorn demo.app:app --port 8000      # from the repo root, then open localhost:8000

CPU only. The model reads InternVideo2-K400 (k768) + BEATs (a768) features, one row per second. They are not
extracted here (InternVideo2-1B on a laptop CPU takes hours per video): an uploaded .mp4 is matched by its
file name (<youtube_id>.mp4) to datasets/k400_feats/<id>.npz; any other video needs its .npz from
tools/pipeline/extract_features.py (GPU), which can be uploaded directly.
"""
import io
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)   # config paths are relative to the repo root

from libs.core import cfg                                   # noqa: E402
from libs.datasets import make_dataset                      # noqa: E402
from libs.modeling import make_multimodal_meta_arch         # noqa: E402
from libs.modeling import postprocess                       # noqa: E402

CKPT = os.environ.get('DEMO_CKPT', 'ckpt/run24/model_best.pth.tar')   # run24: iou_target='all', mAP 32.68
TOP_RECIPES = 3
MAX_SEGMENTS = 15

torch.set_num_threads(os.cpu_count() // 2 or 1)   # physical cores; SMT threads slow matmul down


TOP_OTHER = 3     # other videos recommended per step
INDEX_CACHE = 'demo/cache/omni_index.npz'
OMNI = cfg['dataset']['omni_emb_folder']

# The predicted segments (in steps) of the video being post-processed: event_inference calls seg_ctx on them
# just before omni_gt_vectors, for the same video.
_SEGS = {}


def _span_vectors(omni_span, video, feats, lens, *args, **kwargs):
    """Replaces omni_gt_vectors (it needs GT segments): the span-head omni vector of every predicted segment."""
    return {'student': omni_span(feats, lens, _SEGS['segs'])[0], 'teacher': None, 'span': None, 'point': None,
            'heads': None, 'ridge': None}


postprocess.omni_gt_vectors = _span_vectors


def build_index():
    """Every GT segment with an OmniRetriever (teacher) vector, train and val: (M, 3584) float16 unit vectors,
    with its video, step (global_step_index) and time. Built once (~1 min), then read from INDEX_CACHE."""
    if os.path.exists(INDEX_CACHE):
        z = np.load(INDEX_CACHE)
        return {k: z[k] for k in z}
    embs, steps, segs, vids, train = [], [], [], [], []
    for part in ('train', 'val'):
        for f in sorted(os.listdir(os.path.join(OMNI, part))):
            z = np.load(os.path.join(OMNI, part, f))
            e = z['emb'].astype(np.float32)
            embs.append((e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)).astype(np.float16))
            steps.append(z['step_id']); segs.append(z['segment'].astype(np.float32))
            vids += [f[:-4]] * len(e); train += [part == 'train'] * len(e)
    idx = {'emb': np.concatenate(embs), 'step': np.concatenate(steps), 'seg': np.concatenate(segs),
           'vid': np.array(vids), 'train': np.array(train)}
    os.makedirs(os.path.dirname(INDEX_CACHE), exist_ok=True)
    np.savez(INDEX_CACHE, **idx)
    return idx


# ---- model and retrieval index, loaded once ----
data_cfg = dict(cfg['dataset'], scale_factor=cfg['model']['scale_factor'],
                regression_range=cfg['model']['regression_range'], backbone_arch=cfg['model']['backbone_arch'])
DS = make_dataset('htstep', False, ['none'], **data_cfg)    # no videos: only the step pool and the articles
MODEL = make_multimodal_meta_arch('EventCaptionTransformer', **cfg['model'])
MODEL.set_step_pool(torch.from_numpy(DS.pool_emb), [DS.article_steps[a] for a in DS.articles])
MODEL.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False)['state_dict'])
MODEL.eval()
MODEL.seg_ctx.register_forward_hook(lambda m, i, o: _SEGS.__setitem__('segs', i[2]))
INDEX = build_index()
# teacher mean of the train segments: the span head predicts the deviation around it, and the retrieval
# compares the deviations (as the OmniCosC metric does)
MU = torch.from_numpy(INDEX['emb'][INDEX['train']].astype(np.float32).mean(0))
MODEL.omni_teacher_mean = MU
with open(cfg['dataset']['json_file'], encoding='utf-8') as f:
    VIDEO_ACTIVITY = {k: v['activity'] for k, v in json.load(f).items()}
ARTICLE_NAME = [f'{act}' + ('' if var == 'none' else f' ({var})') for act, var in DS.articles]
FEAT_DIR = cfg['dataset']['feat_folder']

app = FastAPI(title='HT-Step demo')


def make_item(fv, fa, cand):
    """One video dict as HTStepDataset.__getitem__ builds it, without GT."""
    T = DS.max_seq_len
    t = min(len(fv), len(fa))
    stride = t * DS.default_fps / T
    fv = F.normalize(fv[:t], dim=-1, eps=1e-6).t()[None]
    fa = F.normalize(fa[:t], dim=-1, eps=1e-6).t()[None]
    feats = {'visual': F.interpolate(fv, size=T, mode='linear', align_corners=False)[0],
             'audio': F.interpolate(fa, size=T, mode='linear', align_corners=False)[0]}
    return {'video_id': 'upload', 'feats': feats, 'points': DS.point_generator(DS.fpn_strides, feats['visual'], False),
            'fps': DS.default_fps, 'duration': float(t), 'feat_stride': stride, 'feat_num_frames': stride,
            'cand': torch.as_tensor(cand), 'segments_sec': [], 'cap_text': []}


_ART = {}
MODEL.article_head.register_forward_hook(lambda m, i, o: _ART.__setitem__('logits', o))


@torch.inference_mode()
def predict(fv, fa, vid=''):
    # pass 1: the article head reads the features before the recipe conditioning, so any cand works
    MODEL([make_item(fv, fa, DS.article_steps[DS.articles[0]])])
    top = _ART['logits'][0].softmax(-1).topk(TOP_RECIPES)
    # pass 2: segments and their steps, conditioned on each of the top recipes (one batch)
    arts = top.indices.tolist()
    outs = MODEL([make_item(fv, fa, DS.article_steps[DS.articles[a]]) for a in arts])
    recipes = []
    for a, p, r in zip(arts, top.values.tolist(), outs):
        n = min(MAX_SEGMENTS, len(r['segments']))
        segs = [{'start': round(s, 1), 'end': round(e, 1), 'score': round(sc, 3),
                 'step': DS.pool_text[int(lab)], 'step_prob': round(lp, 3)}
                for (s, e), sc, lab, lp in zip(r['segments'][:n].tolist(), r['scores'][:n].tolist(),
                                              r['labels'][:n].tolist(), r['label_probs'][:n].tolist())]
        # recommendation: for every step of the recipe, in recipe order, its best-scored segment (as R@1 of
        # step grounding picks it; None if no segment was labelled with that step), and the GT segments of
        # the same step in other videos closest to it (student span vector vs their teacher vectors)
        best = {}
        for k, ((s, e), sc, lab) in enumerate(zip(r['segments'].tolist(), r['scores'].tolist(), r['labels'].tolist())):
            if int(lab) not in best:   # segments come best first
                best[int(lab)] = {'start': round(s, 1), 'end': round(e, 1), 'score': round(sc, 3),
                                  'others': similar(r['omni_student'][k], DS.pool_ids[int(lab)], vid)}
        steps = DS.article_steps[DS.articles[a]]
        recipes.append({'recipe': ARTICLE_NAME[a], 'prob': round(p, 4), 'segments': segs,
                        'guide': [dict(step=DS.pool_text[s], seg=best.get(s)) for s in steps]})
    return {'duration': float(min(len(fv), len(fa))), 'recipes': recipes}


def similar(student, step_id, vid):
    """The TOP_OTHER GT segments of step step_id in other videos, closest to the student vector."""
    rows = np.nonzero((INDEX['step'] == step_id) & (INDEX['vid'] != vid))[0]
    if len(rows) == 0:
        return []
    teach = F.normalize(torch.from_numpy(INDEX['emb'][rows]).float() - MU, dim=-1)
    sim = teach @ F.normalize(student.float() - MU, dim=-1)
    out, seen = [], set()
    for j in sim.argsort(descending=True).tolist():
        v = str(INDEX['vid'][rows[j]])
        if v in seen:
            continue   # one segment per video
        seen.add(v)
        s, e = INDEX['seg'][rows[j]].tolist()
        out.append({'video': v, 'activity': VIDEO_ACTIVITY.get(v, ''), 'start': round(s, 1), 'end': round(e, 1),
                    'sim': round(float(sim[j]), 3)})
        if len(out) == TOP_OTHER:
            break
    return out


def load_features(name, data):
    """(k768, a768) float tensors from an uploaded .npz, or from datasets/k400_feats for <video_id>.<ext>."""
    if name.lower().endswith('.npz'):
        z = np.load(io.BytesIO(data))
    else:
        vid = os.path.splitext(os.path.basename(name))[0]
        path = os.path.join(FEAT_DIR, vid + '.npz')
        if not os.path.exists(path):
            raise HTTPException(404, f'Không có feature cho "{vid}" trong {FEAT_DIR}. Đặt tên file video theo '
                                     f'YouTube ID (vd 4rrIFuQ1vgI.mp4) hoặc upload file .npz (k768, a768) trích '
                                     f'bằng tools/pipeline/extract_features.py.')
        z = np.load(path)
    if 'k768' not in z or 'a768' not in z:
        raise HTTPException(400, 'File .npz cần hai mảng k768 và a768 (mỗi giây một hàng).')
    return torch.from_numpy(z['k768'].astype(np.float32)), torch.from_numpy(z['a768'].astype(np.float32))


@app.get('/')
def index():
    return FileResponse(os.path.join(ROOT, 'demo', 'index.html'))


@app.post('/predict')
def predict_upload(file: UploadFile = File(...)):
    # a video is matched by its file name only (the page sends it empty); an .npz is read whole
    fv, fa = load_features(file.filename, file.file.read())
    return predict(fv, fa, os.path.splitext(os.path.basename(file.filename))[0])
