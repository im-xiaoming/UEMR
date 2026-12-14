"""Training losses of EventCaptionTransformer, from the outputs of its heads."""
import torch
from torch.nn import functional as F

from .heads import pad_segments
from .losses import ctr_diou_loss_1d, sigmoid_focal_loss, info_NCE_loss, omni_losses


@torch.no_grad()
def quality_targets(
    video_list,  # B dicts: points (per level (T_l, 4): t, range low, high, stride) and segments (n, 2) in steps
    bd,          # (B, P, 2) predicted distances to the start / end, in strides
):
    """(B, P) IoU of the segment predicted at every point with its best-matching GT segment (no gradient)."""
    tgt = torch.zeros(bd.shape[:2], device=bd.device)
    for b, x in enumerate(video_list):
        seg = x['segments'].to(bd.device).float()                                # (n, 2)
        if len(seg) == 0:
            continue
        pts = torch.cat(x['points'], dim=0).to(bd.device)                         # (P, 4)
        o = bd[b].float()
        ps = torch.stack((pts[:, 0] - o[:, 0] * pts[:, 3], pts[:, 0] + o[:, 1] * pts[:, 3]), -1)   # (P, 2)
        inter = (torch.minimum(ps[:, None, 1], seg[None, :, 1]) - torch.maximum(ps[:, None, 0], seg[None, :, 0])).clamp(min=0)
        union = (ps[:, 1] - ps[:, 0])[:, None] + (seg[:, 1] - seg[:, 0])[None] - inter
        tgt[b] = (inter / union.clamp(min=1e-6)).amax(1)
    return tgt


def event_losses(
    model,       # the EventCaptionTransformer (its heads and train_cfg)
    video_list,  # B dicts, one per video
    valid,       # (B, P) bool, True at points of real steps (not padding)
    ev,          # (B, P) event head logits
    bd,          # (B, P, 2) predicted distances to the start / end, in strides
    qu,          # (B, P) IoU-quality logits
    em,          # (B, P, D) normalised embedding of every step
    omni_em,     # (B, P, D)
    raw0,        # (B, D, T) level-0 features of the embedding head, not normalised (for the span means)
    len0,        # (B,) real level-0 steps of every video
    art_logits,  # (B, A) article head logits
    feats,       # per level (B, D, T_l) pyramid features (for the omni span head)
    lens,        # (B, L) real steps of every level
):
    dev = ev.device
    w = model.train_cfg
    gt_cls = torch.stack([x['gt_cls_labels'].to(dev) for x in video_list])   # (B, P, 48)
    gt_off = torch.stack([x['gt_offsets'].to(dev) for x in video_list])      # (B, P, 2)
    cap_pool = torch.stack([x['step_idx'] for x in video_list]).to(dev)      # (B, 48) step of every GT segment

    pool_f = model.embed_head.embed_captions(model.pool_raw)          # (N, 512)

    is_event = gt_cls.sum(-1) > 0                                    # (B, P)
    pos = is_event & valid # (B, P)
    n_pos = max(int(pos.sum()), 1) #  >= 1


    # ========================== Regression Loss ====================================
    #                           (N, 2)     (N, 2)
    rg_loss, iouk = ctr_diou_loss_1d(bd[pos], gt_off[pos], reduction='sum')
    rg_loss = rg_loss / n_pos

    # ============================================= Event Loss ====================================
    #                               (V,)          (V,)
    ev_loss = sigmoid_focal_loss(ev[valid], is_event[valid].float(), reduction='sum') / n_pos

    # ======================================= IoU-quality Loss ===================================
    if w.get('iou_target', 'pos') == 'all':
        # every real point learns the IoU of the segment it predicts with the best-matching GT segment (0 far
        # from any step), as the score is used at inference: on every point, not only inside GT segments
        iou_loss = F.binary_cross_entropy_with_logits(qu[valid], quality_targets(video_list, bd)[valid])
    else:
        # positive points only, target = IoU with their own GT segment (detach: the target must not pull the
        # regression towards what the quality head predicts)
        iou_loss = F.binary_cross_entropy_with_logits(qu[pos], iouk.detach() if w.get('iou_detach', False) else iouk)

    # ========================================== InfoNCE Loss =======================================
    scale = model.embed_head.logit_scale.exp().clamp(max=100)

    ri = pos.nonzero(as_tuple=True)[0]
    gt = cap_pool[ri, gt_cls[pos].argmax(-1)] # (N',)
    #                                   (N', 512)    (512, N)
    emb_loss = info_NCE_loss(em[pos], pool_f, gt, scale)
    #                                       cosin matrix

    # <<<<<<<<<<<<<<<< Omni >>>>>>>>>>>>>>
    omni_point, omni_span = omni_losses(model.omni_span, video_list, pos, gt_cls, omni_em, feats, lens,
                                        w['omni_temperature'], model.omni_queue, w['omni_nce_temperature'],
                                        model.omni_teacher_mean, w.get('use_omni_nce', True))

    # =========================================== Span Loss =========================================
    # every GT segment of the batch in one call: (B, M, 2) padded segments, (B, M) real ones
    segs, real = pad_segments([x['segments'].to(dev).float() for x in video_list])
    qs = model.seg_ctx(raw0, len0, segs)[real]                       # (M', D), video by video
    gs = torch.cat([cap_pool[i, x['labels'].to(dev)] for i, x in enumerate(video_list)])   # (M',) their steps
    #                                   (M', D) x (D, N) = (M', N)
    span_loss = info_NCE_loss(qs, pool_f, gs, scale)

    # 6. article head: the video must pick its own article among all of them
    art_loss = F.cross_entropy(art_logits, torch.as_tensor([x['article'] for x in video_list], device=dev))


    # ======================================== Step scoring loss ====================================
    # every real point x every step of its video's article: 1 for the step of the GT segment holding the point,
    # 0 for the other steps and for background points (focal loss, normalised like the event loss)
    step_loss = ev.new_zeros(())
    if w.get('step_scoring', False):
        s = model.step_scale.exp().clamp(max=100)
        lg, tg = [], []
        for b, x in enumerate(video_list):
            cand = x['cand'].to(dev)                                         # (C,) pool rows of the article
            logit = s * em[b] @ pool_f[cand].t() + model.step_bias           # (P, C)
            tgt = torch.zeros_like(logit)
            pb = pos[b]
            if pb.any():
                gstep = cap_pool[b, gt_cls[b][pb].argmax(-1)]                # (n_b,) step of every positive point
                tgt[pb] = (gstep[:, None] == cand[None]).float()
            lg.append(logit[valid[b]].flatten())
            tg.append(tgt[valid[b]].flatten())
        step_loss = sigmoid_focal_loss(torch.cat(lg), torch.cat(tg), reduction='sum') / n_pos

    total = (ev_loss + w['loss_weight_reg'] * rg_loss + w['loss_weight_iou'] * iou_loss
             + w.get('loss_weight_step', 1.0) * step_loss
             + w['loss_weight_emb'] * emb_loss
             + w['loss_weight_omni_kd'] * omni_point['kd'] + w['loss_weight_omni_cos'] * omni_point['cos']
             + w['loss_weight_omni_kd'] * omni_span['kd'] + w['loss_weight_omni_cos'] * omni_span['cos']
             + (w['loss_weight_omni_nce'] * (omni_point['nce'] + omni_span['nce'])
                if w.get('use_omni_nce', True) else 0.0)
             + w['loss_weight_span'] * span_loss
             + w['loss_weight_article'] * art_loss)

    return {'ev_loss': ev_loss, 'reg_loss': rg_loss, 'iou_loss': iou_loss, 'emb_loss': emb_loss,
            'omni_point_kd': omni_point['kd'], 'omni_point_cos': omni_point['cos'],
            'omni_span_kd': omni_span['kd'], 'omni_span_cos': omni_span['cos'],
            'omni_point_nce': omni_point['nce'], 'omni_span_nce': omni_span['nce'], 'span_loss': span_loss,
            'art_loss': art_loss, 'step_loss': step_loss, 'final_loss': total}
