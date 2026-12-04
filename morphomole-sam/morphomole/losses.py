import torch
import torch.nn.functional as F


def dice_loss(logit, y, eps=1.0):
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


def _soft_erode(x):
    return -F.max_pool2d(-x, 3, 1, 1)


def _soft_skel(x, iters):
    x1 = F.max_pool2d(_soft_erode(x), 3, 1, 1)
    skel = F.relu(x - x1)
    for _ in range(iters):
        x = _soft_erode(x)
        x1 = F.max_pool2d(_soft_erode(x), 3, 1, 1)
        delta = F.relu(x - x1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(logit, y, iters=10, eps=1.0):
    """Soft clDice (Shit và cs., CVPR 2021)."""
    p = torch.sigmoid(logit)
    sp, sy = _soft_skel(p, iters), _soft_skel(y, iters)
    tprec = ((sp * y).sum((1, 2, 3)) + eps) / (sp.sum((1, 2, 3)) + eps)
    tsens = ((sy * p).sum((1, 2, 3)) + eps) / (sy.sum((1, 2, 3)) + eps)
    return (1 - 2 * tprec * tsens / (tprec + tsens)).mean()


def route_loss(logits_list, z, n_cls=3):
    """CE giữa cổng định tuyến và nhãn hình thái theo patch, cân bằng theo tần suất lớp trong batch."""
    cnt = torch.bincount(z.flatten(), minlength=n_cls).float()
    w = torch.where(cnt > 0, cnt.sum() / (n_cls * cnt.clamp(min=1)), torch.zeros_like(cnt)).clamp(max=20)
    loss = 0
    for lg in logits_list:
        loss = loss + F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), z.reshape(-1), weight=w)
    return loss / max(1, len(logits_list))


def balance_loss(logits_list):
    """Load-balancing kiểu Switch Transformer: K * sum_k f_k P_k."""
    loss = 0
    for lg in logits_list:
        p = torch.softmax(lg.float(), -1).reshape(-1, lg.shape[-1])
        K = p.shape[-1]
        f = F.one_hot(p.argmax(-1), K).float().mean(0)
        loss = loss + K * (f * p.mean(0)).sum()
    return loss / max(1, len(logits_list))
