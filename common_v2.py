# ==========================================================
# 메시(오전반 3팀) 프로젝트2 공통 코드 v2
# 축 A·축 B 노트북의 첫 셀에 그대로 붙여넣어 쓴다.
# v1 → v2 변경: dlg_attack / best_of_restarts에 loss·tv·iters 인자 추가 (기본값이면 v1과 동작 동일)
# 여기 값을 바꾸면 A·B 결과를 서로 비교할 수 없게 된다.
# 바꿔야 하면 팀장에게 먼저 알리고 A·B 둘 다 같은 버전으로 맞춘다.
# ==========================================================
import copy, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from scipy.optimize import linear_sum_assignment

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 10          # CIFAR-10
MODEL_SEED = 1234         # 공격 대상 모델 초기화 시드 (DLG 공식 코드와 동일)
ATTACK_ITERS = 300        # LBFGS 외부 반복 횟수 (DLG 공식 코드와 동일)
SUCCESS_PSNR = 20.0       # 이 값 이상이면 '복원 성공'으로 집계 (우리가 정한 기준)
LOCAL_LR = 0.1            # 축 B 로컬 학습률
RESTART_SEEDS = [0, 1, 2] # 공격 재시작 시드 (10클래스에선 시드 하나로는 실패가 잦음)
GOOD_LOSS = 1e-4          # 이보다 작으면 공격이 수렴한 것으로 보고 남은 재시작 생략
COMMON_VERSION = "v2"


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---------- 모델: DLG 공식 LeNet과 같은 구조, 출력만 10클래스 ----------
class LeNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        act = nn.Sigmoid
        self.body = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=5, padding=2, stride=2), act(),
            nn.Conv2d(12, 12, kernel_size=5, padding=2, stride=2), act(),
            nn.Conv2d(12, 12, kernel_size=5, padding=2, stride=1), act(),
        )
        self.fc = nn.Linear(768, num_classes)

    def forward(self, x):
        return self.fc(self.body(x).flatten(1))


def weights_init(m):
    if getattr(m, "weight", None) is not None:
        m.weight.data.uniform_(-0.5, 0.5)
    if getattr(m, "bias", None) is not None:
        m.bias.data.uniform_(-0.5, 0.5)


def make_attack_model():
    """공격 실험용 모델. 항상 같은 가중치로 만들어진다."""
    set_seed(MODEL_SEED)
    net = LeNet().to(DEVICE)
    net.apply(weights_init)
    return net


# ---------- 데이터 ----------
def load_cifar10(root="./data"):
    from torchvision import datasets, transforms
    tf = transforms.ToTensor()   # 정규화 없이 [0,1] 그대로 (DLG 공식 코드와 동일)
    train = datasets.CIFAR10(root, train=True, download=True, transform=tf)
    test = datasets.CIFAR10(root, train=False, download=True, transform=tf)
    return train, test


def image_pool(train, per_class=5):
    """공격 대상 이미지 목록(인덱스). 클래스별 앞에서 per_class장.
    순서: 클래스0 1번째, 클래스1 1번째, ..., 클래스9 1번째, 클래스0 2번째, ...
    축 A와 축 B(B=1)는 이 목록의 앞 10장을 쓴다."""
    t = np.array(train.targets)
    idx = [np.where(t == c)[0][:per_class] for c in range(NUM_CLASSES)]
    return [int(idx[c][k]) for k in range(per_class) for c in range(NUM_CLASSES)]


def get_batch(train, indices):
    x = torch.stack([train[i][0] for i in indices]).to(DEVICE)
    y = torch.tensor([train[i][1] for i in indices], device=DEVICE)
    return x, y


# ---------- 손실 / 실제 그래디언트 ----------
def soft_ce(pred, target_prob):
    return torch.mean(torch.sum(-target_prob * F.log_softmax(pred, dim=-1), dim=1))


def true_gradient(net, x, y):
    loss = soft_ce(net(x), F.one_hot(y, NUM_CLASSES).float())
    g = torch.autograd.grad(loss, list(net.parameters()))
    return [t.detach().clone() for t in g]


# ---------- 방어(=통신 경량화) : 텐서(층)별로 적용 ----------
# kind: "none" | "fp16" | "int8" | "topk"(param=전송 비율) | "noise"(param=상대 노이즈 rho)
def defend(tensors, kind, param=None):
    out = []
    for g in tensors:
        if kind == "none":
            d = g.clone()
        elif kind == "fp16":
            d = g.half().float()
        elif kind == "int8":
            s = g.abs().max() / 127.0
            d = g.clone() if s == 0 else torch.clamp(torch.round(g / s), -127, 127) * s
        elif kind == "topk":
            k = max(1, int(round(g.numel() * param)))
            flat = g.flatten()
            keep = flat.abs().topk(k).indices
            m = torch.zeros_like(flat); m[keep] = 1.0
            d = (flat * m).view_as(g)
        elif kind == "noise":
            d = g + torch.randn_like(g) * (param * g.std())
        else:
            raise ValueError(kind)
        out.append(d)
    return out


def comm_bytes(net, kind, param=None):
    """업데이트 1회 전송량(바이트). top-k는 값 4B + 위치 4B."""
    sizes = [p.numel() for p in net.parameters()]
    P, T = sum(sizes), len(sizes)
    if kind in ("none", "noise"):
        return 4 * P
    if kind == "fp16":
        return 2 * P
    if kind == "int8":
        return P + 4 * T          # 값 1B + 층별 scale 4B
    if kind == "topk":
        return sum(max(1, int(round(n * param))) for n in sizes) * 8
    raise ValueError(kind)


# ---------- DLG 공격 ----------
def total_variation(x):
    """이미지 평활화 항(인접 픽셀 차이의 평균). tv > 0일 때만 쓰인다."""
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def grad_match_loss(dg, target_grads, loss="l2"):
    """가짜 그래디언트 dg와 목표 그래디언트의 차이.
    l2 : 원소 차이 제곱합 (DLG 원본, v1과 동일). 크기까지 맞춰야 한다.
    cos: 1 - 코사인 유사도 (전체 층을 이어 붙여 계산, Geiping et al. 2020 방식). 방향만 맞추면 된다."""
    if loss == "l2":
        return sum(((a - b) ** 2).sum() for a, b in zip(dg, target_grads))
    if loss == "cos":
        dot = sum((a * b).sum() for a, b in zip(dg, target_grads))
        na = torch.sqrt(sum((a * a).sum() for a in dg))
        nb = torch.sqrt(sum((b * b).sum() for b in target_grads))
        return 1 - dot / (na * nb + 1e-12)
    raise ValueError(loss)


def dlg_attack(net, target_grads, batch_size, seed, iters=ATTACK_ITERS, snapshots=None, every=10,
               loss="l2", tv=0.0):
    """target_grads에 맞는 가짜 이미지/라벨을 찾는다. (복원 이미지, 라벨 확률, 최종 손실)
    snapshots에 빈 리스트를 넘기면 every회마다 (반복 횟수, 이미지)를 담아준다(복원 과정 그림용).
    loss="l2"(기본, v1과 동일) | "cos". tv > 0이면 이미지 평활화 항을 더한다(기본 0 = v1과 동일)."""
    set_seed(seed)
    dx = torch.randn(batch_size, 3, 32, 32, device=DEVICE, requires_grad=True)
    dy = torch.randn(batch_size, NUM_CLASSES, device=DEVICE, requires_grad=True)
    opt = torch.optim.LBFGS([dx, dy])
    params = list(net.parameters())

    def closure():
        opt.zero_grad()
        ce = soft_ce(net(dx), F.softmax(dy, dim=-1))
        dg = torch.autograd.grad(ce, params, create_graph=True)
        diff = grad_match_loss(dg, target_grads, loss)
        if tv > 0:
            diff = diff + tv * total_variation(dx)
        diff.backward()
        return diff

    for it in range(iters):
        if snapshots is not None and it % every == 0:
            snapshots.append((it, dx.detach().clamp(0, 1).cpu().clone()))
        v = float(opt.step(closure).detach())
        if not math.isfinite(v):
            break
        if v < 1e-10:            # 완전히 맞으면 조기 종료
            break
    final = float(closure().detach())
    return dx.detach(), F.softmax(dy.detach(), dim=-1), final


def best_of_restarts(net, target_grads, batch_size, seeds=RESTART_SEEDS, iters=ATTACK_ITERS, loss="l2", tv=0.0):
    """여러 시드로 공격해서 최종 손실이 가장 작은 결과를 고른다(공격자도 손실은 볼 수 있음).
    손실이 GOOD_LOSS 아래로 내려가면 남은 시드는 생략한다.
    iters·loss·tv는 dlg_attack에 그대로 전달 (기본값이면 v1과 동일)."""
    best = None
    for s in seeds:
        x, p, f = dlg_attack(net, target_grads, batch_size, s, iters=iters, loss=loss, tv=tv)
        if not math.isfinite(f):
            continue
        if best is None or f < best[2]:
            best = (x, p, f, s)
        if f < GOOD_LOSS:
            break
    if best is None:  # 전부 발산
        x, p, f = dlg_attack(net, target_grads, batch_size, seeds[0], iters=iters, loss=loss, tv=tv)
        best = (x, p, f, seeds[0])
    return best


# ---------- 평가 지표 ----------
def score(recon, label_prob, gt_x, gt_y):
    """배치면 복원 이미지와 원본을 MSE 기준으로 1:1 매칭한 뒤 평균."""
    r = recon.clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)
    g = gt_x.cpu().numpy().transpose(0, 2, 3, 1)
    B = len(g)
    cost = np.array([[((g[i] - r[j]) ** 2).mean() for j in range(B)] for i in range(B)])
    rows, cols = linear_sum_assignment(cost)
    mse, psnr, ssim = [], [], []
    for i, j in zip(rows, cols):
        m = float(cost[i, j])
        mse.append(m)
        psnr.append(min(60.0, float(peak_signal_noise_ratio(g[i], r[j], data_range=1.0))) if m > 0 else 60.0)
        ssim.append(float(structural_similarity(g[i], r[j], channel_axis=2, data_range=1.0)))
    pred = sorted(label_prob.argmax(1).tolist())
    true = sorted(gt_y.tolist())
    inter = sum(min(pred.count(c), true.count(c)) for c in set(true))
    return {
        "mse": float(np.mean(mse)), "psnr": float(np.mean(psnr)), "ssim": float(np.mean(ssim)),
        "label_acc": inter / B, "success": float(np.mean(psnr)) >= SUCCESS_PSNR,
        "order": [int(c) for c in cols],
    }


# ---------- 축 B: 연합학습 클라이언트 업데이트 ----------
def client_delta(net, x, y, local_steps, lr=LOCAL_LR):
    """같은 배치로 local_steps번 SGD 후 (이전 가중치 - 새 가중치)를 돌려준다."""
    local = copy.deepcopy(net)
    opt = torch.optim.SGD(local.parameters(), lr=lr)
    onehot = F.one_hot(y, NUM_CLASSES).float()
    for _ in range(local_steps):
        opt.zero_grad()
        soft_ce(local(x), onehot).backward()
        opt.step()
    return [(a.detach() - b.detach()) for a, b in zip(net.parameters(), local.parameters())]


def pseudo_gradient(delta, local_steps, lr=LOCAL_LR):
    """공격자가 보는 '그래디언트': Δw / (lr x 스텝 수). 스텝 1이면 실제 그래디언트와 같다."""
    return [d / (lr * local_steps) for d in delta]
