"""보완 1-후속 + 2단계 (한 번에 실행).  결과: results/P_*.json, Q_*.json, 마스크 CSV는 results/masks161/

  P  new_baseline : 새 기준(161 px, 여백 40 px)에서 13개 패턴 전부 ILT 재최적화 → 최저 노광량 IoU, 공정 윈도우(초점×노광량), 몬테카를로(64)
  Q  mask_robust  : 마스크 제작 오차(경계 ±2 nm)를 손실의 공정 코너로 넣은 ILT(기본 5패턴) → P 마스크와 MEEF·경계 민감도·몬테카를로 비교
실행(저장소 루트): <torchlitho python> app/validation/suite4.py [--only P,Q]
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, math, sys, time, traceback
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from suite import model, aerial, iou, save, ROOT, OUT, PX
from suite3 import embed, big_model

N, DOSES = 161, (0.95, 1.0, 1.05)
MASKS = OUT / 'masks161'
BASIC = ['dense_squares', 'cross', 'line_space', 'l_corner', 'separated_squares']


def jobs13():
    out = {}
    for d in sorted((ROOT / 'maskstudio_jobs').glob('job_batch_*_optimize_60_tv0.0001/result')):
        name = d.parent.name.split('_', 4)[4].replace('_optimize_60_tv0.0001', '')
        out[name] = d
    return out


def sim_t(m, Mt, focus=0.0):
    import torch
    m.Receipe.Focus = 0; m.Receipe.FocusRange = torch.tensor([float(focus)]); m.Mask.Feature = Mt
    r = m.CalculateAerialImage().Intensity
    if torch.is_complex(r): r = r.real
    return r.float().squeeze()


def soft_bias(M, nm):
    """미분 가능한 경계 편향 근사: 팽창(최대 풀링) 또는 침식 쪽으로 nm/9 만큼 이동."""
    import torch.nn.functional as F
    if nm == 0: return M
    f = abs(nm) / PX; x = M[None, None]
    if nm > 0:
        return M + f * (F.max_pool2d(x, 3, 1, 1)[0, 0] - M)
    return M - f * (M + F.max_pool2d(-x, 3, 1, 1)[0, 0])


def bias_np(mm, nm):
    from scipy.ndimage import binary_dilation, binary_erosion
    if abs(nm) < 1e-12: return mm.astype(np.float32)
    ring = (binary_dilation(mm) & ~mm) if nm > 0 else (mm & ~binary_erosion(mm))
    out = mm.astype(np.float32).copy(); f = min(abs(nm) / PX, 1.0); out[ring] = f if nm > 0 else 1 - f
    return out


def optimize(m, T, thr, iters=60, biases=(0,)):
    import torch
    torch.manual_seed(0); Tt = torch.from_numpy(T.astype(np.float32))
    def score(Mb):
        with torch.no_grad():
            ious = []
            for b in biases:
                a = sim_t(m, torch.from_numpy(bias_np(Mb, b))).numpy()
                ious += [iou(a * dd >= thr, T > .5) for dd in DOSES]
        return (min(ious), float(np.mean(ious)))
    best = (score(T > .5), 'initial', T > .5)
    Z = torch.logit(Tt * 0.7 + 0.15).clone().requires_grad_(True); opt = torch.optim.Adam([Z], lr=0.1)
    for it in range(iters + 1):
        M = torch.sigmoid(Z)
        if it % 5 == 0 or it == iters:
            Mn = M.detach().numpy()
            for th in (0.4, 0.45, 0.5, 0.55, 0.6):
                sc = score(Mn >= th)
                if sc > best[0]: best = (sc, f'iter_{it}_t_{th}', Mn >= th)
        if it == iters: break
        terms = []
        for b in biases:
            a = sim_t(m, soft_bias(M, b))
            terms += [torch.nn.functional.mse_loss(torch.sigmoid((a * dd - thr) / 0.03), Tt) for dd in DOSES]
        loss = torch.stack(terms).mean() + 0.001 * (M * (1 - M)).mean() + 0.0001 * ((M[1:] - M[:-1]).abs().mean() + (M[:, 1:] - M[:, :-1]).abs().mean())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([Z], 5.0); opt.step()
    return best[2], best[1]


def evaluate(m, T, mask, thr, o, samples=64, seed=0):
    """최저 노광량 IoU, 공정 윈도우(초점 7 × 노광량 21, 원래 패턴 영역에서 CD ±10%·연결 유지), 몬테카를로."""
    import batch_metrics as bm
    sys.path.insert(0, str(HERE.parent)); bm.load_modules(HERE.parent)
    core = (slice(o, o + 81), slice(o, o + 81)); t81 = T[core] > .5; gs = bm.gauges(t81.astype(float))
    a0 = aerial(m, mask.astype(np.float32))
    worst = min(iou(a0 * dd >= thr, T > .5) for dd in DOSES)
    focus = [-90, -60, -30, 0, 30, 60, 90]; doses = np.round(np.arange(0.80, 1.2001, 0.02), 3); cells = 0
    for f in focus:
        a = a0 if f == 0 else aerial(m, mask.astype(np.float32), f)
        for dd in doses:
            p = a * dd >= thr
            cells += int(bm.ok_at(t81, p[core], gs) and not (p & ~(np.pad(np.ones((81, 81), bool), o) )).any())
    rng = np.random.default_rng(seed); plan = rng.uniform(size=(samples, 5)); v = []
    for q in plan:
        m.Source.SigmaIn, m.Source.SigmaOut = 0.6 + (-0.02 + 0.04 * q[2]), 0.8 + (-0.02 + 0.04 * q[2])
        a = aerial(m, bias_np(mask, -2 + 4 * q[4]), -60 + 120 * q[1])
        v.append(iou(a * (0.95 + 0.1 * q[0]) >= thr * (0.95 + 0.1 * q[3]), T > .5))
    m.Source.SigmaIn, m.Source.SigmaOut = 0.6, 0.8
    return dict(worst_iou=worst, pw_cells=cells, pw_total=len(focus) * len(doses), mc_mean=float(np.mean(v)), mc_2sigma=float(2 * np.std(v, ddof=1)), mc=v)


def step_P():
    MASKS.mkdir(parents=True, exist_ok=True); m = big_model(N); rows = []
    for name, d in jobs13().items():
        t81 = np.loadtxt(d / 'target.csv', delimiter=',') > .5; T, o = embed(t81, N); T = T > .5
        thr = 0.5 * float(aerial(m, T.astype(np.float32)).max()); t0 = time.time()
        f = MASKS / f'P_{name}.csv'
        if f.exists():
            mk = np.loadtxt(f, delimiter=',') > .5; cand = 'loaded'
        else:
            mk, cand = optimize(m, T, thr); np.savetxt(f, mk.astype(np.uint8), fmt='%d', delimiter=',')
        eb = evaluate(m, T, T, thr, o); ea = evaluate(m, T, mk, thr, o)
        rows.append(dict(pattern=name, threshold=thr, candidate=cand, seconds=time.time() - t0, before={k: v for k, v in eb.items() if k != 'mc'}, after={k: v for k, v in ea.items() if k != 'mc'},
                         mc_gain=float(np.mean(np.array(ea['mc']) - np.array(eb['mc']))), mc_frac_improved=float(np.mean(np.array(ea['mc']) > np.array(eb['mc']))),
                         mc_ci95_low=float(np.mean(np.array(ea['mc']) - np.array(eb['mc'])) - 1.96 * np.std(np.array(ea['mc']) - np.array(eb['mc']), ddof=1) / math.sqrt(len(ea['mc'])))))
        r = rows[-1]
        print(f"[P] {name:18s} 최저 IoU {r['before']['worst_iou']:.3f}→{r['after']['worst_iou']:.3f} · PW {r['before']['pw_cells']}→{r['after']['pw_cells']}/{r['after']['pw_total']} · MC 개선 {r['mc_gain']:+.3f} (하한 {r['mc_ci95_low']:+.3f}) · {r['seconds']:.0f}s", flush=True)
        save('P_new_baseline', dict(canvas_px=N, rows=rows, note='161 px 계산 영역(여백 40 px)에서 13개 패턴 재최적화. 공정 윈도우는 원래 패턴 영역 기준 CD ±10%·연결 유지 + 패턴 영역 밖 인쇄 없음.'))


def subpixel_cd(a, thr, y, x, direction):
    line = a[y, :] if direction == 'horizontal' else a[:, x]; i = x if direction == 'horizontal' else y; n = len(line)
    if line[i] < thr: return None
    l = i
    while l > 0 and line[l - 1] >= thr: l -= 1
    r = i
    while r < n - 1 and line[r + 1] >= thr: r += 1
    if l == 0 or r == n - 1: return None
    return float(((r + (line[r] - thr) / (line[r] - line[r + 1])) - ((l - 1) + (thr - line[l - 1]) / (line[l] - line[l - 1]))) * PX)


def meef(m, T, mask, thr, o):
    import batch_metrics as bm
    sys.path.insert(0, str(HERE.parent)); bm.load_modules(HERE.parent)
    gs = bm.gauges((T[o:o + 81, o:o + 81] > .5).astype(float)); bs = [-2, -1, 0, 1, 2]
    imgs = {b: aerial(m, bias_np(mask, b)) for b in bs}; out = []
    for (_, y, x, dr) in gs:
        vals = [subpixel_cd(imgs[b], thr, y + o, x + o, dr) for b in bs]
        if all(v is not None for v in vals): out.append(float(np.polyfit(bs, vals, 1)[0] / 2))
    return dict(meef_median=float(np.median(out)) if out else None, meef_max=float(max(out)) if out else None, n=len(out))


def step_Q():
    m = big_model(N); rows = []
    for name in BASIC:
        d = jobs13()[name]; t81 = np.loadtxt(d / 'target.csv', delimiter=',') > .5; T, o = embed(t81, N); T = T > .5
        thr = 0.5 * float(aerial(m, T.astype(np.float32)).max()); t0 = time.time()
        p_mask = np.loadtxt(MASKS / f'P_{name}.csv', delimiter=',') > .5
        f = MASKS / f'Q_{name}.csv'
        if f.exists():
            q_mask = np.loadtxt(f, delimiter=',') > .5; cand = 'loaded'
        else:
            q_mask, cand = optimize(m, T, thr, biases=(-2, 0, 2)); np.savetxt(f, q_mask.astype(np.uint8), fmt='%d', delimiter=',')
        row = dict(pattern=name, candidate=cand, seconds=time.time() - t0)
        for tag, mk in (('before', T), ('P_standard', p_mask), ('Q_mask_robust', q_mask)):
            e = evaluate(m, T, mk, thr, o, seed=1)
            bias_iou = {str(b): min(iou(aerial(m, bias_np(mk, b)) * dd >= thr, T) for dd in DOSES) for b in (-2, 2)}
            row[tag] = dict(worst_iou=e['worst_iou'], pw_cells=e['pw_cells'], mc_mean=e['mc_mean'], mc_2sigma=e['mc_2sigma'], worst_iou_bias=bias_iou, **meef(m, T, mk, thr, o))
        rows.append(row)
        print(f"[Q] {name:18s} 최저 IoU 표준 {row['P_standard']['worst_iou']:.3f} / 오차고려 {row['Q_mask_robust']['worst_iou']:.3f} · "
              f"MEEF {row['P_standard']['meef_median']} → {row['Q_mask_robust']['meef_median']} · 경계±2nm 최저 {min(row['P_standard']['worst_iou_bias'].values()):.3f} → {min(row['Q_mask_robust']['worst_iou_bias'].values()):.3f} · {row['seconds']:.0f}s", flush=True)
        save('Q_mask_robust', dict(canvas_px=N, rows=rows, note='Q = 손실에 마스크 경계 편향 −2/0/+2 nm 코너 추가(미분 가능한 팽창·침식 근사), 후보 선택도 편향 코너 포함 최저 IoU. MEEF는 아화소 CD 기울기/2.'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default='P,Q'); a = ap.parse_args(); OUT.mkdir(exist_ok=True); log = []
    for s in a.only.split(','):
        t0 = time.time()
        try:
            dict(P=step_P, Q=step_Q)[s](); log.append(dict(step=s, ok=True, seconds=time.time() - t0))
        except Exception as e:
            log.append(dict(step=s, ok=False, error=repr(e), traceback=traceback.format_exc())); print(f'[{s}] 실패: {e!r}', flush=True)
    prev = json.loads((OUT / '_run_log.json').read_text()) if (OUT / '_run_log.json').exists() else []
    (OUT / '_run_log.json').write_text(json.dumps(prev + [dict(utc=datetime.now(timezone.utc).isoformat(), runs=log)], ensure_ascii=False, indent=1), encoding='utf-8')
    print('완료:', [(x['step'], x['ok']) for x in log])
