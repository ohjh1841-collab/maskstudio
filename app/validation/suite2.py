"""MaskStudio v12 신뢰성 보강 (2차 검증 묶음). suite.py의 도우미를 그대로 쓰고, 결과는 results/G~J_*.json 에 새로 저장.

  G  edge_margin   : 격자 가장자리 인공물의 범위 — 투명 마스크 광도를 가장자리 거리별로 측정하고, 13개 목표 패턴이 영향권 밖에 있는지 확인
  H  independent   : 독립 계산기 5% 차이 원인 소거 — 조명점(자체 격자 vs TorchLitho 실제 조명점·가중치) × 화소 sinc 보정 × 격자 간격 조합
  I  subpixel_meef : 화소(9 nm) 단위가 아닌 아화소 CD(광도 보간)와 MEEF(마스크 오차 증폭 계수) — 보정 전·경계 보정·ILT
  J  mc_convergence: 몬테카를로 표본 64 → 256 으로 늘려 평균·유의성 결론이 바뀌지 않는지

실행(저장소 루트): <torchlitho python> app/validation/suite2.py [--only G,H,I,J]
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, math, sys, time, traceback
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suite as S
from suite import model, aerial, iou, jobs, save, numpy_abbe, LAM, PX, BASIC, ROOT, APP, OUT


def all_targets():
    out = {}
    for q in sorted((ROOT / 'maskstudio_jobs').rglob('result/target.csv')):
        t = np.loadtxt(q, delimiter=',') > .5
        out.setdefault(t.tobytes(), (q.parent.parent.name, t))
    return list(out.values())


# ------------------------------------------------------------------ G
def step_G():
    m = model(); c = aerial(m, np.ones((81, 81)))
    yy, xx = np.mgrid[0:81, 0:81]; dist = np.minimum.reduce([yy, xx, 80 - yy, 80 - xx])
    prof = [dict(edge_distance_px=int(k), max_abs_dev=float(np.abs(c[dist == k] - 1).max()), mean=float(c[dist == k].mean())) for k in range(0, 21)]
    def safe_margin(tol):
        for k in range(0, 41):
            if np.abs(c[dist >= k] - 1).max() <= tol:
                return k
        return None
    pats = []
    for name, t in all_targets():
        ys, xs = np.where(t)
        pats.append(dict(job=name, min_edge_distance_px=int(min(ys.min(), xs.min(), 80 - ys.max(), 80 - xs.max()))))
    margins = {f'{tol:g}': safe_margin(tol) for tol in (0.05, 0.02, 0.01)}
    res = dict(profile=prof, safe_margin_px=margins, patterns=pats,
               interior_max_dev={str(k): float(np.abs(c[dist >= k] - 1).max()) for k in (2, 5, 10, 15)},
               verdict={tol: all(p['min_edge_distance_px'] >= (mg or 99) for p in pats) for tol, mg in margins.items()},
               note='가장자리 거리 k = 가장 가까운 격자 경계까지의 화소 수. safe_margin = 그 거리 이상에서 투명 마스크 광도 편차가 허용치 이하가 되는 최소 거리.')
    for tol, mg in margins.items():
        print(f'[G] 편차 ≤ {tol}: 가장자리에서 {mg} px 이상 → 13개 패턴 모두 그 안쪽? {res["verdict"][tol]}', flush=True)
    save('G_edge_margin', res)


# ------------------------------------------------------------------ H
def numpy_abbe2(mask, na, pts, w, dx, sinc):
    N = mask.shape[0]; F = np.fft.fft2(mask)
    f = np.fft.fftfreq(N, d=dx); FX, FY = np.meshgrid(f, f, indexing='xy')
    if sinc:
        F = F * np.sinc(FX * dx) * np.sinc(FY * dx)
    cut = na / LAM; I = np.zeros(mask.shape); I0 = 0.0
    for (sx, sy), wk in zip(pts, w):
        P = ((FX + sx * cut) ** 2 + (FY + sy * cut) ** 2) <= cut ** 2
        I += wk * np.abs(np.fft.ifft2(F * P)) ** 2; I0 += wk * float(P[0, 0])
    return I / max(I0, 1e-12)


def step_H():
    sys.path.insert(0, str(APP / 'exposure'))
    from engine import Engine
    from core import PRESETS
    eng = Engine(ROOT); ann = next(p for p in PRESETS if p['id'] == 'annular')
    src = eng.source(ann); on = src[:, 2] > 0
    tl_pts, tl_w = src[on, :2], src[on, 2]
    g = np.linspace(-1, 1, 31); SX, SY = np.meshgrid(g, g); R = np.hypot(SX, SY); sel = (R >= .6) & (R <= .8)
    own_pts, own_w = np.column_stack([SX[sel], SY[sel]]), np.ones(sel.sum())
    masks = {k[0]: np.loadtxt(v / 'target.csv', delimiter=',') for k, v in jobs().items() if k[1] == 'optimize'}
    res = dict(torchlitho_source_points=int(on.sum()), own_source_points=int(sel.sum()),
               torchlitho_weight_range=[float(tl_w.min()), float(tl_w.max())], cases=[])
    for na in (0.3, 0.5):
        m = model(na=na)
        tl = {k: aerial(m, t) for k, t in masks.items()}
        for src_name, pts, w in (('own_grid', own_pts, own_w), ('torchlitho', tl_pts, tl_w)):
            for dx_name, dx in (('9nm', 720 / 80), ('8.89nm', 720 / 81)):
                for sinc in (False, True):
                    d = []; dn = []
                    for k, t in masks.items():
                        I = numpy_abbe2(t, na, pts, w, dx, sinc); ref = tl[k]
                        d.append(float(np.abs(I - ref).max() / ref.max()))
                        sc = float((ref * I).sum() / (I * I).sum()); dn.append(float(np.abs(sc * I - ref).max() / ref.max()))
                    res['cases'].append(dict(NA=na, source=src_name, dx=dx_name, pixel_sinc=sinc, worst_rel_diff=max(d), worst_rel_diff_after_scale=max(dn), per_pattern=dict(zip(masks, d))))
                    print(f'[H] NA {na} {src_name:10s} {dx_name:6s} sinc={sinc!s:5s}: 최대 상대차 {max(d):.4f} (배율 보정 후 {max(dn):.4f})', flush=True)
    best = min(res['cases'], key=lambda c: c['worst_rel_diff'])
    res['best'] = dict((k, best[k]) for k in ('NA', 'source', 'dx', 'pixel_sinc', 'worst_rel_diff', 'worst_rel_diff_after_scale'))
    res['note'] = '어느 조합에서 차이가 가장 줄어드는지로 원인을 소거. TorchLitho 조명점 사용 = 조명 표본 차이 제거, sinc = 화소 모양(사각 화소) 스펙트럼 보정.'
    save('H_independent_ablation', res)


# ------------------------------------------------------------------ I
def subpixel_cd(a, thr, y, x, direction):
    line = a[y, :] if direction == 'horizontal' else a[:, x]; i = x if direction == 'horizontal' else y
    if line[i] < thr:
        return None
    l = i
    while l > 0 and line[l - 1] >= thr: l -= 1
    r = i
    while r < 80 and line[r + 1] >= thr: r += 1
    if l == 0 or r == 80:
        return None
    left = (l - 1) + (thr - line[l - 1]) / (line[l] - line[l - 1])
    right = r + (line[r] - thr) / (line[r] - line[r + 1])
    return float((right - left) * PX)


def step_I():
    from scipy.ndimage import binary_dilation, binary_erosion
    sys.path.insert(0, str(APP)); import batch_metrics as bm; bm.load_modules(APP)
    m = model(); res = dict(biases_nm=[-2, -1, 0, 1, 2], cases=[])
    def bias_mask(mm, nm):
        if nm == 0: return mm.astype(np.float32)
        ring = (binary_dilation(mm) & ~mm) if nm > 0 else (mm & ~binary_erosion(mm))
        out = mm.astype(np.float32).copy(); f = abs(nm) / PX; out[ring] = f if nm > 0 else 1 - f
        return out
    done = set()
    for (name, mode), d in sorted(jobs().items()):
        t = np.loadtxt(d / 'target.csv', delimiter=',') > .5; mk = np.loadtxt(d / 'best_binary_mask.csv', delimiter=',') > .5
        thr = float(json.loads((d / 'summary.json').read_text(encoding='utf-8-sig'))['fixed_resist_threshold'])
        gs = bm.gauges(t.astype(float))
        states = [('after_' + mode, mk)] + ([('before', t)] if name not in done else []); done.add(name)
        for state, mm in states:
            cds = {b: [subpixel_cd(aerial(m, bias_mask(mm, b)), thr, y, x, dr) for (_, y, x, dr) in gs] for b in res['biases_nm']}
            gauges_out = []
            for j, (k, y, x, dr) in enumerate(gs):
                tc = (bm.width(t[y], x) if dr == 'horizontal' else bm.width(t[:, x], y)) * PX
                vals = [cds[b][j] for b in res['biases_nm']]
                if any(v is None for v in vals):
                    gauges_out.append(dict(y=y, x=x, direction=dr, target_cd_nm=tc, cd_nm=vals, meef=None)); continue
                slope = float(np.polyfit(res['biases_nm'], vals, 1)[0])            # d(웨이퍼 CD)/d(경계 편향)
                gauges_out.append(dict(y=y, x=x, direction=dr, target_cd_nm=tc, cd_nm=vals, cd_error_nominal_nm=vals[2] - tc, meef=slope / 2))
            me = [g['meef'] for g in gauges_out if g['meef'] is not None]; ce = [abs(g['cd_error_nominal_nm']) for g in gauges_out if g.get('cd_error_nominal_nm') is not None]
            res['cases'].append(dict(pattern=name, state=state, gauges=gauges_out, meef_median=float(np.median(me)) if me else None, meef_max=float(max(me)) if me else None,
                                     subpixel_cd_abs_error_mean_nm=float(np.mean(ce)) if ce else None, subpixel_cd_abs_error_max_nm=float(max(ce)) if ce else None))
            c = res['cases'][-1]
            print(f"[I] {name} {state}: MEEF 중앙값 {c['meef_median']} · 최대 {c['meef_max']} · 아화소 CD 오차 평균 {c['subpixel_cd_abs_error_mean_nm']} nm", flush=True)
    res['note'] = ('아화소 CD: 게이지 선을 따라 광도가 임계값을 지나는 위치를 선형 보간. MEEF = d(웨이퍼 CD)/d(마스크 CD), 마스크 CD 변화 = 2×경계 편향(웨이퍼 기준). '
                   '경계 편향은 경계 화소 회색조 근사. MEEF 1 = 마스크 오차가 그대로 전달, >1 = 증폭.')
    save('I_subpixel_meef', res)


# ------------------------------------------------------------------ J
def step_J(samples=256):
    from scipy.ndimage import binary_dilation, binary_erosion
    m = model(); rng = np.random.default_rng(2); plan = rng.uniform(size=(samples, 5))
    def bias_mask(mm, nm):
        if abs(nm) < 1e-12: return mm.astype(np.float32)
        ring = (binary_dilation(mm) & ~mm) if nm > 0 else (mm & ~binary_erosion(mm))
        out = mm.astype(np.float32).copy(); f = min(abs(nm) / PX, 1); out[ring] = f if nm > 0 else 1 - f
        return out
    res = dict(samples=samples, cases=[], significance={})
    for name in BASIC:
        d = jobs()[(name, 'optimize')]
        t = np.loadtxt(d / 'target.csv', delimiter=',') > .5; mk = np.loadtxt(d / 'best_binary_mask.csv', delimiter=',') > .5
        thr = float(json.loads((d / 'summary.json').read_text(encoding='utf-8-sig'))['fixed_resist_threshold'])
        vals = {}
        for state, mm in (('before', t), ('after_optimize', mk)):
            v = []
            for q in plan:
                m.Source.SigmaIn, m.Source.SigmaOut = 0.6 + (-0.02 + 0.04 * q[2]), 0.8 + (-0.02 + 0.04 * q[2])
                a = aerial(m, bias_mask(mm, -2 + 4 * q[4]), -60 + 120 * q[1])
                v.append(iou(a * (0.95 + 0.1 * q[0]) >= thr * (0.95 + 0.1 * q[3]), t))
            m.Source.SigmaIn, m.Source.SigmaOut = 0.6, 0.8
            v = np.array(v); vals[state] = v
            means = [float(v[:n].mean()) for n in (16, 32, 64, 128, 256) if n <= samples]
            res['cases'].append(dict(pattern=name, state=state, mean=float(v.mean()), std=float(v.std(ddof=1)), mean_by_n=means, samples=v.tolist()))
        diff = vals['after_optimize'] - vals['before']
        res['significance'][name] = dict(mean_gain=float(diff.mean()), se=float(diff.std(ddof=1) / math.sqrt(len(diff))), frac_improved=float((diff > 0).mean()),
                                         ci95_low=float(diff.mean() - 1.96 * diff.std(ddof=1) / math.sqrt(len(diff))))
        print(f"[J] {name}: 개선 {diff.mean():+.3f} (95% 하한 {res['significance'][name]['ci95_low']:+.3f}), 개선 표본 {100 * (diff > 0).mean():.0f}%", flush=True)
    res['note'] = 'F(64표본, 시드 1)와 다른 난수(시드 2)·4배 표본으로 재현. mean_by_n = 표본 16/32/64/128/256개에서의 누적 평균(수렴 확인).'
    save('J_mc_convergence', res)


# ------------------------------------------------------------------ K
def step_K():
    """G·H 후속: 독립 계산기와의 차이가 '가장자리 처리' 때문인지 확인.
    (1) 가장자리에서 k px 이상 떨어진 안쪽만 비교 (2) TorchLitho 광도를 자기 투명 마스크 광도로 나눠(평탄화) 비교."""
    sys.path.insert(0, str(APP / 'exposure'))
    from engine import Engine
    from core import PRESETS
    eng = Engine(ROOT); src = eng.source(next(p for p in PRESETS if p['id'] == 'annular')); on = src[:, 2] > 0
    masks = {k[0]: np.loadtxt(v / 'target.csv', delimiter=',') for k, v in jobs().items() if k[1] == 'optimize'}
    yy, xx = np.mgrid[0:81, 0:81]; dist = np.minimum.reduce([yy, xx, 80 - yy, 80 - xx])
    res = dict(cases=[])
    for na in (0.3, 0.5, 1.35):
        m = model(na=na); clear = aerial(m, np.ones((81, 81)))
        for k, t in masks.items():
            tl = aerial(m, t); npy = numpy_abbe2(t, na, src[on, :2], src[on, 2], 720 / 81, False)
            row = dict(NA=na, pattern=k)
            for margin in (0, 10, 15, 20):
                sel = dist >= margin
                row[f'rel_diff_margin{margin}'] = float(np.abs(npy - tl)[sel].max() / tl.max())
                row[f'rel_diff_flat_margin{margin}'] = float(np.abs(npy - tl / clear)[sel].max() / tl.max())
            res['cases'].append(row)
        print(f"[K] NA {na}: 안쪽(15px) 최대차 {max(r['rel_diff_margin15'] for r in res['cases'] if r['NA'] == na):.4f} · 평탄화 후 {max(r['rel_diff_flat_margin15'] for r in res['cases'] if r['NA'] == na):.4f}", flush=True)
    res['note'] = 'numpy 계산기는 주기 경계(FFT)를 가정. 차이가 안쪽에서·평탄화 후 크게 줄면 원인 = TorchLitho의 가장자리(비주기) 처리.'
    save('K_boundary_cause', res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default='G,H,I,J,K'); ap.add_argument('--force', action='store_true')
    a = ap.parse_args(); OUT.mkdir(exist_ok=True)
    names = dict(G='G_edge_margin', H='H_independent_ablation', I='I_subpixel_meef', J='J_mc_convergence', K='K_boundary_cause'); log = []
    for s in a.only.split(','):
        if (OUT / f'{names[s]}.json').exists() and not a.force:
            print(f'[{names[s]}] 이미 있음 → 건너뜀'); continue
        t0 = time.time()
        try:
            dict(G=step_G, H=step_H, I=step_I, J=step_J, K=step_K)[s]()
            log.append(dict(step=names[s], ok=True, seconds=time.time() - t0))
        except Exception as e:
            log.append(dict(step=names[s], ok=False, seconds=time.time() - t0, error=repr(e), traceback=traceback.format_exc())); print(f'[{names[s]}] 실패: {e!r}', flush=True)
    prev = json.loads((OUT / '_run_log.json').read_text()) if (OUT / '_run_log.json').exists() else []
    (OUT / '_run_log.json').write_text(json.dumps(prev + [dict(utc=datetime.now(timezone.utc).isoformat(), runs=log)], ensure_ascii=False, indent=1), encoding='utf-8')
    print('완료:', [(x['step'], x['ok']) for x in log])
