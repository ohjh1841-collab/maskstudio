"""MaskStudio v12 검증 묶음 (2·3단계) — 한 번 실행으로 전부 돌고, 단계별 결과를 results/*.json 에 남긴다.

  A  theory       : 투명 마스크 광도, 90° 회전·평행 이동 대칭, 회절 이론 정답 48건(2차원 동공 조건)
  B  independent  : TorchLitho를 쓰지 않는 numpy 스칼라 Abbe 계산기 vs TorchLitho 스칼라 모드 (NA 0.5·0.8·1.35), NA 1.35 벡터-스칼라 차이
  C  convergence  : 같은 720 nm 영역을 81 / 161 px로 계산해 IoU·출력 변화
  D  uncertainty  : 노광량·초점·조명 σ·임계값·마스크 경계(±1 px)를 무작위로 흔든 몬테카를로 (기본 5패턴 × 보정 전/경계/ILT)

실행 (저장소 루트에서):  <torchlitho python> app/validation/suite.py [--only A,B,C,D] [--samples 64]
이미 끝난 단계는 results/<단계>.json 이 있으면 건너뛴다 (--force 로 다시).  기존 파일은 수정하지 않음.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, math, sys, time, traceback
import numpy as np

HERE = Path(__file__).resolve().parent
APP = HERE.parent
ROOT = APP.parent
OUT = HERE / 'results'
sys.path.insert(0, str(APP))
LAM, NA0, PX = 193.368, 1.35, 9.0
BASIC = ['dense_squares', 'cross', 'line_space', 'l_corner', 'separated_squares']


# ------------------------------------------------------------------ TorchLitho 모델
def model(na=NA0, mode='vector', n=81, period=720, sigma=(0.6, 0.8)):
    import torch
    sys.path.insert(0, str(ROOT / 'src/models/litho'))
    from ImagingModel import ImagingModel
    from Mask import Mask
    from coordinate_adapter import verify_sources, install_pixel_adapter
    verify_sources(ROOT)
    m = ImagingModel()
    m.Mask = Mask.CreateMask('line'); m.Mask.MaskType = '2DPixel'; m.Mask.Feature = torch.zeros((n, n)); m.Mask.Nf = m.Mask.Ng = n
    m.Mask.Period_X = m.Mask.Period_Y = period
    m.Source.Wavelength = LAM; m.Source.Shape = 'annular'; m.Source.SigmaIn, m.Source.SigmaOut = sigma; m.Source.PntNum = 31
    m.Projector.NA = na; m.Projector.Reduction = 0.25; m.Projector.LensType = 'Immersion'; m.Projector.Index_ImmersionLiquid = 1.44
    m.Numerics.SampleNumber_Source = 31
    for k in ['SampleNumber_Mask_X', 'SampleNumber_Mask_Y', 'SampleNumber_Wafer_X', 'SampleNumber_Wafer_Y']:
        setattr(m.Numerics, k, n)
    m.Numerics.ImageCalculationMethod = 'abbe'; m.Numerics.ImageCalculationMode = mode; m.Numerics.Normalization_Intensity = 1
    m.Receipe.Focus = 0; m.Receipe.FocusRange = torch.tensor([0.])
    install_pixel_adapter(m.Mask)
    return m


def aerial(m, mask, focus=0.0):
    import torch
    m.Receipe.Focus = 0; m.Receipe.FocusRange = torch.tensor([float(focus)])
    m.Mask.Feature = torch.from_numpy(np.asarray(mask, np.float32))
    with torch.no_grad():
        r = m.CalculateAerialImage().Intensity
    if torch.is_complex(r):
        r = r.real
    return r.float().squeeze().numpy().astype(np.float64)


def iou(p, t):
    u = (p | t).sum()
    return float((p & t).sum() / u) if u else 1.0


def jobs():
    base = ROOT / 'maskstudio_jobs'; out = {}
    for name in BASIC:
        for mode, tag in (('optimize', 'optimize_60_tv0.0001'), ('edge', 'edge_60_tv0.0001')):
            hit = sorted(base.glob(f'job_batch_*_{name}_{tag}/result'))
            if hit:
                out[(name, mode)] = hit[0]
    return out


def save(step, data):
    OUT.mkdir(exist_ok=True)
    data.update(step=step, finished_utc=datetime.now(timezone.utc).isoformat())
    (OUT / f'{step}.json').write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    print(f'[{step}] 저장 → {OUT / (step + ".json")}', flush=True)


# ------------------------------------------------------------------ A. 이론
def step_A():
    m = model(); res = {}
    clear = aerial(m, np.ones((81, 81)))
    res['clear_field'] = dict(mean=clear.mean(), min=clear.min(), max=clear.max(), note='투명 마스크 광도 (정규화 1 기대)')
    t = np.loadtxt(jobs()[('l_corner', 'optimize')] / 'target.csv', delimiter=',')   # 비대칭 패턴
    a = aerial(m, t)
    a_rot = aerial(m, np.rot90(t))
    res['rotation_90'] = dict(max_abs_diff=float(np.abs(np.rot90(a) - a_rot).max()), rel=float(np.abs(np.rot90(a) - a_rot).max() / a.max()),
                              note='환형 조명은 90° 회전 대칭 → rot90(광도(M)) = 광도(rot90(M)) 기대')
    a_sh = aerial(m, np.roll(t, 9, axis=1))
    res['translation_9px'] = dict(max_abs_diff=float(np.abs(np.roll(a, 9, axis=1) - a_sh).max()), rel=float(np.abs(np.roll(a, 9, axis=1) - a_sh).max() / a.max()),
                                  note='주기 경계 → 평행 이동하면 광도도 그대로 이동 기대')
    # 48건 회절 이론 시험 (physics_check와 같은 패턴·조명, 판정은 2차원 동공 조건)
    sys.path.insert(0, str(APP / 'exposure'))
    from engine import Engine
    from core import PRESETS
    eng = Engine(ROOT); rows = []
    g = np.linspace(-1, 1, 31)
    for orient in ('vertical', 'horizontal'):
        for pitch in (8, 10, 16, 27):
            f = LAM / (pitch * PX * NA0)
            x = np.arange(81); stripe = ((x % pitch) < pitch // 2).astype(np.float32); lm = np.tile(stripe, (81, 1))
            lm = lm if orient == 'vertical' else lm.T.copy()
            for p in PRESETS:
                s = eng.source(p); on = s[:, 2] > 0
                sx, sy = (s[on, 0], s[on, 1]) if orient == 'vertical' else (s[on, 1], s[on, 0])
                npass = int((((sx + f) ** 2 + sy ** 2 <= 1) | ((sx - f) ** 2 + sy ** 2 <= 1)).sum())
                img = eng.simulate(lm, p, 0.); prof = (img[40, :] if orient == 'vertical' else img[:, 40])[24:57]
                n = (len(prof) // pitch) * pitch; xx = np.arange(24, 24 + n); y = prof[:n]
                mod = float(2 * abs(np.sum((y - y.mean()) * np.exp(-2j * np.pi * xx / pitch))) / n / y.mean())
                rows.append(dict(orientation=orient, pitch_px=pitch, source=p['id'], pass_points=npass, theory_contrast=npass > 0, grating_modulation=mod))
    no = [r['grating_modulation'] for r in rows if not r['theory_contrast']]; yes = [r['grating_modulation'] for r in rows if r['theory_contrast']]
    res['known_answer'] = dict(n=len(rows), max_when_theory_zero=max(no), min_when_theory_nonzero=min(yes), separated=max(no) < min(yes), rows=rows)
    res['pass'] = dict(clear_field=abs(clear.mean() - 1) < 1e-3, rotation=res['rotation_90']['rel'] < 1e-4, translation=res['translation_9px']['rel'] < 1e-4,
                       known_answer=res['known_answer']['separated'])
    save('A_theory', res)


# ------------------------------------------------------------------ B. 독립 계산기
def numpy_abbe(mask, na, sigma=(0.6, 0.8), dx=PX, n_src=31):
    """TorchLitho를 쓰지 않는 스칼라 Abbe: 마스크 FFT × 조명점별로 이동한 동공 → |역FFT|² 를 조명점에 대해 평균.
    격자 주기 = N·dx (FFT 가정), 동공 통과 조건 |f + σ·NA/λ| ≤ NA/λ, 기울기 인자·편광 없음, 투명 마스크 = 1 로 정규화."""
    N = mask.shape[0]; F = np.fft.fft2(mask)
    f = np.fft.fftfreq(N, d=dx); FX, FY = np.meshgrid(f, f, indexing='xy')
    g = np.linspace(-1, 1, n_src); SX, SY = np.meshgrid(g, g); R = np.hypot(SX, SY)
    pts = np.column_stack([SX[(R >= sigma[0]) & (R <= sigma[1])], SY[(R >= sigma[0]) & (R <= sigma[1])]])
    cut = na / LAM; I = np.zeros_like(mask, dtype=np.float64); I0 = 0.0
    for sx, sy in pts:
        P = ((FX + sx * cut) ** 2 + (FY + sy * cut) ** 2) <= cut ** 2
        I += np.abs(np.fft.ifft2(F * P)) ** 2
        I0 += float(P[0, 0])          # 투명 마스크는 DC만 → 통과하면 1
    return I / max(I0, 1e-12), len(pts)


def step_B():
    res = dict(cases=[])
    masks = {k: np.loadtxt(v / 'target.csv', delimiter=',') for k, v in jobs().items() if k[1] == 'optimize'}
    res['note'] = 'TorchLitho scalar 모드는 Calculate2DAerialImage.py 111행 TypeError(obliqueRaysMatrix가 int)로 실행 불가(1차 실행 기록). 그래서 TorchLitho 벡터 모드와 비교하고, NA가 낮을수록 벡터≈스칼라이므로 차이가 NA에 따라 줄어드는지 본다.'
    for na in (0.3, 0.5, 0.8, 1.35):
        m = model(na=na, mode='vector')
        for name, t in masks.items():
            tl = aerial(m, t)
            for label, dx in (('dx=P/(N-1)=9nm', 720 / 80), ('dx=P/N=8.89nm', 720 / 81)):
                npy, npts = numpy_abbe(t, na, dx=dx)
                scale = float((tl * npy).sum() / max((npy * npy).sum(), 1e-12))
                res['cases'].append(dict(NA=na, pattern=name[0], grid=label, source_points=npts,
                                         max_abs_diff=float(np.abs(npy - tl).max()), rel_diff=float(np.abs(npy - tl).max() / tl.max()),
                                         rel_diff_after_scale=float(np.abs(scale * npy - tl).max() / tl.max()), best_scale=scale,
                                         corr=float(np.corrcoef(npy.ravel(), tl.ravel())[0, 1])))
            print(f'[B] NA {na} {name[0]} 완료', flush=True)
    best = {}
    for c in res['cases']:
        k = (c['NA'], c['grid']); best.setdefault(k, []).append(c['rel_diff'])
    res['summary'] = [dict(NA=k[0], grid=k[1], worst_rel_diff=max(v)) for k, v in best.items()]
    res['pass_rule'] = '가장 낮은 NA에서 차이가 가장 작고 NA가 커질수록 커지면(벡터 효과) 독립 구현과 정합. NA 0.3에서 worst_rel_diff ≤ 1e-2 목표. 불일치면 원인(격자·정규화·경사 인자)을 기록'
    save('B_independent', res)


def step_E():
    """A의 투명 마스크 비균일·평행이동 오차 진단: 주기 720 nm(=80·9) vs 729 nm(=81·9)."""
    res = dict(cases=[])
    t = np.loadtxt(jobs()[('l_corner', 'optimize')] / 'target.csv', delimiter=',')
    for period in (720, 729):
        m = model(period=period)
        c = aerial(m, np.ones((81, 81)))
        a = aerial(m, t); a_sh = aerial(m, np.roll(t, 9, axis=1))
        iy, ix = np.unravel_index(np.argmax(c), c.shape)
        res['cases'].append(dict(period_nm=period, clear_mean=float(c.mean()), clear_min=float(c.min()), clear_max=float(c.max()), clear_argmax=[int(iy), int(ix)],
                                 clear_center=float(c[40, 40]), clear_row40_edges=[float(c[40, 0]), float(c[40, 1]), float(c[40, 79]), float(c[40, 80])],
                                 translation_rel=float(np.abs(np.roll(a, 9, axis=1) - a_sh).max() / a.max())))
        print(f'[E] period {period}: clear {c.min():.4f}~{c.max():.4f} @({iy},{ix}), 평행이동 상대오차 {res["cases"][-1]["translation_rel"]:.2e}', flush=True)
    res['question'] = '81 화소 격자의 실제 반복 주기가 720 nm(Period 값)인지 729 nm(81×9)인지: 투명 마스크가 균일해지고 평행이동 오차가 사라지는 쪽이 일관된 설정'
    save('E_period_diagnosis', res)


def step_F(samples):
    """3단계 보정: (1) 요인별 민감도(한 번에 하나) (2) 현실적 범위 몬테카를로 — 마스크 경계는 회색조로 ±2 nm (1 px=9 nm 대신)."""
    from scipy.ndimage import binary_dilation, binary_erosion
    m = model(); res = dict(sensitivity=[], mc=[])
    def bias_mask(mm, nm):            # 경계 화소 투과율로 아화소 편향 근사 (회색조 근사, 정밀 모델 아님)
        if nm == 0:
            return mm.astype(np.float32)
        ring = (binary_dilation(mm) & ~mm) if nm > 0 else (mm & ~binary_erosion(mm))
        out = mm.astype(np.float32).copy(); frac = min(abs(nm) / PX, 1.0)
        out[ring] = frac if nm > 0 else 1.0 - frac
        return out
    def run(mm, t, thr, dose=1.0, focus=0.0, ds=0.0, tf=1.0, bias=0.0):
        m.Source.SigmaIn, m.Source.SigmaOut = 0.6 + ds, 0.8 + ds
        a = aerial(m, bias_mask(mm, bias), focus); m.Source.SigmaIn, m.Source.SigmaOut = 0.6, 0.8
        return iou(a * dose >= thr * tf, t)
    factors = dict(dose=[0.95, 1.05], focus=[-60.0, 60.0], ds=[-0.02, 0.02], tf=[0.95, 1.05], bias=[-2.0, 2.0])
    rng = np.random.default_rng(1); plan = rng.uniform(size=(samples, 5))
    done = set()
    for (name, mode), d in sorted(jobs().items()):
        t = np.loadtxt(d / 'target.csv', delimiter=',') > .5; mk = np.loadtxt(d / 'best_binary_mask.csv', delimiter=',') > .5
        thr = float(json.loads((d / 'summary.json').read_text(encoding='utf-8-sig'))['fixed_resist_threshold'])
        states = [('after_' + mode, mk)] + ([('before', t)] if name not in done else []); done.add(name)
        for state, mm in states:
            nominal = run(mm, t, thr)
            for f, (lo, hi) in factors.items():
                res['sensitivity'].append(dict(pattern=name, state=state, factor=f, low=lo, high=hi, iou_nominal=nominal,
                                               iou_low=run(mm, t, thr, **{f: lo}), iou_high=run(mm, t, thr, **{f: hi})))
            v = []
            for k in range(samples):
                q = plan[k]
                v.append(run(mm, t, thr, dose=0.95 + 0.1 * q[0], focus=-60 + 120 * q[1], ds=-0.02 + 0.04 * q[2], tf=0.95 + 0.1 * q[3], bias=-2 + 4 * q[4]))
            v = np.array(v)
            res['mc'].append(dict(pattern=name, state=state, iou_nominal=nominal, iou_mean=float(v.mean()), iou_std=float(v.std(ddof=1)),
                                  iou_p05=float(np.percentile(v, 5)), iou_min=float(v.min()), samples=v.tolist()))
            print(f'[F] {name} {state}: 기준 {nominal:.3f} · MC {v.mean():.3f} ± {2 * v.std(ddof=1):.3f}', flush=True)
    sig = {}
    for name in BASIC:
        c = {x['state']: x for x in res['mc'] if x['pattern'] == name}
        if 'before' in c and 'after_optimize' in c:
            b, a = np.array(c['before']['samples']), np.array(c['after_optimize']['samples'])
            diff = a - b                                   # 공통 난수 → 표본별 차이로 판정
            sig[name] = dict(mean_gain=float(diff.mean()), gain_2sigma=float(2 * diff.std(ddof=1)), frac_samples_improved=float((diff > 0).mean()),
                             significant=bool(diff.mean() - 2 * diff.std(ddof=1) / math.sqrt(len(diff)) > 0))
    res['ilt_significance'] = sig
    res['note'] = ('1차(D_uncertainty)는 마스크 경계를 ±1 px(9 nm, 4배 마스크로 36 nm)로 흔들어 현실보다 훨씬 큰 섭동이었음. '
                   '여기서는 ±2 nm(웨이퍼 기준)를 경계 화소 회색조로 근사. 유의성은 같은 표본에서 ILT−보정전 차이의 평균에 대한 95% 신뢰하한 > 0.')
    save('F_sensitivity_mc', res)



# ------------------------------------------------------------------ C. 격자 수렴
def step_C():
    res = dict(cases=[])
    m81 = model(n=81); m161 = model(n=161)
    for (name, mode), d in jobs().items():
        if mode != 'optimize':
            continue
        t = np.loadtxt(d / 'target.csv', delimiter=','); mk = np.loadtxt(d / 'best_binary_mask.csv', delimiter=',')
        thr = 0.5 * aerial(m81, t).max()
        idx = np.round(np.arange(161) / 2).astype(int).clip(0, 80)          # 4.5 nm 격자로 최근접 보간
        up = lambda a: a[np.ix_(idx, idx)]
        thr161 = 0.5 * aerial(m161, up(t)).max()
        for state, mm in (('before', t), ('after', mk)):
            a81 = aerial(m81, mm); a161 = aerial(m161, up(mm))
            p81 = a81 >= thr; p161 = a161 >= thr161
            res['cases'].append(dict(pattern=name, state=state, iou_81=iou(p81, t > .5), iou_161=iou(p161, up(t) > .5),
                                     iou_161_downsampled=iou(p161[::2, ::2], t > .5), peak_ratio_161_over_81=float(a161.max() / a81.max())))
        print(f'[C] {name} 완료', flush=True)
    d_iou = [abs(c['iou_81'] - c['iou_161']) for c in res['cases']]
    res['max_abs_iou_change'] = max(d_iou)
    res['ilt_gain_81'] = {c['pattern']: None for c in res['cases']}
    for name in res['ilt_gain_81']:
        b = next(c for c in res['cases'] if c['pattern'] == name and c['state'] == 'before'); a = next(c for c in res['cases'] if c['pattern'] == name and c['state'] == 'after')
        res['ilt_gain_81'][name] = dict(gain_81=a['iou_81'] - b['iou_81'], gain_161=a['iou_161'] - b['iou_161'], same_sign=(a['iou_81'] - b['iou_81']) * (a['iou_161'] - b['iou_161']) > 0)
    res['pass_rule'] = '모든 패턴에서 ILT 개선(gain)의 부호가 81·161 px에서 같으면 "결론이 격자에 무관"으로 판정'
    save('C_convergence', res)


# ------------------------------------------------------------------ D. 불확도
def step_D(samples):
    from scipy.ndimage import binary_dilation, binary_erosion
    rng = np.random.default_rng(0); res = dict(samples=samples, ranges=dict(dose=[0.95, 1.05], focus_nm=[-60, 60], sigma_shift=[-0.02, 0.02],
                                               threshold_factor=[0.95, 1.05], mask_edge_px=[-1, 0, 1]), cases=[])
    m = model(); base = {}
    plan = rng.uniform(size=(samples, 4)); edge = rng.integers(-1, 2, size=samples)
    for (name, mode), d in sorted(jobs().items()):
        t = np.loadtxt(d / 'target.csv', delimiter=',') > .5; mk = np.loadtxt(d / 'best_binary_mask.csv', delimiter=',') > .5
        thr0 = float(json.loads((d / 'summary.json').read_text(encoding='utf-8-sig'))['fixed_resist_threshold'])
        states = [('after_' + mode, mk)] + ([('before', t)] if name not in base else [])
        base[name] = True
        for state, mm in states:
            vals = []
            for k in range(samples):
                dose = 0.95 + 0.10 * plan[k, 0]; focus = -60 + 120 * plan[k, 1]; ds = -0.02 + 0.04 * plan[k, 2]; tf = 0.95 + 0.10 * plan[k, 3]
                mask = binary_dilation(mm) if edge[k] > 0 else binary_erosion(mm) if edge[k] < 0 else mm
                m.Source.SigmaIn, m.Source.SigmaOut = 0.6 + ds, 0.8 + ds
                a = aerial(m, mask.astype(np.float32), focus)
                p = a * dose >= thr0 * tf
                vals.append(dict(iou=iou(p, t), missing=int((t & ~p).sum()), extra=int((p & ~t).sum())))
            m.Source.SigmaIn, m.Source.SigmaOut = 0.6, 0.8
            v = np.array([x['iou'] for x in vals])
            res['cases'].append(dict(pattern=name, state=state, iou_mean=float(v.mean()), iou_std=float(v.std(ddof=1)), iou_p05=float(np.percentile(v, 5)),
                                     iou_min=float(v.min()), samples_raw=vals))
            print(f'[D] {name} {state}: IoU {v.mean():.3f} ± {2 * v.std(ddof=1):.3f} (2σ)', flush=True)
    sig = {}
    for name in BASIC:
        c = {x['state']: x for x in res['cases'] if x['pattern'] == name}
        if 'before' in c and 'after_optimize' in c:
            b, a = c['before'], c['after_optimize']
            gain = a['iou_mean'] - b['iou_mean']; two_sigma = 2 * math.hypot(a['iou_std'], b['iou_std'])
            sig[name] = dict(gain=gain, two_sigma_combined=two_sigma, significant=gain > two_sigma)
    res['ilt_significance'] = sig
    res['note'] = '같은 무작위 표본(시드 0)을 모든 마스크에 사용(공통 난수). 마스크 경계 ±1 px는 제작 오차 대용(MEEF 직접 측정 아님).'
    save('D_uncertainty', res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default='A,B,C,D,E,F'); ap.add_argument('--samples', type=int, default=64); ap.add_argument('--force', action='store_true')
    a = ap.parse_args(); OUT.mkdir(exist_ok=True)
    names = dict(A='A_theory', B='B_independent', C='C_convergence', D='D_uncertainty', E='E_period_diagnosis', F='F_sensitivity_mc'); log = []
    for s in a.only.split(','):
        if (OUT / f'{names[s]}.json').exists() and not a.force:
            print(f'[{names[s]}] 이미 있음 → 건너뜀'); continue
        t0 = time.time()
        try:
            dict(A=step_A, B=step_B, C=step_C, D=lambda: step_D(a.samples), E=step_E, F=lambda: step_F(a.samples))[s]()
            log.append(dict(step=names[s], ok=True, seconds=time.time() - t0))
        except Exception as e:
            log.append(dict(step=names[s], ok=False, seconds=time.time() - t0, error=repr(e), traceback=traceback.format_exc()))
            print(f'[{names[s]}] 실패: {e!r}', flush=True)
    prev = json.loads((OUT / '_run_log.json').read_text()) if (OUT / '_run_log.json').exists() else []
    (OUT / '_run_log.json').write_text(json.dumps(prev + [dict(utc=datetime.now(timezone.utc).isoformat(), runs=log)], ensure_ascii=False, indent=1), encoding='utf-8')
    print('완료:', [(x['step'], x['ok']) for x in log])
