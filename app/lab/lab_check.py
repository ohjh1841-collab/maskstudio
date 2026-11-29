"""lab_check.py — MaskStudio 계산 신뢰성 점검 (기존 파일·결과 수정 없음, 결과는 --out에 새로 저장)

하위 명령
  grad       : 자동미분(Autograd) 기울기 vs 유한차분 기울기 비교 (worker.py와 같은 손실 함수)
  cross      : 같은 마스크·조명·초점에서 MaskStudio 계산 경로와 Exposure Studio 엔진의 광도 일치 확인
  threshold  : 저장된 광도로 (1) 패턴 공통 임계값 재평가 (2) 보정 전 '최적 노광량' 기준선 비교

위치: MaskStudio v10 폴더 안의 lab/ 폴더. 실행은 MaskStudio v10 폴더에서:
  python lab/lab_check.py grad      --root ~/Documents/Capstone/TorchLitho
  python lab/lab_check.py cross     --root ~/Documents/Capstone/TorchLitho --results ~/Documents/Capstone/TorchLitho/maskstudio_jobs
  python lab/lab_check.py threshold --results ~/Documents/Capstone/TorchLitho/maskstudio_jobs
"""
from pathlib import Path
import argparse, json, sys, subprocess, csv, time
import numpy as np

LAB = Path(__file__).resolve().parent
MS = LAB.parent                      # MaskStudio v10 폴더
sys.path.insert(0, str(MS))


# ---------------------------------------------------------------- MaskStudio 계산 경로 (worker.py 70~95행과 동일)
def ms_model(root):
    import torch
    sys.path.insert(0, str(Path(root) / 'src/models/litho'))
    from ImagingModel import ImagingModel
    from Mask import Mask
    from coordinate_adapter import verify_sources, install_pixel_adapter
    verify_sources(root)
    model = ImagingModel()
    model.Mask = Mask.CreateMask('line')
    model.Mask.MaskType = '2DPixel'
    model.Mask.Feature = torch.zeros((81, 81))
    model.Mask.Nf = model.Mask.Ng = 81
    model.Mask.Period_X = model.Mask.Period_Y = 720
    model.Source.Wavelength = 193.368
    model.Source.Shape = 'annular'
    model.Source.SigmaOut = 0.8
    model.Source.SigmaIn = 0.6
    model.Source.PntNum = 31
    model.Projector.NA = 1.35
    model.Projector.Reduction = 0.25
    model.Projector.LensType = 'Immersion'
    model.Projector.Index_ImmersionLiquid = 1.44
    model.Numerics.SampleNumber_Source = 31
    for name in ['SampleNumber_Mask_X', 'SampleNumber_Mask_Y', 'SampleNumber_Wafer_X', 'SampleNumber_Wafer_Y']:
        setattr(model.Numerics, name, 81)
    model.Numerics.ImageCalculationMethod = 'abbe'
    model.Numerics.ImageCalculationMode = 'vector'
    model.Numerics.Normalization_Intensity = 1
    model.Receipe.Focus = 0
    model.Receipe.FocusRange = torch.tensor([0])
    install_pixel_adapter(model.Mask)
    return model


def ms_simulate(model, mask_tensor):
    import torch
    model.Mask.Feature = mask_tensor.squeeze()
    raw = model.CalculateAerialImage().Intensity
    if torch.is_complex(raw):
        raw = raw.real
    return raw.float().squeeze()


# ---------------------------------------------------------------- 1. grad
def cmd_grad(a):
    import torch
    from analysis_core import make_pattern
    torch.manual_seed(0)
    model = ms_model(Path(a.root).expanduser())
    target = torch.from_numpy(make_pattern(a.pattern).astype(np.float32))
    with torch.no_grad():
        thr = float(ms_simulate(model, target).max()) * 0.5
    doses, tau, bw, tvw = [0.95, 1.0, 1.05], 0.03, 0.001, a.tv

    def loss_fn(Z):
        M = torch.sigmoid(Z)
        I = ms_simulate(model, M)
        per = torch.stack([torch.nn.functional.mse_loss(torch.sigmoid((I * d - thr) / tau), target) for d in doses])
        tv = (M[1:] - M[:-1]).abs().mean() + (M[:, 1:] - M[:, :-1]).abs().mean()
        return per.mean() + bw * (M * (1 - M)).mean() + tvw * tv

    start = target * 0.7 + 0.15
    Z0 = torch.logit(start) + 0.3 * torch.randn(81, 81)   # 대칭점을 피하려고 작은 무작위 섭동
    Z = Z0.clone().requires_grad_(True)
    L = loss_fn(Z); L.backward(); g = Z.grad.detach().clone()
    rows = []
    print(f'패턴 {a.pattern} | 손실 {float(L):.6e} | 기울기 노름 {float(g.norm()):.4e} | 0이 아닌 성분 {int((g.abs() > 0).sum())}/6561')
    rng = np.random.default_rng(0)
    for k in range(a.dirs):
        v = torch.from_numpy(rng.standard_normal((81, 81)).astype(np.float32)); v /= v.norm()
        ad = float((g * v).sum())
        for h in (1e-1, 3e-2, 1e-2):
            with torch.no_grad():
                fd = (float(loss_fn(Z0 + h * v)) - float(loss_fn(Z0 - h * v))) / (2 * h)
            rel = abs(fd - ad) / max(abs(ad), 1e-12)
            rows.append(dict(kind='random_direction', index=k, h=h, autograd=ad, finite_diff=fd, rel_error=rel))
            print(f'  방향 {k} h={h:<5} | autograd {ad:+.6e} | 유한차분 {fd:+.6e} | 상대오차 {rel:.2e}')
    # 경계 근처 단일 픽셀
    edge = np.argwhere((target.numpy() > .5) & (np.abs(np.diff(np.pad(target.numpy(), 1), axis=0))[:-1, 1:-1] > 0))
    for k, (y, x) in enumerate(edge[rng.choice(len(edge), size=min(a.pixels, len(edge)), replace=False)]):
        v = torch.zeros(81, 81); v[y, x] = 1.0
        ad = float(g[y, x]); h = 1e-1
        with torch.no_grad():
            fd = (float(loss_fn(Z0 + h * v)) - float(loss_fn(Z0 - h * v))) / (2 * h)
        rel = abs(fd - ad) / max(abs(ad), 1e-12)
        rows.append(dict(kind='edge_pixel', index=f'{y},{x}', h=h, autograd=ad, finite_diff=fd, rel_error=rel))
        print(f'  픽셀 ({y},{x}) | autograd {ad:+.6e} | 유한차분 {fd:+.6e} | 상대오차 {rel:.2e}')
    write(a.out, 'grad_check.csv', rows)
    best = min(r['rel_error'] for r in rows if r['kind'] == 'random_direction')
    print(f'판정 참고: 무작위 방향 최소 상대오차 {best:.2e} (float32 계산이라 1e-2 이하면 일치로 볼 수 있음)')


# ---------------------------------------------------------------- 2. cross
EXPO_SNIPPET = r'''
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from engine import Engine
from core import PRESETS
e = Engine(sys.argv[2])
job = json.load(open(sys.argv[3]))
out = {}
for item in job:
    m = np.load(item['mask'])
    p = next(x for x in PRESETS if x['id'] == item['source'])
    np.save(item['save'], e.simulate(m, p, item['focus']))
print('exposure engine ok', len(job))
'''


def cmd_cross(a):
    import torch
    root = Path(a.root).expanduser(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tmp = out / 'cross_tmp'; tmp.mkdir(exist_ok=True)
    folders = sorted({q.parent for q in Path(a.results).expanduser().rglob('summary.json') if 'job_batch' in str(q) and '_optimize_60_tv0.0001' in str(q)})[:a.limit]
    model = ms_model(root)
    job, ms_out = [], {}
    for p in folders:
        name = p.parent.name
        for tag, csvname in (('target', 'target.csv'), ('mask', 'best_binary_mask.csv')):
            m = np.loadtxt(p / csvname, delimiter=',').astype(np.float32)
            np.save(tmp / f'{name}_{tag}.npy', m)
            with torch.no_grad():
                ms_out[(name, tag)] = ms_simulate(model, torch.from_numpy(m)).numpy().astype(np.float64)
            job.append(dict(mask=str(tmp / f'{name}_{tag}.npy'), source='annular', focus=0.0, save=str(tmp / f'{name}_{tag}_expo.npy')))
    (tmp / 'job.json').write_text(json.dumps(job))
    script = tmp / 'run_expo.py'; script.write_text(EXPO_SNIPPET)
    r = subprocess.run([sys.executable, str(script), str(LAB / 'exposure_ref'), str(root), str(tmp / 'job.json')], capture_output=True, text=True)
    print(r.stdout.strip());
    if r.returncode:
        print(r.stderr[-2000:]); raise SystemExit('Exposure 엔진 실행 실패')
    rows = []
    for p in folders:
        name = p.parent.name
        saved = {'target': np.loadtxt(p / 'initial_aerial_raw.csv', delimiter=','), 'mask': np.loadtxt(p / 'best_aerial_raw.csv', delimiter=',')}
        for tag in ('target', 'mask'):
            ms = ms_out[(name, tag)]; ex = np.load(tmp / f'{name}_{tag}_expo.npy').astype(np.float64); sv = saved[tag]
            row = dict(folder=name, mask=tag, max_abs_ms_vs_expo=float(np.abs(ms - ex).max()), max_abs_ms_vs_saved=float(np.abs(ms - sv).max()),
                       max_abs_expo_vs_saved=float(np.abs(ex - sv).max()), intensity_max=float(sv.max()))
            rows.append(row)
            print(f"{name[:60]} | {tag:6s} | MS-Expo {row['max_abs_ms_vs_expo']:.2e} | MS-저장 {row['max_abs_ms_vs_saved']:.2e} | Expo-저장 {row['max_abs_expo_vs_saved']:.2e} | 최대광도 {row['intensity_max']:.3f}")
    write(out, 'cross_engine.csv', rows)
    worst = max(r['max_abs_ms_vs_expo'] for r in rows)
    print(f'판정: 두 엔진 최대 차이 {worst:.2e} → {"일치 (1e-5 이하)" if worst <= 1e-5 else "불일치 — 원인 확인 필요"}')


# ---------------------------------------------------------------- 3. threshold
def cmd_threshold(a):
    import batch_metrics as bm
    bm.load_modules(MS)
    folders = sorted({q.parent for q in Path(a.results).expanduser().rglob('summary.json') if 'job_batch' in str(q)})
    data = []
    for p in folders:
        s = json.loads((p / 'summary.json').read_text(encoding='utf-8-sig'))
        if s.get('mode') not in ('optimize', 'edge'):
            continue
        t = np.loadtxt(p / 'target.csv', delimiter=',') > .5
        data.append(dict(p=p, name=p.parent.name, s=s, t=t, pat=bm.pattern_name(t), thr=float(s['fixed_resist_threshold']),
                         b=np.loadtxt(p / 'initial_aerial_raw.csv', delimiter=','), af=np.loadtxt(p / 'best_aerial_raw.csv', delimiter=',')))
    anchor = next((d for d in data if d['pat'] == a.anchor), None)
    if anchor is None:
        raise SystemExit('기준 패턴 결과가 없습니다: ' + a.anchor)
    T = anchor['thr']
    print(f'공통 임계값 = {a.anchor}의 임계값 {T:.6f} (결과를 보기 전에 정한 기준 패턴)')
    rows = []
    big = np.round(np.arange(0.50, 1.5001, 0.005), 3)
    for d in data:
        def m(raw, thr, dose): return bm.iou_row(raw * dose >= thr, d['t'])['iou']
        wb = min(m(d['b'], T, x) for x in (0.95, 1.0, 1.05)); wa = min(m(d['af'], T, x) for x in (0.95, 1.0, 1.05))
        nb, na = m(d['b'], T, 1.0), m(d['af'], T, 1.0)
        best_dose = max(big, key=lambda x: m(d['b'], d['thr'], x))
        row = dict(folder=d['name'], pattern=d['pat'], mode=d['s'].get('mode'), own_threshold=d['thr'], ratio_to_common=d['thr'] / T,
                   common_nominal_before=nb, common_nominal_after=na, common_worst_before=wb, common_worst_after=wa,
                   own_nominal_before=m(d['b'], d['thr'], 1.0), own_nominal_after=m(d['af'], d['thr'], 1.0),
                   bestdose_before_dose=float(best_dose), bestdose_before_iou=m(d['b'], d['thr'], best_dose),
                   bestdose_edge_of_range=bool(best_dose in (big[0], big[-1])))
        rows.append(row)
        print(f"{d['name'][10:70]:60s} | {d['pat']:8s} | {row['mode']:8s} | 임계값비 {row['ratio_to_common']:.3f} | 공통 기준 nominal {nb:.3f}→{na:.3f}, worst {wb:.3f}→{wa:.3f}"
              f" | 보정 전 최적 노광량 {best_dose:.3f}에서 {row['bestdose_before_iou']:.3f} (보정 후 1.00: {row['own_nominal_after']:.3f})")
    write(a.out, 'threshold_reeval.csv', rows)


def write(out, name, rows):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out / name).open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print('저장:', (out / name).resolve())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('grad'); g.add_argument('--root', required=True); g.add_argument('--pattern', default='밀집 사각형'); g.add_argument('--tv', type=float, default=0.0001)
    g.add_argument('--dirs', type=int, default=4); g.add_argument('--pixels', type=int, default=4); g.add_argument('--out', default='report_lab')
    c = sub.add_parser('cross'); c.add_argument('--root', required=True); c.add_argument('--results', required=True); c.add_argument('--limit', type=int, default=3); c.add_argument('--out', default='report_lab')
    t = sub.add_parser('threshold'); t.add_argument('--results', required=True); t.add_argument('--anchor', default='밀집 사각형'); t.add_argument('--out', default='report_lab')
    a = ap.parse_args()
    t0 = time.time()
    {'grad': cmd_grad, 'cross': cmd_cross, 'threshold': cmd_threshold}[a.cmd](a)
    print(f'소요 {time.time() - t0:.1f} s')
