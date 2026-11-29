"""focus_eval.py — 저장된 실험의 보정 전/후 마스크를 초점(Focus)별로 다시 노광 계산해
노광량 × 초점 공정 윈도우(Process Window)를 비교한다.

기존 파일과 결과 폴더는 수정하지 않는다. 결과는 --out 폴더에 새로 만든다.

검증 장치: 초점 0 nm에서 다시 계산한 광도가 결과 폴더의 initial_aerial_raw.csv,
best_aerial_raw.csv와 일치하지 않으면 그 실험은 건너뛴다(광학 조건 재구성 오류 방지).

사용법 (MaskStudio 폴더에서, torchlitho 환경):
    python lab/focus_eval.py --root ~/Documents/Capstone/TorchLitho \
        --results ~/Documents/Capstone/TorchLitho/maskstudio_jobs --out report_pw \
        [--match job_batch_2026]   # 폴더 이름에 이 문자열이 들어간 실험만
"""
from pathlib import Path
import argparse, json, math, sys, csv
import numpy as np

HERE = Path(__file__).resolve().parent
if not (HERE / 'batch_metrics.py').exists() and (HERE.parent / 'batch_metrics.py').exists():
    HERE = HERE.parent   # lab/ 안에 둔 경우 MaskStudio 폴더를 기본값으로
FOCUS = [-90, -60, -30, 0, 30, 60, 90]          # nm, 웨이퍼 기준
DOSES = np.round(np.arange(0.80, 1.2001, 0.01), 3)


def build_model(root, optics):
    import torch
    sys.path.insert(0, str(Path(root) / 'src/models/litho'))
    from ImagingModel import ImagingModel
    from Mask import Mask
    from coordinate_adapter import verify_sources, install_pixel_adapter
    verify_sources(root)
    m = ImagingModel()
    m.Mask = Mask.CreateMask('line')
    m.Mask.MaskType = '2DPixel'
    m.Mask.Nf = m.Mask.Ng = 81
    m.Mask.Period_X = m.Mask.Period_Y = optics.get('period', 720)
    m.Source.Wavelength = optics.get('wavelength', 193.368)
    src = optics.get('source', 'annular')
    m.Source.Shape = {'annular': 'annular', 'dipole': 'dipolecirc', 'quasar': 'quasar'}[src]
    m.Source.SigmaOut = optics.get('sigma_out', 0.8)
    m.Source.SigmaIn = optics.get('sigma_in', 0.6)
    if src != 'annular':
        m.Source.OpenAngle = math.radians(optics['pole_open_deg'])
        m.Source.RotateAngle = math.radians(optics['pole_rotate_deg'])
    m.Source.PolarizationType = optics.get('polarization', 't_pol')
    m.Source.PntNum = optics.get('source_samples', 31)
    m.Projector.NA = optics.get('NA', 1.35)
    m.Projector.Reduction = optics.get('reduction', 0.25)
    m.Projector.LensType = 'Immersion'
    m.Projector.Index_ImmersionLiquid = optics.get('index', 1.44)
    m.Numerics.SampleNumber_Source = optics.get('source_samples', 31)
    for n in ['SampleNumber_Mask_X', 'SampleNumber_Mask_Y', 'SampleNumber_Wafer_X', 'SampleNumber_Wafer_Y']:
        setattr(m.Numerics, n, 81)
    m.Numerics.ImageCalculationMethod = 'abbe'
    m.Numerics.ImageCalculationMode = 'vector'
    m.Numerics.Normalization_Intensity = optics.get('normalization_intensity', 1)
    m.Receipe.Focus = 0
    m.Receipe.FocusRange = torch.tensor([0])
    install_pixel_adapter(m.Mask)
    return m


def aerial(model, mask, focus_nm):
    import torch
    model.Receipe.Focus = 0
    model.Receipe.FocusRange = torch.tensor([float(focus_nm)])
    model.Mask.Feature = torch.from_numpy(mask.astype(np.float32))
    with torch.no_grad():
        raw = model.CalculateAerialImage().Intensity
    if torch.is_complex(raw):
        raw = raw.real
    raw = raw.float().squeeze()
    if tuple(raw.shape) != (81, 81):
        raise ValueError(f'광도 크기 오류: {tuple(raw.shape)}')
    return raw.numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='TorchLitho 프로젝트 폴더')
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', default='report_pw')
    ap.add_argument('--match', default='job_batch')
    ap.add_argument('--maskstudio', default=str(HERE))
    ap.add_argument('--tol-px', type=int, default=None, help='지정 시 1px 보조 기준: 연결 유지 + 추가 조각 없음 + CD 오차 ≤ N px')
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.maskstudio).expanduser()))
    import batch_metrics as bm
    bm.load_modules(Path(args.maskstudio).expanduser())
    root = Path(args.root).expanduser()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    folders = sorted({q.parent for q in Path(args.results).expanduser().rglob('summary.json') if args.match in str(q)})
    rows, grid_rows = [], []
    cache = {}
    for p in folders:
        try:
            s = json.loads((p / 'summary.json').read_text(encoding='utf-8-sig'))
            st = json.loads((p / 'settings.json').read_text(encoding='utf-8-sig'))
            if s.get('mode') not in ('optimize', 'edge'):
                continue
            optics = st.get('optics', {})
            key = json.dumps(optics, sort_keys=True)
            if key not in cache:
                cache[key] = build_model(root, optics)
            model = cache[key]
            target = np.loadtxt(p / 'target.csv', delimiter=',') > .5
            mask = np.loadtxt(p / 'best_binary_mask.csv', delimiter=',') > .5
            thr = float(s['fixed_resist_threshold'])
            # 검증: 초점 0에서 저장 광도 재현
            a0b = aerial(model, target, 0); a0a = aerial(model, mask, 0)
            sb = np.loadtxt(p / 'initial_aerial_raw.csv', delimiter=','); sa = np.loadtxt(p / 'best_aerial_raw.csv', delimiter=',')
            if not (np.allclose(a0b, sb, rtol=1e-4, atol=1e-6) and np.allclose(a0a, sa, rtol=1e-4, atol=1e-6)):
                print('건너뜀(초점 0 재현 실패 → 광학 조건 재구성 불일치):', p, float(np.abs(a0b - sb).max()), float(np.abs(a0a - sa).max()))
                continue
            gs = bm.gauges(target)
            name = p.parent.name if p.name == 'result' else p.name
            passed = {'before': np.zeros((len(FOCUS), len(DOSES)), bool), 'after': np.zeros((len(FOCUS), len(DOSES)), bool)}
            ious = {'before': np.zeros((len(FOCUS), len(DOSES))), 'after': np.zeros((len(FOCUS), len(DOSES)))}
            for fi, f in enumerate(FOCUS):
                for tag, m in (('before', target), ('after', mask)):
                    raw = a0b if (f == 0 and tag == 'before') else a0a if (f == 0 and tag == 'after') else aerial(model, m, f)
                    for di, d in enumerate(DOSES):
                        o = raw * d >= thr
                        passed[tag][fi, di] = bm.ok_at(target, o, gs, tol_px=args.tol_px, no_extra=args.tol_px is not None)
                        ious[tag][fi, di] = bm.iou_row(o, target)['iou']
                        grid_rows.append(dict(folder=name, pattern=bm.pattern_name(target), mode=s.get('mode'), focus_nm=f, dose=float(d), state=tag,
                                              criterion='10pct' if args.tol_px is None else f'{args.tol_px}px', ok=bool(passed[tag][fi, di]), iou=round(float(ious[tag][fi, di]), 5)))
            i0 = FOCUS.index(0); j0 = int(np.argmin(abs(DOSES - 1.0)))
            def dof(P):  # 노광량 1.00에서 초점 0을 포함해 연속으로 통과하는 초점 범위(nm)
                if not P[i0, j0]: return 0
                lo = hi = i0
                while lo > 0 and P[lo - 1, j0]: lo -= 1
                while hi + 1 < len(FOCUS) and P[hi + 1, j0]: hi += 1
                return FOCUS[hi] - FOCUS[lo]
            row = dict(folder=name, pattern=bm.pattern_name(target), mode=s.get('mode'), source=optics.get('source', 'annular'),
                       polarization=optics.get('polarization', 't_pol'), iterations=st.get('config', {}).get('iterations'),
                       tv_weight=st.get('config', {}).get('tv_weight'),
                       pw_cells_before=int(passed['before'].sum()), pw_cells_after=int(passed['after'].sum()), pw_cells_total=int(passed['before'].size),
                       dof_at_dose1_before_nm=dof(passed['before']), dof_at_dose1_after_nm=dof(passed['after']),
                       min_iou_window_before=round(float(ious['before'][:, (DOSES >= .95) & (DOSES <= 1.05)][[FOCUS.index(-60), i0, FOCUS.index(60)]].min()), 4),
                       min_iou_window_after=round(float(ious['after'][:, (DOSES >= .95) & (DOSES <= 1.05)][[FOCUS.index(-60), i0, FOCUS.index(60)]].min()), 4))
            rows.append(row)
            heatmap(out, name, passed, ious)
            print(f"{name} | {row['pattern']} | {row['mode']} | {row['source']} | PW 통과 칸 {row['pw_cells_before']}→{row['pw_cells_after']} / {row['pw_cells_total']}"
                  f" | DOF@1.00 {row['dof_at_dose1_before_nm']}→{row['dof_at_dose1_after_nm']} nm | 최저 IoU(±60 nm, ±5%) {row['min_iou_window_before']}→{row['min_iou_window_after']}")
        except Exception as e:
            print('실패:', p, repr(e))
    for name, data in (('pw_summary.csv', rows), ('pw_grid.csv', grid_rows)):
        if data:
            with (out / name).open('w', newline='', encoding='utf-8-sig') as f:
                w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(f'완료: {len(rows)}개 실험 → {out.resolve()}')


def heatmap(out, name, passed, ious):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, tag, title in zip(axs, ('before', 'after'), ('Before optimization', 'After optimization')):
        im = ax.imshow(ious[tag], aspect='auto', origin='lower', cmap='Blues', vmin=0.5, vmax=1.0,
                       extent=[DOSES[0] - .005, DOSES[-1] + .005, -0.5, len(FOCUS) - 0.5])
        ys, xs = np.where(passed[tag])
        ax.scatter(DOSES[xs], ys, s=6, c='#E8833A', marker='s', label='CD ±10% & topology kept')
        ax.set_yticks(range(len(FOCUS)), [str(f) for f in FOCUS]); ax.set_xlabel('Relative dose'); ax.set_title(title)
    axs[0].set_ylabel('Focus (nm)'); axs[1].legend(loc='upper right', fontsize=7, frameon=False)
    fig.colorbar(im, ax=axs, label='IoU', shrink=.85)
    fig.savefig(out / f'{name}_process_window.png', dpi=200, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
