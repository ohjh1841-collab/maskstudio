"""MaskStudio 일괄 평가 스크립트 (보고서·발표용)

기존 MaskStudio 코드와 결과 파일을 수정하지 않습니다. 저장된 결과 폴더를 읽기만 하고,
지정한 출력 폴더에 CSV와 그림을 새로 만듭니다.

사용법 (MaskStudio 폴더에서):
    python batch_metrics.py --results ~/Documents/Capstone/TorchLitho/maskstudio_jobs --out report_metrics

계산 항목
- 노광량 0.95/1.00/1.05에서 보정 전(목표=마스크)과 보정 후(선택 마스크) IoU·누락·추가
  (summary.json 저장값과 교차 검사)
- 노광량별 EPE: 기존 방식(목표→출력, geometry_metrics.calculate_epe)과 양방향 평균
- 연결 상태: 분할·병합·소실·추가 조각 (process_core.topology)
- 다점 CD: 목표의 각 연결 영역 중심에서 가로·세로 선폭
- 노광 여유(Exposure Latitude): 노광량 0.80~1.20에서 연결 상태가 유지되고
  모든 게이지 CD 오차가 목표의 ±10% 이내인 연속 구간 (기준 노광량 1.00 포함)
- 마스크 복잡도: 8연결 영역 수, 격자 둘레, 3 px 이하 조각 (design_tools.geometry)
- nm 환산: 9 nm/px (720 nm 영역 / 81 표본, 웨이퍼 환산 근사)
"""
from pathlib import Path
import argparse, json, sys, math
import numpy as np

HERE = Path(__file__).resolve().parent
PX_NM = 9.0
DOSES = [0.95, 1.0, 1.05]
SWEEP = np.round(np.arange(0.80, 1.2001, 0.005), 3)
CD_TOL = 0.10


def load_modules(maskstudio_dir):
    sys.path.insert(0, str(maskstudio_dir))
    global make_pattern, PATTERNS, calculate_epe, calculate_epe_map, topology, geometry
    from analysis_core import make_pattern, PATTERNS
    from geometry_metrics import calculate_epe, calculate_epe_map
    from process_core import topology
    from design_tools import geometry


def arr(p, name):
    return np.loadtxt(p / name, delimiter=',')


def iou_row(pred, truth):
    union = int((pred | truth).sum())
    return dict(iou=int((pred & truth).sum()) / max(union, 1), missing=int((truth & ~pred).sum()), extra=int((pred & ~truth).sum()))


def bidir_epe(t, p):
    """양방향 최근접 경계 거리 평균·최대 (목표→출력, 출력→목표를 모두 포함)."""
    from scipy.ndimage import binary_erosion, distance_transform_edt
    t = t > .5; p = p > .5
    if not t.any() or not p.any():
        return None, None
    te = t & ~binary_erosion(t); pe = p & ~binary_erosion(p)
    d1 = distance_transform_edt(~pe)[te]; d2 = distance_transform_edt(~te)[pe]
    d = np.concatenate([d1, d2])
    return float(d.mean()), float(d.max())


def gauges(target):
    """목표의 4연결 영역마다 중심 행·열에서 가로/세로 게이지 위치를 만든다."""
    from scipy.ndimage import label
    lab, n = label(target > .5)
    out = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        cy, cx = int(round(ys.mean())), int(round(xs.mean()))
        if not target[cy, cx]:  # L자처럼 중심이 패턴 밖이면 가장 가까운 패턴 픽셀
            i = np.argmin((ys - cy) ** 2 + (xs - cx) ** 2); cy, cx = int(ys[i]), int(xs[i])
        out += [(k, cy, cx, 'horizontal'), (k, cy, cx, 'vertical')]
    return out


def width(line, i):
    if not line[i]:
        return None
    l = r = i
    while l > 0 and line[l - 1]: l -= 1
    while r + 1 < len(line) and line[r + 1]: r += 1
    return r - l + 1


def cd_errors(target, out, gs):
    t = target > .5; p = out > .5; rows = []
    for k, y, x, d in gs:
        tc = width(t[y], x) if d == 'horizontal' else width(t[:, x], y)
        pc = width(p[y], x) if d == 'horizontal' else width(p[:, x], y)
        rows.append(dict(component=k, y=y, x=x, direction=d, target_cd=tc, printed_cd=pc,
                         error=None if tc is None or pc is None else pc - tc))
    return rows


def ok_at(target, out, gs, tol_px=None, no_extra=False):
    """기본: 연결 유지 + 모든 CD 오차 ≤ 목표의 10%.
    tol_px 지정 시: 연결 유지 + 추가 조각 없음(no_extra) + 모든 CD 오차 ≤ tol_px 픽셀."""
    top = topology(target.astype(np.uint8), out.astype(np.uint8))
    if top['split_components'] or top['merged_components'] or top['lost_components']:
        return False
    if no_extra and top['extra_components']:
        return False
    for r in cd_errors(target, out, gs):
        lim = tol_px if tol_px is not None else CD_TOL * r['target_cd']
        if r['error'] is None or abs(r['error']) > lim + 1e-9:
            return False
    return True


def latitude(target, raw, thr, gs, **kw):
    flags = [ok_at(target, raw * d >= thr, gs, **kw) for d in SWEEP]
    i0 = int(np.argmin(abs(SWEEP - 1.0)))
    if not flags[i0]:
        return None, None, flags
    lo = hi = i0
    while lo > 0 and flags[lo - 1]: lo -= 1
    while hi + 1 < len(flags) and flags[hi + 1]: hi += 1
    return float(SWEEP[lo]), float(SWEEP[hi]), flags


def pattern_name(target):
    for n in PATTERNS:
        if np.array_equal(target.astype(np.uint8), make_pattern(n)):
            return n
    try:
        from extra_patterns import EXTRA, make_extra
        for n in EXTRA:
            if np.array_equal(target.astype(np.uint8), make_extra(n)):
                return n
    except ImportError:
        pass
    return '사용자 패턴'


def analyze(p):
    s = json.loads((p / 'summary.json').read_text(encoding='utf-8-sig'))
    st = json.loads((p / 'settings.json').read_text(encoding='utf-8-sig')) if (p / 'settings.json').exists() else {}
    target = arr(p, 'target.csv') > .5
    thr = float(s['fixed_resist_threshold'])
    before_raw = arr(p, 'initial_aerial_raw.csv'); after_raw = arr(p, 'best_aerial_raw.csv')
    mask = arr(p, 'best_binary_mask.csv') > .5
    cfg = st.get('config', {})
    gs = gauges(target)
    base = dict(folder=p.parent.name if p.name == 'result' else p.name, pattern=pattern_name(target), mode=s.get('mode'),
                iterations=cfg.get('iterations', s.get('edge_candidate_budget')), tv_weight=cfg.get('tv_weight'),
                candidate=s.get('candidate'), initial_kept=s.get('candidate') == 'initial',
                elapsed_s=s.get('elapsed_seconds'), simulator_calls=s.get('simulator_calls'),
                threshold=thr, mask_changed_px=int((mask != target).sum()))
    per_dose = []; checks = []
    for d in DOSES:
        rec = dict(base_folder=base['folder'], pattern=base['pattern'], mode=base['mode'], dose=d)
        for tag, raw in (('before', before_raw), ('after', after_raw)):
            out = raw * d >= thr
            m = iou_row(out, target)
            e = calculate_epe(target, out); bm, bx = bidir_epe(target, out)
            top = topology(target.astype(np.uint8), out.astype(np.uint8))
            cds = [r['error'] for r in cd_errors(target, out, gs)]
            valid = [abs(c) for c in cds if c is not None]
            rec.update({f'{tag}_iou': m['iou'], f'{tag}_missing': m['missing'], f'{tag}_extra': m['extra'],
                        f'{tag}_mean_epe_px': e['mean_epe'], f'{tag}_max_epe_px': e['max_epe'],
                        f'{tag}_bidir_mean_epe_px': bm, f'{tag}_bidir_max_epe_px': bx,
                        f'{tag}_split': len(top['split_components']), f'{tag}_merge': len(top['merged_components']),
                        f'{tag}_lost': len(top['lost_components']), f'{tag}_extra_islands': len(top['extra_components']),
                        f'{tag}_cd_gauges': len(cds), f'{tag}_cd_failed': sum(c is None for c in cds),
                        f'{tag}_cd_mean_abs_px': float(np.mean(valid)) if valid else None,
                        f'{tag}_cd_max_abs_px': float(np.max(valid)) if valid else None})
            saved = {'before': s.get('baseline_metrics'), 'after': s.get('metrics')}[tag]
            if saved:
                sr = next((r for r in saved if abs(float(r['dose']) - d) < 1e-6), None)
                if sr is not None:
                    checks.append(abs(sr['iou'] - m['iou']) < 1e-6 and sr['missing'] == m['missing'] and sr['extra'] == m['extra'])
        per_dose.append(rec)
    lb = latitude(target, before_raw, thr, gs); la = latitude(target, after_raw, thr, gs)
    # 보조 기준: 9 nm 격자에서 좁은 선(≤ 9 px)은 10%가 1 px 미만이라 사실상 '오차 0'을 요구하므로,
    # 1 px(≈ 9 nm) 허용 + 추가 조각 금지 기준을 함께 계산한다.
    lb1 = latitude(target, before_raw, thr, gs, tol_px=1, no_extra=True); la1 = latitude(target, after_raw, thr, gs, tol_px=1, no_extra=True)
    g = geometry(mask.astype(np.uint8)); gt = geometry(target.astype(np.uint8))
    run = dict(base, saved_metrics_match=all(checks) if checks else None,
               worst_iou_before=min(r['before_iou'] for r in per_dose), worst_iou_after=min(r['after_iou'] for r in per_dose),
               el_before_lo=lb[0], el_before_hi=lb[1], el_after_lo=la[0], el_after_hi=la[1],
               el_before_pct=None if lb[0] is None else round((lb[1] - lb[0]) * 100, 2),
               el_after_pct=None if la[0] is None else round((la[1] - la[0]) * 100, 2),
               el1px_before_lo=lb1[0], el1px_before_hi=lb1[1], el1px_after_lo=la1[0], el1px_after_hi=la1[1],
               el1px_before_pct=None if lb1[0] is None else round((lb1[1] - lb1[0]) * 100, 2),
               el1px_after_pct=None if la1[0] is None else round((la1[1] - la1[0]) * 100, 2),
               mask_components8=g['components_8'], mask_perimeter_px=g['grid_perimeter_px'], mask_small_le3=g['small_components_le3'],
               target_perimeter_px=gt['grid_perimeter_px'])
    nom = next(r for r in per_dose if r['dose'] == 1.0)
    for k in ('mean_epe_px', 'max_epe_px', 'bidir_mean_epe_px', 'cd_mean_abs_px'):
        b, a = nom['before_' + k], nom['after_' + k]
        run['nominal_before_' + k] = b; run['nominal_after_' + k] = a
        run['nominal_reduction_pct_' + k] = None if b in (None, 0) or a is None else round((b - a) / b * 100, 1)
    run['nominal_before_mean_epe_nm'] = None if nom['before_mean_epe_px'] is None else nom['before_mean_epe_px'] * PX_NM
    run['nominal_after_mean_epe_nm'] = None if nom['after_mean_epe_px'] is None else nom['after_mean_epe_px'] * PX_NM
    sweep = [dict(folder=base['folder'], pattern=base['pattern'], mode=base['mode'], dose=float(d), before_ok=bool(fb), after_ok=bool(fa),
                  before_iou=iou_row(before_raw * d >= thr, target)['iou'], after_iou=iou_row(after_raw * d >= thr, target)['iou'])
             for d, fb, fa in zip(SWEEP, lb[2], la[2])]
    return run, per_dose, sweep, dict(target=target, before=before_raw >= thr, after=after_raw >= thr, mask=mask, thr=thr,
                                      before_raw=before_raw, after_raw=after_raw)


def figures(out, name, run, sweep, a):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    bm = calculate_epe_map(a['target'], a['before']); am = calculate_epe_map(a['target'], a['after'])
    vmax = max(np.nanmax(bm) if np.isfinite(bm).any() else 0, np.nanmax(am) if np.isfinite(am).any() else 0, .01)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, d, t in zip(axs, [bm, am], ['Before optimization', 'After optimization']):
        im = ax.imshow(np.ma.masked_invalid(d), cmap='turbo', norm=Normalize(0, vmax), interpolation='nearest'); ax.set_title(t)
        ax.set_xlabel('X (pixel)'); ax.set_ylabel('Y (pixel)')
    fig.colorbar(im, ax=axs, label='Nearest-boundary distance (px)', shrink=.8)
    fig.savefig(out / f'{name}_epe_map.png', dpi=200, bbox_inches='tight'); plt.close(fig)
    d = np.array([r['dose'] for r in sweep])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(d, [r['before_iou'] for r in sweep], color='#8A94A6', label='Before')
    ax.plot(d, [r['after_iou'] for r in sweep], color='#2F6DB5', label='After')
    for lo, hi, c in ((run['el_before_lo'], run['el_before_hi'], '#8A94A6'), (run['el_after_lo'], run['el_after_hi'], '#2F6DB5')):
        if lo is not None: ax.axvspan(lo, hi, color=c, alpha=.12)
    ax.axvline(1.0, color='#1A2230', lw=.8, ls='--'); ax.set_xlabel('Relative dose'); ax.set_ylabel('IoU'); ax.legend(frameon=False)
    ax.set_title('IoU vs dose (shaded: topology kept and all CD within ±10%)', fontsize=10)
    fig.tight_layout(); fig.savefig(out / f'{name}_dose_latitude.png', dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True, help='maskstudio_jobs 또는 결과 폴더들이 있는 상위 폴더')
    ap.add_argument('--out', default='report_metrics')
    ap.add_argument('--maskstudio', default=str(HERE), help='MaskStudio 소스 폴더 (기본: 이 스크립트 위치)')
    args = ap.parse_args()
    load_modules(Path(args.maskstudio).expanduser())
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    folders = sorted({q.parent for q in Path(args.results).expanduser().rglob('summary.json')})
    import csv
    runs, doses, sweeps = [], [], []
    for p in folders:
        need = ['target.csv', 'initial_aerial_raw.csv', 'best_aerial_raw.csv', 'best_binary_mask.csv']
        if not all((p / n).exists() for n in need):
            print('건너뜀(필요 파일 없음):', p); continue
        try:
            run, pd_, sw, a = analyze(p)
        except Exception as e:
            print('실패:', p, e); continue
        runs.append(run); doses += pd_; sweeps += sw
        figures(out, run['folder'], run, sw, a)
        print(f"{run['folder']} | {run['pattern']} | {run['mode']} | worst IoU {run['worst_iou_before']:.4f}→{run['worst_iou_after']:.4f}"
              f" | mean EPE {run['nominal_before_mean_epe_px']}→{run['nominal_after_mean_epe_px']} | EL {run['el_before_pct']}%→{run['el_after_pct']}% | EL(1px) {run['el1px_before_pct']}%→{run['el1px_after_pct']}%"
              f" | 저장값 일치 {run['saved_metrics_match']}")
    for name, rows in (('runs_summary.csv', runs), ('per_dose_metrics.csv', doses), ('dose_sweep.csv', sweeps)):
        if rows:
            with (out / name).open('w', newline='', encoding='utf-8-sig') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'완료: 실험 {len(runs)}개 → {out.resolve()}')


if __name__ == '__main__':
    main()
