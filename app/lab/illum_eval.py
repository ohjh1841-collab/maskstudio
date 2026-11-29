"""illum_eval.py — 마스크를 고정한 채 조명 6종에서 다시 계산해 같은 기준으로 평가 (A·B·C 비교의 간이판)

  A: 보정 전(목표 그대로) + 기준 환형 조명
  B: 보정 전 + 다른 조명 5종            → "조명만 바꾸면 얼마나 좋아지나"
  C: 환형에서 최적화한 ILT/경계 보정 마스크 + 같은 조명 6종 → "보정 + 조명 조합"
  (조명마다 마스크를 다시 최적화하는 D, 복잡도 제약 E는 이 스크립트 범위 밖)

공정성 장치
  - 임계값 규칙은 MaskStudio와 같음: 조명별로 '목표를 마스크로 쓴 광도 최대값 × 0.5'. (임계값을 바꾸는 것 = 노광량을 바꾸는 것)
  - 그 규칙이 특정 조합에 불리할 수 있으므로, 노광량 0.50~1.50 중 가장 좋은 IoU(best-dose)도 함께 기록
  - 6종 결과를 모두 기록 (가장 좋은 조명 하나만 골라 보고하지 않음)
  - 시작 전 검증: 환형 조명·초점 0에서 저장된 광도(initial/best_aerial_raw.csv)를 재현하지 못하면 중단

실행 (MaskStudio v10 폴더에서):
  $PY lab/illum_eval.py --root $ROOT --results $JOBS --out report_illum
기존 파일·결과 폴더는 수정하지 않음.
"""
from pathlib import Path
import argparse, json, sys, csv, time
import numpy as np

LAB = Path(__file__).resolve().parent
MS = LAB.parent
sys.path.insert(0, str(LAB / 'exposure_ref'))
from engine import Engine            # noqa: E402  (exposure_ref 먼저 불러 이름 충돌 방지)
from core import PRESETS             # noqa: E402
sys.path.insert(0, str(MS))
import batch_metrics as bm           # noqa: E402

FOCUS = [-40.0, 0.0, 40.0]           # Exposure Studio 탐색 초점과 동일
DOSES = [0.95, 1.0, 1.05]
BIG = np.round(np.arange(0.50, 1.5001, 0.01), 2)


def iou(raw, thr, d, t):
    return bm.iou_row(raw * d >= thr, t)['iou']


def evaluate(target, raws, thr, gs):
    """raws: {focus: aerial}. 임계값 thr, 노광량 1.00 기준."""
    r0 = raws[0.0]
    worst = min(iou(raws[f], thr, d, target) for f in FOCUS for d in DOSES)
    lo, hi, _ = bm.latitude(target, r0, thr, gs)
    lo1, hi1, _ = bm.latitude(target, r0, thr, gs, tol_px=1, no_extra=True)
    bd = max(BIG, key=lambda d: iou(r0, thr, d, target))
    out = r0 >= thr
    top = bm.topology(target.astype(np.uint8), out.astype(np.uint8))
    return dict(nominal_iou=iou(r0, thr, 1.0, target), worst_iou_dose_focus=worst,
                el_pct=None if lo is None else round((hi - lo) * 100, 2),
                el1px_pct=None if lo1 is None else round((hi1 - lo1) * 100, 2),
                best_dose=float(bd), best_dose_iou=iou(r0, thr, bd, target), best_dose_at_edge=bool(bd in (BIG[0], BIG[-1])),
                topology_ok=not (top['split_components'] or top['merged_components'] or top['lost_components']),
                extra_islands=len(top['extra_components']) if isinstance(top['extra_components'], (list, tuple)) else int(top['extra_components']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--results', required=True)
    ap.add_argument('--out', default='report_illum'); ap.add_argument('--match', default='job_batch')
    a = ap.parse_args()
    bm.load_modules(MS)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    eng = Engine(Path(a.root).expanduser())
    folders = sorted({q.parent for q in Path(a.results).expanduser().rglob('summary.json') if a.match in str(q)})
    jobs = []
    for p in folders:
        s = json.loads((p / 'summary.json').read_text(encoding='utf-8-sig'))
        if s.get('mode') not in ('optimize', 'edge'):
            continue
        st = json.loads((p / 'settings.json').read_text(encoding='utf-8-sig'))
        if st.get('optics', {}).get('source', 'annular') != 'annular':
            continue                  # 환형에서 만든 마스크만 대상
        t = np.loadtxt(p / 'target.csv', delimiter=',') > .5
        m = np.loadtxt(p / 'best_binary_mask.csv', delimiter=',') > .5
        jobs.append(dict(p=p, name=p.parent.name, mode=s['mode'], t=t, m=m, pat=bm.pattern_name(t),
                         iters=st.get('config', {}).get('iterations'), tv=st.get('config', {}).get('tv_weight'),
                         saved_b=np.loadtxt(p / 'initial_aerial_raw.csv', delimiter=','), saved_a=np.loadtxt(p / 'best_aerial_raw.csv', delimiter=',')))
    print(f'대상 실험 {len(jobs)}개, 조명 {len(PRESETS)}종, 초점 {FOCUS}')
    # 검증
    ann = next(x for x in PRESETS if x['id'] == 'annular')
    for j in jobs[:3]:
        db = np.abs(eng.simulate(j['t'].astype(float), ann, 0.) - j['saved_b']).max()
        da = np.abs(eng.simulate(j['m'].astype(float), ann, 0.) - j['saved_a']).max()
        print(f"검증 {j['name'][:60]}: 보정 전 {db:.2e}, 보정 후 {da:.2e}")
        if max(db, da) > 1e-5:
            raise SystemExit('저장된 광도를 재현하지 못했습니다. 중단합니다.')
    cache, rows, t0 = {}, [], time.time()

    def aerials(mask, src):
        key = (mask.tobytes(), src['id'])
        if key not in cache:
            cache[key] = {f: eng.simulate(mask.astype(float), src, f) for f in FOCUS}
        return cache[key]

    for j in jobs:
        gs = bm.gauges(j['t'])
        for src in PRESETS:
            rb = aerials(j['t'], src)
            thr = float(rb[0.0].max()) * 0.5          # 조명별 임계값 규칙 (MaskStudio와 동일)
            for state, mask in (('before', j['t']), ('after', j['m'])):
                ra = rb if state == 'before' else aerials(j['m'], src)
                r = dict(folder=j['name'], pattern=j['pat'], mode=j['mode'], iterations=j['iters'], tv_weight=j['tv'],
                         source=src['id'], state=state, threshold=thr, **evaluate(j['t'], ra, thr, gs))
                rows.append(r)
        sub = [r for r in rows if r['folder'] == j['name']]
        line = ' | '.join(f"{s}: {next(r['worst_iou_dose_focus'] for r in sub if r['source']==s and r['state']=='before'):.3f}/"
                          f"{next(r['worst_iou_dose_focus'] for r in sub if r['source']==s and r['state']=='after'):.3f}" for s in [x['id'] for x in PRESETS])
        print(f"{j['pat']:8s} {j['mode']:8s} it{j['iters']} tv{j['tv']} | worst IoU 전/후 → {line}  ({time.time()-t0:.0f}s)")
    with (out / 'illum_eval.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    figure(out, rows)
    print('저장:', (out / 'illum_eval.csv').resolve(), f'시뮬레이션 {len(cache) * len(FOCUS)}회')


def figure(out, rows):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ls = [r for r in rows if str(r['pattern']).startswith('ls_p') and r['mode'] == 'optimize']
    if not ls:
        return
    pitches = sorted({int(r['pattern'][4:]) for r in ls})
    k1 = [p * 9 / 2 * 1.35 / 193.368 for p in pitches]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, state, title in zip(axs, ('before', 'after'), ('Target as mask (no correction)', 'ILT mask (optimized under annular)')):
        for src in [x['id'] for x in PRESETS]:
            y = [next(r['worst_iou_dose_focus'] for r in ls if r['pattern'] == f'ls_p{p}' and r['source'] == src and r['state'] == state) for p in pitches]
            ax.plot(k1, y, marker='o', label=src, lw=2.2 if src == 'annular' else 1.3)
        ax.set_xlabel('k1 = half-pitch x NA / wavelength'); ax.set_title(title); ax.grid(alpha=.3)
    axs[0].set_ylabel('Worst IoU (dose ±5%, focus ±40 nm)'); axs[1].legend(fontsize=8, frameon=False)
    fig.savefig(out / 'illum_k1.png', dpi=200, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
