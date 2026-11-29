"""보완 1단계: 계산 영역 확장과 여백(guard band) 규칙.  결과: results/L_*.json, M_*.json

  L  domain_clear  : 화소 9 nm를 유지한 채 계산 영역을 81→121→161→201→241 px로 넓히고, 가운데 81×81(원래 패턴 영역)에서
                     투명 마스크 광도 편차를 측정 → 편차 ≤1%가 되는 최소 영역 = 여백 규칙
  M  domain_reeval : 저장된 실험 마스크 전부(35개)를 넓은 영역(기본 201 px) 가운데에 놓고 다시 계산해
                     (1) 원래 81 px 광도와의 차이  (2) 보정 전·후 IoU, 최저 노광량 IoU  (3) ILT 개선 결론이 유지되는지
                     임계값은 두 가지로 평가: 원래 저장 임계값 / 넓은 영역에서 같은 규칙(목표 광도 최대값×0.5)으로 다시 정한 값
실행(저장소 루트): <torchlitho python> app/validation/suite3.py [--only L,M] [--big 201]
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, sys, time, traceback
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from suite import model, aerial, iou, save, ROOT, OUT, PX

DOSES = (0.95, 1.0, 1.05)


def embed(a, n):
    out = np.zeros((n, n), np.float32); o = (n - 81) // 2
    out[o:o + 81, o:o + 81] = a; return out, o


def big_model(n):
    return model(n=n, period=(n - 1) * PX)        # 화소 9 nm 유지


def step_L():
    res = dict(cases=[])
    yy, xx = np.mgrid[0:81, 0:81]
    for n in (81, 121, 161, 201, 241):
        t0 = time.time(); m = big_model(n); c = aerial(m, np.ones((n, n)))
        o = (n - 81) // 2; core = c[o:o + 81, o:o + 81]
        inner = core[10:71, 10:71]                    # 패턴이 실제로 놓이는 영역(원래 가장자리에서 10 px 이상)
        res['cases'].append(dict(canvas_px=n, canvas_nm=(n - 1) * PX, core81_max_dev=float(np.abs(core - 1).max()), pattern_zone_max_dev=float(np.abs(inner - 1).max()),
                                 center=float(c[n // 2, n // 2]), seconds=time.time() - t0))
        print(f'[L] {n} px ({(n - 1) * PX:.0f} nm): 원래 81×81 영역 최대 편차 {np.abs(core - 1).max():.4f} · 패턴 영역 {np.abs(inner - 1).max():.4f} · {time.time() - t0:.1f}s', flush=True)
    ok = [c for c in res['cases'] if c['core81_max_dev'] <= 0.01]
    res['guard_rule'] = dict(min_canvas_px_for_1pct=ok[0]['canvas_px'] if ok else None,
                             margin_px=((ok[0]['canvas_px'] - 81) // 2 + 0) if ok else None,
                             note='원래 81×81 영역 어디서나 투명 마스크 광도 편차 ≤1%가 되는 최소 계산 영역과, 그때 패턴 영역 바깥에 두는 여백(px)')
    save('L_domain_clear', res)


def step_M(big):
    import batch_metrics as bm
    sys.path.insert(0, str(HERE.parent)); bm.load_modules(HERE.parent)
    m81, mb = big_model(81), big_model(big)
    rows = []
    for d in sorted((ROOT / 'maskstudio_jobs').glob('job_batch_*/result')):
        s = json.loads((d / 'summary.json').read_text(encoding='utf-8-sig'))
        if s.get('mode') not in ('optimize', 'edge'):
            continue
        t = np.loadtxt(d / 'target.csv', delimiter=',') > .5; mk = np.loadtxt(d / 'best_binary_mask.csv', delimiter=',') > .5
        thr0 = float(s['fixed_resist_threshold'])
        tb, o = embed(t, big); sl = (slice(o, o + 81), slice(o, o + 81))
        a81 = {k: aerial(m81, v.astype(np.float32)) for k, v in (('before', t), ('after', mk))}
        ab = {k: aerial(mb, embed(v, big)[0])[sl] for k, v in (('before', t), ('after', mk))}
        thr_big = 0.5 * float(ab['before'].max())
        r = dict(job=d.parent.name, pattern=bm.pattern_name(t), mode=s['mode'], thr_saved=thr0, thr_big_rule=thr_big,
                 max_rel_change_before=float(np.abs(ab['before'] - a81['before']).max() / a81['before'].max()),
                 max_rel_change_after=float(np.abs(ab['after'] - a81['after']).max() / a81['after'].max()))
        for tag, thr in (('saved', thr0), ('rule', thr_big)):
            for state in ('before', 'after'):
                for src, A in (('81', a81[state]), ('big', ab[state])):
                    if tag == 'rule' and src == '81':
                        continue
                    ious = [iou(A * dd >= thr, t) for dd in DOSES]
                    r[f'{state}_{src}_{tag}_nominal'] = ious[1]; r[f'{state}_{src}_{tag}_worst'] = min(ious)
        r['gain_81'] = r['after_81_saved_worst'] - r['before_81_saved_worst']
        r['gain_big_saved'] = r['after_big_saved_worst'] - r['before_big_saved_worst']
        r['gain_big_rule'] = r['after_big_rule_worst'] - r['before_big_rule_worst']
        r['conclusion_kept'] = (r['gain_81'] > 0) == (r['gain_big_rule'] > 0)
        rows.append(r)
        print(f"[M] {r['job'][24:]:42s} 광도 변화 전 {r['max_rel_change_before']:.3f}/후 {r['max_rel_change_after']:.3f} · 최저 IoU 개선 81px {r['gain_81']:+.3f} → 넓은 영역 {r['gain_big_rule']:+.3f} ({'유지' if r['conclusion_kept'] else '뒤집힘'})", flush=True)
    opt = [r for r in rows if r['mode'] == 'optimize']; edg = [r for r in rows if r['mode'] == 'edge']
    res = dict(big_canvas_px=big, rows=rows, summary=dict(
        n=len(rows), conclusion_kept=sum(r['conclusion_kept'] for r in rows),
        ilt_gain_81_mean=float(np.mean([r['gain_81'] for r in opt])), ilt_gain_big_mean=float(np.mean([r['gain_big_rule'] for r in opt])),
        edge_gain_81_mean=float(np.mean([r['gain_81'] for r in edg])), edge_gain_big_mean=float(np.mean([r['gain_big_rule'] for r in edg])),
        max_intensity_change=float(max(max(r['max_rel_change_before'], r['max_rel_change_after']) for r in rows))),
        note='넓은 영역 = 같은 9 nm 화소로 계산 영역만 확장(패턴 주변은 차광). IoU는 원래 81×81 영역에서 계산. ILT 마스크는 81 px 모델에서 최적화된 것을 그대로 사용(재최적화 아님).')
    print('[M] 요약', json.dumps(res['summary'], ensure_ascii=False), flush=True)
    save('M_domain_reeval', res)


def step_N(big=161, iters=60):
    """M에서 ILT 개선이 줄어든 원인 확인: 넓은 영역(161 px, 여백 40 px)에서 ILT를 '다시 최적화'해 비교.
    worker.py와 같은 손실·설정(노광량 0.95/1/1.05 강건 MSE, 온도 0.03, 이진 0.001, TV 1e-4, Adam 0.1, 기울기 노름 5, 5회마다 임계값 0.4~0.6 후보, 초기 마스크 포함, 최저 노광량 IoU 우선)."""
    import torch
    torch.manual_seed(0)
    mb = big_model(big); res = dict(canvas_px=big, iters=iters, rows=[])
    def sim(Mt):
        mb.Receipe.Focus = 0; mb.Receipe.FocusRange = torch.tensor([0.])
        mb.Mask.Feature = Mt
        r = mb.CalculateAerialImage().Intensity
        if torch.is_complex(r): r = r.real
        return r.float().squeeze()
    for name in ('dense_squares', 'cross', 'line_space', 'l_corner', 'separated_squares'):
        d = sorted((ROOT / 'maskstudio_jobs').glob(f'job_batch_*_{name}_optimize_60_tv0.0001/result'))[0]
        t81 = np.loadtxt(d / 'target.csv', delimiter=',') > .5
        T, o = embed(t81, big); Tt = torch.from_numpy(T)
        with torch.no_grad():
            thr = 0.5 * float(sim(Tt).max())
        def score(Mb):
            with torch.no_grad():
                a = sim(torch.from_numpy(Mb.astype(np.float32))).numpy()
            ious = [iou(a * dd >= thr, T > .5) for dd in DOSES]
            return (min(ious), ious[1])
        best = (score(T > .5), 'initial', T > .5); t0 = time.time()
        Z = torch.logit(Tt * 0.7 + 0.15).clone().requires_grad_(True); opt = torch.optim.Adam([Z], lr=0.1)
        for it in range(iters + 1):
            M = torch.sigmoid(Z)
            if it % 5 == 0 or it == iters:
                Mn = M.detach().numpy()
                for th in (0.4, 0.45, 0.5, 0.55, 0.6):
                    sc = score(Mn >= th)
                    if sc > best[0]: best = (sc, f'iter_{it}_t_{th}', Mn >= th)
            if it == iters: break
            a = sim(M)
            loss = torch.stack([torch.nn.functional.mse_loss(torch.sigmoid((a * dd - thr) / 0.03), Tt) for dd in DOSES]).mean() \
                + 0.001 * (M * (1 - M)).mean() + 0.0001 * ((M[1:] - M[:-1]).abs().mean() + (M[:, 1:] - M[:, :-1]).abs().mean())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([Z], 5.0); opt.step()
        b = score(T > .5)
        # 81 px에서 최적화한 기존 마스크를 넓은 영역에 넣었을 때 (M 단계와 같은 조건)
        old = score(embed(np.loadtxt(d / 'best_binary_mask.csv', delimiter=',') > .5, big)[0] > .5)
        row = dict(pattern=name, before_worst=b[0], old_mask_worst=old[0], reopt_worst=best[0][0], reopt_nominal=best[0][1], candidate=best[1],
                   gain_old_mask=old[0] - b[0], gain_reopt=best[0][0] - b[0], seconds=time.time() - t0,
                   mask_pixels_outside_core=int(best[2].sum() - best[2][o:o + 81, o:o + 81].sum()))
        res['rows'].append(row)
        np.savetxt(OUT / f'N_reopt_mask_{name}.csv', best[2].astype(np.uint8), fmt='%d', delimiter=',')
        print(f"[N] {name}: 보정 전 {b[0]:.3f} · 기존(81 px) 마스크 {old[0]:.3f} · 넓은 영역 재최적화 {best[0][0]:.3f} ({best[1]}, {time.time() - t0:.0f}s)", flush=True)
    res['note'] = '넓은 영역(161 px = 1440 nm, 원래 패턴 영역 바깥 여백 40 px)에서 같은 규칙의 임계값으로 재최적화. 최저 노광량 IoU는 노광량 0.95/1.00/1.05 중 최저, 전체 계산 영역 기준.'
    save('N_domain_reopt', res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default='L,M,N'); ap.add_argument('--big', type=int, default=201); ap.add_argument('--force', action='store_true')
    a = ap.parse_args(); OUT.mkdir(exist_ok=True)
    names = dict(L='L_domain_clear', M='M_domain_reeval', N='N_domain_reopt'); log = []
    for s in a.only.split(','):
        if (OUT / f'{names[s]}.json').exists() and not a.force:
            print(f'[{names[s]}] 이미 있음 → 건너뜀'); continue
        t0 = time.time()
        try:
            dict(L=step_L, M=lambda: step_M(a.big), N=step_N)[s](); log.append(dict(step=names[s], ok=True, seconds=time.time() - t0))
        except Exception as e:
            log.append(dict(step=names[s], ok=False, error=repr(e), traceback=traceback.format_exc())); print(f'[{names[s]}] 실패: {e!r}', flush=True)
    prev = json.loads((OUT / '_run_log.json').read_text()) if (OUT / '_run_log.json').exists() else []
    (OUT / '_run_log.json').write_text(json.dumps(prev + [dict(utc=datetime.now(timezone.utc).isoformat(), runs=log)], ensure_ascii=False, indent=1), encoding='utf-8')
    print('완료:', [(x['step'], x['ok']) for x in log])
