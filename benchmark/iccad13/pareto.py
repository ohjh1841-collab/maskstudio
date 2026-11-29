"""보완 3단계: 정확도(L2)–강건성(PVBand) 균형 곡선. 결과: results/pareto.json (클립마다 바로 저장, 이어서 실행 가능)

같은 모델·평가(OpenILT)에서, 공정 코너(최대/최소) 항의 가중치 w를 바꾸며 두 방법의 곡선을 그린다.
  SimpleILT  : 원저자 손실 L2nom + w·(L2max + L2min), SGD 0.5, 60회 (w=1이 원래 설정)
  MaskStudio : 같은 손실 + Adam(학습률 0.3→0.03 코사인 감소) + 최악 코너 우선 후보 선택, 60회
             (20회에서 진 원인이 학습률 0.1의 느린 수렴이었으므로 학습률을 올리고 감소 스케줄을 둠)
"""
import json, math, time
import torch, torch.nn.functional as F
import run as R
import pycommon.glp as glp
import pyilt.initializer as initializer
import pyilt.evaluation as evaluation
from pyilt.simpleilt import SimpleCfg, SimpleILT

WEIGHTS = [0.0, 0.5, 1.0, 2.0, 4.0]
ITERS = 60


def ms_solve(target, params, w, iters=ITERS):
    c = R.CFG; filt = torch.zeros_like(target)
    filt[c['OffsetX']:c['OffsetX'] + c['ILTSizeX'], c['OffsetY']:c['OffsetY'] + c['ILTSizeY']] = 1
    backup = params.clone(); p = params.clone().requires_grad_(True); opt = torch.optim.Adam([p], lr=0.3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.03)
    mask_of = lambda q: torch.sigmoid(c['SigmoidSteepness'] * q) * filt + torch.sigmoid(c['SigmoidSteepness'] * backup) * (1 - filt)
    def score(mb):
        l2 = [float(((b - target) ** 2).sum()) for b in R.binary_corners(mb)]
        return (l2[0] + w * (l2[1] + l2[2]), l2[0])               # 같은 가중치로 후보 선택
    best = (score(target.clone()), target.clone())
    for it in range(iters + 1):
        m = mask_of(p)
        if it % 5 == 0 or it == iters:
            with torch.no_grad():
                for th in (0.4, 0.45, 0.5, 0.55, 0.6):
                    mb = (m >= th).float(); s = score(mb)
                    if s < best[0]: best = (s, mb.clone())
        if it == iters: break
        nom, mx, mn = R.LITHO(m)
        loss = F.mse_loss(nom, target, reduction='sum') + w * (F.mse_loss(mx, target, reduction='sum') + F.mse_loss(mn, target, reduction='sum'))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return best[1]


def main():
    out = R.OUT / 'pareto.json'
    data = json.loads(out.read_text()) if out.exists() else {}
    for idx in range(1, 11):
        d = glp.Design(f'./benchmark/ICCAD2013/M1_test{idx}.glp', down=R.SCALE); d.center(512, 512, 128, 128)
        target, params = initializer.PixelInit().run(d, 512, 512, 128, 128)
        ref = glp.Design(f'./benchmark/ICCAD2013/M1_test{idx}.glp', down=1); ref.center(2048, 2048, 512, 512)
        t2048, _ = initializer.PixelInit().run(ref, 2048, 2048, 512, 512)
        for w in WEIGHTS:
            for meth in ('simpleilt', 'maskstudio'):
                key = f'{idx}|{meth}|{w}'
                if key in data: continue
                t0 = time.time()
                if meth == 'simpleilt':
                    cfg = SimpleCfg('./config/simpleilt512.txt'); cfg._config['Iterations'] = ITERS; cfg._config['WeightPVBL2'] = w
                    _, _, _, mk = SimpleILT(cfg, R.LITHO).solve(target.clone(), params.clone())
                else:
                    mk = ms_solve(target.clone(), params.clone(), w)
                l2, pvb, epe, _ = evaluation.evaluate(mk.clone(), t2048, R.LITHO, scale=R.SCALE, shots=False)
                data[key] = dict(testcase=idx, method=meth, weight=w, L2=l2, PVBand=pvb, EPE=epe, seconds=time.time() - t0)
                out.write_text(json.dumps(data, indent=1))
                print(f'[pareto] test{idx} {meth:10s} w={w}: L2 {l2:.0f} · PVBand {pvb:.0f} · EPE {epe:.0f} · {time.time() - t0:.0f}s', flush=True)
    import numpy as np
    summ = {}
    for meth in ('simpleilt', 'maskstudio'):
        for w in WEIGHTS:
            rs = [v for v in data.values() if v['method'] == meth and v['weight'] == w]
            summ[f'{meth}|{w}'] = dict(L2=float(np.mean([r['L2'] for r in rs])), PVBand=float(np.mean([r['PVBand'] for r in rs])), EPE=float(np.mean([r['EPE'] for r in rs])))
    (R.OUT / 'pareto_summary.json').write_text(json.dumps(summ, indent=1))
    for k, v in summ.items():
        print(f"[pareto 평균] {k:16s} L2 {v['L2']:.0f} · PVBand {v['PVBand']:.0f} · EPE {v['EPE']:.1f}")


if __name__ == '__main__':
    main()
