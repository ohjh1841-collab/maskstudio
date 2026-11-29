"""ICCAD 2013 마스크 최적화 벤치마크 (v12 4단계).

같은 리소그래피 모델(OpenILT lithosimple: ICCAD13 커널 24개, 노광량 0.98/1.00/1.02, 초점/디포커스 코너)과
같은 평가 코드(OpenILT evaluation: L2, PVBand, EPE)로 세 방법을 비교한다.
  none        : 보정 없음 (목표 = 마스크)
  simpleilt   : OpenILT SimpleILT 기본 설정 (simpleilt512: SGD 0.5, 20회) — 로컬 재현 기준선
  maskstudio  : MaskStudio 방식 = 같은 매개변수화·같은 손실(세 코너 합) + Adam + '최악 코너 우선' 후보 선택(5회마다 이진화 임계값 0.4~0.6, 초기 마스크 포함)
                20회(계산량 맞춤)와 60회 두 가지
최적화는 512×512(4 nm/px), 평가는 OpenILT와 같이 2048×2048(1 nm/px)로 확대해서 수행 (OpenILT parallel() 모드와 같은 방식).
결과: results/<클립>.json (클립마다 바로 저장 → 중단돼도 이어서 실행), results/summary.json
OpenILT 원본은 수정하지 않는다 (third_party/OpenILT, MIT).
"""
from pathlib import Path
import json, os, sys, time, types
import numpy as np

HERE = Path(__file__).resolve().parent
OIL = HERE.parents[1] / 'third_party' / 'OpenILT'
OUT = HERE / 'results'
os.chdir(OIL); sys.path.insert(0, str(OIL))
sys.modules.setdefault('adabox', types.SimpleNamespace(proc=None, tools=None))   # shot 계산(adaptive-boxes)은 쓰지 않음

import torch, torch.nn.functional as F
from pycommon.settings import REALTYPE, DEVICE
import pycommon.glp as glp
import pylitho.simple as lithosim
import pyilt.initializer as initializer
import pyilt.evaluation as evaluation
from pyilt.simpleilt import SimpleCfg, SimpleILT

SCALE = 4
LITHO = lithosim.LithoSim('./config/lithosimple.txt')
CFG = SimpleCfg('./config/simpleilt512.txt')


def binary_corners(mask_bin):
    with torch.no_grad():
        nom, mx, mn = LITHO(mask_bin)
    return [(p >= 0.5).float() for p in (nom, mx, mn)]


def maskstudio_solve(target, params, iters, lr=0.1, every=5, thresholds=(0.4, 0.45, 0.5, 0.55, 0.6)):
    filt = torch.zeros_like(target); c = CFG
    filt[c['OffsetX']:c['OffsetX'] + c['ILTSizeX'], c['OffsetY']:c['OffsetY'] + c['ILTSizeY']] = 1
    backup = params.clone(); p = params.clone().requires_grad_(True); opt = torch.optim.Adam([p], lr=lr)
    def mask_of(q):
        return torch.sigmoid(c['SigmoidSteepness'] * q) * filt + torch.sigmoid(c['SigmoidSteepness'] * backup) * (1 - filt)
    def score(mb):
        l2 = [float(((b - target) ** 2).sum()) for b in binary_corners(mb)]
        return (max(l2), l2[0])                                  # 최악 코너 L2 우선, 다음 정상 L2
    best = (score(target.clone()), target.clone(), 'initial')   # 초기(목표) 마스크도 후보
    cands = 1
    for it in range(iters + 1):
        m = mask_of(p)
        if it % every == 0 or it == iters:
            with torch.no_grad():
                for th in thresholds:
                    mb = (m >= th).float(); s = score(mb); cands += 1
                    if s < best[0]:
                        best = (s, mb.clone(), f'iter_{it}_t_{th}')
        if it == iters:
            break
        nom, mx, mn = LITHO(m)
        loss = F.mse_loss(nom, target, reduction='sum') + F.mse_loss(mx, target, reduction='sum') + F.mse_loss(mn, target, reduction='sum')
        opt.zero_grad(); loss.backward(); opt.step()
    return best[1], dict(candidate=best[2], candidates=cands, worst_corner_l2_512=best[0][0], nominal_l2_512=best[0][1])


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    rows = []
    for idx in range(1, 11):
        f = OUT / f'M1_test{idx}.json'
        if f.exists():
            rows.append(json.loads(f.read_text())); print(f'[test{idx}] 이미 있음 → 건너뜀', flush=True); continue
        d = glp.Design(f'./benchmark/ICCAD2013/M1_test{idx}.glp', down=SCALE)
        d.center(CFG['TileSizeX'], CFG['TileSizeY'], CFG['OffsetX'], CFG['OffsetY'])
        target, params = initializer.PixelInit().run(d, CFG['TileSizeX'], CFG['TileSizeY'], CFG['OffsetX'], CFG['OffsetY'])
        ref = glp.Design(f'./benchmark/ICCAD2013/M1_test{idx}.glp', down=1)
        ref.center(CFG['TileSizeX'] * SCALE, CFG['TileSizeY'] * SCALE, CFG['OffsetX'] * SCALE, CFG['OffsetY'] * SCALE)
        t2048, _ = initializer.PixelInit().run(ref, CFG['TileSizeX'] * SCALE, CFG['TileSizeY'] * SCALE, CFG['OffsetX'] * SCALE, CFG['OffsetY'] * SCALE)
        rec = dict(testcase=idx, target_pixels_2048=int(t2048.sum().item()), methods={})
        def ev(name, mask, t0, extra=None):
            l2, pvb, epe, _ = evaluation.evaluate(mask.clone(), t2048, LITHO, scale=SCALE, shots=False)
            rec['methods'][name] = dict(L2=l2, PVBand=pvb, EPE=epe, seconds=time.time() - t0, **(extra or {}))
            print(f"[test{idx}] {name:16s} L2 {l2:8.0f} · PVBand {pvb:8.0f} · EPE {epe:3.0f} · {time.time() - t0:6.1f}s", flush=True)
        t0 = time.time(); ev('none', target.clone(), t0)
        t0 = time.time(); _, _, _, mk = SimpleILT(CFG, LITHO).solve(target.clone(), params.clone()); ev('simpleilt_20', mk, t0)
        for n in (20, 60):
            t0 = time.time(); mk, info = maskstudio_solve(target.clone(), params.clone(), n); ev(f'maskstudio_{n}', mk, t0, info)
        f.write_text(json.dumps(rec, indent=1)); rows.append(rec)
    names = list(rows[0]['methods'])
    summ = {n: dict(L2=float(np.mean([r['methods'][n]['L2'] for r in rows])), PVBand=float(np.mean([r['methods'][n]['PVBand'] for r in rows])),
                    EPE=float(np.mean([r['methods'][n]['EPE'] for r in rows])), seconds=float(np.mean([r['methods'][n]['seconds'] for r in rows]))) for n in names}
    wins = {n: sum(r['methods'][n]['L2'] + r['methods'][n]['PVBand'] < r['methods']['simpleilt_20']['L2'] + r['methods']['simpleilt_20']['PVBand'] for r in rows) for n in names}
    (OUT / 'summary.json').write_text(json.dumps(dict(average=summ, wins_vs_simpleilt_L2plusPVB=wins, device=str(DEVICE), torch=torch.__version__,
                                                      setting='opt 512x512 (4nm/px), eval 2048x2048, OpenILT lithosimple + evaluation.Basic/EPEChecker',
                                                      published_reference='NVIDIA arXiv 2411.07311 Table 4 (ICCAD13 평균, GPU·다른 설정): A2-ILT MSE 36622/PV 50157, MultiILT ref 27174/39873 — 직접 비교용 아님(설정 다름)'), indent=1))
    for n in names:
        print(f"[평균] {n:16s} L2 {summ[n]['L2']:8.0f} · PVBand {summ[n]['PVBand']:8.0f} · EPE {summ[n]['EPE']:.1f} · {summ[n]['seconds']:.1f}s · SimpleILT보다 L2+PVB 좋음 {wins[n]}/10")


if __name__ == '__main__':
    main()
