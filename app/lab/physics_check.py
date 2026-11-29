"""physics_check.py — 이론으로 답이 정해진 경우(known-answer)로 TorchLitho 광학 계산 자체를 확인

TorchLitho를 TorchLitho와 비교하는 대신, 회절 이론으로 결과를 미리 알 수 있는 상황을 만들어 맞는지 본다.

원리: 피치 p인 세로선(x 방향 반복)의 1차 회절광은 동공 좌표에서 λ/(p·NA)만큼 떨어져 있다.
      조명점 σx에 대해 0차와 ±1차 중 하나가 동공(|σ|≤1) 안에 같이 들어와야 명암(contrast)이 생긴다.
      → 조건: 어떤 조명점이라도 |σx| ≥ λ/(p·NA) − 1 이어야 명암이 생긴다.
      λ=193.368 nm, NA=1.35, 화소 9 nm (주기 80 화소 = 720 nm 이므로 80의 약수 피치만 사용)

  피치  8 px (72 nm): λ/(p·NA)−1 = 0.99  → 어떤 조명(σ ≤ 0.86)도 명암 0 이어야 함
  피치 10 px (90 nm): 0.59 → 환형(σx 최대 0.8)·dipole_x·quad는 명암 有, dipole_y(σx ≤ 0.8·sin15° ≈ 0.21)는 명암 0
  피치 16 px (144 nm): −0.005 → 모든 조명에서 명암 有
  가로선(y 방향 반복)은 dipole_x/dipole_y 기대가 서로 바뀐다 → 좌표·조명 방향 규약 확인

v2: 1차 실행에서 '명암 0이어야 할' 경우에도 전체 행 명암이 0.19 안팎으로 나와, 81 화소 격자의 경계 이음매(0열과 80열)
    때문인지 가리기 위해 판정을 '가운데 구간의 격자 주파수 성분'으로 바꾸고 각 행 광도 분포를 저장한다. 피치 27 px 추가.

실행: $PY lab/physics_check.py --root $ROOT --out report_physics
"""
from pathlib import Path
import argparse, sys, csv, math
import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB / 'exposure_ref'))
from engine import Engine      # noqa: E402
from core import PRESETS       # noqa: E402

LAM, NA, PX = 193.368, 1.35, 9.0


def lines(pitch, orient):
    x = np.arange(81)
    stripe = ((x % pitch) < pitch // 2).astype(np.float32)
    a = np.tile(stripe, (81, 1))                    # 세로선: 열(x) 방향으로 반복
    return a if orient == 'vertical' else a.T.copy()


def source_sigma_max(eng, p, axis):
    s = eng.source(p)                                # 열: X, Y, Value
    on = s[:, 2] > 0
    return float(np.abs(s[on, 0 if axis == 'x' else 1]).max())


def contrast(img, orient):
    prof = img[40, :] if orient == 'vertical' else img[:, 40]
    return float((prof.max() - prof.min()) / max(prof.max() + prof.min(), 1e-12)), float(prof.mean())


WIN = slice(24, 57)   # 경계(0, 80열)에서 24 px 이상 떨어진 가운데 구간


def lockin(img, orient, pitch):
    """가운데 구간에서 격자 주파수(1/pitch) 성분의 진폭 / 평균 광도. 경계 이음매 영향 배제."""
    prof = (img[40, :] if orient == 'vertical' else img[:, 40]).astype(np.float64)
    x = np.arange(81)[WIN]; y = prof[WIN]
    n = (len(x) // pitch) * pitch; x, y = x[:n], y[:n]      # 정수 주기만 사용
    z = np.sum((y - y.mean()) * np.exp(-2j * np.pi * x / pitch))
    return float(2 * abs(z) / n / max(y.mean(), 1e-12)), prof


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--out', default='report_physics')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    eng = Engine(Path(a.root).expanduser())
    rows, bad, profiles = [], 0, []
    for orient in ('vertical', 'horizontal'):
        axis = 'x' if orient == 'vertical' else 'y'
        for pitch in (8, 10, 16, 27):
            need = LAM / (pitch * PX * NA) - 1
            for p in PRESETS:
                smax = source_sigma_max(eng, p, axis)
                expect = smax >= need + 1e-9
                img = eng.simulate(lines(pitch, orient), p, 0.)
                c, mean = contrast(img, orient)
                m, prof = lockin(img, orient, pitch)
                cw = prof[WIN]; cc = float((cw.max() - cw.min()) / max(cw.max() + cw.min(), 1e-12))
                profiles.append([orient, pitch, p['id']] + [round(float(v), 6) for v in prof])
                # 판정은 격자 주파수 성분(m) 기준: 명암 기대 → m > 0.02, 명암 0 기대 → m < 0.005
                near = need > 0 and abs(smax - need) < 2 * (2 / 30)
                verdict = ('경계(판정 보류)' if near else 'OK' if ((m > 0.02) if expect else (m < 0.005)) else '불일치')
                bad += verdict == '불일치'
                rows.append(dict(orientation=orient, pitch_px=pitch, pitch_nm=pitch * PX, source=p['id'], required_sigma=round(need, 4),
                                 source_sigma_max_along_axis=round(smax, 4), expect_contrast=expect, contrast_fullrow=c, contrast_center=cc, grating_modulation=m, mean_intensity=mean, verdict=verdict))
                print(f"{orient:10s} 피치 {pitch:2d}px({pitch*PX:.0f} nm) | {p['id']:8s} | 필요 σ≥{need:+.3f}, 조명 σ최대 {smax:.3f} → 기대 {'有' if expect else '0 '} | 전체행 명암 {c:.3f} 가운데 {cc:.3f} 격자성분 {m:.2e} | {verdict}")
    with (out / 'physics_check.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (out / 'physics_profiles.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['orientation', 'pitch_px', 'source'] + [f'x{i}' for i in range(81)]); w.writerows(profiles)
    print(f'불일치 {bad}건 / {len(rows)}건 → 저장 {(out / "physics_check.csv").resolve()}')


if __name__ == '__main__':
    main()
