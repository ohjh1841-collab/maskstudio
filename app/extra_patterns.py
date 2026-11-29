"""MaskStudio 추가 실험용 패턴 (기존 analysis_core.py는 수정하지 않음)

모든 패턴: 81x81, 1 = 목표 패턴, 계산 영역 가장자리에서 최소 9 px 이상 떨어짐.
1 px ≈ 9 nm (720 nm 영역 / 81 표본, 웨이퍼 환산 근사).
"""
import numpy as np

PX_NM = 9.0
WAVELENGTH, NA = 193.368, 1.35


def line_end():
    """Line-end: 선폭 9 px(≈81 nm), 피치 18 px 가로선 3줄, 각 줄 가운데 끝-끝 간격 9 px."""
    a = np.zeros((81, 81), np.uint8)
    for y in (18, 36, 54):
        a[y:y + 9, 12:36] = 1
        a[y:y + 9, 45:69] = 1
    return a


def complex_layout():
    """복합 패턴: T자 연결 + 콘택 2개 + 꺾인(jog) 선. 선폭 9 px, 최소 간격 9 px."""
    a = np.zeros((81, 81), np.uint8)
    a[12:69, 12:21] = 1      # 세로선
    a[12:21, 12:50] = 1      # 위쪽 가로선 (T/L 연결)
    a[32:41, 32:41] = 1      # 콘택 1
    a[32:41, 50:59] = 1      # 콘택 2
    a[56:65, 30:62] = 1      # 아래 가로선
    a[47:65, 62:71] = 1      # 꺾인 부분 (jog)
    return a


def line_space(pitch):
    """선·공간 피치 스윕: 선폭 = pitch // 2, 선 길이 51 px(행 15~65), 가운데 정렬."""
    w = pitch // 2
    n = max(3, int(round(50 / pitch)))
    span = (n - 1) * pitch + w
    x0 = (81 - span) // 2
    a = np.zeros((81, 81), np.uint8)
    for i in range(n):
        a[15:66, x0 + i * pitch: x0 + i * pitch + w] = 1
    return a


def k1(pitch_px):
    return (pitch_px * PX_NM / 2) * NA / WAVELENGTH


PITCHES = [12, 14, 16, 18, 20, 24]

EXTRA = {'line_end': line_end, 'complex': complex_layout}
EXTRA.update({f'ls_p{p}': (lambda p=p: line_space(p)) for p in PITCHES})


def make_extra(name):
    return EXTRA[name]()


def save_png(name, path):
    from PIL import Image
    Image.fromarray(make_extra(name) * 255).save(path)


if __name__ == '__main__':
    for n in EXTRA:
        a = make_extra(n)
        edge = int(a[:9].sum() + a[-9:].sum() + a[:, :9].sum() + a[:, -9:].sum())
        extra = ''
        if n.startswith('ls_p'):
            p = int(n[4:]); extra = f' | 피치 {p} px ≈ {p * PX_NM:.0f} nm, 선폭 {p // 2} px, k1 ≈ {k1(p):.2f}'
        print(f'{n}: 흰색 {int(a.sum())} px, 가장자리 9 px 안쪽 침범 {edge}{extra}')
