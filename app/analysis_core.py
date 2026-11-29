import numpy as np

PATTERNS = ['비대칭 F자 · 좌표 확인', '십자형', '선·공간', 'L자 코너', '분리 사각형', '밀집 사각형']

def make_pattern(name):
    a = np.zeros((81, 81), dtype=np.uint8)
    if name == '비대칭 F자 · 좌표 확인':
        a[16:65,18:29] = 1
        a[16:27,18:61] = 1
        a[36:47,18:49] = 1
    elif name == '십자형':
        a[15:66, 35:46] = 1
        a[35:46, 15:66] = 1
    elif name == '선·공간':
        for x in (17, 35, 53): a[15:66, x:x+11] = 1
    elif name == 'L자 코너':
        a[18:64, 20:31] = 1
        a[53:64, 20:64] = 1
    elif name == '분리 사각형':
        a[27:54, 12:33] = 1
        a[27:54, 48:69] = 1
    elif name == '밀집 사각형':
        for y in (13, 34, 55):
            for x in (13, 34, 55): a[y:y+13, x:x+13] = 1
    else: raise ValueError('알 수 없는 패턴: ' + name)
    return a

def audit_arrays(target, mask, printed, aerial, threshold):
    arrays = [np.asarray(x) for x in (target, mask, printed, aerial)]
    if any(x.ndim != 2 or x.shape != arrays[0].shape for x in arrays):
        raise ValueError('목표·마스크·출력·광학 이미지의 2차원 크기가 일치하지 않습니다.')
    if any(not np.isfinite(x).all() for x in arrays):
        raise ValueError('저장 배열에 NaN 또는 Inf가 있습니다.')
    if any(not np.isin(x, [0, 1]).all() for x in arrays[:3]):
        raise ValueError('목표·이진 마스크·출력 파일은 0 또는 1이어야 합니다.')
    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('출력 고정 임계값은 유한한 양수여야 합니다.')
    target, mask, printed, aerial = arrays
    pred = aerial >= threshold
    truth = target > .5
    union = int((pred | truth).sum())
    return {'iou': int((pred & truth).sum()) / max(1, union),
            'missing': int((truth & ~pred).sum()),
            'extra': int((pred & ~truth).sum()),
            'saved_output_mismatch': int((pred != (printed > .5)).sum()),
            'mask_changed_pixels': int(((mask > .5) != truth).sum())}
