
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def validate_patterns(target, printed):
    t = np.asarray(target)
    p = np.asarray(printed)

    if t.ndim != 2 or p.ndim != 2 or t.shape != p.shape:
        raise ValueError("두 패턴의 크기가 같아야 합니다.")

    if not np.isfinite(t).all() or not np.isfinite(p).all():
        raise ValueError("NaN 또는 Inf가 포함되어 있습니다.")

    return t > 0.5, p > 0.5


def extract_boundary(mask):
    return mask & ~binary_erosion(mask)


def calculate_epe(target, printed):
    """경계 최근접 거리 기반 EPE 근사값 (px)"""
    t, p = validate_patterns(target, printed)

    if not t.any() or not p.any():
        return {"mean_epe": None, "max_epe": None}

    target_edge = extract_boundary(t)
    printed_edge = extract_boundary(p)

    distance_map = distance_transform_edt(~printed_edge)
    errors = distance_map[target_edge]

    return {
        "mean_epe": float(np.mean(errors)),
        "max_epe": float(np.max(errors)),
    }


def measure_width(line, position):
    line = np.asarray(line, dtype=bool)
    position = int(position)

    if not (0 <= position < len(line)) or not line[position]:
        return None

    left = position
    right = position

    while left > 0 and line[left - 1]:
        left -= 1

    while right + 1 < len(line) and line[right + 1]:
        right += 1

    return right - left + 1


def calculate_cd(target, printed, row, col, direction="horizontal"):
    """지정한 위치의 선폭 및 CD 오차 계산 (px)"""
    t, p = validate_patterns(target, printed)
    row, col = int(row), int(col)

    if not (0 <= row < t.shape[0] and 0 <= col < t.shape[1]):
        raise ValueError("측정 위치가 패턴 범위를 벗어났습니다.")

    if direction == "horizontal":
        target_cd = measure_width(t[row, :], col)
        printed_cd = measure_width(p[row, :], col)
    elif direction == "vertical":
        target_cd = measure_width(t[:, col], row)
        printed_cd = measure_width(p[:, col], row)
    else:
        raise ValueError("잘못된 측정 방향입니다.")

    if target_cd is None or printed_cd is None:
        return {
            "target_cd": target_cd,
            "printed_cd": printed_cd,
            "cd_error": None,
            "cd_error_percent": None,
        }

    error = printed_cd - target_cd

    return {
        "target_cd": int(target_cd),
        "printed_cd": int(printed_cd),
        "cd_error": int(error),
        "cd_error_percent": float(100 * error / target_cd),
    }


def calculate_epe_map(target, printed):
    """
    목표 패턴 경계의 최근접 출력 경계 거리 맵.
    반환값은 target과 같은 크기의 2D 배열입니다.
    경계가 아닌 위치는 NaN으로 표시합니다.
    단위: px
    """
    t, p = validate_patterns(target, printed)

    error_map = np.full(t.shape, np.nan, dtype=float)

    if not t.any() or not p.any():
        return error_map

    target_edge = extract_boundary(t)
    printed_edge = extract_boundary(p)

    if not target_edge.any() or not printed_edge.any():
        return error_map

    distances = distance_transform_edt(~printed_edge)
    error_map[target_edge] = distances[target_edge]

    return error_map

