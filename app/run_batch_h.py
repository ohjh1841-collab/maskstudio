"""H 그룹 실험 (새 파일). run_batch_extra.py의 run_one을 그대로 사용하고, 기록만 별도 파일에 남긴다.

사용법 (MaskStudio 폴더에서):
    python run_batch_h.py
실행 기록: batch_log/manifest_h.csv
"""
import run_batch_extra as rbe

rbe.MANIFEST = rbe.HERE / 'batch_log' / 'manifest_h.csv'  # 모듈 변수만 덮어씀 (파일 수정 없음)
H = [(p, 'optimize', 60, tv) for p in ('line_end', 'complex') for tv in (0.003, 0.01)]

if __name__ == '__main__':
    for i, spec in enumerate(H, 1):
        try:
            rbe.run_one('H', i, *spec)
        except Exception as e:  # 한 실험 실패해도 계속
            print(f'[H{i}] 실행 준비 실패: {e!r}', flush=True)
            rbe.append(dict(group='H', index=i, pattern=spec[0], pattern_en=spec[0], mode=spec[1],
                            iterations=spec[2], tv_weight=spec[3], status='failed', error=repr(e)))
