"""추가 실험 일괄 실행 (새 파일 — 기존 코드는 수정하지 않음).

사용법 (MaskStudio 폴더에서):
    python run_batch_extra.py --groups D E F G

폴더 규칙은 run_batch.py와 동일:
  ~/Documents/Capstone/TorchLitho/maskstudio_jobs/job_batch_<날짜시간>_<패턴>_<모드>_<반복>_<TV>/
      target.png, run.log, result/ (worker가 생성)
실행 기록: batch_log/manifest_extra.csv
"""
from pathlib import Path
from datetime import datetime
import argparse, csv, json, subprocess, sys, time
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analysis_core import make_pattern
from extra_patterns import save_png

ROOT = Path('~/Documents/Capstone/TorchLitho').expanduser()
JOBS = ROOT / 'maskstudio_jobs'
PY = sys.executable
MANIFEST = HERE / 'batch_log' / 'manifest_extra.csv'

CORE_EN = {'밀집 사각형': 'dense_squares', '십자형': 'cross', '선·공간': 'line_space',
           'L자 코너': 'l_corner', '분리 사각형': 'separated_squares'}
FIVE = ['밀집 사각형', '십자형', '선·공간', 'L자 코너', '분리 사각형']
LS = ['ls_p12', 'ls_p14', 'ls_p16', 'ls_p18', 'ls_p20', 'ls_p24']
GROUPS = {
    'D': [(p, m, 60, 0.0001) for p in ('line_end', 'complex') for m in ('optimize', 'edge')],
    'E': [(p, 'optimize', 60, 0.0001) for p in LS],
    'F': [(p, 'edge', 120, 0.0001) for p in FIVE],
    'G': [('L자 코너', 'optimize', 60, 0.003), ('L자 코너', 'optimize', 60, 0.01)],
}
FIELDS = ['group', 'index', 'pattern', 'pattern_en', 'mode', 'iterations', 'tv_weight', 'job_dir',
          'status', 'returncode', 'wall_seconds', 'started', 'candidate', 'initial_kept', 'error']


def en(pattern):
    return CORE_EN.get(pattern, pattern)


def write_target(pattern, png):
    if pattern in CORE_EN:
        Image.fromarray((make_pattern(pattern) * 255).astype(np.uint8)).save(png)
    else:
        save_png(pattern, png)


def append(rec):
    MANIFEST.parent.mkdir(exist_ok=True)
    new = not MANIFEST.exists()
    with MANIFEST.open('a', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(rec)


def run_one(group, idx, pattern, mode, iters, tv):
    assert iters in (20, 60, 120) and tv in (0.0001, 0.003, 0.01)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    job = JOBS / f'job_batch_{stamp}_{en(pattern)}_{mode}_{iters}_tv{tv:g}'
    job.mkdir(parents=True, exist_ok=False)
    dest = job / 'result'  # 미리 만들지 않음
    png = job / 'target.png'
    write_target(pattern, png)
    script = 'edge_worker.py' if mode == 'edge' else 'worker.py'
    cmd = [PY, str(HERE / script), '--root', str(ROOT), '--image', str(png), '--iterations', str(iters),
           '--tv-weight', str(tv), '--mode', mode, '--destination', str(dest)]
    rec = dict(group=group, index=idx, pattern=pattern, pattern_en=en(pattern), mode=mode, iterations=iters,
               tv_weight=tv, job_dir=str(job), started=datetime.now().isoformat(timespec='seconds'),
               candidate='', initial_kept='', error='')
    print(f'[{group}{idx}] {pattern} {mode} it={iters} tv={tv} → {job.name}', flush=True)
    t0 = time.perf_counter()
    try:
        with (job / 'run.log').open('w', encoding='utf-8') as log:
            log.write('$ ' + ' '.join(cmd) + '\n\n'); log.flush()
            rc = subprocess.run(cmd, cwd=str(HERE), stdout=log, stderr=subprocess.STDOUT).returncode
        rec['returncode'] = rc
    except Exception as e:
        rc = None; rec['returncode'] = ''; rec['error'] = repr(e)
    rec['wall_seconds'] = round(time.perf_counter() - t0, 2)
    summ = dest / 'summary.json'
    if rc == 0 and summ.exists():
        s = json.loads(summ.read_text(encoding='utf-8'))
        rec['status'] = 'success'; rec['candidate'] = s.get('candidate')
        rec['initial_kept'] = s.get('candidate') == 'initial'
    else:
        rec['status'] = 'failed'
        if not rec['error']:
            tail = (job / 'run.log').read_text(encoding='utf-8', errors='replace').strip().splitlines()[-3:]
            rec['error'] = ' | '.join(tail)[:500]
    with (job / 'run.log').open('a', encoding='utf-8') as log:
        log.write(f"\n# returncode={rec['returncode']} wall_seconds={rec['wall_seconds']} status={rec['status']}\n")
    print(f"    {rec['status']} ({rec['wall_seconds']} s) candidate={rec['candidate']} {rec['error']}", flush=True)
    append(rec)
    time.sleep(1.1)  # 폴더 이름 타임스탬프 중복 방지
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', choices=list(GROUPS), required=True)
    args = ap.parse_args()
    for g in args.groups:
        for i, spec in enumerate(GROUPS[g], 1):
            try:
                run_one(g, i, *spec)
            except Exception as e:  # 한 실험 실패해도 계속
                print(f'[{g}{i}] 실행 준비 실패: {e!r}', flush=True)
                append(dict(group=g, index=i, pattern=spec[0], pattern_en=en(spec[0]), mode=spec[1],
                            iterations=spec[2], tv_weight=spec[3], status='failed', error=repr(e)))


if __name__ == '__main__':
    main()
