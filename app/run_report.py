"""batch_metrics 실행 → report_metrics.zip 압축 → 실행 기록 요약 출력 (새 파일)."""
from pathlib import Path
import csv, shutil, subprocess, sys

HERE = Path(__file__).resolve().parent
JOBS = Path('~/Documents/Capstone/TorchLitho/maskstudio_jobs').expanduser()

r = subprocess.run([sys.executable, str(HERE / 'batch_metrics.py'), '--results', str(JOBS), '--out', 'report_metrics'],
                   cwd=str(HERE), capture_output=True, text=True)
(HERE / 'batch_log').mkdir(exist_ok=True)
(HERE / 'batch_log' / 'batch_metrics_stdout.txt').write_text(r.stdout + r.stderr, encoding='utf-8')
print('=== batch_metrics (returncode', r.returncode, ') ===')
print(r.stdout); print(r.stderr[-3000:])
if (HERE / 'report_metrics').is_dir():
    z = shutil.make_archive(str(HERE / 'report_metrics'), 'zip', root_dir=str(HERE), base_dir='report_metrics')
    print('ZIP:', z)
m = HERE / 'batch_log' / 'manifest.csv'
if m.exists():
    print('=== manifest ===')
    for row in csv.DictReader(m.open(encoding='utf-8-sig')):
        print(row['group'] + row['index'], row['pattern_en'], row['mode'], row['iterations'], row['tv_weight'],
              row['status'], row['wall_seconds'], row['candidate'], row['initial_kept'], row['error'][:150], sep=' | ')
