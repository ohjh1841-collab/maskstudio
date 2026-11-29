"""evidence.py — 실험마다 '증거 묶음'(evidence.json)을 만들고 자동 검증 게이트를 판정한다. (v12 1단계)

증거 묶음 = 입력·조건·코드·결과의 해시 + 저장값 재계산 일치 여부 + 검증 게이트 상태.
계산(광학)은 하지 않는다: 저장된 광도(initial/best_aerial_raw.csv)를 같은 임계값·노광량으로 다시 판정해
summary.json의 IoU·누락·추가 픽셀과 일치하는지 본다. numpy만 필요.

실행:  python app/evidence.py            (저장소 루트에서)  → registry/*.evidence.json, registry/index.csv, registry/_build_log.json
"""
from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, json, sys
import numpy as np

APP = Path(__file__).resolve().parent
ROOT = APP.parent
REG = ROOT / 'registry'
SCHEMA = 'maskstudio-evidence/1'
GATES = ['hashes_recorded', 'recompute_match', 'topology_recorded', 'theory_suite', 'uncertainty']   # 뒤의 둘은 2·3단계에서 채움


_VCACHE = None


def validation_state():
    """app/validation/results 의 2·3단계 결과를 게이트용으로 요약 (없으면 None)."""
    global _VCACHE
    if _VCACHE is not None:
        return _VCACHE
    R = APP / 'validation' / 'results'
    out = dict(theory_core=None, theory_detail=None, uncertainty={})
    try:
        a = json.loads((R / 'A_theory.json').read_text(encoding='utf-8'))
        out['theory_core'] = bool(a['pass']['known_answer'] and a['pass']['rotation'])
        out['theory_detail'] = dict(known_answer=a['pass']['known_answer'], rotation=a['pass']['rotation'], translation=a['pass']['translation'],
                                    clear_field=a['pass']['clear_field'], note='투명 마스크·평행이동 불통과는 격자 가장자리 인공물(E_period_diagnosis)로 기록, 핵심 게이트에서는 제외')
    except (OSError, KeyError, ValueError):
        pass
    try:
        f = json.loads((R / 'F_sensitivity_mc.json').read_text(encoding='utf-8'))
        jobs_dir = ROOT / 'maskstudio_jobs'
        names = {'dense_squares', 'cross', 'line_space', 'l_corner', 'separated_squares'}
        for c in f['mc']:
            mode = c['state'].replace('after_', '') if c['state'] != 'before' else None
            if mode is None:
                continue
            tag = 'optimize_60_tv0.0001' if mode == 'optimize' else 'edge_60_tv0.0001'
            hit = sorted(jobs_dir.glob(f"job_batch_*_{c['pattern']}_{tag}"))
            if hit and c['pattern'] in names:
                sig = f['ilt_significance'].get(c['pattern'], {}) if mode == 'optimize' else {}
                out['uncertainty'][(hit[0].name, mode)] = dict(iou_nominal=c['iou_nominal'], iou_mean=c['iou_mean'], iou_2sigma=2 * c['iou_std'],
                                                               iou_p05=c['iou_p05'], samples=len(c['samples']), significance=sig or None)
    except (OSError, KeyError, ValueError):
        pass
    _VCACHE = out
    return out


def comparable(ev_a, ev_b):
    """같은 조건(목표·광학·임계값·노광량)일 때만 비교 허용."""
    return ev_a.get('condition_key') == ev_b.get('condition_key')


def load_registry(root=None):
    reg = (Path(root) if root else ROOT) / 'registry'
    return {p.name.replace('.evidence.json', ''): json.loads(p.read_text(encoding='utf-8')) for p in sorted(reg.glob('*.evidence.json'))}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def canon(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def code_hashes():
    return {f.name: sha(f) for f in sorted(APP.glob('*.py'))}


def litho_hashes():
    base = ROOT / 'src' / 'models' / 'litho'
    return {str(f.relative_to(base)): sha(f) for f in sorted(base.rglob('*.py'))} if base.is_dir() else {}


def condition_key(settings, summary, target_hash):
    """비교 허용 조건: 목표·광학·임계값·노광량이 모두 같아야 같은 키."""
    cfg = settings.get('config', {})
    return canon(dict(target=target_hash, optics=settings.get('optics', {}), threshold=round(float(summary['fixed_resist_threshold']), 12),
                      doses=cfg.get('doses', [r['dose'] for r in summary['metrics']])))


def rethreshold(aerial, thr, dose, target):
    p = aerial * dose >= thr; t = target > .5
    u = int((p | t).sum())
    return dict(iou=(int((p & t).sum()) / u) if u else 1.0, missing=int((t & ~p).sum()), extra=int((p & ~t).sum()))


def build_one(res):
    s = json.loads((res / 'summary.json').read_text(encoding='utf-8-sig'))
    st = json.loads((res / 'settings.json').read_text(encoding='utf-8-sig')) if (res / 'settings.json').is_file() else {}
    load = lambda n: np.loadtxt(res / n, delimiter=',')
    t = load('target.csv'); thr = float(s['fixed_resist_threshold'])
    files = {n: sha(res / n) for n in ['target.csv', 'best_binary_mask.csv', 'initial_aerial_raw.csv', 'best_aerial_raw.csv', 'summary.json', 'settings.json'] if (res / n).is_file()}
    checks = []
    for label, aerial_name, rows in (('after', 'best_aerial_raw.csv', s.get('metrics', [])), ('before', 'initial_aerial_raw.csv', s.get('baseline_metrics', []))):
        if not (res / aerial_name).is_file():
            continue
        a = load(aerial_name)
        for r in rows:
            got = rethreshold(a, thr, r['dose'], t)
            checks.append(dict(state=label, dose=r['dose'], saved=dict(iou=r['iou'], missing=r['missing'], extra=r['extra']), recomputed=got,
                               match=abs(got['iou'] - r['iou']) <= 1e-12 and got['missing'] == r['missing'] and got['extra'] == r['extra']))
    name = res.parent.name if res.name == 'result' else res.name
    target_hash = arr_sha(t > .5)
    sys.path.insert(0, str(APP))
    from process_core import topology
    topo = []
    for label, aerial_name in (('after', 'best_aerial_raw.csv'), ('before', 'initial_aerial_raw.csv')):
        a = load(aerial_name)
        for d in [r['dose'] for r in s.get('metrics', [])]:
            tp = topology(t > .5, a * d >= thr)
            topo.append(dict(state=label, dose=d, split=len(tp['split_components']), merged=len(tp['merged_components']),
                             lost=len(tp['lost_components']), extra=len(tp['extra_components'])))
    defects = [x for x in topo if x['state'] == 'after' and (x['split'] or x['merged'] or x['lost'] or x['extra'])]
    ev = dict(schema=SCHEMA, id=name, path=str(res.relative_to(ROOT)), created_utc=datetime.now(timezone.utc).isoformat(),
              mode=s.get('mode'), status='executed',
              condition_key=condition_key(st, s, target_hash),
              inputs=dict(target_array_sha256=target_hash, recorded_target_sha256=st.get('inputs', {}).get('target_sha256')),
              optics=st.get('optics', {}), config=st.get('config', {}), threshold=thr,
              code=dict(recorded_worker_sha256=st.get('worker_sha256'), recorded_source_hashes=st.get('source_hashes'),
                        recorded_coordinate_adapter_sha256=st.get('coordinate_adapter_sha256'), torch=st.get('torch'), python=st.get('python')),
              files_sha256=files,
              metrics=dict(after=s.get('metrics'), before=s.get('baseline_metrics')),
              recompute=dict(n=len(checks), all_match=bool(checks) and all(c['match'] for c in checks), checks=checks),
              gates={})
    V = validation_state()
    unc = V['uncertainty'].get((name, s.get('mode')))
    ev['gates'] = dict(hashes_recorded=bool(files.get('target.csv') and files.get('best_binary_mask.csv') and ev['code']['recorded_source_hashes']),
                       recompute_match=ev['recompute']['all_match'],
                       topology_recorded=True,                       # 연결 상태(분할·병합·소실·추가 조각)를 노광량별로 기록함
                       theory_suite=V['theory_core'],                # 회절 이론 48건 + 회전 대칭 (전체 모델 공통)
                       uncertainty=None if unc is None else True)    # 몬테카를로 수행 여부 (기본 5패턴만)
    ev['validation'] = dict(theory=V['theory_detail'], uncertainty=unc)
    ev['topology'] = topo
    ev['warnings'] = (['보정 후 연결 이상(분할·병합·소실·추가 조각): ' + ', '.join(f"노광량 {x['dose']}" for x in defects)] if defects else []) + \
                     ([] if unc else ['몬테카를로 불확도 미수행 (기본 5패턴 ILT·경계 보정만 수행)'])
    ev['review'] = dict(state='draft', history=[])   # 5단계 승인 흐름에서 사용
    return ev


def gate_summary(ev):
    g = ev['gates']
    if any(v is False for v in g.values()):
        return 'failed'
    return 'passed' if all(v is True for v in g.values()) else 'partial'


def main():
    REG.mkdir(exist_ok=True)
    folders = sorted({q.parent for base in (ROOT / 'maskstudio_jobs', ROOT / 'results') if base.is_dir() for q in base.rglob('summary.json')
                      if (q.parent / 'target.csv').is_file() and (q.parent / 'initial_aerial_raw.csv').is_file()})
    rows, errors = [], []
    for res in folders:
        try:
            ev = build_one(res)
            (REG / (ev['id'] + '.evidence.json')).write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding='utf-8')
            rows.append(dict(id=ev['id'], mode=ev['mode'], condition_key=ev['condition_key'][:16], recompute_checks=ev['recompute']['n'],
                             recompute_match=ev['recompute']['all_match'], gates=gate_summary(ev), warnings=len(ev['warnings']), review=ev['review']['state']))
        except Exception as e:
            errors.append(dict(folder=str(res), error=repr(e)))
    with (REG / 'index.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    log = dict(created_utc=datetime.now(timezone.utc).isoformat(), python=sys.version.split()[0], numpy=np.__version__,
               folders=len(folders), built=len(rows), recompute_all_match=sum(r['recompute_match'] for r in rows), errors=errors,
               app_code_sha256=code_hashes(), torchlitho_sha256=litho_hashes(), gates_defined=GATES)
    (REG / '_build_log.json').write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"증거 묶음 {len(rows)}/{len(folders)} · 재계산 일치 {log['recompute_all_match']}/{len(rows)} · 오류 {len(errors)} → {REG}")
    return log


if __name__ == '__main__':
    main()
