from pathlib import Path
import html,io,base64
import numpy as np
from PIL import Image

def data_image(arr):
    im=Image.fromarray((np.clip(arr,0,1)*255).astype('uint8'));b=io.BytesIO();im.save(b,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()

def build_report(out,r):
    out=Path(out);esc=html.escape;main=r['config']['patterns'][0]['id'];threshold=r['thresholds'][main];best=next(c for c in r['candidates'] if c['id']==r['selected'])
    arrays=[np.load(out/(main+'_target.npy')),np.load(out/(main+'_mask.npy'))]
    arrays += [np.load(out/'aerial'/(main+'_mask_'+sid+'_0.0.npy'))>=threshold for sid in ['annular',best['id']]]
    figures=''.join('<figure><img src="'+data_image(a)+'"><figcaption>'+title+'</figcaption></figure>' for a,title in zip(arrays,['목표','고정 마스크','기준 조명 출력','선택 조명 출력']))
    rows=''.join(f"<tr><td>{esc(c['name'])}</td><td>{c['nominal']:.4f}</td><td>{c['worst']:.4f}</td><td>{'선택' if c['id']==best['id'] else ''}</td></tr>" for c in r['candidates'])
    audits=[]
    for item in r['config']['patterns']+([r['config']['holdout']] if r['config'].get('holdout') else []):
        for sid in dict.fromkeys(['annular',best['id']]):
            rr=[x for x in r['audit'] if x['pattern']==item['id'] and x['source']==sid]
            if rr:audits.append(f"<tr><td>{esc(item['name'])}</td><td>{esc(sid)}</td><td>{min(x['iou'] for x in rr):.4f}</td><td>{sum(x['iou']>=r['config']['accept_iou'] for x in rr)}/{len(rr)}</td></tr>")
    document=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Exposure Studio · 실험 보고서</title><style>body{{font:16px system-ui;max-width:1100px;margin:60px auto;padding:20px;color:#142d39;background:#f5f7f6}}h1{{font-size:38px}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}}figure{{margin:0}}img{{width:100%;image-rendering:pixelated;border-radius:12px}}figcaption{{margin:10px 0}}table{{width:100%;border-collapse:collapse;background:white;margin:24px 0}}td,th{{padding:12px;border-bottom:1px solid #e1e7e5;text-align:left}}small{{color:#526b70}}@media(max-width:650px){{.grid{{grid-template-columns:repeat(2,1fr)}}}}</style><small>EXPOSURE STUDIO / RESEARCH RECORD</small><h1>{esc(r['config']['title'])}</h1><p>선택 조명: <b>{esc(best['name'])}</b> · 탐색 조건 최저 IoU {best['worst']:.4f} · 정초점 평균 IoU {best['nominal']:.4f}</p><div class="grid">{figures}</div><h2>조명 탐색</h2><table><tr><th>조명</th><th>정초점 평균 IoU</th><th>탐색 표본 최저 IoU</th><th>상태</th></tr>{rows}</table><h2>선택 후 정밀 검증</h2><p>초점 −60~60 nm의 7개 표본 × 노광량 0.90~1.10의 9개 표본. 합격 기준 IoU ≥ {r['config']['accept_iou']:.2f}.</p><table><tr><th>패턴</th><th>조명</th><th>최저 IoU</th><th>합격 표본 수</th></tr>{''.join(audits)}</table><p>목표별 고정 임계값: {esc(str(r['thresholds']))}</p><small>조명별 개방 영역 정규화 유지. 동일 레이저 입력 전력 또는 제조비 비교가 아닙니다. 합격률은 평가한 격자 표본 비율이며 실제 공정창 면적이나 수율이 아닙니다. 자세한 조건과 원시 배열은 함께 저장된 JSON/CSV/NPY에 있습니다.</small></html>'''
    (out/'report.html').write_text(document,encoding='utf-8')
