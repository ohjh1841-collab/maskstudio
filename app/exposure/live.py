"""Display actual committed optical samples; no synthetic intermediate images."""
import base64,html,io
import numpy as np
from PIL import Image

def png(a,color=False):
    a=np.clip(np.asarray(a),0,1)
    if color:
        rgb=np.stack([.035+.64*a,.12+.8*a,.16+.56*a],axis=-1)
    else:rgb=np.stack([.035+.76*a,.12+.82*a,.16+.69*a],axis=-1)
    buf=io.BytesIO();Image.fromarray((np.clip(rgb,0,1)*255).astype('uint8')).save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()

def live_html(snapshot,dose=1.,animate=True):
    a=np.asarray(snapshot['aerial']);target=np.asarray(snapshot['target'])>.5
    printed=a*dose>=snapshot['threshold'];union=np.logical_or(printed,target).sum();iou=float(np.logical_and(printed,target).sum()/union) if union else 1.
    dots=''.join(f'<circle cx="{120+float(x)*102:.3f}" cy="{120-float(y)*102:.3f}" r="2.7" opacity="{min(1,max(.1,float(w))):.3f}"/>' for x,y,w in snapshot['source'])
    source='<svg viewBox="0 0 240 240" aria-label="실제 조명 샘플"><circle cx="120" cy="120" r="103" fill="none" stroke="#345a63"/><path d="M12 120H228M120 12V228" stroke="#22454e"/><g fill="#96ebcc">'+dots+'</g></svg>'
    # One fixed display scale from the baseline intensity threshold; never per-image normalization.
    intensity=png(a/(snapshot['threshold']*2),True)
    panels=[('01 / SOURCE','계산한 조명',source),('02 / MASK','고정 마스크','<img src="'+png(snapshot['mask'])+'">'),('03 / AERIAL','광학 강도','<img src="'+intensity+'">'),('04 / PRINT','예측 출력','<img src="'+png(printed)+'">')]
    cards=''.join(f'<div class="panel"><small>{n}</small><div class="visual">{v}</div><b>{label}</b></div>' for n,label,v in panels)
    name=html.escape(str(snapshot['name']));mode='저장된 계산 재사용' if snapshot.get('cached') else '완료된 광학 계산'
    return '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>body{margin:0;font-family:Arial,'Malgun Gothic',sans-serif;background:#f4f7f5;color:#18363e}.shell{border:1px solid #d6e3df;border-radius:22px;padding:22px;background:white}.top{display:flex;justify-content:space-between;align-items:center;margin-bottom:20px}.tag{font-size:10px;letter-spacing:2px;color:#147b70}.dot{display:inline-block;width:7px;height:7px;background:#1ea88c;border-radius:50%;margin-right:8px}.panels{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}.panel small{display:block;color:#78938e;font-size:10px;letter-spacing:1.5px;margin-bottom:10px}.visual{background:#092b34;border-radius:16px;aspect-ratio:1;overflow:hidden;display:grid;place-items:center}.visual img{width:100%;height:100%;image-rendering:pixelated}.visual svg{width:100%;height:100%}.panel b{display:block;margin-top:10px;font-size:12px}.foot{margin-top:16px;display:flex;gap:20px;font-size:12px;color:#64817d}.foot strong{color:#146f64}@keyframes arrive{from{opacity:.3;transform:translateY(6px)}to{opacity:1;transform:none}}.motion .visual{animation:arrive .45s ease-out}@media(prefers-reduced-motion:reduce){.motion .visual{animation:none}}@media(max-width:600px){.shell{padding:12px}.panels{gap:6px}.panel small{font-size:8px;letter-spacing:0}.panel b{font-size:10px}.foot{gap:8px;font-size:10px}}</style>'''+f'<div class="shell {"motion" if animate else ""}"><div class="top"><div><span class="tag"><i class="dot"></i>EXPERIMENT OBSERVATORY</span><h3 style="margin:8px 0 0">{name}</h3></div><span class="tag">{mode}</span></div><div class="panels">{cards}</div><div class="foot"><span>초점 {snapshot["focus"]:g} nm</span><span>표시 노광량 {dose:.3f}×</span><span>주 패턴 IoU <strong>{iou:.4f}</strong></span></div></div></html>'
