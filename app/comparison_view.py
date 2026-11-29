"""Four-stage comparison from saved arrays; no optical recalculation."""
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def initial_output(raw, threshold, shape):
    raw=np.asarray(raw)
    if raw.shape != tuple(shape) or raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError('초기 광학 이미지의 크기 또는 수치가 올바르지 않습니다.')
    threshold=float(threshold)
    if not np.isfinite(threshold) or threshold<=0:
        raise ValueError('유효한 고정 출력 임계값이 필요합니다.')
    return (raw>=threshold).astype(np.uint8)

def comparison_png(target, initial, mask, final, mode="optimize"):
    arrays=[np.asarray(x) if x is not None else None for x in (target,initial,mask,final)]
    if any(x is not None and (x.shape!=arrays[0].shape or x.ndim!=2 or not np.isfinite(x).all() or not np.isin(x,[0,1]).all()) for x in arrays):
        raise ValueError('비교 이미지는 같은 크기의 2차원 이진 배열이어야 합니다.')
    def font(size):
        for name in ('DejaVuSans.ttf','arial.ttf'):
            try:return ImageFont.truetype(name,size)
            except OSError:pass
        return ImageFont.load_default()
    canvas=Image.new('RGB',(1840,620),'#f5f7fb');draw=ImageDraw.Draw(canvas)
    titles=['01  Target pattern','02  Before optimization','03  Selected mask','04  After optimization']
    if mode!='optimize':titles=['01  Target pattern','02  Target-mask output','03  Edited mask' if mode=='manual' else '03  Target mask','04  Simulated output']
    notes=['Desired output / initial mask','Initial mask = target','Binary mask selected by optimizer','Selected-mask predicted output']
    if mode!='optimize':notes=['Desired output','Reference: mask = target','Supplied binary mask','Supplied-mask predicted output']
    for i,(a,title,note) in enumerate(zip(arrays,titles,notes)):
        x=24+i*456
        draw.rounded_rectangle((x,20,x+424,590),radius=14,fill='white',outline='#dce3ef')
        draw.text((x+16,38),title,fill='#18243d',font=font(23))
        if a is None:
            draw.text((x+25,255),'Initial data unavailable',fill='#67748a',font=font(22))
        else:
            im=Image.fromarray((a*255).astype('uint8')).convert('RGB').resize((392,392),Image.Resampling.NEAREST)
            canvas.paste(im,(x+16,85))
        draw.text((x+16,496),note,fill='#67748a',font=font(17))
        if i in (1,3) and a is not None:
            truth=arrays[0]>.5;pred=a>.5
            union=int((truth|pred).sum());iou=int((truth&pred).sum())/max(union,1)
            draw.text((x+16,527),f'IoU {iou:.4f} | Missing {int((truth&~pred).sum())} | Extra {int((~truth&pred).sum())}',fill='#285ce6',font=font(18))
    draw.text((24,598),'Predicted binary outputs: dose 1.00, same fixed output threshold within this experiment.',fill='#67748a',font=font(16))
    buffer=io.BytesIO();canvas.save(buffer,format='PNG');return buffer.getvalue()
