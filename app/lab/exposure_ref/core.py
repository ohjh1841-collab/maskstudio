"""Exposure Studio: fixed-mask candidate search; no image normalization."""
from pathlib import Path
import json, math, hashlib
import numpy as np
from PIL import Image
VERSION = '3.0.0'
DOSES = [0.95, 1.0, 1.05]
OPTICS = dict(wavelength=193.368, NA=1.35, period=720, source_samples=31,
              reduction=0.25, index=1.44, focus=0, method='abbe', mode='vector',
              normalization_intensity=1, polarization='t_pol')
PRESETS = [
    dict(id='annular', name='기준 환형', Shape='annular', SigmaIn=.6, SigmaOut=.8),
    dict(id='disk', name='원형 · σ 0.60', Shape='annular', SigmaIn=0., SigmaOut=.6),
    dict(id='dipole_x', name='좌우 2방향', Shape='dipolecirc', SigmaIn=.6, SigmaOut=.8, OpenAngle=math.pi/6, RotateAngle=0.),
    dict(id='dipole_y', name='상하 2방향', Shape='dipolecirc', SigmaIn=.6, SigmaOut=.8, OpenAngle=math.pi/6, RotateAngle=math.pi/2),
    dict(id='quad', name='4방향 · 축 방향', Shape='multipole', SigmaCenter=.7, SigmaRadius=.16, PoleNumber=4, RotateAngle=0.),
    dict(id='quad45', name='4방향 · 대각선', Shape='multipole', SigmaCenter=.7, SigmaRadius=.16, PoleNumber=4, RotateAngle=math.pi/4),
]

def binary(a):
    a=np.asarray(a)
    if a.shape!=(81,81) or not np.isfinite(a).all():
        raise ValueError('81×81의 유한한 배열이 필요합니다.')
    if not np.all((a==0)|(a==1)):
        raise ValueError('마스크/목표 CSV는 0과 1만 포함해야 합니다.')
    return a.astype(np.float32)

def read_input(path, resize=False):
    path=Path(path)
    if path.suffix.lower()=='.csv': return binary(np.loadtxt(path,delimiter=','))
    with Image.open(path) as im:
        if im.mode=='RGBA':
            bg=Image.new('RGBA',im.size,(0,0,0,255));bg.alpha_composite(im);im=bg.convert('RGB')
        im=im.convert('L')
        if im.size!=(81,81):
            if not resize: raise ValueError('고정 마스크 PNG는 정확히 81×81이어야 합니다. 임의 크기 조정은 하지 않습니다.')
            im=im.resize((81,81),Image.Resampling.NEAREST)
        return binary((np.array(im)>=128).astype(float))

def pattern(name):
    a=np.zeros((81,81),np.float32)
    if name=='십자': a[15:66,35:46]=1;a[35:46,15:66]=1
    elif name=='평행선':
        for x in (19,36,53):a[16:65,x:x+9]=1
    elif name=='L자': a[17:64,20:31]=1;a[53:64,20:64]=1
    else:
        for y in (20,49):
            for x in (20,49):a[y:y+12,x:x+12]=1
    return a

def metrics(a,target,threshold,doses=DOSES):
    a=np.asarray(a,dtype=np.float64);t=binary(target).astype(bool)
    if a.shape!=t.shape or not np.isfinite(a).all() or a.min() < -1e-6:
        raise ValueError('광학 출력의 크기 또는 값이 유효하지 않습니다.')
    if not math.isfinite(threshold) or threshold<=0: raise ValueError('양의 고정 임계값이 필요합니다.')
    rows=[]
    for d in doses:
        if not math.isfinite(d) or d<=0: raise ValueError('양의 노광량이 필요합니다.')
        p=a*d>=threshold;u=int((p|t).sum());inter=int((p&t).sum())
        rows.append(dict(dose=float(d),iou=inter/u if u else 1.,missing=int((t&~p).sum()),extra=int((p&~t).sum()),pixel_error=float((p!=t).mean())))
    return rows

def score(rows): return min(x['iou'] for x in rows),next(x['iou'] for x in rows if x['dose']==1.)
def digest(a): return hashlib.sha256(np.asarray(a,dtype=np.float32).tobytes()).hexdigest()
def write_json(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def preview_source(p,n=151):
    # UI illustration only. Worker saves exact TorchLitho source samples separately.
    yy,xx=np.meshgrid(np.linspace(1,-1,n),np.linspace(-1,1,n),indexing='ij');r=np.hypot(xx,yy);angle=np.arctan2(yy,xx)
    if p['Shape']=='multipole':
        z=np.zeros((n,n),bool)
        for k in range(p['PoleNumber']):
            th=p['RotateAngle']+2*np.pi*k/p['PoleNumber'];z|=(xx-p['SigmaCenter']*np.cos(th))**2+(yy-p['SigmaCenter']*np.sin(th))**2<=p['SigmaRadius']**2
    else:
        z=(r>=p['SigmaIn'])&(r<=p['SigmaOut'])
        if p['Shape']=='dipolecirc':z &= np.abs(np.cos(angle-p['RotateAngle']))>=np.cos(p['OpenAngle']/2)
    return z.astype(float)
