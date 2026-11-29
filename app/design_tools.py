"""Pure array/input tools. No simulator calls; all coordinates are [y,x] pixels."""
from pathlib import Path
import io,json,hashlib
import numpy as np
from PIL import Image,ImageOps
from workspace_core import binary,digest

def components(a):
    a=np.asarray(a,dtype=bool);seen=np.zeros(a.shape,bool);sizes=[]
    for y,x in zip(*np.where(a)):
        if seen[y,x]:continue
        todo=[(int(y),int(x))];seen[y,x]=True;n=0
        while todo:
            yy,xx=todo.pop();n+=1
            for dy,dx in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
                Y,X=yy+dy,xx+dx
                if 0<=Y<a.shape[0] and 0<=X<a.shape[1] and a[Y,X] and not seen[Y,X]:seen[Y,X]=True;todo.append((Y,X))
        sizes.append(n)
    return sorted(sizes,reverse=True)

def geometry(a):
    a=binary(a);pad=np.pad(a.astype(int),1)
    perimeter=int(np.abs(np.diff(pad,axis=0)).sum()+np.abs(np.diff(pad,axis=1)).sum())
    sizes=components(a)
    return dict(white_pixels=int(a.sum()),area_fraction=float(a.mean()),components_8=len(sizes),small_components_le3=sum(n<=3 for n in sizes),grid_perimeter_px=perimeter,border_pixels=int(a[0].sum()+a[-1].sum()+a[1:-1,0].sum()+a[1:-1,-1].sum()))

def prepare_input(data,threshold=128,invert=False,fit='contain',crop=False):
    if fit not in ('contain','stretch') or not 1<=int(threshold)<=254:raise ValueError('입력 변환 설정을 확인하세요.')
    with Image.open(io.BytesIO(data)) as im:
        if im.width*im.height>16_000_000:raise ValueError('입력은 1,600만 픽셀 이하로 준비하세요.')
        original_size=list(im.size);rgba=im.convert('RGBA');bg=Image.new('RGBA',rgba.size,'black');bg.alpha_composite(rgba);gray=bg.convert('L')
    if invert:gray=ImageOps.invert(gray)
    original_gray=gray.copy();box=None
    if crop:
        truth=np.asarray(gray)>=threshold;ys,xs=np.where(truth)
        if len(xs):
            margin=max(1,int(max(xs.max()-xs.min()+1,ys.max()-ys.min()+1)*.06))
            box=(max(0,int(xs.min())-margin),max(0,int(ys.min())-margin),min(gray.width,int(xs.max())+margin+1),min(gray.height,int(ys.max())+margin+1));gray=gray.crop(box)
    if fit=='contain':
        resized=ImageOps.contain(gray,(81,81),Image.Resampling.NEAREST);canvas=Image.new('L',(81,81),0);canvas.paste(resized,((81-resized.width)//2,(81-resized.height)//2))
    else:canvas=gray.resize((81,81),Image.Resampling.NEAREST)
    target=(np.asarray(canvas)>=threshold).astype(np.uint8);stats=geometry(target);warnings=[]
    if not 0<stats['white_pixels']<6561:warnings.append('목표에 흰색과 검은색이 모두 필요합니다.')
    if fit=='stretch' and gray.width!=gray.height:warnings.append('정사각형으로 늘리면서 원본의 종횡비가 달라집니다.')
    if stats['border_pixels']:warnings.append('패턴이 계산 영역의 가장자리에 닿습니다. 주기 경계의 영향을 확인하세요.')
    if stats['small_components_le3']:warnings.append('1~3픽셀 크기의 작은 연결 영역이 있습니다. 계산 격자에서 모양을 확인하세요.')
    metadata=dict(schema='maskstudio.input.v1',source_sha256=hashlib.sha256(data).hexdigest(),original_size=original_size,threshold=int(threshold),invert=bool(invert),fit=fit,crop=bool(crop),crop_box=box,target_sha256=digest(target),stats=stats)
    return target,original_gray,metadata,warnings

def array(p,name,bin=False):
    a=np.loadtxt(Path(p)/name,delimiter=',')
    if a.shape!=(81,81) or not np.isfinite(a).all():raise ValueError('올바른 81×81 저장 배열이 아닙니다: '+name)
    return binary(a) if bin else a

def metric(pred,target):
    truth=binary(target)>0;pred=binary(pred)>0;union=int((truth|pred).sum())
    return dict(iou=float((truth&pred).sum()/max(1,union)),missing=int((truth&~pred).sum()),extra=int((~truth&pred).sum()))

def load_result(path):
    p=Path(path);s=json.loads((p/'summary.json').read_text(encoding='utf-8-sig'))
    target=array(p,'target.csv',True);mask=array(p,'best_binary_mask.csv',True);output=array(p,'best_printed_pattern.csv',True);raw=array(p,'best_aerial_raw.csv')
    threshold=float(s['fixed_resist_threshold'])
    if not np.isfinite(threshold) or threshold<=0:raise ValueError('고정 출력 임계값 오류')
    if not np.array_equal(raw>=threshold,output):raise ValueError('저장 광학 이미지와 출력 패턴이 일치하지 않습니다.')
    rows=s.get('metrics',[]);nom=next((r for r in rows if abs(float(r['dose'])-1)<1e-8),None)
    if nom is None:raise ValueError('기준 노광량 평가 기록이 없습니다.')
    m=metric(output,target)
    if abs(float(nom['iou'])-m['iou'])>1e-6 or int(nom['missing'])!=m['missing'] or int(nom['extra'])!=m['extra']:raise ValueError('저장 지표와 실제 배열이 일치하지 않습니다.')
    for row in rows:
        expected=metric((raw*float(row['dose'])>=threshold).astype(np.uint8),target)
        if abs(float(row['iou'])-expected['iou'])>1e-6:raise ValueError('노광량별 저장 지표가 배열과 일치하지 않습니다.')
    settings={}
    if (p/'settings.json').exists():settings=json.loads((p/'settings.json').read_text(encoding='utf-8-sig'))
    before_raw=array(p,'initial_aerial_raw.csv') if (p/'initial_aerial_raw.csv').exists() else None
    return dict(path=str(p),summary=s,settings=settings,target=target,mask=mask,output=output,raw=raw,before_raw=before_raw,threshold=threshold,metrics=m,geometry=geometry(mask))

def comparability(a,b):
    checks=[]
    def check(label,ok,known=True):checks.append(dict(criterion=label,status='일치' if ok and known else '다름' if known else '정보 부족',passed=bool(ok and known)))
    check('목표 배열',np.array_equal(a['target'],b['target']))
    sa,sb=a['settings'],b['settings']
    for key,label in [('optics','광학·정규화 조건'),('source_hashes','TorchLitho 소스'),('coordinate_adapter_sha256','좌표 어댑터')]:
        check(label,sa.get(key)==sb.get(key),bool(sa.get(key)) and bool(sb.get(key)))
    same_worker=bool(sa.get('worker_sha256')) and sa.get('worker_sha256')==sb.get('worker_sha256')
    contract_a,contract_b=sa.get('evaluation_contract_sha256'),sb.get('evaluation_contract_sha256')
    if same_worker:check('계산 엔진 소스',True)
    else:check('공통 광학·평가 코드 계약',contract_a==contract_b,bool(contract_a) and bool(contract_b))
    ca=a['summary'].get('coordinate_version');cb=b['summary'].get('coordinate_version');check('좌표 규약',ca==cb,bool(ca) and bool(cb))
    check('고정 출력 임계값',bool(np.isclose(a['threshold'],b['threshold'],rtol=1e-7,atol=1e-10)))
    da=sorted(float(r['dose']) for r in a['summary']['metrics']);db=sorted(float(r['dose']) for r in b['summary']['metrics']);check('평가 노광량 표본',da==db)
    return dict(comparable=all(r['passed'] for r in checks),checks=checks,policy='같은 목표·광학·검증된 소스·공통 광학평가 코드·좌표·고정 임계값·노광량 표본이 모두 확인될 때만 차이와 우열을 표시합니다.')

def inspector_data(result):
    before=(result['before_raw']>=result['threshold']).astype(np.uint8) if result['before_raw'] is not None else None
    arrays=[result['target'],before,result['mask'],result['output']]
    panels=[dict(name=name,pixels=None if a is None else a.ravel().tolist()) for name,a in zip(['목표 패턴','보정 전 출력','선택된 마스크','보정 후 출력'],arrays)]
    raws=[dict(name='보정 후 광도',values=result['raw'].ravel().tolist(),threshold=result['threshold'])]
    if result['before_raw'] is not None:raws.insert(0,dict(name='보정 전 광도',values=result['before_raw'].ravel().tolist(),threshold=result['threshold']))
    return dict(id=result['path'],panels=panels,target=result['target'].ravel().tolist(),raws=raws,description='좌표는 계산 격자의 픽셀입니다. 선 그래프는 저장된 절대 광도이며, nm 단위 EPE 측정이 아닙니다.')
