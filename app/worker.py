import matplotlib
matplotlib.use('Agg')
# 전체 실행: 프로젝트 폴더에서 실행하세요. 기존 results 파일은 덮어쓰지 않습니다.
from pathlib import Path
from datetime import datetime
import sys, json, csv, time, hashlib, platform
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

# 실행 설정: 먼저 기본값으로 비교하고, 결과 확인 후 반복 수를 늘리세요.
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--root', required=True)
parser.add_argument('--image', required=True)
parser.add_argument('--iterations',type=int,default=60)
parser.add_argument('--tv-weight',type=float,default=0.0001)
parser.add_argument('--mode',choices=['optimize','forward','manual'],default='optimize')
parser.add_argument('--mask-image')
parser.add_argument('--destination',required=True)
parser.add_argument('--stop-file')
args = parser.parse_args()
ROOT = Path(args.root)
if not (ROOT / 'src/models/litho').is_dir():
    raise FileNotFoundError('지정한 TorchLitho 프로젝트 경로가 없습니다: ' + str(ROOT))
if not (ROOT / 'src/models/litho').is_dir():
    raise FileNotFoundError('ROOT를 TorchLitho 프로젝트 폴더로 지정하세요.')
CFG = dict(iterations=args.iterations, learning_rate=0.10, initial_softness=0.15, doses=[0.95,1.0,1.05],
           temperature=0.03, binary_weight=0.001, tv_weight=args.tv_weight,
           evaluate_every=5, mask_thresholds=[0.40,0.45,0.50,0.55,0.60],
           fixed_threshold=None, seed=0)
# fixed_threshold=None: 최초 마스크 max의 50%를 한 번만 사용.
# 공정 보정된 레지스트 모델이 아닌 고정 임계값 실험입니다.
torch.manual_seed(CFG['seed'])
if args.iterations not in (20,60,120) or args.tv_weight not in (0.0001,0.003,0.01):
    raise ValueError('지원하지 않는 실행 설정입니다.')
OUT = Path(args.destination)
STOP = Path(args.stop_file) if args.stop_file else None
stopped = False
completed_iteration = 0
OUT.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(ROOT / 'src/models/litho'))
from ImagingModel import ImagingModel
from Mask import Mask
from coordinate_adapter import verify_sources, install_pixel_adapter, COORDINATE_VERSION
from analysis_core import make_pattern
from comparison_view import comparison_png
source_hashes = verify_sources(ROOT)
from evaluation_contract import contract
EVALUATION_CONTRACT = contract(Path(__file__))

def two_d(x):
    x = x.squeeze()
    if x.ndim != 2 or tuple(x.shape) != (81,81):
        raise ValueError(f'81x81 필요, 실제 {tuple(x.shape)}')
    if not torch.isfinite(x).all():
        raise ValueError('NaN 또는 Inf가 있습니다.')
    return x

image_path = Path(args.image)
with Image.open(image_path) as im:
    target = torch.from_numpy((np.asarray(im.convert('L').resize(
        (81,81), Image.Resampling.NEAREST)) >= 128).astype(np.float32))
if target.sum() == 0 or target.sum() == target.numel():
    raise ValueError('목표 이미지에 흰색과 검은색 영역이 모두 필요합니다.')

# 원본 노트북과 같은 광학 설정. 라이브러리 내부 정규화 설정도 유지.
model = ImagingModel()
model.Mask = Mask.CreateMask('line')
model.Mask.MaskType = '2DPixel'
model.Mask.Feature = target.clone()
model.Mask.Nf = model.Mask.Ng = 81
model.Mask.Period_X = model.Mask.Period_Y = 720
model.Source.Wavelength = 193.368
model.Source.Shape = 'annular'
model.Source.SigmaOut = 0.8
model.Source.SigmaIn = 0.6
model.Source.PntNum = 31
model.Projector.NA = 1.35
model.Projector.Reduction = 0.25
model.Projector.LensType = 'Immersion'
model.Projector.Index_ImmersionLiquid = 1.44
model.Numerics.SampleNumber_Source = 31
for name in ['SampleNumber_Mask_X','SampleNumber_Mask_Y',
             'SampleNumber_Wafer_X','SampleNumber_Wafer_Y']:
    setattr(model.Numerics, name, 81)
model.Numerics.ImageCalculationMethod = 'abbe'
model.Numerics.ImageCalculationMode = 'vector'
model.Numerics.Normalization_Intensity = 1
model.Receipe.Focus = 0
model.Receipe.FocusRange = torch.tensor([0])

original_spectrum = install_pixel_adapter(model.Mask)
print('좌표 규약:', COORDINATE_VERSION, flush=True)

calls = 0
started = time.perf_counter()
def simulate(mask):
    global calls
    model.Mask.Feature = two_d(mask)
    raw = model.CalculateAerialImage().Intensity
    calls += 1
    if torch.is_complex(raw):
        if raw.imag.detach().abs().max() > 1e-6 * raw.real.detach().abs().max().clamp_min(1):
            raise ValueError('광학 출력 허수부가 큽니다. 내부 구현 확인 필요.')
        raw = raw.real
    # 여기서 min/max 정규화나 detach를 하지 않습니다.
    return two_d(raw.float())

with torch.no_grad():
    initial_aerial = simulate(target).detach().clone()
THRESHOLD = (float(initial_aerial.max()) * 0.5 if CFG['fixed_threshold'] is None
             else float(CFG['fixed_threshold']))

def measure(aerial):
    rows = []
    truth = target.bool()
    for dose in CFG['doses']:
        pred = aerial * dose >= THRESHOLD
        intersection = int((pred & truth).sum())
        union = int((pred | truth).sum())
        rows.append(dict(dose=dose, iou=intersection / max(union,1),
                         missing=int((truth & ~pred).sum()),
                         extra=int((pred & ~truth).sum())))
    return rows

def score(rows):
    # 최저 노광량 성능 우선, 동률이면 nominal 성능.
    return (min(r['iou'] for r in rows), next(r['iou'] for r in rows if r['dose']==1.0))

records, history = [], []
best = None
@torch.no_grad()
def consider(mask, label, iteration, threshold=None):
    global best
    mask = two_d(mask).detach().clone()
    aerial = simulate(mask).detach().clone()
    rows = measure(aerial)
    for r in rows:
        records.append(dict(candidate=label, iteration=iteration, mask_threshold=threshold, changed_pixels=int((mask.bool()!=target.bool()).sum()), **r))
    if best is None or score(rows) > score(best['rows']):
        best = dict(mask=mask, aerial=aerial, rows=rows, label=label,
                    iteration=iteration, threshold=threshold)
        # Save a coherent checkpoint of the last fully evaluated best candidate.
        np.savetxt(OUT/'best_binary_mask.csv', mask.numpy(), delimiter=',', fmt='%d')
        Image.fromarray((mask.numpy()*255).astype(np.uint8)).save(OUT/'best_binary_mask.png')
        np.savetxt(OUT/'checkpoint_aerial.csv',aerial.numpy(),delimiter=',')
        np.savetxt(OUT/'checkpoint_printed.csv',(aerial>=THRESHOLD).numpy().astype(int),delimiter=',',fmt='%d')
    return rows

# 初期マスクも候補に残し、選択基準で悪化する結果を採用しません。
baseline_rows = consider(target, 'initial', 0)
np.savetxt(OUT/'initial_aerial_raw.csv',best['aerial'].numpy(),delimiter=',')
if args.mode == 'manual':
    if not args.mask_image: raise ValueError('수정 마스크 파일이 필요합니다.')
    with Image.open(args.mask_image) as im:
        if im.size != (81,81):raise ValueError('수정 마스크는 81×81이어야 합니다.')
        supplied=torch.from_numpy((np.asarray(im.convert('L'))>=128).astype(np.float32))
    # Manual mode evaluates exactly the supplied mask, even when it scores worse.
    best=None
    consider(supplied,'manual_mask',0)

inputs = dict(target_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(), target_array_sha256=hashlib.sha256(target.numpy().tobytes()).hexdigest())
if args.mode=='manual':
    inputs['supplied_mask_array_sha256']=hashlib.sha256(supplied.numpy().tobytes()).hexdigest()
start_mask = target * (1 - 2*CFG['initial_softness']) + CFG['initial_softness']
# 웹 실행은 항상 현재 목표로부터 독립적으로 시작합니다.
# 다른 목표의 과거 파일도 현재 목표로 재평가하며 자동으로 좋은 결과라고 가정하지 않습니다.
np.savetxt(OUT/'target.csv',target.numpy(),delimiter=',',fmt='%d')
np.savetxt(OUT/'start_continuous_mask.csv',start_mask.numpy(),delimiter=',')
metadata = dict(evaluation_contract_sha256=EVALUATION_CONTRACT,app_version='05.0', coordinate_version=COORDINATE_VERSION, worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), source_hashes=source_hashes, coordinate_adapter_sha256=hashlib.sha256((Path(__file__).parent/'coordinate_adapter.py').read_bytes()).hexdigest(), config=CFG, mode=args.mode, threshold=THRESHOLD, inputs=inputs,
                torch=torch.__version__, python=platform.python_version(),
                optics=dict(wavelength=193.368,NA=1.35,period=720,source='annular',
                            sigma_in=0.6,sigma_out=0.8,source_samples=31,focus=0,
                            reduction=0.25,index=1.44,mode='vector',method='abbe',
                            normalization_intensity=1))
(OUT/'settings.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print('고정 임계값:',THRESHOLD,'저장 폴더:',OUT)

logits = torch.nn.Parameter(torch.logit(start_mask))
optimizer = torch.optim.Adam([logits],lr=CFG['learning_rate'])
with (OUT/'training.csv').open('w',newline='',encoding='utf-8') as f:
    writer = csv.DictWriter(f,fieldnames=['iteration','loss','continuous_nominal','continuous_worst'])
    writer.writeheader()
    # iteration=0 시작 상태부터 마지막 update 이후까지 평가.
    for iteration in (range(CFG['iterations']+1) if args.mode=='optimize' else []):
        if STOP is not None and STOP.exists():
            stopped=True
            break
        completed_iteration=iteration
        optimizer.zero_grad(set_to_none=True)
        mask = logits.sigmoid()
        aerial = simulate(mask)
        per_dose = torch.stack([F.mse_loss(torch.sigmoid(
            (aerial*d-THRESHOLD)/CFG['temperature']),target) for d in CFG['doses']])
        tv = (mask[1:]-mask[:-1]).abs().mean() + (mask[:,1:]-mask[:,:-1]).abs().mean()
        loss = per_dose.mean() + CFG['binary_weight']*(mask*(1-mask)).mean() + CFG['tv_weight']*tv
        if not torch.isfinite(loss):
            raise ValueError('손실이 유한하지 않습니다.')
        rows = measure(aerial.detach())
        row = dict(iteration=iteration,loss=float(loss.detach()),
                   continuous_nominal=score(rows)[1],continuous_worst=score(rows)[0])
        history.append(row); writer.writerow(row); f.flush()
        if iteration % CFG['evaluate_every']==0 or iteration==CFG['iterations']:
            np.savetxt(OUT/f'continuous_{iteration:03d}.csv',mask.detach().numpy(),delimiter=',')
            for threshold in CFG['mask_thresholds']:
                consider((mask.detach()>=threshold).float(),f'iter_{iteration}_t_{threshold:.2f}',iteration,threshold)
            print(f"반복 {iteration:02d} | loss={row['loss']:.6f} | 최선 이진 nominal={score(best['rows'])[1]:.4f}, worst={score(best['rows'])[0]:.4f}",flush=True)
        if iteration==CFG['iterations']:
            break
        loss.backward()
        if logits.grad is None or not torch.isfinite(logits.grad).all() or logits.grad.abs().max()==0:
            raise RuntimeError('유효한 마스크 기울기가 없습니다.')
        torch.nn.utils.clip_grad_norm_([logits],5.0)
        optimizer.step()

# 최선 후보 재실행 검증 및 저장. 모델 캐시에만 의존한 선택을 확인합니다.
with torch.no_grad():
    verified_aerial = simulate(best['mask']).detach().clone()
if not torch.allclose(verified_aerial,best['aerial'],atol=1e-6,rtol=1e-5):
    raise RuntimeError('같은 최선 마스크의 재계산 결과가 다릅니다. 캐시/결정성 점검 필요.')
final_rows = measure(verified_aerial)
pattern = (verified_aerial>=THRESHOLD).float()
np.savetxt(OUT/'best_aerial_raw.csv',verified_aerial.numpy(),delimiter=',')
np.savetxt(OUT/'best_printed_pattern.csv',pattern.numpy(),delimiter=',',fmt='%d')
Image.fromarray((pattern.numpy()*255).astype(np.uint8)).save(OUT/'best_printed_pattern.png')
with (OUT/'candidates.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
summary=dict(app_version='05.0', coordinate_version=COORDINATE_VERSION,baseline_metrics=baseline_rows,mask_changed_pixels=int((best['mask'].bool()!=target.bool()).sum()),candidate=best['label'],iteration=best['iteration'],mask_threshold=best['threshold'],
             fixed_resist_threshold=THRESHOLD,mode=args.mode,stopped=stopped,completed_iteration=completed_iteration,metrics=final_rows,simulator_calls=calls,
             elapsed_seconds=time.perf_counter()-started,
             selection=('maximum worst-dose IoU, then nominal IoU; initial binary included' if args.mode=='optimize' else 'evaluate supplied mask without optimization or candidate replacement'),
             limitation='Dose sensitivity experiment, not a calibrated process window or manufacturing qualification.')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
initial_pattern=(initial_aerial>=THRESHOLD).float()
np.savetxt(OUT/'initial_printed_pattern.csv',initial_pattern.numpy(),delimiter=',',fmt='%d')
Image.fromarray((initial_pattern.numpy()*255).astype(np.uint8)).save(OUT/'initial_printed_pattern.png')
(OUT/'comparison_4stage.png').write_bytes(comparison_png(target.numpy(),initial_pattern.numpy(),best['mask'].numpy(),pattern.numpy(),mode=args.mode))

fig,axs=plt.subplots(2,3,figsize=(13,8),layout='constrained')
for ax,data,title in zip(axs.flat,[target,best['mask'],pattern,
      (initial_aerial>=THRESHOLD).float(),pattern-target],
      ['Target','Selected binary mask' if args.mode=='optimize' else 'Supplied binary mask','Simulated output','Target-mask output','Extra (+) / Missing (-)']):
    error='Extra' in title
    ax.imshow(data.numpy(),cmap='bwr' if error else 'gray',vmin=-1 if error else 0,vmax=1)
    ax.set_title(title);ax.axis('off')
axs[1,2].plot([h['iteration'] for h in history],[h['loss'] for h in history])
axs[1,2].set(title='Training objective',xlabel='Iteration',ylabel='Loss')
fig.savefig(OUT/'comparison.png',dpi=180)
plt.close(fig)
print(json.dumps(summary,indent=2,ensure_ascii=False))
print('완료. 결과 폴더:',OUT)
print('MASKSTUDIO_RESULT=' + str(OUT.resolve()), flush=True)
