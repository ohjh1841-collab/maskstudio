"""Adapter for the user's audited TorchLitho installation. No files patched."""
from pathlib import Path
import sys, hashlib
import numpy as np
from core import OPTICS, binary
from coordinate_adapter import verify_sources, install_pixel_adapter
class Engine:
    def __init__(self,root):
        import torch
        self.torch=torch;self.root=Path(root)
        torch.set_num_threads(max(1,min(4,torch.get_num_threads())))
        self.hashes=verify_sources(self.root)
        base=self.root/'src/models/litho';sys.path.insert(0,str(base))
        from ImagingModel import ImagingModel
        from Mask import Mask
        self.model=ImagingModel();m=self.model
        m.Mask=Mask.CreateMask('line');m.Mask.MaskType='2DPixel';m.Mask.Nf=m.Mask.Ng=81
        m.Mask.Period_X=m.Mask.Period_Y=OPTICS['period']
        m.Source.Wavelength=OPTICS['wavelength'];m.Source.PntNum=31
        m.Source.PolarizationType='t_pol';m.Source.AdvancedParametersEnable=0;m.Source.PSFEnable=False
        m.Projector.NA=1.35;m.Projector.Reduction=.25;m.Projector.LensType='Immersion';m.Projector.Index_ImmersionLiquid=1.44
        m.Numerics.SampleNumber_Source=31
        for name in ['SampleNumber_Mask_X','SampleNumber_Mask_Y','SampleNumber_Wafer_X','SampleNumber_Wafer_Y']:setattr(m.Numerics,name,81)
        m.Numerics.ImageCalculationMethod='abbe';m.Numerics.ImageCalculationMode='vector';m.Numerics.Normalization_Intensity=1
        m.Receipe.Focus=0;m.Receipe.FocusRange=torch.tensor([0.])
        install_pixel_adapter(m.Mask)
        for name in ['Source.py','functions/CalculateNormalImage.py','ProjectionObjective.py','Receipe.py','Numerics.py']:
            self.hashes[name]=hashlib.sha256((base/name).read_bytes()).hexdigest()
    def source(self,p):
        s=self.model.Source
        for key,value in p.items():
            if key not in ('id','name'):setattr(s,key,value)
        d=s.Calc_SourceSimple()
        arr=np.column_stack([v.detach().cpu().numpy().reshape(-1).copy() for v in (d.X,d.Y,d.Value)])
        if len(arr)==0 or not np.isfinite(arr).all() or arr[:,2].sum()<=0:raise ValueError('조명 샘플이 비어 있거나 유효하지 않습니다.')
        return arr
    def simulate(self,mask,p,focus=0.):
        t=self.torch;self.source(p);self.model.Mask.Feature=t.from_numpy(binary(mask).copy())
        self.model.Receipe.Focus=0
        self.model.Receipe.FocusRange=t.tensor([float(focus)])
        with t.no_grad(): raw=self.model.CalculateAerialImage().Intensity
        if t.is_complex(raw):
            if raw.imag.abs().max()>1e-6*raw.real.abs().max().clamp_min(1):raise ValueError('광학 출력 허수부가 큽니다.')
            raw=raw.real
        a=raw.detach().cpu().numpy().squeeze().copy()
        if a.shape!=(81,81) or not np.isfinite(a).all() or a.min() < -1e-6:raise ValueError('광학 출력 검증에 실패했습니다.')
        return a
