"""Audited pixel-spectrum adapter. Scope: 2DPixel, vector Abbe, single focus."""
import hashlib
from pathlib import Path
COORDINATE_VERSION = 'pixel_spectrum_yx_to_xy_v1'
EXPECTED = {'Mask.py': 'fe600cb08b9e162cfa0b652c56a55ee30c9d4ab7c75785b7fb72949f6e5893ab', 'ImagingModel.py': '910b69c098fec1d14b296e9ccab8822d4bd53b43bc2b704e097cbe16e35c991f', 'Calculate2DAerialImage.py': 'a51269f17f22162415e93cb804a4c19fb9a2d11cbed64108f5224be441be30e6'}

def verify_sources(root):
    base = Path(root)/'src/models/litho'
    actual = {}
    for name, expected in EXPECTED.items():
        path = base/('functions' if name == 'Calculate2DAerialImage.py' else '')/name
        # Universal newline normalization permits identical Windows CRLF sources.
        digest = hashlib.sha256(path.read_text(encoding='utf-8-sig').encode()).hexdigest()
        actual[name] = digest
        if digest != expected:
            raise RuntimeError('검토한 TorchLitho 소스와 다릅니다: '+str(path)+
                               '. 자동 좌표 보정을 중단합니다. 해당 파일을 다시 확인하세요.')
    return actual

def install_pixel_adapter(mask):
    if getattr(mask, '_maskstudio_coordinate_version', None):
        raise RuntimeError('좌표 어댑터 중복 적용')
    original = mask.CalculateMaskSpectrum
    def spectrum_xy(projector, source):
        spectrum, f, g, blank = original(projector, source)
        if mask.MaskType.lower() != '2dpixel':
            raise RuntimeError('이 어댑터는 2DPixel 전용입니다.')
        if tuple(spectrum.shape) != (len(g), len(f)):
            raise ValueError('픽셀 스펙트럼의 Y,X 크기가 예상과 다릅니다.')
        # PixelMask yields [g,f]; Abbe meshgrid and analytic 2D masks use [f,g].
        # Tensor operations retain the autograd graph. Never rotate by target IoU.
        return spectrum.transpose(0,1).contiguous(), f, g, (None if blank is None else blank.transpose(0,1).contiguous())
    mask.CalculateMaskSpectrum = spectrum_xy
    mask._maskstudio_coordinate_version = COORDINATE_VERSION
    return original
