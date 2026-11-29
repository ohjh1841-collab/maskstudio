"""Deterministic SVG composition from the applied target, not simulation imagery."""
from html import escape
import numpy as np

LOGO='''<svg viewBox="0 0 40 40" fill="none" aria-hidden="true"><rect x="2" y="2" width="36" height="36" rx="3" stroke="#1c5861" stroke-width="1.5"/><path d="M10 28V12h7v10h6V12h7v16" stroke="#1c5861" stroke-width="3"/><path d="M25 5h10v10" stroke="#c88638" stroke-width="2"/></svg>'''

def plate_art(target):
    a=np.asarray(target)
    if a.shape!=(81,81):return ''
    # Merge horizontal runs to keep the small SVG lightweight.
    runs=[]
    for y,row in enumerate(a):
        x=0
        while x<81:
            if row[x]>.5:
                end=x+1
                while end<81 and row[end]>.5:end+=1
                runs.append(f'<rect x="{x}" y="{y}" width="{end-x}" height="1"/>');x=end
            else:x+=1
    shape=''.join(runs)
    return '''<svg viewBox="0 0 310 220" role="img" aria-label="현재 목표 패턴을 사용한 마스크 레이어 개념도"><defs><pattern id="dots" width="10" height="10" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".6" fill="#c9d4cb"/></pattern></defs><rect width="310" height="220" fill="url(#dots)"/><path d="M22 165L157 211L289 145M22 145L157 191L289 125" fill="none" stroke="#c1d0c5"/><path d="M22 125L157 171L289 105L154 60Z" fill="#ecf0e6" stroke="#b0c2b4"/><path d="M22 105L157 151L289 85L154 40Z" fill="#dce7db" fill-opacity=".5" stroke="#9fb8a9"/><path d="M22 85L157 131L289 65L154 20Z" fill="#193f48" stroke="#193f48"/><g transform="matrix(1.65 .56 -1.62 .81 154 20)" fill="#eaf4dc">'''+shape+'''</g><path d="M154 20V4M289 65H304M22 85H5" stroke="#c88638"/><circle cx="154" cy="20" r="3" fill="#c88638"/><path d="M43 90L43 120M267 75L267 105M157 131V164" stroke="#8ba79a" stroke-dasharray="3 4"/><text x="18" y="199" font-family="Consolas,monospace" font-size="8" fill="#668478" letter-spacing="1">APPLIED TARGET / 81 × 81</text><text x="219" y="14" font-family="Consolas,monospace" font-size="8" fill="#8b9b8e">LAYER STUDY</text></svg>'''

def header(page,target,connected):
    heads={
        '설계 작업실':('DESIGN WORKSPACE','빛을 계산하고,<br><em>패턴을 설계합니다.</em>','목표 패턴을 그리고, 마스크를 다듬고, 빛이 만든 출력을 확인하세요.'),
        '결과 분석':('RESULT INSPECTION','설계의 차이를,<br><em>선명하게 살펴봅니다.</em>','같은 기준으로 비교하는 목표와 출력. 패턴의 변화부터 노광량 민감도까지.'),
        '실험 기록':('EXPERIMENT ARCHIVE','설계의 과정을,<br><em>차곡차곡 기록합니다.</em>','완료된 실험의 조건과 결과를 다시 확인하세요.'),
        '작업 보관함':('PROJECT LIBRARY','생각이 멈춘 곳에서,<br><em>다시 설계합니다.</em>','목표, 마스크, 메모와 설정. 하나의 작업으로 보관하고 이어서 여세요.')}
    eyebrow,title,sub=heads[page]
    return f'''<div class="masthead"><strong>MASK STUDIO / COMPUTATIONAL LITHOGRAPHY</strong><span>LOCAL WORKSPACE — EDITION 05.1</span></div><div class="hero"><div class="hero-copy"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{sub}</p></div><div class="hero-art">{plate_art(target)}<div class="hero-art-label">현재 목표 패턴을 이용한 레이어 개념도</div></div></div><div class="spec-strip"><span><small>ENGINE</small><b>TorchLitho</b></span><span><small>WAVELENGTH</small><b>193.368 <small>nm</small></b></span><span><small>OPTICS</small><b>NA 1.35 / Vector Abbe</b></span><span><small>GRID</small><b>81 × 81</b></span></div>'''
