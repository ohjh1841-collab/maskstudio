"""GDS bridge. Fixed 0.720 um wafer-equivalent field; nodal grid, not 81 cells.

Binary GDS is a nearest-node, clipped Voronoi reconstruction. Round-trip
agreement checks representation only, not lithography or mask fabrication.
"""
from pathlib import Path
import hashlib, io, json, tempfile, zipfile
import numpy as np
from PIL import Image, ImageDraw
from workspace_core import binary, digest

FIELD = .720
DBU = .0005
GRID = 'nodal_81_span_720nm_y_down_v1'
LIMITATION = ('Wafer-equivalent research geometry; no reticle 4x scaling, '
              'no process calibration or foundry DRC/MRC. Pixel-to-polygon '
              'reconstruction is not the continuous optical mask model.')

def backend():
    try:
        import klayout.db as db
    except ImportError as e:
        raise RuntimeError('GDS 기능에 klayout 패키지가 필요합니다. Anaconda Prompt에서 python -m pip install klayout==0.30.12 를 실행하세요.') from e
    return db

def read_layout(data):
    if not data or len(data)>20*1024*1024:
        raise ValueError('20 MB 이하의 작은 GDS 파일을 선택하세요.')
    db=backend()
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'input.gds';p.write_bytes(data)
        layout=db.Layout();layout.read(str(p))
    if not np.isfinite(layout.dbu) or layout.dbu<=0:
        raise ValueError('유효하지 않은 GDS DBU입니다.')
    return layout

def inventory(layout):
    tops=[c.name for c in layout.top_cells()]
    layers=[dict(index=i,layer=layout.get_info(i).layer,datatype=layout.get_info(i).datatype)
            for i in layout.layer_indexes()]
    if not tops or not layers:raise ValueError('셀과 도형 레이어가 필요합니다.')
    return tops,layers

def field_box(cx,cy):
    if not np.isfinite([cx,cy]).all() or max(abs(cx),abs(cy))>100000:
        raise ValueError('좌표는 ±100000 um 범위의 유한수여야 합니다.')
    # Align to the half-nanometer export DBU, without rescaling source geometry.
    cx=round(float(cx)/DBU)*DBU;cy=round(float(cy)/DBU)*DBU
    return [cx-FIELD/2,cy-FIELD/2,cx+FIELD/2,cy+FIELD/2]

def validate_box(box):
    b=np.asarray(box,dtype=float)
    if b.shape!=(4,) or not np.isfinite(b).all() or not np.allclose(b[2:]-b[:2],FIELD,rtol=0,atol=1e-10):
        raise ValueError('현재 엔진은 정확히 0.720 × 0.720 um 영역만 지원합니다.')
    if not np.allclose(b/DBU,np.round(b/DBU),rtol=0,atol=1e-6):raise ValueError('ROI 좌표가 0.5 nm DBU에 맞지 않습니다.')
    if np.max(np.abs(b))>100001:raise ValueError('ROI 좌표 범위 초과')
    return b.tolist()

def clipped_region(layout,cell_name,layer_index,box):
    db=backend();box=validate_box(box)
    cell=layout.cell(cell_name)
    if cell is None or layer_index not in list(layout.layer_indexes()):raise ValueError('셀·레이어 선택 오류')
    # Iterator spatial filter preserves hierarchical transforms and limits work.
    q=db.Box(int(np.floor(box[0]/layout.dbu)),int(np.floor(box[1]/layout.dbu)),
             int(np.ceil(box[2]/layout.dbu)),int(np.ceil(box[3]/layout.dbu)))
    it=layout.begin_shapes_touching(cell.cell_index(),layer_index,q)
    region=db.Region();n=0
    while not it.at_end():
        n+=1
        if n>20000:raise ValueError('선택 영역의 도형이 너무 많습니다. 더 단순한 셀·레이어를 선택하세요.')
        shape=it.shape()
        if shape.is_polygon() or shape.is_box() or shape.is_path():
            region.insert(shape.polygon.transformed(it.trans()))
        it.next()
    region &= db.Region(q)
    region.merge()
    polys=[p.to_dtype(layout.dbu) for p in region.each()]
    vertices=sum(p.num_points() for p in polys)
    if len(polys)>2000 or vertices>100000:raise ValueError('선택 영역이 너무 복잡합니다. 작은 연구용 패턴으로 시작하세요.')
    return polys

def sample(polys,box):
    db=backend();x0,y0,x1,y1=validate_box(box)
    a=np.zeros((81,81),np.uint8)
    # Row zero is GDS y_max, so the displayed PNG and KLayout have the same orientation.
    xs=np.linspace(x0,x1,81);ys=np.linspace(y1,y0,81)
    for p in polys:
        b=p.bbox()
        for y in np.where((ys>=b.bottom-1e-12)&(ys<=b.top+1e-12))[0]:
            for x in np.where((xs>=b.left-1e-12)&(xs<=b.right+1e-12))[0]:
                if p.inside(db.DPoint(float(xs[x]),float(ys[y]))):a[y,x]=1
    return a

def preview(polys,box,size=520):
    x0,y0,x1,y1=box;im=Image.new('RGB',(size,size),'#142e2f');d=ImageDraw.Draw(im)
    def pts(points):return [((p.x-x0)/(x1-x0)*(size-1),(y1-p.y)/(y1-y0)*(size-1)) for p in points]
    for p in polys:
        d.polygon(pts(p.each_point_hull()),fill='#edf3df')
        for k in range(p.holes()):d.polygon(pts(p.each_point_hole(k)),fill='#142e2f')
    return im

def import_target(data,name,cell,layer,box):
    layout=read_layout(data);polys=clipped_region(layout,cell,layer,box);a=sample(polys,box)
    info=layout.get_info(layer)
    border=int(a[0].sum()+a[-1].sum()+a[1:-1,0].sum()+a[1:-1,-1].sum())
    meta=dict(schema='maskstudio.input.v1',target_sha256=digest(a),source_sha256=hashlib.sha256(data).hexdigest(),
              gds=dict(schema='maskstudio.gds.v1',filename=Path(name).name,cell=cell,layer=info.layer,datatype=info.datatype,
                       input_dbu_um=layout.dbu,roi_um=validate_box(box),grid=GRID,field_um=FIELD,
                       sample_pitch_nm=9.0,row_zero='y_max',units='wafer_equivalent_um',border_samples=border,
                       export_dbu_um=DBU,limitation=LIMITATION))
    return a,meta,preview(polys,box)

def pixel_region(a,box):
    db=backend();a=binary(a);x0,y0,x1,y1=validate_box(box)
    xs=np.linspace(x0,x1,81);ys=np.linspace(y0,y1,81)
    xe=np.r_[x0,(xs[:-1]+xs[1:])/2,x1];ye=np.r_[y0,(ys[:-1]+ys[1:])/2,y1]
    xi=np.rint(xe/DBU).astype(np.int64);yi=np.rint(ye/DBU).astype(np.int64)
    r=db.Region()
    for row in range(81):
        line=a[row];edges=np.diff(np.r_[0,line,0].astype(int))
        for left,right in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
            j=80-row;r.insert(db.Box(int(xi[left]),int(yi[j]),int(xi[right]),int(yi[j+1])))
    r.merge();return r

def export_bundle(target,mask,output,meta,provenance=None):
    db=backend();target=binary(target);mask=binary(mask);output=binary(output)
    if meta.get('target_sha256')!=digest(target):raise ValueError('GDS 원본 기록과 현재 목표가 다릅니다. 원래 GDS를 다시 적용하세요.')
    g=meta.get('gds',{})
    if g.get('schema')!='maskstudio.gds.v1' or g.get('grid')!=GRID or g.get('units')!='wafer_equivalent_um':
        raise ValueError('검증된 GDS 좌표 기록이 없습니다.')
    box=validate_box(g['roi_um']);ly=db.Layout();ly.dbu=DBU;cell=ly.create_cell('MASKSTUDIO_ROI')
    names=['TARGET','SELECTED_MASK','PREDICTED_OUTPUT'];arrays=[target,mask,output]
    rows=[]
    for number,name,a in zip([10,20,30],names,arrays):
        idx=ly.layer(number,0);cell.shapes(idx).insert(pixel_region(a,box));rows.append(dict(layer=number,datatype=0,name=name,sha256=digest(a)))
    # ROI on its own layer; never injected into target/mask layers.
    cell.shapes(ly.layer(99,0)).insert(db.Box(*[int(round(v/DBU)) for v in box]))
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'maskstudio_roi.gds';options=db.SaveLayoutOptions();options.gds2_max_vertex_count=180;options.gds2_multi_xy_records=False
        ly.write(str(path),options);data=path.read_bytes()
    check=read_layout(data);checks=[]
    for row,a in zip(rows,arrays):
        li=check.find_layer(row['layer'],0)
        recovered=sample(clipped_region(check,'MASKSTUDIO_ROI',li,box),box)
        differences=int(np.count_nonzero(recovered!=a));checks.append(dict(layer=row['layer'],different_samples=differences))
        if differences:raise ValueError('GDS 재입력 검증 실패: '+str(checks))
    manifest=dict(schema='maskstudio.gds_export.v1',source=meta,provenance=provenance or {},layers=rows,
                  roi_layer=99,round_trip=checks,gds_sha256=hashlib.sha256(data).hexdigest(),
                  reconstruction='Nearest-node clipped Voronoi, half-width endpoint cells; not continuous mask reconstruction',limitation=LIMITATION)
    text=('Mask Studio GDS bridge\nOpen maskstudio_roi.gds in KLayout.\n'
          '10/0 target; 20/0 selected mask; 30/0 predicted binary output; 99/0 ROI.\n'
          'Toggle one layer at a time. Units: wafer-equivalent micrometers.\n'
          'This file contains the selected ROI only, not the original full chip.\n'+LIMITATION+'\n')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('maskstudio_roi.gds',data);z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2));z.writestr('README.txt',text)
    return data,buf.getvalue(),manifest

def demo_gds():
    db=backend();ly=db.Layout();ly.dbu=DBU;top=ly.create_cell('DEMO_TOP');sub=ly.create_cell('ASYMMETRIC_F')
    # Hierarchical, translated source; exact half-grid boundaries avoid sampling ambiguity.
    from analysis_core import make_pattern
    box=field_box(0,0)
    sub.shapes(ly.layer(1,0)).insert(pixel_region(make_pattern('비대칭 F자 · 좌표 확인'),box))
    top.insert(db.CellInstArray(sub.cell_index(),db.Trans(2000,4000)))
    top.shapes(ly.layer(2,0)).insert(pixel_region(make_pattern('밀집 사각형'),field_box(1,2)))
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'demo.gds';ly.write(str(p));return p.read_bytes()
