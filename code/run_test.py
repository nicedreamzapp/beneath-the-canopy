import os, sys, subprocess, json, numpy as np, pandas as pd, pyreadr
from pyproj import Transformer
from PIL import Image, ImageDraw
BASE='https://data.ornldaac.earthdata.nasa.gov/protected/cms/LiDAR_Forest_Inventory_Brazil/data/'
tiles=sys.argv[1:]
inv=pd.read_csv('data/inv.csv').set_index('filename')
ew=list(pyreadr.read_r('data/zenodo/repo/ade2541-1.0.0/Database/Earthworks.rds').values())[0]
os.makedirs('data/laz',exist_ok=True)
summary=[]
for i,f in enumerate(tiles,1):
    p=f'data/laz/{f}'
    if not os.path.exists(p):
        print(f'[{i}/{len(tiles)}] downloading {f}',flush=True)
        subprocess.run(['curl','-s','-n','-L','-c','data/ck','-b','data/ck','-o',p,BASE+f],check=True)
    out=f'out{os.environ.get("TAG","")}/{f[:-4]}'
    print(f'[{i}/{len(tiles)}] terrain stack {f}',flush=True)
    r=subprocess.run(['.venv/bin/python','bin/terrain_stack.py',out,p],capture_output=True,text=True)
    if r.returncode: print(r.stderr[-800:]); continue
    meta=json.load(open(f'{out}/meta.json'))
    zone=inv.loc[f,'utmzone']; tr=Transformer.from_crs('EPSG:4326',f'+proj=utm +zone={zone[:-1]} +south +ellps=GRS80 +units=m',always_xy=True)
    x0,y0,x1,y1=meta['bounds']
    pts=[]
    for lon,lat in zip(ew.Longitude,ew.Latitude):
        x,y=tr.transform(lon,lat)
        if x0-300<=x<=x1+300 and y0-300<=y<=y1+300: pts.append(((x-x0)/meta['res_m'],(y1-y)/meta['res_m']))
    for layer in ('composite','slrm','svf'):
        im=Image.open(f'{out}/{layer}.png').convert('RGB'); d=ImageDraw.Draw(im)
        for px,py in pts: rr=60/meta['res_m']; d.ellipse([px-rr,py-rr,px+rr,py+rr],outline=(255,255,0),width=4)
        im.save(f'{out}/{layer}_known.png')
    meta['known_sites_in_view']=len(pts); json.dump(meta,open(f'{out}/meta.json','w'),indent=1)
    summary.append((f,meta['shape'],meta['ground_classified'],len(pts)))
    print(f'[{i}/{len(tiles)}] done {f} shape={meta["shape"]} classified={meta["ground_classified"]} known_sites={len(pts)}',flush=True)
print('ALL DONE',summary)
