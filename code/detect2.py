"""Earthwork detector: DINOv2 embeddings of LiDAR relief crops + logistic regression.
Fair check first: leave-one-site-out ranking of every known site, then scan for new candidates."""
import os, glob, json, numpy as np, pandas as pd, pyreadr, rasterio, torch, timm
from scipy import ndimage
from pyproj import Transformer
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(12)
WIN, STRIDE, RES = 160, 64, 2.0          # 320 m window, 128 m step, 2 m pixels
OUT = 'det2'; TRAIN_PRE = ('RIB_A01_2014', 'BON_A01_2013', 'HUM_A01_2013'); os.makedirs(OUT, exist_ok=True)
inv = pd.read_csv('data/inv.csv').set_index('filename')
ew = list(pyreadr.read_r('data/zenodo/repo/ade2541-1.0.0/Database/Earthworks.rds').values())[0]
prec = ew[ew.Database == 'TREES/INPE']

def norm(a):
    lo, hi = np.nanpercentile(a, [5, 95]); return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)

def tile_rgb(d):
    dtm = rasterio.open(f'{d}/dtm.tif'); z = dtm.read(1)
    r8 = z - ndimage.uniform_filter(z, 17); r15 = z - ndimage.uniform_filter(z, 31)
    svf = rasterio.open(f'{d}/svf.tif').read(1)
    cov = rasterio.open(f'{d}/coverage.tif').read(1) > 0.5
    return (np.dstack([norm(r8), norm(r15), norm(svf)]) * 255).astype('uint8'), cov, dtm.transform

model = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def embed(crops):
    out = []
    for i in range(0, len(crops), 64):
        x = torch.tensor(np.stack(crops[i:i + 64])).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=224, mode='bilinear', align_corners=False)
        with torch.no_grad(): f = model((x - mean) / std).numpy()
        out.append(f / np.linalg.norm(f, axis=1, keepdims=True))
    return np.concatenate(out) if out else np.zeros((0, 384))

tiles = sorted(t for t in glob.glob('out_2m/*/dtm.tif') if os.path.exists(t.replace('dtm.tif', 'coverage.tif'))); grid, pos = [], []
hard = pd.read_csv('det/candidates_PRIVATE.csv'); hardneg = []
for n, t in enumerate(tiles, 1):
    d = os.path.dirname(t); name = os.path.basename(d)
    rgb, cov, tf = tile_rgb(d)
    zone = inv.loc[name + '.laz', 'utmzone']
    tr = Transformer.from_crs('EPSG:4326', f'+proj=utm +zone={zone[:-1]} +south +ellps=GRS80 +units=m', always_xy=True)
    inv_tr = Transformer.from_crs(f'+proj=utm +zone={zone[:-1]} +south +ellps=GRS80 +units=m', 'EPSG:4326', always_xy=True)
    allpx = [~tf * tr.transform(lo, la) for lo, la in zip(ew.Longitude, ew.Latitude)]
    H, W = cov.shape; crops, meta = [], []
    for r in range(0, H - WIN + 1, STRIDE):
        for c in range(0, W - WIN + 1, STRIDE):
            if cov[r:r + WIN, c:c + WIN].mean() < 0.85: continue
            cc, rc = c + WIN / 2, r + WIN / 2
            near = min([np.hypot(cc - x, rc - y) * RES for x, y in allpx] or [1e9])
            lon, lat = inv_tr.transform(*(tf * (cc, rc)))
            crops.append(rgb[r:r + WIN, c:c + WIN]); meta.append((name, r, c, lon, lat, near))
    for lo, la in zip(prec.Longitude, prec.Latitude):        # positives: precise known sites, 8 flips/rotations x shifts
        x, y = ~tf * tr.transform(lo, la)
        for dx in (-12, 0, 12):
            for dy in (-12, 0, 12):
                r, c = int(y - WIN / 2 + dy), int(x - WIN / 2 + dx)
                if r < 0 or c < 0 or r + WIN > H or c + WIN > W or cov[r:r + WIN, c:c + WIN].mean() < 0.85: continue
                for k in range(4):
                    for fl in (False, True):
                        a = np.rot90(rgb[r:r + WIN, c:c + WIN], k); a = a[:, ::-1] if fl else a
                        pos.append((f'{lo:.5f},{la:.5f}', np.ascontiguousarray(a), dx == 0 and dy == 0 and k == 0 and not fl))
    for _, hn in hard[hard.tile == name].iterrows():
        a0 = rgb[int(hn.row):int(hn.row) + WIN, int(hn.col):int(hn.col) + WIN]
        for k in range(4):
            for fl in (False, True):
                a = np.rot90(a0, k); hardneg.append(np.ascontiguousarray(a[:, ::-1] if fl else a))
    if crops:
        e = embed(crops); grid += [(m, v) for m, v in zip(meta, e)]
        Image.fromarray(rgb).save(f'{OUT}/{name}.jpg', quality=85)
    print(f'[embed {n}/{len(tiles)}] {name} crops={len(crops)} positives_so_far={len(pos)}', flush=True)

pe = embed([p[1] for p in pos]); sites = np.array([p[0] for p in pos]); center = np.array([p[2] for p in pos])
G = np.array([v for _, v in grid]); M = [m for m, _ in grid]
train_t = np.array([m[0].startswith(TRAIN_PRE) for m in M])
neg_idx = np.array([i for i, m in enumerate(M) if m[5] > 600 and train_t[i]])   # negatives: Acre training tiles, far from known sites
HN = embed(hardneg); print(f'hard negatives (streams, roads): {len(HN)}', flush=True)
print(f'sites with positives: {len(set(sites))}, positive crops: {len(pe)}, negatives: {len(neg_idx)}', flush=True)

def fit(Xp):
    X = np.vstack([Xp, G[neg_idx], HN]); y = np.r_[np.ones(len(Xp)), np.zeros(len(neg_idx) + len(HN))]
    return LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000).fit(X, y)

# FAIR CHECK: hold each known site out, train on the rest, see where it ranks among all far-away crops
loo = []
for s in sorted(set(sites)):
    clf = fit(pe[sites != s]); sc = float(np.median(clf.decision_function(pe[sites == s])))
    negsc = clf.decision_function(np.vstack([G[neg_idx], HN])); loo.append((s, round(float((negsc < sc).mean() * 100), 2)))
    print(f'[holdout] site {s}: scores above {loo[-1][1]}% of background', flush=True)

# STRICTER CHECK: sites within 5 km form one place; hide a whole place, train only on the other(s)
from pyproj import Geod
geod = Geod(ellps='WGS84'); us = sorted(set(sites)); place = {}
for s_ in us:
    lo_, la_ = map(float, s_.split(','))
    for p_, members in list(place.items()):
        lo2, la2 = map(float, members[0].split(','))
        if geod.inv(lo_, la_, lo2, la2)[2] < 5000: members.append(s_); break
    else: place[len(place)] = [s_]
lpo = []
for p_, members in place.items():
    held = np.isin(sites, members)
    if held.all(): continue
    clf = fit(pe[~held]); negsc = clf.decision_function(np.vstack([G[neg_idx], HN]))
    for s_ in members:
        sc = float(np.median(clf.decision_function(pe[sites == s_]))); lpo.append((f'place {p_ + 1}', s_, round(float((negsc < sc).mean() * 100), 2)))
        print(f'[place-holdout] place {p_ + 1} hidden, site scores above {lpo[-1][2]}% of background', flush=True)
clf = fit(pe); S = clf.decision_function(G)
order = np.argsort(-S); picked = []
for i in order:
    m = M[i]
    if m[5] < 500 or train_t[i]: continue                      # scan NEW ground only
    if any(m[0] == p[0] and abs(m[1] - p[1]) < WIN and abs(m[2] - p[2]) < WIN for p in picked): continue
    picked.append(m + (float(S[i]),))
    if len(picked) >= 30: break
np.save(f'{OUT}/scores.npy', S); pd.DataFrame(M, columns=['tile','row','col','lon','lat','dist_known_m']).assign(score=S).to_csv(f'{OUT}/all_scores_PRIVATE.csv', index=False)
pd.DataFrame(picked, columns=['tile', 'row', 'col', 'lon', 'lat', 'dist_known_m', 'score']).to_csv(f'{OUT}/candidates_PRIVATE.csv', index=False)
# contact sheet (no coordinates on it)
th = 240; sheet = Image.new('RGB', (6 * th, 5 * (th + 22)), 'white'); dr = ImageDraw.Draw(sheet)
cache = {}
for k, (name, r, c, *_rest) in enumerate(picked):
    if name not in cache: cache[name] = Image.open(f'{OUT}/{name}.jpg')
    im = cache[name].crop((c, r, c + WIN, r + WIN)).resize((th, th))
    x, y = (k % 6) * th, (k // 6) * (th + 22); sheet.paste(im, (x, y + 22)); dr.text((x + 4, y + 4), f'#{k + 1}  score {_rest[-1]:.1f}', fill='black')
sheet.save(f'{OUT}/candidates_sheet.jpg', quality=88)
json.dump({'holdout': loo, 'place_holdout': lpo, 'n_hard_negatives': int(len(HN)), 'scan_tiles': sorted(set(m[0] for m in M if not m[0].startswith(TRAIN_PRE))), 'n_tiles': len(tiles), 'n_crops': len(G)}, open(f'{OUT}/report.json', 'w'), indent=1)
print('DETECT DONE', json.dumps({'holdout': loo}), flush=True)
