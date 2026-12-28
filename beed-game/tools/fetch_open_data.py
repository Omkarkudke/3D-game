"""Downloads open map data for the play area and writes ../data/open_data.json.

Sources: Overture Maps (buildings from OpenStreetMap, Google Open Buildings and Microsoft; places; roads) and
Google Open Buildings 2.5D Temporal (building heights, 2023). No Google Maps or Street View content.
Run: python beed-game/tools/fetch_open_data.py [overture-release]     about half a minute
Needs: numpy shapely pyarrow pyproj rasterio
"""
import json,os,sys,urllib.request as U
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
import numpy as np,pyarrow as pa,pyarrow.compute as pc,pyarrow.fs as fs,pyarrow.parquet as pq
import rasterio,shapely
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from shapely.geometry import shape

REPO=Path(__file__).resolve().parents[2];RELEASE=sys.argv[1] if len(sys.argv)>1 else '2026-12-16.0'
X0,Y0,X1,Y1=75.7430,18.9872,75.7613,18.9971          # lon/lat box around the play area
CA=os.environ.get('SSL_CERT_FILE') or os.environ.get('CURL_CA_BUNDLE');PX=os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
kw=dict(anonymous=True,region='us-west-2')
if CA: kw['tls_ca_file_path']=CA;os.environ['CURL_CA_BUNDLE']=CA
if PX:
    u=urlparse(PX);kw['proxy_options']=dict(scheme=u.scheme,host=u.hostname,port=u.port,**({'username':u.username,'password':u.password} if u.username else {}));os.environ['GDAL_HTTP_PROXY']=PX
s3=fs.S3FileSystem(**kw)

def overture(theme,typ):
    base=f'overturemaps-us-west-2/release/{RELEASE}/theme={theme}/type={typ}/'
    fl=[f for f in s3.get_file_info(fs.FileSelector(base)) if f.size>0]
    def scan(f):
        p=pq.ParquetFile(s3.open_input_file(f.path));m=p.metadata;n=[m.row_group(0).column(j).path_in_schema for j in range(m.num_columns)];ix={k:n.index('bbox.'+k) for k in('xmin','xmax','ymin','ymax')};hit=[]
        for r in range(m.num_row_groups):
            g=m.row_group(r);s=lambda k:g.column(ix[k]).statistics
            if s('xmin').min<=X1 and s('xmax').max>=X0 and s('ymin').min<=Y1 and s('ymax').max>=Y0: hit.append(r)
        out=[]
        for r in hit:
            T=p.read_row_group(r);b=T['bbox'].combine_chunks();
            k=pc.and_(pc.and_(pc.less_equal(b.field('xmin'),X1),pc.greater_equal(b.field('xmax'),X0)),pc.and_(pc.less_equal(b.field('ymin'),Y1),pc.greater_equal(b.field('ymax'),Y0)));T=T.filter(k)
            if len(T): out.append(T)
        return out
    with ThreadPoolExecutor(48) as ex: o=[t for r in ex.map(scan,fl) for t in r]
    T=pa.concat_tables(o,promote_options='permissive').to_pylist();print(typ,len(T));return T

def heights():
    os.environ['GDAL_DISABLE_READDIR_ON_OPEN']='EMPTY_DIR'
    tr=Transformer.from_crs(4326,32643,always_xy=True).transform
    x0,y0=tr(X0,Y0);x1,y1=tr(X1,Y1);x0-=30;y0-=30;x1+=30;y1+=30
    W,H=int((x1-x0)*2),int((y1-y0)*2);out=None
    for f in ('v1/manifests/39_EPSG_32643_2023_06_30.json','v1/manifests/3b_EPSG_32643_2023_06_30.json'):
        m=json.loads(U.urlopen('https://storage.googleapis.com/open-buildings-temporal-data/'+f,timeout=40).read());pre=m['uriPrefix'].replace('gs://','/vsicurl/https://storage.googleapis.com/')
        for s in m['tilesets'][0]['sources']:
            a=s['affineTransform'];tx,ty=a['translateX'],a['translateY'];w=s['dimensions']['width']*.5;h=s['dimensions']['height']*.5
            if tx<x1 and tx+w>x0 and ty>y0 and ty-h<y1:
                with rasterio.open(pre+s['uris'][0]) as r:
                    d=r.read(window=from_bounds(x0,y0,x0+W/2,y0+H/2,r.transform),boundless=True,fill_value=0,out_shape=(r.count,H,W)).astype('f4');d=np.nan_to_num(d,nan=0,posinf=0,neginf=0);d[np.abs(d)>1e4]=0
                    out=d if out is None else np.maximum(out,d)
    return out,x0,y0,W,H

with ThreadPoolExecutor(4) as ex:
    fb,fp,fs_,fh=ex.submit(overture,'buildings','building'),ex.submit(overture,'places','place'),ex.submit(overture,'transportation','segment'),ex.submit(heights)
    BLD,PLC,SEG,(hg,x0,y0,W,H)=fb.result(),fp.result(),fs_.result(),fh.result()
def transform(f,g): return shapely.transform(g,lambda c:np.stack(f(c[:,0],c[:,1]),1))
lm=json.load(open(str(REPO)+'/3D game/data/beed_landmarks.json'))['origin'];K=(lm['lon'],lm['lat'],lm['metres_per_deg_lon'],lm['metres_per_deg_lat'])
loc=lambda x,y,z=None:((np.asarray(x)-K[0])*K[2],(np.asarray(y)-K[1])*K[3])
A=shape(json.load(open(str(REPO)+'/3D game/data/play_area.geojson'))['features'][0]['geometry'])
tr=Transformer.from_crs(4326,32643,always_xy=True).transform;T=from_origin(x0,y0+H/2,.5,.5)
B=[r for r in BLD];geo=[shapely.from_wkb(r['geometry']) for r in B]
ut=[transform(tr,g) for g in geo];lab=rasterize(((g,i+1) for i,g in enumerate(ut)),(H,W),transform=T,dtype='int32')
order=np.argsort(lab.ravel(),kind='stable');lv=lab.ravel()[order];hv=hg[1].ravel()[order];pv=hg[2].ravel()[order]
s=np.searchsorted(lv,np.arange(1,len(B)+2));out=[];hs=[]
for i,(r,g) in enumerate(zip(B,geo)):
    if not A.buffer(.0003).intersects(g): continue
    a,b=s[i],s[i+1];h=float(np.percentile(hv[a:b],80)) if b>a else 0;p=float(pv[a:b].mean()) if b>a else 0
    q=transform(loc,g);q=max(q.geoms,key=lambda z:z.area) if q.geom_type=='MultiPolygon' else q
    d=r['sources'][0]['dataset'];out.append({'s':{'OpenStreetMap':'o','Google Open Buildings':'g','Microsoft ML Buildings':'m'}[d],'id':r['sources'][0]['record_id'] or r['id'],'h':round(h,1),'p':round(p,2),'c':round(r['sources'][0].get('confidence') or 1,2),'xy':[[round(x,2),round(y,2)] for x,y in list(q.exterior.coords)[:-1]]});hs.append((d,h,p,q.area))
h=np.array([x[1] for x in hs]);print(len(out),'heights',np.percentile(h,[10,25,50,75,90,99]).round(1),'presence<.25:',sum(x[2]<.25 for x in hs))
P=[]
for r in PLC:
    g=shapely.from_wkb(r['geometry'])
    if A.intersects(g):
        x,y=loc(g.x,g.y);t=(r.get('taxonomy') or {});P.append({'n':r['names']['primary'],'k':t.get('hierarchy') or [],'c':round(r['confidence'],2),'st':r.get('operating_status'),'x':round(float(x),1),'y':round(float(y),1)})
print('places',len(P))
S=[]
for r in SEG:
    if r['sources'][0]['dataset']!='TomTom' or r['subtype']!='road': continue
    g=transform(loc,shapely.from_wkb(r['geometry']));S.append([[round(x,1),round(y,1)] for x,y in g.coords])
print('extra roads',len(S))
json.dump({'release':f'Overture Maps {RELEASE}; Google Open Buildings 2.5D Temporal 2023','buildings':out,'places':P,'roads':S},open(str(REPO)+'/beed-game/data/open_data.json','w'),ensure_ascii=False,separators=(',',':'))
