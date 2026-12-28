"""Sculpts the Shivaji Maharaj statue and writes ../statue_data.js (two levels of detail).

Horse: Poly Haven "Horse Statue 01" (CC0), re-posed from rearing to a walk with one foreleg raised.
Rider, tack, mane and tail: modelled here as distance fields, by eye from a reference photo.
Run: python beed-game/tools/build_statue.py    (about half a minute)
Needs: numpy scipy scikit-image trimesh fast-simplification, and Git LFS for the horse model.
"""
import sys,json
from pathlib import Path
import numpy as np,trimesh
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra,connected_components
from scipy.spatial import cKDTree
from scipy.interpolate import splprep,splev
from skimage import measure
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];ARGV=sys.argv

# ---------------------------------------------------------------- rider (distance fields -> meshes)
H=.0115
def grid(lo,hi,h=H):
    ax=[np.arange(l,u,h,dtype=np.float32) for l,u in zip(lo,hi)];return np.stack(np.meshgrid(*ax,indexing='ij'),-1)
ln=lambda v:np.sqrt((v*v).sum(-1))
A=lambda *v:np.array(v,np.float32)
def ell(p,c,r): q=(p-A(*c))/A(*r);k0=ln(q);k1=ln(q/A(*r));return k0*(k0-1)/np.maximum(k1,1e-6)
def cap(p,a,b,r0,r1=None):
    a,b=A(*a),A(*b);r1=r0 if r1 is None else r1;ba=b-a;h=np.clip(((p-a)@ba)/(ba@ba),0,1);return ln(p-a-h[...,None]*ba)-(r0+(r1-r0)*h)
def su(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1);return b+(a-b)*h-k*h*(1-h)
def rbox(p,c,b,r,R=None):
    q=p-A(*c); q=q if R is None else q@R.astype(np.float32); d=np.abs(q)-A(*b);return ln(np.maximum(d,0))+np.minimum(d.max(-1),0)-r
def torus(p,c,ax,R,r,sq=(1,1)):
    ax=A(*ax)/np.linalg.norm(ax);q=p-A(*c);y=q@ax;l=ln(q-y[...,None]*ax);return np.sqrt(((l-R)*sq[0])**2+(y*sq[1])**2)-r
def chain(p,pts,k=.02):
    d=None
    for (a,ra),(b,rb) in zip(pts[:-1],pts[1:]): e=cap(p,a,b,ra,rb); d=e if d is None else su(d,e,k)
    return d
def mesh(f,lo,hi,h=H):
    d=f(grid(lo,hi,h));v,t,_,_=measure.marching_cubes(d,0,spacing=(h,)*3);m=trimesh.Trimesh(v+np.array(lo),t);assert m.volume>0,'surface is inside out';return m
def rotz(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])

def body(p):
    x,y,z=p[...,0],p[...,1],p[...,2];an=np.arctan2(z,x-.0)
    pel=ell(p,(0,0,0),(.165,.14,.20))
    d=su(pel,ell(p,(.012,.17,0),(.140,.17,.168)),.07)
    d=su(d,ell(p,(.015,.37,0),(.152,.21,.205)),.08)
    d=su(d,ell(p,(.045,.43,.075),(.095,.10,.110)),.06);d=su(d,ell(p,(.045,.43,-.075),(.095,.10,.110)),.06)
    d=su(d,cap(p,(-.005,.515,-.185),(-.005,.515,.185),.072),.06)
    d=su(d,cap(p,(.01,.55,0),(.03,.68,0),.066,.058),.05)
    # gathered coat above and below the sash
    f=np.exp(-((y-.06)/.12)**2)*.0055*np.sin(an*26)+np.exp(-((y-.24)/.09)**2)*.0035*np.sin(an*18+1);d=d+f
    # crossed lapel of the angrakha
    lap=np.abs((z*.80+(y-.34)*.60))-.012;d=np.maximum(d,-np.maximum(lap-.0,np.abs(d+.004)-.007)*1.) if False else d-.006*np.exp(-(lap/.012)**2)*(x>0)*(y>.12)*(y<.56)
    # collar
    d=su(d,torus(p,(.022,.60,0),(.15,1,0),.066,.013),.012)
    # sash: twisted cloth round the waist, knot and hanging ends
    q=torus(p,(.0,.115,0),(0.04,1,0),.152,.036,(1.,.62));q=q+.005*np.sin(an*9+y*95);sz=np.sqrt(((x)/.95)**2+(z/1.13)**2)
    q=np.sqrt((sz-.128)**2+((y-.115)*.62)**2)-.034+.0045*np.sin(an*7+y*110);d=su(d,q,.012)
    d=su(d,ell(p,(.135,.10,.075),(.04,.045,.04)),.015)
    for a,b in (((.15,.09,.08),(.235,-.20,.16)),((.14,.08,.10),(.20,-.15,.215))): d=np.minimum(d,cap(p*A(1,1,1),a,b,.018,.034)+.004*np.sin(z*190))
    # shoulder sash (diagonal, right shoulder to left hip) and sword belt
    pl=np.abs((y-.33)*.66-z*.75)
    tor=su(ell(p,(.012,.17,0),(.140,.17,.168)),ell(p,(.015,.37,0),(.152,.21,.205)),.08);tor=su(tor,cap(p,(-.005,.515,-.185),(-.005,.515,.185),.072),.06);tor=su(tor,ell(p,(.045,.43,.075),(.095,.10,.110)),.06);tor=su(tor,ell(p,(.045,.43,-.075),(.095,.10,.110)),.06)
    d=su(d,np.maximum(np.maximum(pl-.030,tor-.017+.003*np.cos(pl*260)),.11-y),.006)
    return d
def head(p):
    x,y,z=p[...,0],p[...,1],p[...,2];az=np.abs(z);m=np.stack([x,y,az],-1)
    d=ell(p,(.030,.815,0),(.100,.118,.084));d=su(d,ell(p,(.068,.760,0),(.070,.080,.058)),.04)   # skull, face
    d=su(d,cap(p,(.06,.715,0),(.106,.708,0),.040,.032),.03)                                       # jaw, chin
    d=su(d,cap(m,(.112,.835,.012),(.098,.832,.052),.013,.011),.014)                               # brow
    d=su(d,cap(m,(.098,.785,.045),(.070,.79,.066),.016),.02)                                      # cheekbones
    e=ell(m,(.126,.814,.033),(.013,.0135,.020));d=-su(-d,e,.012);d=np.minimum(d,ell(m,(.1015,.812,.033),(.0175,.0135,.0175)));up=np.maximum(ell(m,(.1005,.812,.033),(.0205,.0165,.0205)),np.maximum(-(y-.8175-.18*(az-.033)*0),-(-y+.0)-9));lo=np.maximum(ell(m,(.1005,.812,.033),(.0195,.0155,.0200)),y-.8035);d=su(d,np.minimum(up,lo),.003)  # eyes and lids
    nose=su(cap(p,(.128,.822,0),(.160,.785,0),.0095,.0125),cap(p,(.160,.785,0),(.143,.767,0),.012,.010),.008);nose=su(nose,ln(m-A(.140,.770,.011))-.0095,.006);d=su(d,nose,.012)
    d=su(d,cap(m,(.128,.738,.0),(.118,.739,.022),.0085,.005),.005)                                # lower lip
    # moustache: thick, sweeping out and turned up
    mo=chain(m,[((.143,.757,.004),.0105),((.133,.750,.030),.0115),((.112,.752,.056),.0085),((.098,.768,.074),.0045)],.006);d=su(d,mo+.0006*np.sin(az*700+y*500),.004)
    # beard: along the jaw to a point
    b=su(cap(m,(.045,.775,.068),(.082,.708,.042),.010,.018),cap(p,(.098,.708,0),(.126,.640,0),.035,.008),.03);d=su(d,b+.0010*np.sin(az*620+x*260+y*60),.012)
    d=su(d,ell(m,(.022,.795,.083),(.017,.028,.009)),.008);d=np.minimum(d,ln(m-A(.030,.758,.088))-.010)     # ears and pearl earrings
    d=su(d,cap(p,(-.03,.66,0),(-.015,.78,0),.052,.062),.03)
    return d
def turban(p):
    # jiretop: tilted wrapped band, rising crown that leans back, tail behind
    T=rotz(np.radians(12));q=(p-A(.022,.888,0))@T.astype(np.float32);x,y,z=q[...,0],q[...,1],q[...,2];an=np.arctan2(z,x);l=np.sqrt((x/1.16)**2+z*z)
    d=np.sqrt((l-.086)**2+(y*.72)**2)-.030+.0045*np.sin(an*3+y*170)
    c=su(ell(q,(-.012,.040,0),(.108,.066,.092)),ell(q,(-.052,.078,0),(.068,.046,.060)),.03);c=c+.0030*np.sin((x*.8+y*.7)*165+np.abs(z)*40)
    d=su(d,c,.010)
    d=su(d,chain(q,[((-.085,.02,0),.034),((-.125,-.03,0),.030),((-.140,-.10,.0),.020),((-.128,-.155,0),.026)],.02)+.003*np.sin(z*260),.012)
    d=np.minimum(d,ell(q,(.128,.018,0),(.014,.030,.020)));d=np.minimum(d,ln(q-A(.141,.018,0))-.010)    # jewel
    for i in range(7): t=i/6;d=np.minimum(d,ln(q-A(.115-.03*t,.035-.055*np.sin(np.pi*t)*.8-.01,.050+.045*t))-.0085)                              # pearl string
    # plume, sweeping up and back
    f=chain(q,[((.105,.045,0),.009),((.085,.125,0),.012),((.030,.180,0),.019),((-.045,.195,0),.022),((-.115,.172,0),.015),((-.150,.135,0),.005)],.012);d=np.minimum(d,f+.004*np.sin((x+y*.4)*330)*(x<.07))
    return d
def coat(p):
    d=None
    for s in (1,-1):
        q=p*A(1,1,s);x,y,z=q[...,0],q[...,1],q[...,2]
        a=cap(q,(.0,.0,.09),(.215,-.165,.285),.155,.112)
        for tx,ty,r0 in ((.225,-.46,.098),(.10,-.50,.100),(-.04,-.49,.098),(-.17,-.43,.090)): a=su(a,cap(q,(tx*.6,-.12,.21),(tx,ty,.345),.125,r0),.10)
        t=np.clip((.03-y)/.42,0,1);phi=np.arctan2(x+.0,.22-y)                       # pleats radiate from the waist
        f=np.abs(((phi*7.2+.25*np.sin(y*9))%1)*2-1);a=a+t*(.026*(f*f*(3-2*f))-.012)+t*.004*np.sin(phi*85)
        hem=.445+.05*np.cos(x*5)-.018*f;a=np.maximum(a,-(y+hem))
        a=np.maximum(a,-(ell(q,(.02,-.50,.06),(.60,.42,.215))))                          # hollow over the horse
        d=a if d is None else su(d,a,.03)
        d=np.minimum(d,np.maximum(np.abs(y+hem-.022)-.008,np.maximum(a-.006,.0-a-.02)))
    return d
def legs(p):
    d=None
    for s in (1,-1):
        q=p*A(1,1,s)
        a=cap(q,(.16,-.42,.325),(.13,-.70,.365),.066,.052);a=su(a,ell(q,(.115,-.55,.355),(.066,.11,.055)),.04)    # calf, boot
        a=np.minimum(a,torus(q,(.155,-.560,.356),(-.16,1,.05),.066,.012))
        a=su(a,cap(q,(.125,-.735,.368),(.265,-.765,.395),.046,.036),.035);a=su(a,cap(q,(.265,-.765,.395),(.330,-.735,.405),.032,.010),.02)  # shoe with turned-up toe
        a=np.minimum(a,rbox(q,(.185,-.812,.380),(.060,.004,.050),.005))
        for k in (-1,1): a=np.minimum(a,cap(q,(.185,-.812,.380+k*.052),(.175,-.62,.380+k*.012),.0065))                                # stirrup
        a=np.minimum(a,rbox(q,(.175,-.58,.400),(.012,.05,.003),.003))
        d=a if d is None else np.minimum(d,a)
    return d
HR=(-.16,.035,.375);HL=(.43,.235,-.075)
def arms(p):
    # right: down and slightly back, fist at the hip. left: forward with the reins
    d=chain(p,[((-.005,.505,.200),.074),((-.085,.33,.300),.058),((-.150,.225,.335),.052)],.03)
    d=su(d,chain(p,[((-.150,.225,.335),.050),((-.155,.12,.365),.043),((HR[0],HR[1]+.045,HR[2]),.031)],.02),.03)
    d=d+(.0022*np.sin(p[...,1]*80+p[...,2]*55+p[...,0]*25)+.0016*np.sin(p[...,1]*47-p[...,2]*60))*np.clip((p[...,1]-.12)/.1,0,1)
    d=np.minimum(d,torus(p,(-.157,.098,.371),(0,1,-.12),.040,.0115))
    d2=chain(p,[((-.005,.505,-.200),.074),((.115,.34,-.285),.058),((.170,.265,-.275),.052)],.03);d2=su(d2,chain(p,[((.170,.265,-.275),.050),((.30,.245,-.17),.042),((HL[0]-.04,HL[1],HL[2]-.025),.031)],.02),.03)
    d2=d2+.0026*np.sin(p[...,0]*70-p[...,1]*60+p[...,2]*20)*np.clip((.30-p[...,0])/.08,0,1);d2=np.minimum(d2,torus(p,(.335,.240,-.140),(1,-.05,.75),.040,.0115))
    d=np.minimum(d,d2)
    # fists: palm, four curled fingers, thumb
    for c,ax,up,s in ((HR,A(1,-.02,0),A(0,1,0),1),(HL,A(0,1,.1),A(0,0,1),-1)):
        ax=ax/np.linalg.norm(ax);n=np.cross(ax,up);n/=np.linalg.norm(n);b=np.cross(n,ax);c=A(*c)
        h=ell(p,c+b*.012,(.040,.036,.036))
        for i in range(4): o=c+ax*(-.030+.020*i);h=su(h,chain(p,[(o+b*.026-n*.018,.0115),(o+n*-.036,.0115),(o-b*.024-n*.026,.011),(o-b*.028+n*.006,.0095)],.004),.004)
        h=su(h,chain(p,[(c+b*.018+n*.026+ax*.02,.013),(c-b*.010+n*.030+ax*.036,.011),(c-b*.026+n*.010+ax*.036,.009)],.005),.006);d=su(d,h,.012)
    return d
def sword(p):
    q=p-A(*HR);x,y,z=q[...,0],q[...,1],q[...,2];d=cap(q,(-.075,0,0),(.075,0,0),.0125)+.0012*np.sin(x*330)
    d=np.minimum(d,ell(q,(-.088,0,0),(.009,.036,.036)));d=np.minimum(d,ln(q-A(-.106,0,0))-.012)         # disc pommel
    d=np.minimum(d,rbox(q,(.080,0,0),(.004,.052,.017),.006));d=np.minimum(d,chain(q,[((.080,-.045,0),.0065),((.03,-.066,0),.0065),((-.04,-.062,0),.0065),((-.085,-.030,0),.0065)],.004))
    t=np.clip((x-.08)/1.02,0,1);cy=-.02*t+.115*t*t;w=.021*(1-.25*t)*np.where(t>.93,np.sqrt(np.clip((1-t)/.07,0,1)),1)
    bl=np.maximum(np.abs(y-cy)*1.0+np.abs(z)*2.4-w-.004,np.maximum(.08-x,x-1.10));return np.minimum(d,bl*.38)
def scab(p):
    d=chain(p,[((.10,.02,-.215),.026),((-.12,-.12,-.300),.025),((-.38,-.235,-.350),.022),((-.62,-.29,-.355),.016)],.01)
    for c in ((.095,.017,-.217),(-.12,-.12,-.300),(-.60,-.286,-.355)): d=np.minimum(d,ln((p-A(*c))/A(.6,1,1))-.031)
    return d
def build():
    M=[mesh(body,(-.26,-.2,-.30),(.30,.70,.30),.0085),mesh(head,(-.10,.58,-.13),(.20,.96,.13),.0036),mesh(turban,(-.20,.70,-.14),(.22,1.12,.14),.0046),
       mesh(coat,(-.42,-.60,-.50),(.44,.19,.50),.0090),mesh(legs,(-.02,-.86,-.48),(.38,-.26,.48),.0080),mesh(arms,(-.26,-.05,-.40),(.52,.62,.46),.0062),
       mesh(sword,(-.32,-.08,.31),(.98,.20,.44),.0052),mesh(scab,(-.68,-.36,-.42),(.16,.08,-.16),.0075)]
    for k in (1,2): M[k].vertices=(M[k].vertices-[-.01,.70,0])*1.10+[.0,.655,0]
    return M

# ---------------------------------------------------------------- horse: load and re-pose
D=str(REPO)+'/blender/data/assets/models/horse_statue_01/'
g=json.load(open(D+'horse_statue_01.gltf'));b=open(D+'horse_statue_01.bin','rb').read()
def acc(i):
    a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];n={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']];t={5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]
    return np.frombuffer(b,t,a['count']*n,v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n)
p=g['meshes'][0]['primitives'][0];P=acc(p['attributes']['POSITION']).astype(float)*10;I=acc(p['indices']).reshape(-1,3).astype(int)
u,inv=np.unique(np.round(P,5),axis=0,return_inverse=True);inv=inv.ravel();F=inv[I];F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
V=u.copy()
m0=trimesh.Trimesh(V,F,process=False);fc=m0.triangles_center;fnn=m0.face_normals
ok=(fc[:,1]<.36)&(np.abs(fnn[:,1])>.0)
adj=m0.face_adjacency;ang=m0.face_adjacency_angles;good=(ang<np.radians(20))&ok[adj[:,0]]&ok[adj[:,1]]
nc,lab=connected_components(sp.coo_matrix((np.ones(good.sum()),(adj[good,0],adj[good,1])),shape=(len(F),len(F))))
rim=np.hypot(fc[:,0],fc[:,2])
base=np.zeros(len(F),bool)
for k in np.unique(lab[ok&(rim>.35)&(fnn[:,1]>.9)]):
    q=lab==k
    if m0.area_faces[q].sum()>.15: base|=q
print('base faces',base.sum(),'area',m0.area_faces[base].sum())
base|=(fc[:,1]<.165)&(rim>.3)&(np.abs(fc[:,2])>-1)&(fc[:,0]<.1)
F=F[~base]
nc,l=connected_components(sp.coo_matrix((np.ones(len(F)*3),(np.concatenate([F[:,0],F[:,1],F[:,2]]),np.concatenate([F[:,1],F[:,2],F[:,0]]))),shape=(len(V),len(V))))
big=np.bincount(l).argmax();print('parts',np.sort(np.bincount(l))[::-1][:5]);F=F[l[F[:,0]]==big]
keep=np.unique(F);re=-np.ones(len(V),int);re[keep]=np.arange(len(keep));F=re[F];V=V[keep];N=len(V)
E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);L=np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1);G=sp.coo_matrix((L,(E[:,0],E[:,1])),shape=(N,N)).tocsr();G=G.maximum(G.T)
near=lambda c:int(np.argmin(((V-c)**2).sum(1)))
ss=lambda e0,e1,x:(lambda t:t*t*(3-2*t))(np.clip((x-e0)/(e1-e0),0,1))
geo=lambda c:dijkstra(G,indices=near(c))
def at(D,c,r=.09): q=np.linalg.norm(V-c,axis=1);k=np.argsort(q)[:25];return D[k].mean()
W=V.copy()
print('low',V[V[:,1]<.4].min(0),V[V[:,1]<.4].max(0))
def rot(j,deg,w):
    global W
    a=np.radians(deg)*w;c,s=np.cos(a),np.sin(a);d=W[:,:2]-j;W[:,0]=j[0]+c*d[:,0]-s*d[:,1];W[:,1]=j[1]+s*d[:,0]+c*d[:,1]
J=dict(hip=(.39,.86),lum=(.17,1.10),neck=(-.10,1.46),neck2=(-.17,1.72),poll=(-.30,1.93))
def limb(tip,joints):       # joints from tip to root: (x,y,z,deg,soft)
    D=geo(np.array(tip,float))
    for x,y,z,deg,s in joints:
        d=at(D,np.array([x,y,z]));w=1-ss(d-s,d+s,D);rot(np.array([x,y]),deg,w)
    return D
# front A (right, stays raised), front B (left, straightened to stand)
DA=limb((-.79,1.22,-.1),[(-.74,1.34,-.1,18,.06),(-.54,1.49,-.1,20,.08),(-.23,1.30,-.1,-10,.16)])
DB=limb((-.68,1.0,.2),[(-.70,1.17,.2,-86,.07),(-.58,1.39,.2,-74,.12),(-.22,1.28,.15,62,.20)])
# hind 1 (left), hind 2 (right)
D1=limb((.07,.17,.24),[(.18,.27,.24,-34,.06),(.39,.45,.22,50,.09),(.17,.73,.2,-38,.13),(.36,.86,.2,2,.22)])
D2=limb((-.08,.27,-.15),[(.01,.37,-.15,-30,.06),(.26,.48,-.15,44,.09),(.13,.72,-.2,-32,.13),(.36,.86,-.2,-12,.22)])
DT=geo(np.array([.10,.13,.45]))
front=np.maximum(1-ss(.75,.95,DA),1-ss(.7,.9,DB))
q=V[:,:2]-J['poll'];rot(np.array(J['poll']),10,ss(.0,.22,q@np.array([-.77,-.63]))*(1-front)*(V[:,1]>1.6))
ax=np.array([-.3,.954]);q=(V[:,:2]-J['neck2'])@ax;rot(np.array(J['neck2']),-12,ss(-.16,.16,q)*(1-front))
q=(V[:,:2]-J['neck'])@ax;rot(np.array(J['neck']),-20,ss(-.2,.2,q)*(1-front))
ax=np.array([-.57,.82]);q=(V[:,:2]-J['lum'])@ax;rot(np.array(J['lum']),18,ss(-.28,.28,q))
rot(np.array(J['hip']),31,np.ones(N))
W[:,0]*=-1;W[:,2]*=-1       # face +x, right side = +z
W[:,1]-=W[:,1].min()
W[:,1]-=.0
# straighten the head: it is sculpted turned and tilted, so find its plane of symmetry and turn that upright
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot
DM=geo(np.array([-.56,1.73,.13]));hq=(DM<.44)&(front<.5);Hp=W[hq];PO=np.array([.76,1.36,-.05])
_s=np.random.RandomState(0).permutation(len(Hp))[:1500];KT_=cKDTree(Hp)
def sym(v,full=False):
    n=np.array([np.sin(v[0]),np.sin(v[1]),1]);n/=np.linalg.norm(n);X=Hp if full else Hp[_s];d=(X-PO)@n-v[2];r=KT_.query(X-2*d[:,None]*n)[0]
    return (r,n) if full else np.sort(r)[:int(len(r)*.75)].mean()
bst=min((minimize(sym,v0,method='Nelder-Mead',options=dict(xatol=1e-3,fatol=1e-6,initial_simplex=np.array(v0)+.12*np.vstack([np.zeros(3),np.eye(3)*[1,1,.15]]))) for v0 in ([0,0,0],[.35,.3,0],[-.35,.3,0],[.35,-.3,0],[-.35,-.3,0])),key=lambda q:q.fun)
_r,hn=sym(bst.x,True);print('head symmetry',bst.x.round(3),'error',round(float(bst.fun),4))
Rv=Rot.align_vectors([[0,0,1]],[hn])[0].as_rotvec();wt=(1-ss(.40,.66,DM))*(front<.5)*(W[:,1]>.95)
W=(np.array(Rot.from_rotvec(Rv*wt[:,None]).apply(W-PO)))+PO
xs=np.linspace(.35,.72,10);_q=(front<.5)&(W[:,1]>1.02);_z=[]
for _x in xs:
    _b=_q&(np.abs(W[:,0]-_x)<.04)&(W[:,1]<np.interp(_x,[.35,.45,.56,.72],[1.2,1.32,1.40,1.40]))&(DM>.40);_z.append((W[_b,2].min()+W[_b,2].max())/2)
_c=np.median(W[(DM<.20)&(front<.5),2]);W[:,2]-=np.interp(W[:,0],np.r_[.15,xs,.80],np.r_[0,_z,_c])*_q
hair=np.zeros(N,bool);hair[np.where(hq)[0]]=(_r>.022)&(DM[hq]>.24)
if '--head' in ARGV:
    q=(front<.5)&(W[:,0]>.55)&(W[:,1]>1.0);G2=F[q[F].all(1)];m=trimesh.Trimesh(W,G2,process=False)
    json.dump({'p':W.ravel().tolist(),'n':m.vertex_normals.ravel().tolist(),'i':G2.ravel().tolist(),'c':np.where(hair,.25,1).tolist()},open('hh.json','w'));sys.exit()
C=np.array([(.10,1.10),(.20,1.105),(.27,1.14),(.33,1.25),(.43,1.375),(.56,1.466),(.68,1.495),(.80,1.500),(.875,1.468),(.92,1.42)])
tck,_=splprep(C.T,s=0);t=np.linspace(0,1,300);cx=np.stack(splev(t,tck),1);dt=np.gradient(cx,axis=0);dt/=np.linalg.norm(dt,axis=1)[:,None];nn=np.stack([-dt[:,1],dt[:,0]],1)
_,k=cKDTree(cx).query(W[:,:2]);h=((W[:,:2]-cx[k])*nn[k]).sum(1);al=((W[:,:2]-cx[k])*dt[k]).sum(1)
r=.055;hh=np.where(h>0,np.where(h<.02,h,.02+(h-.02)*.72),0);side=np.clip(W[:,2]+.02,-.05,.05)*.55
th=np.minimum(hh/r,2.75);ext=np.maximum(hh-r*2.75,0);R=r+side
flat=((h>.012)&(k>12)&(front<.5))|((W[:,0]>.80)&(W[:,1]>1.37)&(np.abs(W[:,2]+.01)>.098)&(front<.5))|((W[:,0]>.942)&(W[:,1]>1.36))
F=F[~flat[F].any(1)]
# cut the old tail off, smooth the throat crease
root=np.array([-.665,1.03]);tl=(DT<at(DT,np.array([.60,.93,.02]),.1))
F=F[~tl[F].all(1)];F=F[~(DB<at(DB,np.array([-.50,1.36,.2]),.1))[F].all(1)]
A2=sp.coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(N,N)).tocsr() if len(E) and E.max()<N else None
e=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);e=np.concatenate([e,e[:,::-1]]);A2=sp.coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(N,N)).tocsr();deg=np.maximum(np.asarray(A2.sum(1)).ravel(),1)
def smooth(c,rad,it):
    global W
    w=(1-ss(rad*.5,rad,np.linalg.norm(W[:,:len(c)]-np.array(c),axis=1)))[:,None]
    for _ in range(it): W=W+w*.6*((A2@W)/deg[:,None]-W)
smooth((.575,1.09),.16,40);smooth((.42,.70,-.15),.13,8)
for lg in (DB,D1,D2):                      # flatten the soles onto the plinth
    q=lg<.12
    print('hoof',W[q].min(0).round(3),W[q].max(0).round(3))

# ---------------------------------------------------------------- tack, mane, tail, plinth
A=lambda *v:np.array(v,np.float32)
horse=trimesh.Trimesh(W,F,process=False);horse.remove_unreferenced_vertices();horse=trimesh.Trimesh(horse.vertices,horse.faces,process=True);horse=max(horse.split(only_watertight=False),key=lambda q:len(q.faces))
hs=horse.subdivide_loop(1)
_e=hs.edges_unique;_n=len(hs.vertices);_A=sp.coo_matrix((np.ones(len(_e)*2),(np.r_[_e[:,0],_e[:,1]],np.r_[_e[:,1],_e[:,0]])),shape=(_n,_n)).tocsr();_g=np.maximum(np.asarray(_A.sum(1)).ravel(),1)[:,None]
_v=np.array(hs.vertices);_b=np.zeros(_n,bool);_b[trimesh.grouping.group_rows(hs.edges_sorted,require_count=1).size and hs.edges_sorted[trimesh.grouping.group_rows(hs.edges_sorted,require_count=1)].ravel()]=True
for _c,_r,_k in (((-.52,1.06),.26,70),((-.30,1.12),.22,30),((.02,.66),.22,25)):
    _w=(1-ss(_r*.45,_r,np.linalg.norm(_v[:,:2]-np.array(_c),axis=1)))[:,None]*(~_b[:,None])
    for _ in range(_k): _v=_v+_w*.6*((_A@_v)/_g-_v)
hs=trimesh.Trimesh(_v,hs.faces,process=False)
np.random.seed(1);pt,fi=trimesh.sample.sample_surface(hs,350000,seed=1)
bc=trimesh.triangles.points_to_barycentric(hs.triangles[fi],pt);nr=(hs.vertex_normals[hs.faces[fi]]*bc[:,:,None]).sum(1);nr/=np.linalg.norm(nr,axis=1)[:,None]
tree=cKDTree(pt)
def hd(p):       # distance to the horse's skin
    q=p.reshape(-1,3);d,i=tree.query(q,k=4,workers=-1);sd=((q[:,None]-pt[i])*nr[i]).sum(2).mean(1);return np.where(np.abs(sd)>.3*d[:,0],np.sign(sd)*np.maximum(np.abs(sd),d[:,0]*.9),sd).reshape(p.shape[:-1]).astype(np.float32)
shell=lambda d,o,t:np.abs(d-o)-t
def band(p,a,b,w):   # signed distance to a strap plane through a,b (seen from the side)
    a,b=np.array(a),np.array(b);u=(b-a)/np.linalg.norm(b-a);n=np.array([-u[1],u[0]]);q=p[...,:2]-a;return np.abs(q@n)-w,q@u,np.linalg.norm(b-a),q@n
mx=lambda *a:np.maximum.reduce(a)
mn=lambda *a:np.minimum.reduce(a)
def tack_body(p):
    x,y,z=p[...,0],p[...,1],p[...,2];d=hd(p);az=np.abs(z)
    # saddle cloth with scalloped, corded edge
    edge=mx(np.abs(x+.075)-.285,(.735+.016*np.abs(np.sin(x*36)))-y);o=shell(d,.010,.012);out=mx(o,edge)
    out=np.minimum(out,mx(shell(d,.012,.020),np.abs(edge+.012)-.008));out=np.minimum(out,mx(shell(d,.012,.017),np.abs(edge+.048)-.006))
    # breast collar with scallops, and crupper band
    b,t,L,s=band(p,(.18,1.0),(.50,.80),.026);sc=.012*np.abs(np.sin(t*48));out=mn(out,mx(shell(d,.008,.013),b-sc,-t,.12-x),mx(shell(d,.010,.020),np.abs(b+.004)-.004,-t,.12-x))
    b,t,L,s=band(p,(-.34,.97),(-.70,.95),.019);out=mn(out,mx(shell(d,.008,.011),b-.010*np.abs(np.sin(t*52)),-t))
    out=mn(out,mx(shell(d,.008,.011),np.abs(x-.13)-.024,y-.78))                       # girth
    out=mn(out,ell(p,(-.29,1.150,0),(.045,.105,.155)),ell(p,(.175,1.175,0),(.040,.095,.095)))   # cantle, pommel
    return out
P0,M0=np.array([.822,1.455]),np.array([.895,1.12])
def tack_head(p):
    x,y,z=p[...,0],p[...,1],p[...,2];d=hd(p);u=(M0-P0)/np.linalg.norm(M0-P0);n=np.array([-u[1],u[0]]);q=p[...,:2]-P0;t=q@u;s=q@n;near=np.sqrt(s*s+z*z)-.17;o=shell(d,.006,.0085)
    out=mx(o,np.abs(t-.205)-.012,near);out=mn(out,mx(o,np.abs(t-.055+.35*s)-.011,near))       # noseband, throat strap
    out=mn(out,mx(o,np.abs(s+.018)-.010,-t-.02,t-.27,near));out=mn(out,mx(o,np.abs(t-.018-.9*s)-.009,near,-s*1.0-.02))   # cheek strap, browband
    out=mn(out,mx(o,np.abs(z)-.010,near,.0-s,t-.21,-t+.02))                                 # strap down the face
    return mx(out,y-1.445,np.abs(z)-.106)
_t=np.linspace(0,1,4000);CR=np.stack(splev(_t,tck),1);_d=np.gradient(CR,axis=0);_d/=np.linalg.norm(_d,axis=1)[:,None];NN=np.stack([-_d[:,1],_d[:,0]],1)
#                                 # crest line from pose2
def mane(p):
    x,y,z=p[...,0],p[...,1],p[...,2];d=hd(p);D_,k=cKDTree(CR).query(p[...,:2].reshape(-1,2));k=k.reshape(x.shape);D_=D_.reshape(x.shape);h=((p[...,:2]-CR[k])*NN[k]).sum(-1);t=k/4000.
    dep=-h;lean=t*21+np.maximum(dep,0)*9+.35*np.sin(np.maximum(dep,0)*26)                                       # locks sweep back as they fall
    f=np.abs((lean%1)*2-1);lock=np.floor(lean);jag=.5+.5*np.sin(lock*2.4)*np.sin(lock*5.1+1)
    long=np.where(z>-.02,.150+.055*jag,.045)*np.clip((t-.10)/.12,0,1)*np.clip((.90-t)/.05,0,1)
    end=dep+.050*f**1.5-long;thick=.012+.020*np.sqrt(np.clip(1-f*f,0,1))*np.clip(1-np.maximum(dep,0)/(long+.05),.25,1)+.0022*np.sin(lean*31)
    return mx(np.abs(d-.004)-thick,end,D_-.30,h-.045,np.abs(z+.005)-(.30-.235*ss(.70,.82,t)),(.10-t)*.8)*.7
def forelock(p):
    d=ell(p,(.845,1.462,-.005),(.085,.042,.050));z=p[...,2]
    for a,b,c,r in ((-.030,-.040,.02,.017),(-.010,-.012,.05,.019),(.012,.016,.035,.018),(.030,.042,.0,.015),(-.002,.004,.075,.014)): d=su(d,chain(p,[((.84,1.490,a*.7),.018),((.905,1.462,a),r),((.944,1.395,b),r*.85),((.958,1.325-c*.6,b*1.15),.004)],.012),.010)
    d=d+.0022*np.sin(z*420+p[...,1]*40);m=np.stack([p[...,0],p[...,1],np.abs(z+.005)],-1)
    e=su(cap(m,(.850,1.455,.055),(.868,1.520,.066),.022,.021),cap(m,(.868,1.520,.066),(.893,1.572,.064),.021,.004),.015)     # ears
    return np.minimum(d,np.maximum(e,-cap(m,(.888,1.500,.074),(.905,1.560,.070),.013,.004)))
def tail(p):
    c=np.array([[-.60,1.03],[-.70,1.055],[-.80,1.00],[-.865,.86],[-.89,.68],[-.90,.48],[-.925,.30],[-.965,.17]]);rad=np.array([.040,.050,.062,.072,.080,.078,.060,.022])
    tc,_=splprep(np.c_[c,rad].T,s=0);L=np.stack(splev(np.linspace(0,1,160),tc),1);D_,k=cKDTree(L[:,:2]).query(p[...,:2].reshape(-1,2));k=k.reshape(p.shape[:-1]);T=np.gradient(L[:,:2],axis=0);T/=np.linalg.norm(T,axis=1)[:,None]
    q=p[...,:2]-L[k,:2];n=np.stack([-T[:,1],T[:,0]],1)[k];s=(q*n).sum(-1);al=(q*T[k]).sum(-1);z=p[...,2]-.02*np.sin(k*.03);a=np.arctan2(z,s);r=np.sqrt(s*s+(z*1.15)**2);t=k/160.
    R=L[k,2]*(1+.10*np.sin(a*3+t*7)+.055*np.sin(a*9-t*12+1)+.030*np.sin(a*21+t*9));return su(mx((r-R)*.75,np.abs(al)-.03),ell(p,(-.60,1.045,0),(.125,.062,.080)),.035)
def leg(p):
    z0=-.165;q=p-A(0,0,z0);x,y=q[...,0],q[...,1]
    d=chain(q,[((.265,.74,.01),.074),((.290,.56,.0),.050),((.300,.47,.0),.040)],.04);d=su(d,ell(q,(.306,.435,0),(.043,.055,.043)),.025)
    d=su(d,cap(q,(.300,.41,0),(.290,.215,0),.029,.027),.02);d=np.minimum(d,cap(q,(.274,.38,0),(.264,.21,0),.015,.017)+.0);d=su(d,ell(q,(.283,.185,0),(.040,.038,.038)),.02)
    d=su(d,cap(q,(.290,.17,0),(.325,.115,0),.030,.033),.02);h=(x-.335-(.10-y)*.55);rr=np.sqrt(h*h+(q[...,2]*1.08)**2)-(.046+(.115-y)*.16);d=su(d,mx(rr*.85,y-.115,.025-y),.010);return d
def lines(p):
    S_=.82;O=np.array([-.055,1.215,0]);H_=np.array(HL)*S_+O;d=None
    for s in (1,-1):
        c=[((.878,1.138,s*.056),.0085),((.80,1.10,s*.098),.0085),((.68,1.155,s*.125),.0085),((.54,1.265,s*.115),.0085),((.42,1.36,s*.055),.0085),((H_[0],H_[1],H_[2]),.0085)];e=chain(p,c,.02);d=e if d is None else np.minimum(d,e)
        d=mn(d,torus(p,(.880,1.128,s*.060),(0,0,1),.020,.0060))
    # neck cord with a tassel hanging below the throat
    d=mn(d,chain(p,[((.70,1.27,0),.010),((.715,1.12,0),.010),((.712,1.03,0),.013)],.01),ln(p-A(.712,1.03,0))-.022)
    x,y,z=p[...,0]-.712,p[...,1],p[...,2];r=np.sqrt(x*x+z*z);R=.018+(1.02-y)*.24;return mn(d,mx((r-R-.003*np.sin(np.arctan2(z,x)*14))*.9,y-1.02,.90+.004*np.sin(np.arctan2(z,x)*14)-y))
def neckcord(p):
    d=hd(p);b,t,L,s=band(p,(.52,1.42),(.715,1.23),.012);return mx(shell(d,.008,.011),b,-t-.05,t-L-.05)
def rock(p):
    x,y,z=p[...,0],p[...,1],p[...,2];n=.006*np.sin(x*7.3+z*5.1+y*20)*np.sin(z*8.7-x*3.1)+.003*np.sin(x*31+z*23)*np.sin(z*37-x*13);return rbox(p,(-.03,-.035,0),(.66,.055,.34),.03)+n*.55
def statue():
    S_=.82;O=np.array([-.055,1.215,0]);L=[]
    for m in build(): m.vertices=m.vertices*S_+O;L.append(m)
    from multiprocessing.pool import ThreadPool
    jobs=[(tack_body,(-.80,.52,-.32),(.62,1.30,.32),.0085),(tack_head,(.66,1.02,-.17),(1.05,1.56,.17),.0055),(mane,(.10,1.0,-.18),(.93,1.56,.20),.0068),(forelock,(.72,1.22,-.12),(1.0,1.60,.12),.0055),
      (tail,(-1.10,.12,-.13),(-.46,1.15,.13),.0075),(leg,(.18,.0,-.27),(.44,.84,-.06),.0075),(lines,(.25,.86,-.16),(.94,1.45,.16),.0055),(neckcord,(.40,1.0,-.18),(.80,1.45,.18),.0060),(rock,(-.80,-.14,-.46),(.74,.08,.46),.016)]
    with ThreadPool(4) as T: parts=[hs]+T.map(lambda j:mesh(*j),jobs)
    return parts+L
def bake(out):
    """hi-res sculpt -> two light meshes with baked shading, packed for the game"""
    import fast_simplification,gzip,base64
    from scipy.ndimage import gaussian_filter
    P=statue();L=[]
    # small loose crumbs from the straps are dropped
    for m in P:
        c=m.split(only_watertight=False) if len(m.faces)>500 else [m]
        L.append(trimesh.util.concatenate([q for q in c if len(q.faces)>120]))
    m=trimesh.util.concatenate(L);h=.014;lo=m.bounds[0]-.2;sh=np.ceil((np.ptp(m.bounds,axis=0)+.4)/h).astype(int);occ=np.zeros(sh,np.float32)
    s_,_=trimesh.sample.sample_surface(m,2000000,seed=2);i=((s_-lo)/h).astype(int);occ[i[:,0],i[:,1],i[:,2]]=1;B=[(sg,w,gaussian_filter(occ,sg)) for sg,w in ((1.3,.45),(3.5,.55),(8,.6))]
    KT=cKDTree(m.vertices);HN=np.array(m.vertex_normals);rng=None;C=[];buf=b''
    for total in (60000,8000):
        V_,N_,F_=[],[],[];n0=0;w=np.array([11,5,3.5,4.5,1.5,3,1.4,2.2,.5,.6, 6,12,6.5,6.5,3,5,1.2,.6]);assert len(w)==len(L);w=w/w.sum()
        for q,k in zip(L,w):
            k=int(total*k);v,f=(q.vertices,q.faces) if k>=len(q.faces) else fast_simplification.simplify(np.asarray(q.vertices,np.float32),np.asarray(q.faces),target_count=k,agg=3 if total>20000 else 7)
            t=trimesh.Trimesh(v,f,process=False);t.remove_unreferenced_vertices();own=cKDTree(q.vertices);nn_=np.asarray(q.vertex_normals)[own.query(t.vertices)[1]];V_.append(t.vertices);N_.append(nn_);F_.append(t.faces+n0);n0+=len(t.vertices)
        V_,N_,F_=map(np.concatenate,(V_,N_,F_));assert len(V_)<65536
        c=np.zeros(len(V_))
        for sg,w,b in B:
            j=np.clip(((V_+N_*sg*h*1.6-lo)/h).astype(int),0,sh-1);v=b[j[:,0],j[:,1],j[:,2]]
            if len(C)==0: (rng:=rng or []).append((np.percentile(v,8),np.percentile(v,97)))
            a_,z_=rng[[1.3,3.5,8].index(sg)];c+=w*np.clip((v-a_)/(z_-a_),0,1)
        ao=(np.clip(1-c/1.25,0,1)*255).astype(np.uint8);C.append((V_,N_,F_,ao));print(total,'->',len(F_),'triangles',len(V_),'vertices')
    lo,hi=m.bounds;q=float((hi-lo).max()/65535);meta=[]
    for V_,N_,F_,ao in C:
        for a in (np.round((V_-lo)/q).clip(0,65535).astype('<u2'),np.round(N_*127).astype('i1'),ao,F_.astype('<u2')): b=a.tobytes();buf+=b+b'\0'*(-len(b)%4)
        meta.append({'v':len(V_),'i':int(F_.size)})
    data={'o':[round(float(x),5) for x in lo],'q':q,'lod':meta,'geo':base64.b64encode(gzip.compress(buf,9)).decode()}
    open(out,'w').write('// Generated by tools/build_statue.py - do not edit.\nwindow.STATUE = '+json.dumps(data,separators=(',',':'))+';\n');return C
if __name__=='__main__':
    out=ARGV[1] if len(ARGV)>1 else str(HERE.parent/'statue_data.js');C=bake(out)
    if '--view' in ARGV:
        for k,(V_,N_,F_,ao) in enumerate(C): json.dump({'p':V_.astype(float).round(4).ravel().tolist(),'n':N_.round(3).ravel().tolist(),'i':F_.ravel().tolist(),'c':(.15+.85*ao/255).round(3).tolist()},open(f's{k}.json','w'))
