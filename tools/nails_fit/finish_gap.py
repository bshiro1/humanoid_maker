"""Clean the gap picture in feet.npz: no band where the new front meets the old foot."""
import numpy as np,cv2,sys,os,collections; sys.path.insert(0,'.')
from hm import model
b=model.base(); f='data/nails/feet.npz'; z=dict(np.load(f)); x,y,e=z['gap_window']; gl=z['gone_l']
c=collections.Counter(); uv={}
for a in gl:
    q=b.F[a].tolist(); u=b.uv[b.uv_faces[a]]
    for i in range(4):
        k=frozenset((q[i],q[(i+1)%4])); c[k]+=1; uv[k]=(u[i],u[(i+1)%4])
m=np.zeros((256,256),np.uint8)
for k,n in c.items():
    if n==1: p=((np.array(uv[k])-[x,y])/e*[256,-256]+[0,256]); cv2.line(m,p[0].astype(int).tolist(),p[1].astype(int).tolist(),255,1)
d=cv2.distanceTransform(255-m,cv2.DIST_L2,5); w=np.clip((d-9)/5,0,1)
# grow the outer line of the toes' picture past the island border, so that small textures do not bleed white
g=np.stack([(a*w).astype(np.uint8) for a in z['gap']])
z['gap']=g; np.savez_compressed(f+'.tmp.npz',**z); os.replace(f+'.tmp.npz',f)
