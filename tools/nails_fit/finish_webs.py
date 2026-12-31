"""Smooth the crumpled skin deep between the toes (feet.npz V), keep the seam and the toes as they are."""
import sys,os; sys.path.insert(0,'.')
import numpy as np,scipy.sparse as sp,cv2
from hm import geom,softrender as SR,quick
S=__import__('os').environ['HM_NAILS_WORK'] + '/'
f='data/nails/feet.npz'; z=dict(np.load(f)); q=z['q2']; n=z['V'].shape[1]
A=geom.adjacency(n,q).tocsr(); A.data[:]=1; D=np.maximum(np.asarray(A.sum(1)).ravel(),1); M=sp.diags(1/D)@A
seam=np.unique(np.concatenate([z['sew1_l'][z['sew1_l']>=0]])); fix=np.zeros(n); fix[seam]=1
for _ in range(3): fix=np.maximum(fix,(A@fix>0))
out=[]
for s in (0,1):
    V=z['V'][s].astype(float); e=np.linalg.norm(V[q[:,0]]-V[q[:,1]],axis=1)
    N=geom.vertex_normals(V,q); L=(M@V-V); r=np.einsum('nd,nd->n',L,N)*1000  # + = hollow
    Nq=geom.normalize(np.cross(V[q[:,2]]-V[q[:,0]],V[q[:,3]]-V[q[:,1]])); 
    # disagreement of a vertex' faces
    I=sp.csr_matrix((np.ones(q.size),(q.ravel(),np.repeat(np.arange(len(q)),4))),shape=(n,len(q))); mean=I@Nq/np.maximum(np.asarray(I.sum(1)),1); rough=1-np.linalg.norm(mean,axis=1)
    from hm.nails import plate; c=plate.table()['c'][s][5:]; near=np.clip((np.min([np.linalg.norm(V-k,axis=1)/(.013 if i==0 else .0085) for i,k in enumerate(c)],0)-1)/.3,0,1)
    bad=(rough>.035)&(fix==0)&(near>0); print('sex',s,'folded',bad.sum(),'max',rough[fix==0].max().round(2)); 
    C=V[bad]; 
    if len(C): print((C[np.argsort(-rough[bad])[:8]]*1000).round(1).tolist())
    w=bad.astype(float)
    for _ in range(4): w=np.maximum(w,.85*(M@w>0)*np.maximum(w,A.multiply(w[None,:]).max(1).toarray().ravel()*.8))
    w*=(fix==0)*near; U=V.copy()
    for k in range(90): U=U+w[:,None]*.5*(M@U-U)
    Nq2=geom.normalize(np.cross(U[q[:,2]]-U[q[:,0]],U[q[:,3]]-U[q[:,1]])); mean=I@Nq2/np.maximum(np.asarray(I.sum(1)),1); print(' after',(1-np.linalg.norm(mean,axis=1))[fix==0].max().round(2),'moved mm',np.linalg.norm(U-V,axis=1).max()*1000, (w>.05).sum())
    out.append(U)
if '--write' in sys.argv:
    z['V']=np.stack(out).astype(np.float32); np.savez_compressed(f+'.tmp.npz',**z); os.replace(f+'.tmp.npz',f)
np.save(S+'web.npy',np.stack(out))
