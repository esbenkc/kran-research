# Iris: numeric check of the continuous O(h) x O(h) symmetry of the coupling key family (no model).
import sys, json, torch; sys.path.insert(0,'code')
from keys import make_key, coupling_apply
from model import haar_orthogonal
torch.set_default_dtype(torch.float64)
d,h=128,64; g=torch.Generator().manual_seed(1234); E=torch.randn(4096,d,generator=g)/d**0.5
T,p=make_key('coupling',d,1,E.float(),w=4.0,amp=1.1); P={k:v.double() for k,v in p.items() if torch.is_tensor(v)}
O1,O2=haar_orthogonal(h,77).double(),haar_orthogonal(h,78).double()
D=torch.block_diag(O1,O2)
base=coupling_apply(E,P['Q1'],P['Q2'],P['A1'],P['B1'],P['A2'],P['B2'],4.0,1.1)
moved=coupling_apply(E,D@P['Q1'],P['Q2']@D.T,P['A1']@O1.T,O2@P['B1'],P['A2']@O2.T,O1@P['B2'],4.0,1.1)
# control: a move that is NOT a symmetry (rotate Q1 only)
ctrl=coupling_apply(E,D@P['Q1'],P['Q2'],P['A1'],P['B1'],P['A2'],P['B2'],4.0,1.1)
r=dict(max_abs_diff_symmetry=float((base-moved).abs().max()),max_abs_diff_control=float((base-ctrl).abs().max()),
       row_rms=float(base.pow(2).mean().sqrt()),p_family=2*d*(d-1)//2+4*h*h,dim_symmetry=2*h*(h-1)//2)
r['p_eff']=r['p_family']-r['dim_symmetry']; r['ratio_to_rot']=r['p_eff']/(d*(d-1)/2)
print(json.dumps(r,indent=1)); json.dump(r,open('iris/coupling_symmetry.json','w'),indent=1)
