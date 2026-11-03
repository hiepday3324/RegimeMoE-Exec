"""Numerical checks on the unchanged native router; synthetic inputs only."""
import importlib.util
from pathlib import Path
import numpy as np
import torch

V=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('r1_audit',V/'run_signal_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
base=a.s.v6.load_backend(a.ROOT)
import MOE
router=MOE.SoftSymbolicRouter()
parameters=np.array([.2,-.1,.4,.2,.6,.8,.3,.7,1.2])
router.set_parameters(parameters)
z=np.array([[-2.,0.,1.],[0.,0.,0.],[2.,2.,2.]],dtype=np.float32)
weights,details=router(torch.tensor(z))
beta,theta,tau=np.split(router.parameter_vector(),3)
alpha=np.exp(beta-beta.max());alpha/=alpha.sum()
mf=1/(1+np.exp(-(z-theta)/tau));ma=1/(1+np.exp(-(-z-theta)/tau))
ef=(mf*alpha).sum(1);ea=(ma*alpha).sum(1)
evidence=np.stack([ef,1-np.abs(ef-ea),ea],axis=-1)
np.testing.assert_allclose(weights.numpy(),evidence/evidence.sum(-1,keepdims=True),atol=1e-7)
np.testing.assert_allclose(weights.sum(-1).numpy(),1.,atol=1e-7)
assert weights.shape==(3,3) and bool((weights>=0).all())
rejections=0
for bad in [np.zeros(9),np.full(9,np.nan),np.ones(8)]:
    try:router.set_parameters(bad)
    except ValueError:rejections+=1
assert rejections==3
a.write(a.OUT/'verification/router_contract_tests.json',dict(passed=True,checks=5,
    unchanged_native_implementation=True,synthetic_only=True,production_normalizer_fit=False,
    formula_parity=True,weight_simplex=True,parameter_vector_shape=9,
    invalid_parameter_cases_rejected=rejections,
    limitations='Does not validate a feature schema or calibrate R1; paper PDF/Logic-Q source unavailable locally.'))
print('Native router contract: 5 checks PASS')
