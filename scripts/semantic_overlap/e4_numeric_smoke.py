"""Small independent exponential-mass checks for canonical-name pooling and ties."""
import json
import torch
from torch.nn import functional as F
from losses.groupwise_rnc import groupwise_rnc_loss


def reference_direction(a,b,ia,ib,ta,tb):
    terms=[]
    for anchor, name in zip(a,ia):
        if name<0:
            continue
        scores=(F.normalize(anchor,dim=0) @ F.normalize(b,dim=1).T / .1).exp()
        groups=ib[ib>=0].unique()
        masses=torch.stack([scores[ib==g].sum() for g in groups])
        similarity=F.normalize(ta[name],dim=0) @ F.normalize(tb[groups],dim=1).T
        for g in range(len(groups)):
            terms.append((masses[similarity<=similarity[g]+1e-6].sum()/masses[g]).log())
    return torch.stack(terms).mean()


def main():
    torch.manual_seed(42)
    a=torch.randn(5,4,requires_grad=True); b=torch.randn(6,4,requires_grad=True)
    ta=torch.eye(3); tb=torch.tensor([[1.,0,0],[0.,1,0],[0.,0,1]])
    ia=torch.tensor([0,1,1,0,-1])
    # Original target regions 8 and 14 both have canonical name 1.
    raw=torch.tensor([3,8,14,9,14,-1]); lookup={3:0,8:1,14:1,9:2,-1:-1}
    ib=torch.tensor([lookup[v.item()] for v in raw])
    def loss(i,j,symmetric=True):
        return groupwise_rnc_loss(a,b,i,j,ta,tb,allow_empty=True,symmetric=symmetric)
    actual=loss(ia,ib)
    expected=(reference_direction(a,b,ia,ib,ta,tb)+reference_direction(b,a,ib,ia,tb,ta))/2
    torch.testing.assert_close(actual,expected)
    for grad in torch.autograd.grad(actual,(a,b)):
        assert grad.isfinite().all() and grad.norm()>0
    singleton=torch.zeros_like(ib)
    assert loss(ia,singleton,False).item()==0
    for i,j in ((ia,ib*0-1),(ia*0-1,ib),(ia*0-1,ib*0-1)):
        z=loss(i,j)
        assert z.item()==0 and all(g.count_nonzero()==0 for g in torch.autograd.grad(z,(a,b)))
    print(json.dumps(dict(actual=actual.item(),reference=expected.item(),pooled_regions=[8,14],
                    inclusive_ties=True,finite_gradients=True,empty_and_singleton_checks=True),indent=2))


if __name__=="__main__":
    main()
