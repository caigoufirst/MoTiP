"""Complete raw-feature contribution expansion for the original linear backbone."""
import numpy as np
from .backbone_fit import bank_raw
from .cox_core import clinical_transform,offset_values


def raw_contributions(data,bundle,rows):
    rows=np.asarray(rows,int);ct=bundle['kind']=='CT';tissue=bundle['generator']['full'] if ct else bundle
    if data.dictionary_id!=bundle['dictionary_id']:raise ValueError('Ledger dictionary/model identity mismatch')
    multiplier=float(bundle['model'].coef_[0]/bundle['generator']['scale']) if ct else 1.
    beta=tissue['model'].coef_;cursor=0;blocks=[];values=[]
    for st,keep in tissue['banks']:
        b=np.zeros(len(st['within']));b[keep]=beta[cursor:cursor+len(keep)]*multiplier;cursor+=len(keep)
        projected=np.zeros(len(st['positions']));pos=0
        for block in st['blocks']:
            dim=block['loadings'].shape[1]
            projected[block['positions']]+=block['loadings']@b[pos:pos+dim];pos+=dim
        raw=bank_raw(data,st,rows)
        contributions=(raw[:,st['positions']]-st['mean'])/st['scale']*projected
        ids=st['ids'];k=len(ids)
        for j,rawpos in enumerate(st['positions']):
            rp=int(rawpos)
            family=None
            if st['kind']=='area':kind='coarse_area';family=data.coarse_keys[int(ids[rp])]
            elif rp<2*k:
                kind='local_coverage' if rp<k else 'local_concentration';family=data.coarse_keys[int(ids[rp%k])]
            else:kind='local_valid_fraction' if rp<2*k+180 else 'local_empty_flag'
            blocks.append(dict(bank=st['kind'],raw_position=rp,input_kind=kind,coarse_family=family,
                               composition=tuple(sorted(family[1:])) if family is not None and family[0]==8 else None))
        values.append(contributions)
    if cursor!=len(beta):raise AssertionError('Tissue coefficient accounting mismatch')
    x=np.column_stack(values)
    fixed=np.zeros(len(rows))
    if ct:
        clinical=bundle['clinical'];ce=clinical['model'].predict(clinical_transform(data,clinical['state'],rows))
        fixed=offset_values(clinical,ce,data.tau)
        g=bundle['generator'];zero=np.zeros(len(rows))
        fixed=fixed+multiplier*(offset_values(g['full'],zero,data.tau)-g['mean'])
    return dict(columns=blocks,contributions=x,fixed_clinical_and_intercept=fixed,eta=x.sum(1)+fixed)
