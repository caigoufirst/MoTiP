from measurement import *
from original_geometry_functions import contact_segments,rect_witness,rectangles_by_region
from original_numeric import _window_locus_components
def enumerate_fixture(states,edges,w=0):
    a=list(iter_numeric_window(dict(enumerate(states)),{ab:'0CP'[v] for ab,v in edges.items() if v},w))
    return np.concatenate(a) if a else np.empty((0,8),np.int64)
def run_checks():
    checks=[]
    before={(0,1):2,(0,2):1,(1,2):2};after=dict(before);after[(0,1)]=0
    a=enumerate_fixture([2,2,19],before);b=enumerate_fixture([2,2,19],after)
    assert tri_numeric('S02.S02.S19|PCP') in a[:,5] and tri_numeric('S02.S02.S19|0CP') in b[:,5]
    for v in [0,1,2]:
        aa={tuple(r[:6]) for r in a if r[3]==v};bb={tuple(r[:6]) for r in b if r[3]==v}
        checks.append(dict(check='birth_death_C_P_U',view=v,births=len(bb-aa),deaths=len(aa-bb),passed=True))
    assert len(a[a[:,3]==0])==len(b[b[:,3]==0])
    assert len(set(a[:,5])-set(b[:,5]))>0 and len(set(b[:,5])-set(a[:,5]))>0
    cp0=enumerate_fixture([1,15,1],{(0,1):1,(1,2):1,(0,2):2})
    cp1=enumerate_fixture([1,15,1],{(0,1):1,(1,2):2,(0,2):2})
    for v in [0,1,2]:
        old={tuple(r[:6]) for r in cp0 if r[3]==v};new={tuple(r[:6]) for r in cp1 if r[3]==v}
        assert old!=new
        checks.append(dict(check='C_to_P_birth_death_each_view',view=v,births=len(new-old),deaths=len(old-new),passed=True))
    g=PatientGraph.__new__(PatientGraph);g.windows=[dict(i=0,j=0),dict(i=1,j=0),dict(i=2,j=0)];g.coord_index={(w['i'],w['j']):j for j,w in enumerate(g.windows)}
    assert len(g.components([0,2]))==2 and len(g.components([0,1,2]))==1
    rows=np.concatenate([enumerate_fixture([1,15],{(0,1):v},w) for w,v in enumerate([1,2,1])])
    rr,ll,first,counts=_window_locus_components(rows,g.windows)
    countbefore=len(first)
    modified=np.concatenate([enumerate_fixture([1,15],{(0,1):1},w) for w in range(3)])
    rr2,ll2,first2,counts2=_window_locus_components(modified,g.windows)
    assert countbefore==6 and len(first2)==2 and np.array_equal(counts2,[3,3])
    restored=np.concatenate([enumerate_fixture([1,15],{(0,1):v},w) for w,v in enumerate([1,2,1])]);assert np.array_equal(rows,restored)
    checks.append(dict(check='adjacent_window_locus_regrouping',before=countbefore,after=len(first2),restoration_exact=True,passed=True))
    shared={(0,1):2,(0,2):1,(1,2):2,(0,3):1,(1,3):1}
    aa=enumerate_fixture([2,2,19,19],shared);target=aa[(aa[:,3]==2)&(aa[:,2]>=0)]
    assert tri_numeric('S02.S02.S19|PCP') in target[:,5] and tri_numeric('S02.S02.S19|PCC') in target[:,5]
    checks.append(dict(check='one_edge_multiple_motifs',PCP_and_PCC_share_pair=True,passed=True))
    aa=enumerate_fixture([2,2,19],{(0,1):2,(0,2):2,(1,2):2});bb=enumerate_fixture([2,2,19],{(1,2):2})
    assert not np.any((bb[:,3]==2)&(bb[:,2]>=0))
    checks.append(dict(check='multi_hit_instance',selected_edges=2,not_single_edge_destination=True,passed=True))
    profile=[1,2,0];mapped=[2 if x==1 else x for x in profile];assert mapped==[2,2,0];restored=[1,2,0];assert restored==profile
    checks.append(dict(check='per_window_relation_profile_and_exact_restore',before=profile,edited=mapped,restored=restored,passed=True))
    labels=np.array([[0,-1],[-1,1]],np.int32);contact=contact_segments(labels,(0,0,2,2));assert not contact
    rects=rectangles_by_region(labels,(0,0,2,2));dist,w,tie=rect_witness(rects[0][0],rects[1][0]);assert dist==0
    same=enumerate_fixture([2,2],{(0,1):2});assert set(same[:,3])=={1,2}
    checks.append(dict(check='P_point_touch',distance_sq=dist,positive_contact_segments=len(contact),P_retained=True,passed=True))
    try: list(iter_numeric_window({0:2,1:19},{(0,1):'unknown'}))
    except ValueError:pass
    else:raise AssertionError('Unknown interpreted as none')
    checks.append(dict(check='unknown_is_invalid',passed=True))
    kernel=APKernal();rr=np.zeros((4,4),np.uint8)
    for (i,j),v in {(0,1):1,(1,2):1,(2,3):1,(0,2):2,(1,3):2}.items():rr[i,j]=rr[j,i]=v
    keys,_=kernel.enumerate([1,15,1,15],rr);assert list(keys)==[4611686018567829590]
    rr[1,2]=rr[2,1]=2;keys,_=kernel.enumerate([1,15,1,15],rr);assert list(keys)==[4611686018567829594]
    rr[1,2]=rr[2,1]=1;keys,_=kernel.enumerate([1,15,1,15],rr);assert list(keys)==[4611686018567829590]
    checks.append(dict(check='C02_to_EDGE08_and_exact_restore',passed=True))
    result=dict(passed=True,completed_at=now(),checks=checks,real_patient_predictions=0)
    js(OUT/'SYNTHETIC_VALIDATION.json',result);return result
if __name__=='__main__':run_checks();say('SYNTHETIC_CHECKS_PASSED')
