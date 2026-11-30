from common import *
d=data()
for slot in [0,25]:
    s=d['scopes'][slot];sites=np.asarray(d['patients'].source_id)
    print('SPLIT',slot,[(len(q['train']),len(q['validation']),len(set(sites[q['train']])&set(sites[q['validation']]))) for q in s['inner']],flush=True)
    for bg in BG:
        b=old_bundle(d,slot,bg);p=b['bone_procedure'];print('PROC',slot,bg,list(p),flush=True)
        model=load(b['bone_path']);print('CONFIG',bg,model['configuration'],flush=True)
        if bg=='T':
            for key in ['tuning_splits','child_seeds','source_validation','scope','fit_seed']:print(key,p.get(key),flush=True)
            cache=load(b['AP_path']);print('AP_CACHE_KEYS',list(cache),flush=True)
            refs=cache['backbone_crossfit_scopes'];print('CROSSREFS',refs,flush=True)
            sub=load(BASE/f'models/backbones/{refs[0]}/fitted_procedure.pkl');print('INNERPROC',list(sub),'trN',len(sub['training_rows']),flush=True)
        else:
            q=p['cross'][0];print('CTCROSS',q,flush=True);sub=load(q['fit_path']);print('INNERFITKEYS',list(sub),flush=True)
            sel=h.read(q['selection_path']);print('INNER_SELECTION',sel.keys(),'children',sel.get('children'),flush=True)
            for child in sel['children'][:1]:
                a=h.read(child);print('CHILDNODE',a,flush=True)
                par=Path(child).parent;print('CHILDFILES',[x.name for x in par.iterdir()],flush=True)
