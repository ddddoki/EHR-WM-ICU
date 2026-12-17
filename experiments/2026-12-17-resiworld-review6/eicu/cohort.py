"""Reconstruct eICU norepinephrine episodes for fixed-model external validation.
No patient identifiers or observations are exported in the report. Run locally from this directory.
"""
import json, sys
from pathlib import Path
import numpy as np
from collections import defaultdict
import duckdb
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
BLUE=BASE/'csd_full_blueprint_20261204'
ANCH=BASE/'csd_eicu_map_anchor_20261207/PRIVATE'
AUD=BASE/'csd_eicu_audit_20261126'
sys.path.insert(0,str(BLUE))
from hist_build import build
PRIV=HERE/'PRIVATE'
PRIV.mkdir(exist_ok=True)
DRUGS=['norepinephrine','vasopressin','epinephrine','phenylephrine','dopamine']
def history():
    ids={}; seen=set(); seen_all=set()
    for name,files in [('eicu',(BLUE/'PRIVATE/eicu').glob('part*.npz'))]+[(k,ANCH.glob(k+'_[0-9]*.npz')) for k in ('prefix','absolute')]:
        ids[name]=set()
        for f in sorted(files):
            with np.load(f) as a:
                for k in ['d_site','r_site','s_site']:
                    if k in a:seen_all.update(a[k].tolist())
                if 'sp' not in a:continue
                keep=np.isfinite(a['sy'][:,3:,1]).any(1)
                seen.update(a['s_site'][keep].tolist())
                ids[name].update(a['sp'][keep].tolist())
    assert [len(v) for v in ids.values()]==[120,69,180]
    assert len(set.union(*ids.values()))==369
    for f in sorted(ANCH.glob('clinical_*_[0-9]*.npz')):
        with np.load(f) as a:
            for k in ['dpat','rmeta']:
                if k in a:seen_all.update(a[k][:,-1].astype(int).tolist())
    return ids,seen,seen_all

def setup():
    db=duckdb.connect(str(AUD/'PRIVATE/eicu_audit.duckdb'),read_only=True)
    db.execute('set threads=2')
    db.execute("set memory_limit='2800MB'")
    db.execute("attach '../../csd_stage_b4_20261127/input_audit_PRIVATE.duckdb' as med (read_only)")
    db.execute("""create temp table base as select a.stay_id sid,a.hospital_id site,a.patient_id person,a.discharge_offset finish,
        lower(p.unitdischargestatus) status,try_cast(p.admissionweight as double) kg,
        row_number() over(order by hash(a.stay_id)) pid from cohort a join read_csv_auto(?,all_varchar=true) p
        on a.stay_id=try_cast(p.patientunitstayid as bigint) where a.adult and a.valid_exit
        and a.is_patient_representative and a.discharge_offset>1440""",[str(AUD/'source_cache_PRIVATE/patient.csv.gz')])
    db.execute("""create temp table doses as select sid,family,t,
        min(case when family='norepinephrine' and unit='mcg/min' then rate/nullif(kg,0) else rate end) rate,
        bool_or(family='norepinephrine' and rate>0 and unit='mcg/min') abs_rate,
        bool_or(family='norepinephrine' and rate>0 and unit='mcg/kg/min') norm_rate,
        bool_or(rate is null or not isfinite(rate) or rate<0 or (rate>0 and family='norepinephrine' and
          (coalesce(unit,'') not in ('mcg/min','mcg/kg/min') or (unit='mcg/min' and
          (kg is null or kg not between 40 and 200 or (weight is not null and abs(weight-kg)>0.15*kg))))))
          or min(rate)!=max(rate) bad
        from base join med.usable m on m.stay_id=sid where t between 0 and finish and family in
        (select unnest(?)) group by all""",[DRUGS])
    db.execute("""create temp table spans as select *,lead(t) over(partition by sid,family order by t) until_t from doses""")
    db.execute("""create temp table chosen as select b.*, c.*,coalesce(stop6,finish) cutoff,coalesce(stop3,finish) cutoff3
        from base b join (select sid,min(t) filter(where rate>0 and (until_t is null or until_t-t>360)) stop6,
        min(t) filter(where rate>0 and (until_t is null or until_t-t>180)) stop3, bool_or(abs_rate) absolute,
        min(t) filter(where family='norepinephrine' and rate>0) start_ne
        from spans group by sid having not bool_or(bad) and (bool_or(abs_rate) or bool_or(norm_rate))
        and not (bool_or(abs_rate) and bool_or(norm_rate))) c using(sid)
        where coalesce(stop6,finish)>1695 and start_ne<coalesce(stop6,finish) and status in ('alive','expired')""")
    return db
def main():
    ids,seen,seen_all=history()
    db=setup()
    roster=db.execute("select sid,pid,site,cutoff,cutoff3,absolute,stop6 is null from chosen order by sid").fetchall()
    assert len(roster)==db.execute('select count(distinct person) from chosen').fetchall()[0][0]
    print('Screened',len(roster),'new-sites stays',sum(x[2] not in seen_all for x in roster),flush=True)
    if '--counts' in sys.argv:return
    # All eight prediction horizons and identical inputs across models. Process vital stream once.
    db.execute("""create temp table extra as select sid,observationoffset as t,
      median(temperature) filter(where temperature between 25 and 45) te,
      median(sao2) filter(where sao2 between 30 and 100) ox,
      median(respiration) filter(where respiration between 1 and 100) rr
      from read_csv_auto(?) v join chosen on sid=v.patientunitstayid
      where v.observationoffset>=0 and v.observationoffset<=cutoff group by all""",
      [str(AUD/'source_cache_PRIVATE/vitalPeriodic.csv.gz')])
    print('Vital stream ready',flush=True)
    rows=defaultdict(list)
    for j in range(0,len(roster),128):
        bucket=roster[j:j+128];keys=[i[0] for i in bucket]
        obs=defaultdict(list); meds=defaultdict(list)
        for sid,t,hr,mp in db.execute("""select sid,t,hr_value,map_value from observations join chosen on sid=stay_id
            where t>=0 and t<=cutoff and sid in (select unnest(?)) order by sid,t""",[keys]).fetchall():
            for k,v in (('hr',hr),('map',mp)):
                if v is not None and np.isfinite(v):obs[sid].append((k,t/60,t/60,v,2))
        for sid,t,te,ox,rr in db.execute("select * from extra where sid in (select unnest(?))",[keys]).fetchall():
            for k,v in (("temperature_c",te),("spo2",ox),("rr",rr)):
                if v is not None:obs[sid].append((k,t/60,t/60,v,1))
        for sid,drug,t,r,end in db.execute("""select sid,family,t,rate,least(until_t,cutoff) from spans
            join chosen using(sid) where sid in (select unnest(?)) and t<cutoff and rate>0
            and until_t-t<=360 order by sid,t""",[keys]).fetchall():
            meds[sid].append((t/60,t/60,end/60,drug,r,"mcg/kg/min" if drug==DRUGS[0] else "other"))
        for sid,p,site,cutoff,cutoff3,absolute,whole in bucket:
            if not meds[sid]:continue
            _,_,_,x,a,y,t,h=build(cutoff/60,obs[sid],meds[sid],return_origins=True)
            good=(t<3)&(h*60+255<cutoff-1e-6)&np.isfinite(y[:,3:,1]).any(1)
            if not good.any():continue
            for k,v in dict(sx=x[good],sa=a[good],sy=y[good],st=t[good],s3=(h[good]*60+255<cutoff3-1e-6)).items():rows[k].append(v)
            for k,v in dict(sp=p,s_site=site,unseen_map=site not in seen,unseen_all=site not in seen_all,
                            absolute=absolute,whole=whole,archive=next((tag for tag,pool in ids.items() if p in pool),'new')).items():
                rows[k].append(np.full(good.sum(),v))
    data={k:np.concatenate(v) for k,v in rows.items()}
    assert not (data['unseen_all']&(data['archive']!='new')).any()
    def stats(mask):
        return dict(n_patients=int(len(np.unique(data['sp'][mask]))),n_sites=int(len(np.unique(data['s_site'][mask]))),events=int(mask.sum()))
    summary=dict(screened=len(roster), seen_MAP_sites=len(seen),seen_all_sites=len(seen_all),uniform=stats(data['sp']>0),new_map=stats(data['unseen_map']),new_all=stats(data['unseen_all']),
        by_archive={k:stats(data['archive']==k) for k in (*ids,'new')})
    np.savez_compressed(PRIV/'external.npz',**data)
    (HERE/'screen.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
if __name__=='__main__':main()
