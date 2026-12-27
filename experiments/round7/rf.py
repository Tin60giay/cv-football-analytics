from evaluate import *
if __name__=='__main__':
    sys.path.insert(0,'experiments/bench5')
    from predict import GSR,infer,frames,geometry
    s='RF'
    for w in ['SV_kp','SV_lines']:
        infer.run(w,GSR(),[s],frames,bench)
    geometry.calibrate(s,bench,bench)
    p=load(s)
    q=pd.read_csv(root/'RF_consensus.csv')
    z,t=candidates(p,q,feature(s,p),project(s,p))
    from segments import segment
    r=segment(p,q,feature(s,p),project(s,p))
    r.to_csv(out/'RF_selected.csv',index=False)
    a=pd.read_csv(root/'rf_sample.csv',dtype={'crop':str})
    b=a.merge(r,left_on=['frame','track'],right_on=['frame','track_id'],validate='one_to_one')
    b.to_csv(out/'rf_review.csv',index=False)
    print(pd.crosstab(b.visual_review,b.cls))
    print(b[b.visual_review==GK][['crop','frame','track','cls','team']])

