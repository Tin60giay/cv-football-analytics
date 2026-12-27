from roles import *
rows=[]
for s in legacy:
    g=gt(s)
    for tag in ['v7','11m','v8']:
        p=load(s,tag)
        rows.append(evaluate(s,g,p,matched(g,p),tag))
    print(s)
pd.DataFrame(rows).to_csv(root/'old_models.csv',index=False)
