from study import *
blocks,meta=dataset(1);out={};folder=W/'update_ablation';folder.mkdir(exist_ok=True)
for hour in [6,12,18]:
 s,days,tr=run(blocks,meta,1,1,1,update_hours=[hour])
 out[str(hour)]=s;days.to_csv(folder/f'{hour}_days.csv',index=False)
 json.dump(out,open(folder/'summary.json','w'),indent=2)
 print(hour,s['total'],flush=True)
