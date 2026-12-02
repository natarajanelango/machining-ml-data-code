import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.compose import TransformedTargetRegressor
from pathlib import Path
root=Path(__file__).resolve().parents[1]; p=root/'results'/'recomputed'; p.mkdir(parents=True,exist_ok=True); d=pd.read_csv(root/'data/raw/Mg_Alloy_Composites_new(1).csv'); d['run']=np.arange(1,82);d['time']=2*d.run;d['wear']=d.Vwear+d.Material_number.map({1:0,2:.0021/8.1,3:.0664/8.1});d['FR_calc']=np.sqrt((d[['Mean_Fx','Mean_Fy','Mean_Fz']]**2).sum(axis=1)); d['dT']=d.Tmax-d.Tc;d['spread']=d.Tmax-d.Tmin;d['Tload']=2*d.Tc;d['Fload']=2*d.FR_calc;d['TF']=d.FR_calc*d.Tc
import openpyxl
w=openpyxl.load_workbook(root/'data/raw/Thermal Data_Machining of samples_Split_Temp_Values.xlsx',data_only=True)
d['raw_mass_g']=[w[f'Results_Sample {i}'].cell(j,6).value for i in range(1,4) for j in range(8,35)]
d['csv_campaign_wear']=d.wear
d['mass_status']=np.where(d.run==18,'unresolved',np.where(d.run==24,'probable decimal error','recorded'))
# Reconstruct thermal means from available numeric readings, not an assumed denominator.
raw_t=[]; n_t=[]
for i in range(1,4):
 for j in range(8,35):
  vals=[w[f'Results_Sample {i}'].cell(j,k).value for k in range(22,40)]
  t=np.array([v if isinstance(v,(int,float)) else np.nan for v in vals],float).reshape(-1,3)
  raw_t.append(np.nanmean(t,axis=0));n_t.append(np.isfinite(t[:,0]).sum())
for c in ['Tmax','Tmin','Tc']: d['csv_'+c]=d[c]
d[['Tmax','Tmin','Tc']]=np.array(raw_t);d['thermal_numeric_count']=n_t
d['dT']=d.Tmax-d.Tc;d['spread']=d.Tmax-d.Tmin;d['Tload']=2*d.Tc;d['TF']=d.FR_calc*d.Tc
d['wear']=(96.9514-d.raw_mass_g)/8.1
d.loc[d.run.isin([18,24]),'wear']=np.nan
mach=['Vc','f','ap']; thermal=['Tc','Tmax','Tmin']; force=['Mean_Fx','Mean_Fy','Mean_Fz']; time=['time']; configs={'SVR time':time,'SVR machining':mach,'SVR machining + sensors':mach+thermal+force,'SVR time + machining':time+mach,'SVR time + machining + sensors':time+mach+thermal+force,'SVR time + machining + force':time+mach+force,'SVR time + machining + thermal':time+mach+thermal,'SVR time + machining + sensors + derived':time+mach+thermal+force+['FR_calc','dT','spread','Tload','Fload','TF']}
rows=[]
for scenario in ['primary80','conservative79','imputed81','raw18','csv81','csv_thermal80']:
 z=d.copy();
 if scenario=='csv81':
  z['wear']=z.csv_campaign_wear
  for c in ['Tmax','Tmin','Tc']: z[c]=z['csv_'+c]
  z['dT']=z.Tmax-z.Tc;z['spread']=z.Tmax-z.Tmin;z['Tload']=2*z.Tc;z['TF']=z.FR_calc*z.Tc
 z.loc[z.run==24,'wear']=(96.9514-96.9496)/8.1
 if scenario=='csv_thermal80':
  for c in ['Tmax','Tmin','Tc']: z[c]=z['csv_'+c]
  z['dT']=z.Tmax-z.Tc;z['spread']=z.Tmax-z.Tmin;z['Tload']=2*z.Tc;z['TF']=z.FR_calc*z.Tc
 if scenario in ['primary80','conservative79','csv_thermal80']: z=z[z.run!=18]
 if scenario=='conservative79': z=z[z.run!=24]
 if scenario=='imputed81': z.loc[z.run==18,'wear']=(96.9514-96.9500)/8.1
 if scenario=='raw18': z.loc[z.run==18,'wear']=(96.9514-96.9549)/8.1
 for end in range(18,81,9):
  tr=z[z.run<=end].copy();te=z[(z.run>end)&(z.run<=end+9)&(z.run!=24)].copy()
  if scenario=='imputed81' and end<19: tr=tr[tr.run!=18]
  y=tr.wear.to_numpy(); yt=te.wear.to_numpy();inner=[]
  for cut in range(max(6,end-18),end-3,6):
   a=np.flatnonzero(tr.run.to_numpy()<=cut); b=np.flatnonzero((tr.run.to_numpy()>cut)&(tr.run.to_numpy()<=min(cut+6,end))&(~tr.run.isin([18,24]).to_numpy()))
   if scenario=='imputed81' and cut<19: a=a[tr.run.to_numpy()[a]!=18]
   if len(a)>=5 and len(b)>=2: inner.append((a,b))
  models={'Linear time':LinearRegression().fit(tr[time],y).predict(te[time]),'Persistence':np.repeat(y[-1],len(te))}
  for name,cols in configs.items():
   reg=TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),SVR()),transformer=StandardScaler())
   gs=GridSearchCV(reg,{'regressor__svr__C':[1,10],'regressor__svr__gamma':[.01,.1],'regressor__svr__epsilon': [.01]},cv=inner,scoring='neg_mean_squared_error',n_jobs=1)
   gs.fit(tr[cols],y);models[name]=gs.predict(te[cols])
  for name,pred in models.items():
   for run,obs,pr in zip(te.run,yt,pred):rows.append([scenario,end,run,name,obs,pr])
r=pd.DataFrame(rows,columns=['scenario','train_end','run','model','observed','predicted']);r.to_csv(p/'Round2_final_predictions.csv',index=False)
s=r.groupby(['scenario','model']).apply(lambda g:pd.Series({'n':len(g),'R2':r2_score(g.observed,g.predicted),'RMSE':mean_squared_error(g.observed,g.predicted)**.5,'MAE':mean_absolute_error(g.observed,g.predicted)})).reset_index();s.to_csv(p/'Round2_final_metrics.csv',index=False);print(s.to_string(index=False));d.to_csv(p/'Round2_audit_base.csv',index=False)
