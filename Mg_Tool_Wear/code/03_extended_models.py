import pandas as pd,numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold,KFold,GridSearchCV,LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer,TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from xgboost import XGBRegressor
root=Path(__file__).resolve().parents[1];p=root/'results'/'recomputed';p.mkdir(parents=True,exist_ok=True);d=pd.read_csv(root/'data/processed/audited_81_conditions.csv').dropna(subset=['wear']).reset_index(drop=True)
base=['Vc','f','ap','Tc','Tmax','Tmin','Mean_Fx','Mean_Fy','Mean_Fz'];derived=['FR_calc','dT','spread','Tload','Fload','TF'];y=d.wear.to_numpy();g=d.Material_number.to_numpy();outer=list(StratifiedKFold(5,shuffle=True,random_state=42).split(d,g))
def model(kind,cols,mat):
 prep=ColumnTransformer([('numeric',StandardScaler(),cols)]+([('material',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Material_number'])] if mat else []))
 if kind=='SVR': reg=SVR();grid={'regressor__model__C':[1,10],'regressor__model__gamma':[.01,.1],'regressor__model__epsilon':[.01]}
 elif kind=='LR':reg=LinearRegression();grid={}
 elif kind=='RF':reg=RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1);grid={'regressor__model__max_depth':[3,None],'regressor__model__min_samples_leaf':[1,3]}
 else:reg=XGBRegressor(n_estimators=100,learning_rate=.1,random_state=42,n_jobs=1,verbosity=0);grid={'regressor__model__max_depth':[2,3],'regressor__model__min_child_weight':[1,3]}
 return TransformedTargetRegressor(regressor=Pipeline([('prep',prep),('model',reg)]),transformer=StandardScaler()),grid

# Additional analysis reconstructed from manuscript settings and archived estimator definitions.
rows=[]; folds=[]; material_rows=[]; lomo=[]; chronological=[]
def fit(kind,cols,mat,tr,inner):
 reg,grid=model(kind,cols,mat)
 return GridSearchCV(reg,grid,cv=inner,scoring='neg_mean_squared_error',n_jobs=1).fit(d.iloc[tr],y[tr])
for kind in ['LR','SVR','RF','XGB']:
 for k,(tr,te) in enumerate(outer):
  inner=list(StratifiedKFold(4,shuffle=True,random_state=42).split(d.iloc[tr],g[tr]))
  configs=[('Time only',['time'],False),('Measured + identity',base,True)]
  if kind in ['SVR','XGB']: configs += [('Measured only',base,False),('Measured + identity + derived',base+derived,True)]
  for name,cols,mat in configs:
   pred=fit(kind,cols,mat,tr,inner).predict(d.iloc[te])
   folds.append([kind,name,k,r2_score(y[te],pred),mean_squared_error(y[te],pred)**.5,mean_absolute_error(y[te],pred)])
   rows.extend([kind,name,k,d.run.iloc[i],g[i],y[i],v] for i,v in zip(te,pred))
  if kind in ['SVR','XGB']:
   for m in sorted(set(g)):
    a=tr[g[tr]==m];b=te[g[te]==m];pred=fit(kind,base,False,a,KFold(4,shuffle=True,random_state=42)).predict(d.iloc[b]);material_rows.extend([kind,k,d.run.iloc[i],g[i],y[i],v] for i,v in zip(b,pred))
 if kind in ['SVR','XGB']:
  for tr,te in LeaveOneGroupOut().split(d,y,g):
   pred=fit(kind,base,False,tr,KFold(4,shuffle=True,random_state=42)).predict(d.iloc[te]);lomo.extend([kind,d.run.iloc[i],g[i],y[i],v] for i,v in zip(te,pred))
 mach=base[:3];thermal=base[3:6];force=base[6:];time=['time']; configs={'Time only':time,'Machining':mach,'Machining + sensors':base,'Time + machining':time+mach,'Time + machining + thermal':time+mach+thermal,'Time + machining + force':time+mach+force,'Time + machining + sensors':time+base,'Time + machining + sensors + derived':time+base+derived}
 for end in range(18,81,9):
  tr=np.flatnonzero(d.run.to_numpy()<=end);te=np.flatnonzero((d.run.to_numpy()>end)&(d.run.to_numpy()<=end+9));inner=[]; rr=d.run.to_numpy()[tr]
  for cut in range(max(6,end-18),end-3,6):
   a=np.flatnonzero(rr<=cut);b=np.flatnonzero((rr>cut)&(rr<=min(cut+6,end)))
   if len(a)>=5 and len(b)>=2:inner.append((a,b))
  for name,cols in configs.items():
   pred=fit(kind,cols,False,tr,inner).predict(d.iloc[te]);chronological.extend([kind,name,end,d.run.iloc[i],g[i],y[i],v] for i,v in zip(te,pred))
for name,records,columns in [('extended_nested_predictions',rows,['model','configuration','fold','run','material','observed','predicted']),('extended_nested_folds',folds,['model','configuration','fold','R2','RMSE','MAE']),('extended_material_predictions',material_rows,['model','fold','run','material','observed','predicted']),('extended_lomo_predictions',lomo,['model','run','material','observed','predicted']),('extended_chronological_predictions',chronological,['model','configuration','train_end','run','material','observed','predicted'])]:
 pd.DataFrame(records,columns=columns).to_csv(p/(name+'.csv'),index=False)
