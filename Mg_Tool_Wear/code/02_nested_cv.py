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
specs=[('SVR measured + material','SVR',base,True),('LR measured + material','LR',base,True),('RF measured + material','RF',base,True),('XGB measured + material','XGB',base,True),('SVR measured only','SVR',base,False),('SVR measured + material + derived','SVR',base+derived,True),('SVR time only','SVR',['time'],False)]
rows=[];foldrows=[]
for name,kind,cols,mat in specs:
 for k,(tr,te) in enumerate(outer):
  inner=list(StratifiedKFold(4,shuffle=True,random_state=42).split(d.iloc[tr],g[tr]));reg,grid=model(kind,cols,mat);gs=GridSearchCV(reg,grid,cv=inner,scoring='neg_mean_squared_error',n_jobs=1).fit(d.iloc[tr],y[tr]);pr=gs.predict(d.iloc[te]);
  foldrows.append([name,k,r2_score(y[te],pr),mean_squared_error(y[te],pr)**.5,mean_absolute_error(y[te],pr)])
  for i,v in zip(te,pr):rows.append([name,k,d.run.iloc[i],g[i],y[i],v])
# block holdout: no material label; mixed blocks during tuning, exploratory, not forecasting
for tr,te in LeaveOneGroupOut().split(d,y,g):
 reg,grid=model('SVR',base,False);inner=KFold(4,shuffle=True,random_state=42);gs=GridSearchCV(reg,grid,cv=inner,scoring='neg_mean_squared_error',n_jobs=1).fit(d.iloc[tr],y[tr]);pr=gs.predict(d.iloc[te]);name='SVR block holdout'
 for i,v in zip(te,pr):rows.append([name,int(g[i]),d.run.iloc[i],g[i],y[i],v])
r=pd.DataFrame(rows,columns=['model','fold','run','material','observed','predicted']);r.to_csv(p/'Round2_random_predictions.csv',index=False)
f=pd.DataFrame(foldrows,columns=['model','fold','R2','RMSE','MAE']);f.to_csv(p/'Round2_random_folds.csv',index=False)
metrics=lambda x:pd.Series({'n':len(x),'R2':r2_score(x.observed,x.predicted),'RMSE':mean_squared_error(x.observed,x.predicted)**.5,'MAE':mean_absolute_error(x.observed,x.predicted)})
a=r[r.model!='SVR block holdout'].groupby('model').apply(metrics).reset_index();a.to_csv(p/'Round2_random_metrics.csv',index=False)
b=r[(r.model!='SVR block holdout')&(r.run>=19)].groupby('model').apply(metrics).reset_index();b.to_csv(p/'Round2_random_common_metrics.csv',index=False)
c=r[r.model=='SVR block holdout'].groupby('material').apply(metrics).reset_index();c.to_csv(p/'Round2_block_metrics.csv',index=False)
print(a.to_string(index=False));print(b.to_string(index=False));print(c.to_string(index=False))
