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
from scipy.stats import wilcoxon
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=pd.read_csv(root/'results/Round2_random_predictions.csv');f=pd.read_csv(root/'results/Round2_random_folds.csv');out=[];lc=[]
for k,(tr,te) in enumerate(outer):
 for m in sorted(set(g)):
  a=tr[g[tr]==m];b=te[g[te]==m];reg,grid=model('SVR',base,False);gs=GridSearchCV(reg,grid,cv=KFold(4,shuffle=True,random_state=42),scoring='neg_mean_squared_error').fit(d.iloc[a],y[a]);out.extend([(k,int(d.run.iloc[i]),m,y[i],v) for i,v in zip(b,gs.predict(d.iloc[b]))])
 for frac in [.3,.45,.6,.8,1.]:
  rng=np.random.default_rng(42+k);a=np.concatenate([rng.permutation(tr[g[tr]==m])[:max(4,round(sum(g[tr]==m)*frac))] for m in sorted(set(g))]);reg,grid=model('SVR',base,True);gs=GridSearchCV(reg,grid,cv=list(StratifiedKFold(4,shuffle=True,random_state=42).split(d.iloc[a],g[a])),scoring='neg_mean_squared_error').fit(d.iloc[a],y[a]);lc.append([k,frac,len(a),mean_squared_error(y[te],gs.predict(d.iloc[te]))**.5])
s=pd.DataFrame(out,columns=['fold','run','material','observed','predicted']);s.to_csv(p/'Restored_material_predictions.csv',index=False);l=pd.DataFrame(lc,columns=['fold','fraction','n','RMSE']);l.to_csv(p/'Restored_learning_curve.csv',index=False)
q=r[r.model=='SVR measured + material']; print('material',[(m,mean_squared_error(q[q.material==m].observed,q[q.material==m].predicted)**.5,mean_squared_error(s[s.material==m].observed,s[s.material==m].predicted)**.5) for m in sorted(set(g))]); print(l.groupby('fraction').agg({'n':'mean','RMSE':['mean','std']}));print(f.groupby('model')[['R2','RMSE','MAE']].agg(['mean','std']));print(wilcoxon(f[f.model=='SVR measured + material'].RMSE.to_numpy(),f[f.model=='XGB measured + material'].RMSE.to_numpy()))
