# Base quantile models: monthly retrain, strictly out-of-sample predictions for orders purchased >= 2017-05-01
import pandas as pd, numpy as np, lightgbm as lgb, sys
d=pd.read_pickle("orders.pkl").sort_values("order_purchase_timestamp").reset_index(drop=True)
day0=d.pday.min()
d["pd_i"]=(d.pday-day0).dt.days; d["dd_i"]=(d.dday-day0).dt.days
# nowcast features from orders DELIVERED in the 14 days before purchase day (known information only)
nd=d.dd_i.max()+2
byday=[[] for _ in range(nd)]
for dd,td in zip(d.dd_i.values,d.Td.values): byday[dd].append(td)
net_med=np.full(nd,np.nan); net_q90=np.full(nd,np.nan)
for t in range(nd):
    v=[x for k in range(max(0,t-14),t) for x in byday[k]]
    if len(v)>=30: net_med[t]=np.median(v); net_q90[t]=np.quantile(v,.9)
d["net_med14"]=net_med[d.pd_i.values]; d["net_q90_14"]=net_q90[d.pd_i.values]
F=["dow","hour","customer_state","seller_state","same_state","dist","price","freight","weight","vol","n_items","n_sellers","cat","sell_hist_h","sell_hist_n","SLd"]
ALPH=[0.15,0.10,0.075,0.05,0.03]
starts=pd.date_range("2017-05-01","2018-08-01",freq="MS")
for a in ALPH:
    col=f"q_{a}"; d[col]=np.nan
    for r in starts:
        r_end=r+pd.offsets.MonthBegin(1)
        tr=d[d.dday<r]; te=d[(d.pday>=r)&(d.pday<r_end)]
        if len(te)==0: continue
        m=lgb.LGBMRegressor(objective="quantile",alpha=1-a,n_estimators=300,learning_rate=0.05,num_leaves=31,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=0,verbose=-1)
        m.fit(tr[F],tr.Td)
        d.loc[te.index,col]=m.predict(te[F])
    print(a,"done",d[col].notna().sum(),flush=True)
d.to_pickle("orders_pred2.pkl")
