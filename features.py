import pandas as pd, numpy as np, os
# Folder that holds the Olist CSV files: set the OLIST_DIR environment variable, or keep the CSV files one level above this folder
D=os.path.join(os.environ.get("OLIST_DIR",".."),"")
o=pd.read_csv(D+"olist_orders_dataset.csv")
for c in ["order_purchase_timestamp","order_approved_at","order_delivered_carrier_date","order_delivered_customer_date","order_estimated_delivery_date"]:
    o[c]=pd.to_datetime(o[c])
it=pd.read_csv(D+"olist_order_items_dataset.csv",parse_dates=["shipping_limit_date"])
pr=pd.read_csv(D+"olist_products_dataset.csv")
se=pd.read_csv(D+"olist_sellers_dataset.csv")
cu=pd.read_csv(D+"olist_customers_dataset.csv")
ge=pd.read_csv(D+"olist_geolocation_dataset.csv")
ge=ge[(ge.geolocation_lat.between(-35,6))&(ge.geolocation_lng.between(-75,-33))]
gz=ge.groupby("geolocation_zip_code_prefix")[["geolocation_lat","geolocation_lng"]].median()
it=it.merge(pr[["product_id","product_category_name","product_weight_g","product_length_cm","product_height_cm","product_width_cm"]],on="product_id",how="left")
it["vol"]=it.product_length_cm*it.product_height_cm*it.product_width_cm
g=it.sort_values(["order_id","order_item_id"]).groupby("order_id")
a=g.agg(n_items=("order_item_id","size"),n_sellers=("seller_id","nunique"),seller_id=("seller_id","first"),
        cat=("product_category_name","first"),price=("price","sum"),freight=("freight_value","sum"),
        weight=("product_weight_g","sum"),vol=("vol","sum"),ship_limit=("shipping_limit_date","max")).reset_index()
d=o.merge(a,on="order_id",how="inner").merge(cu[["customer_id","customer_zip_code_prefix","customer_state"]],on="customer_id",how="left")
d=d.merge(se[["seller_id","seller_zip_code_prefix","seller_state"]],on="seller_id",how="left")
d=d.merge(gz.add_prefix("c_"),left_on="customer_zip_code_prefix",right_index=True,how="left").merge(gz.add_prefix("s_"),left_on="seller_zip_code_prefix",right_index=True,how="left")
def hav(a1,o1,a2,o2):
    a1,o1,a2,o2=map(np.radians,(a1,o1,a2,o2)); h=np.sin((a2-a1)/2)**2+np.cos(a1)*np.cos(a2)*np.sin((o2-o1)/2)**2
    return 6371*2*np.arcsin(np.sqrt(h))
d["dist"]=hav(d.c_geolocation_lat,d.c_geolocation_lng,d.s_geolocation_lat,d.s_geolocation_lng)
d["same_state"]=(d.customer_state==d.seller_state).astype(int)
p=d.order_purchase_timestamp
d["pday"]=p.dt.normalize()
d["dow"]=p.dt.dayofweek; d["hour"]=p.dt.hour
d["Td"]=(d.order_delivered_customer_date.dt.normalize()-d.pday).dt.days
d["Pd"]=(d.order_estimated_delivery_date.dt.normalize()-d.pday).dt.days
d["Hd"]=(d.order_delivered_carrier_date-p).dt.total_seconds()/86400
d["SLd"]=(d.ship_limit-p).dt.total_seconds()/86400
# seller history: handling times of seller's orders handed to carrier strictly before this purchase
d=d.sort_values("order_purchase_timestamp").reset_index(drop=True)
sh_mean=np.full(len(d),np.nan); sh_n=np.zeros(len(d))
for sid,gi in d.groupby("seller_id").indices.items():
    sub=d.iloc[gi]; ok=sub.order_delivered_carrier_date.notna()&(sub.Hd>=0)
    ct=sub.order_delivered_carrier_date[ok].values.astype("int64"); hv=sub.Hd[ok].values
    if len(ct)==0: continue
    od=np.argsort(ct); ct=ct[od]; cs=np.cumsum(hv[od])
    k=np.searchsorted(ct,sub.order_purchase_timestamp.values.astype("int64"),side="left")
    sh_n[gi]=k; sh_mean[gi]=np.where(k>0,cs[np.maximum(k-1,0)]/np.maximum(k,1),np.nan)
d["sell_hist_h"]=sh_mean; d["sell_hist_n"]=sh_n
for c in ["customer_state","seller_state","cat"]:
    d[c]=d[c].astype("category")
keep=d[(d.order_status=="delivered")&d.Td.notna()&(d.Td>=0)&d.order_delivered_carrier_date.notna()].copy()
keep["dday"]=keep.order_delivered_customer_date.dt.normalize()
print(len(d),len(keep), "late",(keep.Td>keep.Pd).mean())
keep.to_pickle("orders.pkl")
# never-delivered shipped orders for sensitivity
d[(d.order_status=="shipped")].to_pickle("shipped_only.pkl")
