from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib

st.set_page_config(page_title="Fraud Prediction & Monitoring System", page_icon="🛡️", layout="wide")
BASE=Path(__file__).resolve().parent; DATA=BASE/'data'; MODELS=BASE/'models'; OUTPUTS=BASE/'outputs'

@st.cache_data(show_spinner=False)
def load_csv(path): return pd.read_csv(path,low_memory=False)
@st.cache_resource(show_spinner=False)
def load_artifact(): return joblib.load(MODELS/'fraud_model.joblib')

def risk_label(p, threshold):
    if p>=threshold: return 'High','🚨'
    if p>=max(.20,threshold*.5): return 'Medium','⚠️'
    return 'Low','✅'

def score_frame(df, artifact, threshold):
    missing=[c for c in artifact['features'] if c not in df.columns]
    if missing: raise ValueError('Missing required columns: '+', '.join(missing))
    X=df[artifact['features']].apply(pd.to_numeric,errors='coerce')
    if X.isna().any().any(): raise ValueError('Missing/non-numeric values found in required feature columns.')
    p=artifact['model'].predict_proba(X)[:,1]
    out=df.copy(); out['fraud_probability']=p; out['predicted_class']=(p>=threshold).astype(int)
    out['prediction']=np.where(out.predicted_class.eq(1),'Fraud','Legitimate')
    out['risk_level']=[risk_label(x,threshold)[0] for x in p]
    return out

credit=load_csv(DATA/'creditcard.csv'); olist=load_csv(DATA/'olist_combined_dataset.csv'); artifact=load_artifact()
if 'alerts' not in st.session_state: st.session_state.alerts=pd.DataFrame(columns=['timestamp','source','reference','fraud_probability','risk_level','status'])
st.title('🛡️ E-Commerce Fraud Prediction & Monitoring System')
st.caption('Verified fraud prediction using credit-card labels plus transparent Olist business-risk monitoring.')
page=st.sidebar.radio('Navigation',['Command Center','Predict Transaction','Batch Monitoring','Alert Management','Olist Monitoring','Model Evaluation','Data Explorer'])
threshold=st.sidebar.slider('Fraud decision threshold',0.05,0.95,float(artifact.get('threshold',.5)),.01)
st.sidebar.caption(f"Best model: {artifact.get('model_name','Saved model')}")

if page=='Command Center':
    scored=score_frame(credit.head(50000).drop(columns='Class'),artifact,threshold)
    c1,c2,c3,c4=st.columns(4); c1.metric('Total transactions',f'{len(credit):,}'); c2.metric('Verified fraud',f"{int(credit.Class.sum()):,}"); c3.metric('High-risk monitored',f"{int((scored.risk_level=='High').sum()):,}"); c4.metric('Open alerts',f'{len(st.session_state.alerts):,}')
    left,right=st.columns(2)
    with left:
        dist=credit.Class.map({0:'Legitimate',1:'Fraud'}).value_counts().reset_index(); dist.columns=['Class','Count']; st.plotly_chart(px.bar(dist,x='Class',y='Count',log_y=True,title='Verified class distribution'),use_container_width=True)
    with right:
        rd=scored.risk_level.value_counts().reset_index(); rd.columns=['Risk','Count']; st.plotly_chart(px.pie(rd,names='Risk',values='Count',hole=.45,title='Monitoring risk mix'),use_container_width=True)
    fraud=credit[credit.Class==1].copy(); fraud['hour']=(fraud.Time//3600).astype(int); trend=fraud.groupby('hour').size().reset_index(name='Fraud Count'); st.plotly_chart(px.line(trend,x='hour',y='Fraud Count',markers=True,title='Verified fraud by dataset hour'),use_container_width=True)

elif page=='Predict Transaction':
    st.header('Single Transaction Prediction')
    mode=st.radio('Input method',['Use an existing genuine row','Manual transformed features'],horizontal=True)
    row=None; reference='manual'
    if mode.startswith('Use'):
        idx=st.number_input('Dataset row',0,len(credit)-1,0,1); selected=credit.iloc[[int(idx)]]; st.dataframe(selected,use_container_width=True); row=selected[artifact['features']]; reference=f'creditcard row {idx}'
    else:
        st.info('V1-V28 are anonymized transformed variables. Use genuine transformed values; customer names or card numbers are not valid replacements.')
        defaults=credit[artifact['features']].median(); vals={}
        with st.form('manual'):
            cols=st.columns(3)
            for i,f in enumerate(artifact['features']): vals[f]=cols[i%3].number_input(f,value=float(defaults[f]),format='%.6f')
            submitted=st.form_submit_button('Predict fraud risk',type='primary')
        if submitted: row=pd.DataFrame([vals])
    if row is not None:
        p=float(artifact['model'].predict_proba(row)[0,1]); risk,icon=risk_label(p,threshold); pred='Fraud' if p>=threshold else 'Legitimate'
        st.subheader(f'{icon} Prediction: {pred}'); st.metric('Fraud probability',f'{p:.2%}'); st.write('Risk level:',risk); st.progress(min(max(p,0.0),1.0))
        st.warning('Recommended action: hold and manually review.') if pred=='Fraud' else st.success('Recommended action: continue normal processing while retaining routine monitoring.')
        if st.button('Add to alert log'):
            st.session_state.alerts=pd.concat([st.session_state.alerts,pd.DataFrame([{'timestamp':datetime.now().strftime('%Y-%m-%d %H:%M:%S'),'source':'Single prediction','reference':reference,'fraud_probability':p,'risk_level':risk,'status':'Open'}])],ignore_index=True); st.success('Alert added.')

elif page=='Batch Monitoring':
    st.header('Batch Fraud Monitoring'); up=st.file_uploader('Upload CSV with Time, V1-V28 and Amount',type='csv'); source=pd.read_csv(up) if up else credit.head(10000).copy()
    try:
        result=score_frame(source.drop(columns='Class',errors='ignore'),artifact,threshold)
        if 'Class' in source: result['actual_class']=source.Class.values
        c1,c2,c3,c4=st.columns(4); c1.metric('Rows',f'{len(result):,}'); c2.metric('Predicted fraud',f"{int((result.prediction=='Fraud').sum()):,}"); c3.metric('High risk',f"{int((result.risk_level=='High').sum()):,}"); c4.metric('Average probability',f"{result.fraud_probability.mean():.2%}")
        choices=st.multiselect('Risk filter',['High','Medium','Low'],default=['High','Medium']); view=result[result.risk_level.isin(choices)].sort_values('fraud_probability',ascending=False); st.dataframe(view.head(2000),use_container_width=True)
        st.download_button('Download scored report',result.to_csv(index=False).encode(),'fraud_monitoring_report.csv','text/csv')
        if st.button('Add high-risk rows to alert log'):
            high=result[result.risk_level=='High'].head(500); new=pd.DataFrame({'timestamp':datetime.now().strftime('%Y-%m-%d %H:%M:%S'),'source':'Batch monitoring','reference':[f'batch row {i}' for i in high.index],'fraud_probability':high.fraud_probability.values,'risk_level':'High','status':'Open'}); st.session_state.alerts=pd.concat([st.session_state.alerts,new],ignore_index=True); st.success(f'Added {len(new)} alerts.')
    except ValueError as e: st.error(str(e))

elif page=='Alert Management':
    st.header('Alert Management')
    if st.session_state.alerts.empty: st.info('No alerts have been added.')
    else:
        st.dataframe(st.session_state.alerts.sort_values('fraud_probability',ascending=False),use_container_width=True); st.download_button('Download alert log',st.session_state.alerts.to_csv(index=False).encode(),'fraud_alert_log.csv','text/csv')
        if st.button('Clear all alerts'): st.session_state.alerts=st.session_state.alerts.iloc[0:0]; st.rerun()

elif page=='Olist Monitoring':
    st.header('Olist Business-Risk Monitoring'); st.warning('Olist has no verified fraud target. The results below are explainable risk alerts, not confirmed fraud predictions.')
    df=olist.copy()
    for c in ['payment_value','price','freight_value','payment_installments','review_score']:
        if c in df: df[c]=pd.to_numeric(df[c],errors='coerce')
    df['risk_score']=0; reason=pd.Series('',index=df.index,dtype='object')
    if 'payment_value' in df:
        flag=df.payment_value>df.payment_value.quantile(.99); df.loc[flag,'risk_score']+=35; reason.loc[flag]+='Very high payment; '
    if {'freight_value','price'}.issubset(df.columns):
        flag=df.freight_value>df.price; df.loc[flag,'risk_score']+=20; reason.loc[flag]+='Freight exceeds price; '
    if 'payment_installments' in df:
        flag=df.payment_installments>=10; df.loc[flag,'risk_score']+=15; reason.loc[flag]+='Many installments; '
    if 'order_status' in df:
        flag=df.order_status.isin(['canceled','unavailable']); df.loc[flag,'risk_score']+=20; reason.loc[flag]+='Canceled/unavailable; '
    if 'review_score' in df:
        flag=df.review_score<=1; df.loc[flag,'risk_score']+=10; reason.loc[flag]+='Very low review; '
    df['risk_reason']=reason.str.rstrip('; '); df['risk_level']=pd.cut(df.risk_score,[-1,19,39,100],labels=['Low','Medium','High'])
    c1,c2,c3=st.columns(3); c1.metric('Records',f'{len(df):,}'); c2.metric('High risk',f"{int((df.risk_level=='High').sum()):,}"); c3.metric('Medium risk',f"{int((df.risk_level=='Medium').sum()):,}")
    cols=[c for c in ['order_id','customer_unique_id','payment_value','price','freight_value','payment_installments','order_status','review_score','risk_score','risk_level','risk_reason'] if c in df]; risk=df[df.risk_level.astype(str).isin(['High','Medium'])].sort_values('risk_score',ascending=False); st.dataframe(risk[cols].head(2500),use_container_width=True); st.download_button('Download Olist risk report',df[cols].to_csv(index=False).encode(),'olist_risk_report.csv','text/csv')

elif page=='Model Evaluation':
    st.header('Model Evaluation: Train, Test and Validation')
    comp=load_csv(OUTPUTS/'model_comparison.csv'); st.dataframe(comp.style.format({c:'{:.4f}' for c in ['Accuracy','Precision','Recall','F1','ROC_AUC']}),use_container_width=True)
    selected=artifact['metrics']; split=st.selectbox('Evaluation dataset',['Train','Test','Validation']); vals=selected[split]; cols=st.columns(5)
    for c,(k,v) in zip(cols,vals.items()): c.metric(k.replace('_','-'),f'{v:.4f}')
    cm=np.array(artifact['confusion_matrix']); fig=px.imshow(cm,text_auto=True,x=['Pred Legitimate','Pred Fraud'],y=['Actual Legitimate','Actual Fraud'],title='Validation confusion matrix'); st.plotly_chart(fig,use_container_width=True)
    roc=artifact['roc']; fig2=go.Figure(); fig2.add_trace(go.Scatter(x=roc['fpr'],y=roc['tpr'],mode='lines',name=artifact['model_name'])); fig2.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='Random baseline')); fig2.update_layout(title='Validation ROC curve',xaxis_title='False Positive Rate',yaxis_title='True Positive Rate'); st.plotly_chart(fig2,use_container_width=True)
    st.info('Accuracy is not enough for this imbalanced dataset. Recall shows detected fraud, precision shows alert reliability, and ROC-AUC measures ranking quality.')

else:
    st.header('Data Explorer'); choice=st.selectbox('Dataset',['Credit Card','Olist']); df=credit if choice=='Credit Card' else olist; st.write('Shape:',df.shape); st.dataframe(df.head(1000),use_container_width=True); st.download_button('Download preview',df.head(5000).to_csv(index=False).encode(),f'{choice.lower().replace(" ","_")}_preview.csv','text/csv')
