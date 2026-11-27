import streamlit as st
import pandas as pd, numpy as np, plotly.express as px, requests
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
ROOT=Path(__file__).parent
DATA=pd.read_csv(ROOT/'data'/'inventory_dss_demo.csv'); KB=pd.read_csv(ROOT/'data'/'inventory_dss_knowledge_base.csv')
DATA['date']=pd.to_datetime(DATA.date,errors='coerce'); DATA=DATA.dropna(subset=['date']).copy()
st.set_page_config(page_title='Intelligent Inventory DSS',page_icon='📦',layout='wide')
st.markdown('''<style>
.stApp{background:#f3f6fa;color:#142b45}.block-container{padding-top:1.1rem;padding-bottom:2rem;max-width:1550px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#142d45,#087987)}[data-testid="stSidebar"] *{color:#f5fbff!important}
[data-testid="stMetric"]{background:#fff;border:1px solid #e2e8f0;border-radius:15px;padding:15px 18px;box-shadow:0 3px 12px #122b4508}
[data-testid="stMetricLabel"]{color:#65758b!important;font-weight:600}[data-testid="stMetricValue"]{color:#132c47!important;font-weight:800}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:650;border:1px solid #d6e0eb}.stDataFrame{border:1px solid #e2e8f0;border-radius:12px;background:white}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:7px}
[data-testid="stSidebar"] .stRadio>div{gap:7px}
[data-testid="stSidebar"] label{font-weight:650!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#f5fbff!important}
h1,h2,h3,h4{color:#132c47!important}
p,li,label,.stCaption{color:#34465e}
[data-testid="stPlotlyChart"] svg text{fill:#334155!important}
[data-testid="stPlotlyChart"] .legend text{fill:#334155!important}.hero{background:linear-gradient(115deg,#087e89,#1d5798);border-radius:18px;padding:24px 28px;color:white;margin-bottom:17px}.hero h1{color:white!important;font-size:28px!important;margin:0}.hero p{color:#e7f5ff;margin:7px 0 0}.panel{background:white;border:1px solid #e2e8f0;border-radius:15px;padding:16px 19px}

/* FORCE readable form controls across Streamlit themes */
.stApp input, .stApp textarea, .stApp select,
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea,
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
 background-color:#ffffff !important; color:#142b45 !important;
 border-color:#cbd5e1 !important; caret-color:#142b45 !important;
}
.stApp input::placeholder, .stApp textarea::placeholder,
[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {
 color:#64748b !important; opacity:1 !important;
}
[data-baseweb="input"] div, [data-baseweb="textarea"] div { color:#142b45 !important; }
[data-testid="stTextInput"] label, [data-testid="stTextArea"] label,
[data-testid="stSelectbox"] label { color:#243b53 !important; font-weight:650 !important; }
.stApp button { color:#142b45 !important; }
.stApp button[kind="primary"] { color:white !important; }

</style>''',unsafe_allow_html=True)
latest=DATA.date.max()
stats=DATA.sort_values('date').groupby('product_id').agg(product_name=('product_name','last'),category=('category','last'),price=('price','last'),stock=('stock','last'),incoming_stock=('incoming_stock','last'),lead_time_days=('lead_time_days','last'),safety_stock=('safety_stock','last'),avg_demand=('sales','mean'),sd_demand=('sales','std')).reset_index()
stats.sd_demand=stats.sd_demand.fillna(0);stats['available']=stats.stock+stats.incoming_stock
stats['calc_rop']=np.ceil(stats.avg_demand*stats.lead_time_days+stats.safety_stock).clip(lower=0).astype(int);stats['order_qty']=np.maximum(0,stats.calc_rop-stats.available).astype(int)
stats['status']=np.where(stats.available<=0,'Hết hàng',np.where(stats.available<stats.calc_rop,'Cần nhập hàng','Đủ tồn'))
st.sidebar.markdown('<div style="font-size:25px;font-weight:800;margin:6px 0">📦 INVENTORY DSS</div><div style="font-size:13px">Hệ hỗ trợ quyết định quản lý kho</div><hr>',unsafe_allow_html=True)
st.sidebar.markdown('**TRUNG TÂM ĐIỀU HÀNH**');st.sidebar.markdown('---');st.sidebar.markdown('**Thông tin dữ liệu**');st.sidebar.caption('Dữ liệu mô phỏng phục vụ học thuật');st.sidebar.caption(f'Ngày dữ liệu cuối: {latest:%d/%m/%Y}');st.sidebar.caption(f'{len(DATA):,} bản ghi • {stats.product_id.nunique()} SKU')
page=st.sidebar.radio('Điều hướng',[
 '📊 Tổng quan','📦 Kho hàng','📈 Dự báo nhu cầu','🧠 Mô hình AI',
 '🤖 Trợ lý AI Ollama','🗂️ Dữ liệu','ℹ️ Kiến thức hệ thống'
],label_visibility='collapsed')
page=page.split(' ',1)[1]
def hero(title,subtitle): st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)
def chart(fig):
 fig.update_layout(template='plotly_white',paper_bgcolor='white',plot_bgcolor='white',font=dict(color='#172b45'),margin=dict(l=20,r=20,t=45,b=30),legend_title_text='');st.plotly_chart(fig,use_container_width=True)
monthly=DATA.groupby(DATA.date.dt.to_period('M').astype(str)).sales.sum().reset_index(name='sales')
if page=='Tổng quan':
 hero('📦 Intelligent Inventory DSS','Bảng điều hành kho • Phân tích • Dự báo • Khuyến nghị nhập hàng • AI cục bộ')
 a,b,c,d=st.columns(4);a.metric('Danh mục SKU',stats.product_id.nunique());b.metric('Tồn khả dụng',f'{int(stats.available.sum()):,}');c.metric('SKU cần nhập',int((stats.order_qty>0).sum()));d.metric('SKU hết hàng',int((stats.available<=0).sum()))
 left,right=st.columns([1.65,1])
 with left:
  st.markdown('#### Tồn khả dụng theo sản phẩm');chart(px.bar(stats.sort_values('available',ascending=False),x='product_name',y='available',color='status',labels={'product_name':'Sản phẩm','available':'Tồn khả dụng','status':'Trạng thái'}))
  st.markdown('#### Xu hướng nhu cầu theo tháng');chart(px.line(monthly,x='date',y='sales',markers=True,labels={'date':'Tháng','sales':'Lượng bán'}))
 with right:
  st.markdown('#### Cơ cấu trạng thái tồn kho');chart(px.pie(stats.groupby('status').size().reset_index(name='count'),names='status',values='count',hole=.58));st.markdown('#### Ưu tiên xử lý');st.dataframe(stats[stats.order_qty>0].sort_values('order_qty',ascending=False)[['product_id','product_name','available','calc_rop','order_qty','status']].head(8),hide_index=True,use_container_width=True)
 st.info('Dữ liệu mô phỏng phục vụ demo học thuật. Khuyến nghị nhập hàng là tham khảo và cần người quản lý xác nhận.')
elif page=='Kho hàng':
 hero('Quản lý kho hàng','Tra cứu SKU, theo dõi tồn kho, điểm đặt hàng và đề xuất bổ sung')
 f1,f2,f3=st.columns([1,1,2]);choice=f1.selectbox('Trạng thái',['Tất cả','Cần nhập hàng','Hết hàng','Đủ tồn']);category=f2.selectbox('Danh mục',['Tất cả']+sorted(stats.category.dropna().unique().tolist()));q=f3.text_input('Tìm SKU / tên sản phẩm')
 view=stats.copy()
 if choice!='Tất cả':view=view[view.status==choice]
 if category!='Tất cả':view=view[view.category==category]
 if q:view=view[view.product_name.astype(str).str.contains(q,case=False,na=False)|view.product_id.astype(str).str.contains(q,case=False,na=False)]
 st.dataframe(view[['product_id','product_name','category','price','stock','incoming_stock','available','avg_demand','lead_time_days','safety_stock','calc_rop','order_qty','status']],hide_index=True,use_container_width=True)
 chart(px.bar(view.sort_values('order_qty',ascending=False),x='product_name',y='order_qty',color='status',labels={'order_qty':'Đề xuất nhập','product_name':'Sản phẩm'}));st.download_button('⬇️ Xuất đề xuất nhập hàng CSV',view.to_csv(index=False).encode('utf-8-sig'),'inventory_recommendations.csv','text/csv')
elif page=='Dự báo nhu cầu':
 hero('Phân tích nhu cầu','Xem lịch sử nhu cầu theo sản phẩm, xu hướng và thống kê')
 product=st.selectbox('Chọn sản phẩm',sorted(DATA.product_id.unique()));ts=DATA[DATA.product_id==product].sort_values('date');chart(px.line(ts,x='date',y='sales',markers=True,labels={'date':'Ngày','sales':'Lượng bán'},title=f'Lịch sử nhu cầu • {product}'))
 a,b,c=st.columns(3);a.metric('Nhu cầu TB/ngày',round(ts.sales.mean(),2));b.metric('Độ lệch chuẩn',round(ts.sales.std(),2));c.metric('Tổng lượng bán',int(ts.sales.sum()));chart(px.line(monthly,x='date',y='sales',markers=True,title='Tổng nhu cầu theo tháng',labels={'date':'Tháng','sales':'Lượng bán'}));st.caption('Trang mô tả lịch sử; đánh giá dự báo định lượng nằm ở trang Mô hình AI.')
elif page=='Mô hình AI':
 hero('Mô hình dự báo Random Forest','Huấn luyện và đánh giá theo mốc thời gian, hạn chế rò rỉ dữ liệu')
 df=DATA.sort_values('date').copy();features=[x for x in ['price','promotion','discount_pct','day_of_week','month','quarter','is_weekend','stock','incoming_stock','lead_time_days'] if x in df.columns];dates=sorted(df.date.unique());split=max(1,int(len(dates)*.8));cutoff=pd.Timestamp(dates[split-1]);train=df[df.date<=cutoff];test=df[df.date>cutoff]
 if len(test)==0 or len(train)==0:st.warning('Không đủ dữ liệu để phân chia train/test.')
 else:
  model=RandomForestRegressor(n_estimators=200,max_depth=12,min_samples_leaf=2,random_state=42,n_jobs=-1)
  model.fit(train[features],train.sales)
  pred=model.predict(test[features])
  a,b,c=st.columns(3)
  a.metric('MAE',round(mean_absolute_error(test.sales,pred),2))
  b.metric('RMSE',round(np.sqrt(mean_squared_error(test.sales,pred)),2))
  c.metric('R²',round(r2_score(test.sales,pred),3))
  st.write(f'**Train:** {len(train):,} dòng • **Test:** {len(test):,} dòng • **Mốc chia:** {cutoff:%d/%m/%Y}')
  imp=pd.DataFrame({'feature':features,'importance':model.feature_importances_}).sort_values('importance')
  chart(px.bar(imp,x='importance',y='feature',labels={'importance':'Mức quan trọng','feature':'Biến'},title='Feature importance'))
  st.markdown('#### So sánh thực tế và dự đoán (test)')
  st.dataframe(pd.DataFrame({'Thực tế':test.sales.values,'Dự đoán':pred}).head(100),use_container_width=True)
 st.caption('Chỉ số được tính trực tiếp khi chạy ứng dụng; không sử dụng kết quả cũ chưa kiểm chứng.')
elif page=='Trợ lý AI Ollama':
 hero('Trợ lý AI Ollama','Phân tích dữ liệu kho bằng mô hình chạy cục bộ • Không cần API Key');x,y=st.columns(2);modelname=x.text_input('Tên model',value='qwen2.5:3b');url=y.text_input('Ollama URL',value='http://localhost:11434');prompt=st.text_area('Yêu cầu phân tích',value='Phân tích tình trạng tồn kho. Nêu 5 sản phẩm cần ưu tiên nhập và giải thích dựa trên số liệu.',height=110)
 if st.button('🤖 Phân tích bằng Ollama',type='primary'):
  top=stats.sort_values('order_qty',ascending=False).head(15);context='BẢNG TÓM TẮT SKU:\n'+top[['product_id','product_name','avg_demand','available','calc_rop','order_qty','status']].to_string(index=False)+'\n\nKNOWLEDGE BASE:\n'+KB.to_string(index=False);system='Bạn là trợ lý hỗ trợ ra quyết định tồn kho. Trả lời tiếng Việt có cấu trúc, dựa trên dữ liệu, không tự đặt số liệu hay thực hiện đặt hàng. Dữ liệu mô phỏng học thuật.\n'+context
  try:
   with st.spinner('Ollama đang phân tích...'):r=requests.post(url.rstrip('/')+'/api/chat',json={'model':modelname,'stream':False,'messages':[{'role':'system','content':system},{'role':'user','content':prompt}]},timeout=240);r.raise_for_status()
   st.markdown(r.json()['message']['content'])
  except Exception as e:st.error(f'Không kết nối Ollama. Kiểm tra Ollama đang chạy và tên model. Chi tiết: {e}')
 st.caption('AI chỉ giải thích và hỗ trợ ra quyết định; người quản lý chịu trách nhiệm xác nhận.')
elif page=='Dữ liệu':
 hero('Dữ liệu & chất lượng','Kiểm tra phạm vi, cấu trúc, dữ liệu thiếu và tải dữ liệu nguồn');a,b,c,d=st.columns(4);a.metric('Số bản ghi',f'{len(DATA):,}');b.metric('SKU',DATA.product_id.nunique());c.metric('Ô thiếu',int(DATA.isna().sum().sum()));d.metric('Dòng trùng',int(DATA.duplicated().sum()));st.write('**Khoảng dữ liệu:**',f'{DATA.date.min():%d/%m/%Y} — {DATA.date.max():%d/%m/%Y}');st.markdown('#### Phân bố trạng thái');st.dataframe(stats[['product_id','product_name','status','available','calc_rop','order_qty']],hide_index=True,use_container_width=True);st.markdown('#### Dữ liệu giao dịch');st.dataframe(DATA.head(150),use_container_width=True);st.download_button('⬇️ Tải dữ liệu CSV',DATA.to_csv(index=False).encode('utf-8-sig'),'inventory_dss_demo.csv','text/csv')
elif page=='Kiến thức hệ thống':
 hero('Kiến thức & kiến trúc DSS','Luồng dữ liệu, công thức quyết định và giới hạn hệ thống');st.markdown('''<div class="panel"><b>Luồng hệ thống</b><br>CSV → Pandas → KPI & dashboard → Random Forest → Quy tắc ROP → Ollama giải thích → Người quản lý xem xét.</div><br><div class="panel"><b>Tồn khả dụng</b><br>Tồn hiện tại + hàng đang về.</div><br><div class="panel"><b>Điểm đặt hàng (ROP)</b><br>Nhu cầu trung bình/ngày × thời gian giao hàng + tồn kho an toàn.</div><br><div class="panel"><b>Lượng nhập đề xuất</b><br>max(0, ROP − tồn khả dụng).</div><br><div class="panel"><b>Giới hạn</b><br>Dữ liệu mô phỏng, chưa kết nối ERP; AI không tự thực hiện giao dịch.</div>''',unsafe_allow_html=True);st.markdown('#### Knowledge Base');st.dataframe(KB,use_container_width=True)
