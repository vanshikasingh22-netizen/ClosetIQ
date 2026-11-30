import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).parent
DATA_PATH = BASE / 'styles.csv'
MODEL_PATH = BASE / 'usage_classifier.joblib'
METRICS_PATH = BASE / 'model_metrics.json'

st.set_page_config(page_title='ClosetIQ | Smart Wardrobe', page_icon='👗', layout='wide')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(135deg,#fbf8f6 0%,#f5f0ed 55%,#f7f4f1 100%); color:#292321;}
.block-container {padding-top:1.4rem; max-width:1400px;}
.hero {padding:2rem 2.2rem;border-radius:24px;background:linear-gradient(115deg,#332b32,#6f5361 58%,#b58b91);color:white;margin-bottom:1.4rem;}
.hero h1 {font-family:'Playfair Display',serif;font-size:3rem;margin:0;letter-spacing:-1px;}
.hero p {font-size:1.03rem;color:#f5e9eb;margin:.45rem 0 0;}
.kpi {background:white;border:1px solid #eee4e0;border-radius:16px;padding:1rem 1.2rem;}
.kpi b {font-size:1.65rem;color:#674958;display:block;}
.kpi span {font-size:.85rem;color:#766a68;}
.section-title {font-family:'Playfair Display',serif;font-size:1.7rem;color:#493642;margin:.5rem 0 1rem;}
.product {background:white;border:1px solid #eee4e0;border-radius:14px;padding:13px 15px;margin:7px 0;}
div.stButton>button {border-radius:10px;background:#674958;color:white;border:0;font-weight:600;}
div.stButton>button:hover {background:#4e3647;color:white;border:0;}
[data-testid="stSidebar"] {background:#f0e8e5;}

/* ---- Readability and contrast improvements ---- */
:root { color-scheme: light; }
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    color: #352832 !important;
}

/* Main text, paragraphs and captions */
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
.stCaption,
small {
    color: #554650 !important;
}

/* Section and standard headings */
h1, h2, h3, h4, h5, h6,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: #392936 !important;
}

/* Tabs: make inactive and active labels clearly visible */
.stTabs [data-baseweb="tab-list"] button,
.stTabs [data-baseweb="tab"] {
    color: #594650 !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] div {
    color: inherit !important;
}
.stTabs [aria-selected="true"],
.stTabs [aria-selected="true"] p {
    color: #b43f60 !important;
    font-weight: 700 !important;
}

/* Form labels, help text and input values */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
.stSelectbox label,
.stTextInput label,
.stNumberInput label,
.stRadio label,
.stCheckbox label {
    color: #493b45 !important;
    font-weight: 600 !important;
}
input, textarea,
[data-baseweb="select"] *,
[data-baseweb="input"] * {
    color: #30262d !important;
}
input::placeholder, textarea::placeholder {
    color: #776873 !important;
    opacity: 1 !important;
}

/* Metrics and dataframe/table text */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p,
[data-testid="stMetricDelta"] {
    color: #66515e !important;
}
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    color: #30262d !important;
}

/* Expander labels and secondary controls */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
.stDownloadButton button {
    color: #493b45 !important;
}

/* Keep custom hero and KPI colours intentional */
.hero, .hero h1, .hero p,
.kpi b, .kpi span,
div.stButton > button,
div.stButton > button p {
    /* Preserve the component-specific colours defined above. */
}
</style>''', unsafe_allow_html=True)

@st.cache_data(show_spinner='Loading the fashion catalogue...')
def load_data():
    d = pd.read_csv(DATA_PATH, engine='python', on_bad_lines='skip')
    # Normalize catalogue text fields explicitly. The source CSV contains
    # missing baseColour values which pandas may represent as float NaNs;
    # converting every categorical field prevents mixed-type sorting errors.
    text_columns = ['gender', 'masterCategory', 'subCategory', 'articleType',
                    'baseColour', 'season', 'usage', 'productDisplayName']
    for c in text_columns:
        if c in d.columns:
            d[c] = d[c].fillna('Unknown').astype(str).str.strip()
    d['year'] = pd.to_numeric(d['year'], errors='coerce')
    d = d.drop_duplicates(subset=['id']).reset_index(drop=True)
    return d

@st.cache_resource(show_spinner='Preparing the recommendation index...')
def recommendation_index(data):
    fields = ['gender','masterCategory','subCategory','articleType','baseColour','season','usage','productDisplayName']
    corpus = data[fields].fillna('Unknown').astype(str).agg(' '.join, axis=1)
    vec = TfidfVectorizer(ngram_range=(1,2), stop_words='english', max_features=50000, sublinear_tf=True)
    matrix = vec.fit_transform(corpus)
    return vec, matrix

@st.cache_resource
def load_model():
    if MODEL_PATH.exists(): return joblib.load(MODEL_PATH)
    return None

def recommend(data, matrix, idx, n=6):
    sims = cosine_similarity(matrix[idx], matrix).ravel()
    sims[idx] = -1
    best = np.argsort(sims)[::-1]
    out = data.iloc[best].copy()
    out['Similarity'] = sims[best]
    return out.head(n)

df = load_data()
vec, tfidf = recommendation_index(df)
model = load_model()

if 'wardrobe' not in st.session_state: st.session_state.wardrobe = []
if 'recent_search' not in st.session_state: st.session_state.recent_search = ''

st.markdown('''<div class="hero"><h1>ClosetIQ</h1><p>Your wardrobe, understood. Discover pieces that work with what you already own.</p></div>''', unsafe_allow_html=True)

c1,c2,c3,c4 = st.columns(4)
for col, value, label in [(c1,f'{len(df):,}','Products in catalogue'),(c2,str(df['masterCategory'].nunique()),'Product categories'),(c3,str(df['baseColour'].nunique()),'Colour options'),(c4,str(len(st.session_state.wardrobe)),'Items in your wardrobe')]:
    with col: st.markdown(f'<div class="kpi"><b>{value}</b><span>{label}</span></div>',unsafe_allow_html=True)

pages = st.tabs(['Discover','Find my match','My wardrobe','Style insights','ML prediction'])

with pages[0]:
    st.markdown('<div class="section-title">Explore the catalogue</div>',unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    genders = ['All'] + sorted(df.gender.unique().tolist())
    cats = ['All'] + sorted(df.masterCategory.unique().tolist())
    colours = ['All'] + sorted(df.baseColour.unique().tolist())
    types = ['All'] + sorted(df.articleType.unique().tolist())
    gender = a.selectbox('Gender',genders,key='discover_gender')
    category = b.selectbox('Category',cats,key='discover_cat')
    colour = c.selectbox('Colour',colours,key='discover_colour')
    article = d.selectbox('Item type',types,key='discover_type')
    search = st.text_input('Search by product or brand name',placeholder='e.g. grey sweatshirt, denim, kurta...')
    view = df.copy()
    if gender!='All': view=view[view.gender==gender]
    if category!='All': view=view[view.masterCategory==category]
    if colour!='All': view=view[view.baseColour==colour]
    if article!='All': view=view[view.articleType==article]
    if search.strip(): view=view[view.productDisplayName.str.contains(search.strip(),case=False,na=False)]
    st.caption(f'{len(view):,} matching products')
    if len(view):
        show=view.head(60)
        st.dataframe(show[['id','productDisplayName','gender','masterCategory','articleType','baseColour','season','usage']],use_container_width=True,hide_index=True)
        choices = {f"{r.productDisplayName}  ·  ID {r.id}": int(r.id) for r in show.itertuples()}
        chosen = st.selectbox('Add an item to your wardrobe',list(choices.keys()),key='discover_add')
        if st.button('＋ Add selected item',key='add_from_discover'):
            pid=choices[chosen]
            if pid not in st.session_state.wardrobe: st.session_state.wardrobe.append(pid)
            st.success('Added to your wardrobe.')
    else: st.info('No products match those filters. Try broadening your search.')

with pages[1]:
    st.markdown('<div class="section-title">Find pieces similar to an item you like</div>',unsafe_allow_html=True)
    q = st.text_input('Search for a starting item',placeholder='Type a product name, e.g. Adidas grey hoodie')
    candidates=df[df.productDisplayName.str.contains(q,case=False,na=False)].head(150) if q.strip() else df.head(150)
    if len(candidates):
        selected_label=st.selectbox('Choose your reference item',candidates.apply(lambda r:f"{r.productDisplayName} · ID {r.id}",axis=1).tolist())
        selected_id=int(selected_label.rsplit('ID ',1)[1])
        if st.button('Show my recommendations'):
            idx=int(df.index[df.id==selected_id][0])
            recs=recommend(df,tfidf,idx,8)
            st.success('Recommendations are ranked by content similarity across product name, category, type, colour, season and usage.')
            st.dataframe(recs[['productDisplayName','gender','masterCategory','articleType','baseColour','season','Similarity']],use_container_width=True,hide_index=True)
            st.caption('Similarity is a ranking score, not a probability that you will purchase or like an item.')
    else: st.info('No matching starting item found.')

with pages[2]:
    st.markdown('<div class="section-title">My wardrobe</div>',unsafe_allow_html=True)
    if st.session_state.wardrobe:
        wardrobe=df[df.id.isin(st.session_state.wardrobe)].copy()
        st.dataframe(wardrobe[['id','productDisplayName','gender','masterCategory','articleType','baseColour','season']],use_container_width=True,hide_index=True)
        remove_label=st.selectbox('Remove an item', ['Choose']+[f"{r.productDisplayName} · ID {r.id}" for r in wardrobe.itertuples()])
        if remove_label!='Choose' and st.button('Remove selected item'):
            rid=int(remove_label.rsplit('ID ',1)[1]); st.session_state.wardrobe.remove(rid); st.rerun()
        st.download_button('Download wardrobe as CSV',wardrobe.to_csv(index=False).encode('utf-8'),file_name='my_closetiq_wardrobe.csv',mime='text/csv')
    else: st.info('Your wardrobe is empty. Add products from the Discover tab to start building it.')

with pages[3]:
    st.markdown('<div class="section-title">What is in the catalogue?</div>',unsafe_allow_html=True)
    x,y=st.columns(2)
    with x:
        st.write('**Products by category**')
        st.bar_chart(df.masterCategory.value_counts().head(10))
        st.write('**Gender distribution**')
        st.bar_chart(df.gender.value_counts())
    with y:
        st.write('**Most common colours**')
        st.bar_chart(df.baseColour.value_counts().head(12))
        st.write('**Usage labels**')
        st.bar_chart(df.usage.value_counts().head(10))

with pages[4]:
    st.markdown('<div class="section-title">Predict the likely use of a fashion item</div>',unsafe_allow_html=True)
    if model is None:
        st.warning('The trained model file is missing. Run `python train_model.py` in this folder, then restart the app.')
    else:
        st.write('A Random Forest classifier estimates the likely usage label from product attributes. The prediction is based on patterns in the labelled catalogue; it is not a personal preference score.')
        f1,f2,f3=st.columns(3); f4,f5,f6=st.columns(3)
        g=f1.selectbox('Gender',sorted(df.gender.unique()),key='pred_g')
        mc=f2.selectbox('Main category',sorted(df.masterCategory.unique()),key='pred_mc')
        sub=f3.selectbox('Sub-category',sorted(df.subCategory.unique()),key='pred_sub')
        at=f4.selectbox('Article type',sorted(df.articleType.unique()),key='pred_at')
        bc=f5.selectbox('Base colour',sorted(df.baseColour.unique()),key='pred_bc')
        ss=f6.selectbox('Season',sorted(df.season.unique()),key='pred_season')
        yr=st.number_input('Product year',min_value=1990,max_value=2035,value=2024)
        if st.button('Predict usage category'):
            sample=pd.DataFrame([{'gender':g,'masterCategory':mc,'subCategory':sub,'articleType':at,'baseColour':bc,'season':ss,'year':yr}])
            pred=model.predict(sample)[0]
            st.success(f'Predicted usage: **{pred}**')
            if hasattr(model,'predict_proba'):
                probs=model.predict_proba(sample)[0]
                labels=model.classes_
                probdf=pd.DataFrame({'Usage':labels,'Model score':probs}).sort_values('Model score',ascending=False)
                st.bar_chart(probdf.set_index('Usage'))
                st.caption('Scores are model class probabilities and may be less reliable for under-represented classes.')
        if METRICS_PATH.exists():
            m=json.loads(METRICS_PATH.read_text())
            st.divider(); st.write('**Held-out model evaluation**')
            m1,m2,m3=st.columns(3)
            m1.metric('Test accuracy',f"{m['accuracy']:.1%}")
            m2.metric('Macro F1',f"{m['macro_f1']:.3f}")
            m3.metric('Test records',f"{m['test_rows']:,}")
            st.caption(f"Trained on {m['train_rows']:,} records; evaluated on a separate stratified test set. Supported labels: {', '.join(m['supported_classes'])}.")
            with st.expander('View detailed classification report'):
                st.json(m['classification_report'])

st.divider()
st.caption('ClosetIQ · Student prototype · Dataset: fashion product catalogue · Recommendations use content similarity; usage prediction uses a supervised Random Forest classifier.')
