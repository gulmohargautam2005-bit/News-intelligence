import os
import sys
from pathlib import Path
from datetime import datetime

import altair as alt
import joblib
import numpy as np
import pandas as pd
import re
import requests
import streamlit as st
import xml.etree.ElementTree as ET
from math import exp

from nltk import download as nltk_download
from rake_nltk import Rake
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def _ensure_streamlit_context():
    """Allow `python News.py` by delegating to Streamlit runner."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            return
    except Exception:
        pass

   
    try:
        from streamlit.web import bootstrap
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit runtime is unavailable; ensure the package is installed."
        ) from exc

    script_path = os.path.abspath(__file__)
    bootstrap.run(script_path, "", [], flag_options={})
    sys.exit(0)


_ensure_streamlit_context()

st.set_page_config(
    page_title="🧠 Sentinel News Intelligence",
    page_icon="📰",
    layout="wide",
)


_nltk_initialized = False

def _ensure_nltk_data():
    """Lazy load NLTK data - only download if not already present."""
    global _nltk_initialized
    if _nltk_initialized:
        return
    
    try:
        import nltk
        # Check if data already exists before downloading
        nltk_packages = {
            "punkt": "tokenizers/punkt",
            "punkt_tab": "tokenizers/punkt_tab", 
            "stopwords": "corpora/stopwords"
        }
        for pkg, path in nltk_packages.items():
            try:
                nltk.data.find(path)
            except LookupError:
                nltk_download(pkg, quiet=True)
        _nltk_initialized = True
    except Exception:
        # If NLTK check fails, try downloading anyway
        for pkg in ("punkt", "punkt_tab", "stopwords"):
            nltk_download(pkg, quiet=True)
        _nltk_initialized = True


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "combined.csv"
TFIDF_PATH = BASE_DIR / "tfidf_vectorizer.joblib"
PAC_PATH = BASE_DIR / "pac_model.joblib"

CURRENTS_API_KEY = os.getenv("CURRENTS_API_KEY", "").strip()
FACTCHECK_API_KEY = os.getenv("FACTCHECK_API_KEY", "").strip()


@st.cache_data(show_spinner=False)
def load_dataset_snapshot(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["text", "label"])
    return pd.read_csv(path)


def _train_and_cache_models():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found at {DATA_PATH}. Place combined.csv next to News.py."
        )

    df = pd.read_csv(DATA_PATH)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("combined.csv must contain 'text' and 'label' columns.")

    train_x, _, train_y, _ = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    tfid_vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
    tf_train = tfid_vectorizer.fit_transform(train_x)

    pac = PassiveAggressiveClassifier(max_iter=1000, C=0.5, random_state=42, tol=1e-3)
    pac.fit(tf_train, train_y)

    joblib.dump(tfid_vectorizer, TFIDF_PATH)
    joblib.dump(pac, PAC_PATH)


@st.cache_resource(show_spinner=False)
def load_models():
    if not TFIDF_PATH.exists() or not PAC_PATH.exists():
        _train_and_cache_models()

    tfidf_vectorizer = joblib.load(TFIDF_PATH)
    pac_model = joblib.load(PAC_PATH)
    return tfidf_vectorizer, pac_model


# Lazy loading - only load when needed
_tfid_vectorizer = None
_pac = None
_rake = None
_analyzer = None


def get_models():
    """Lazy load models - cached per session."""
    global _tfid_vectorizer, _pac
    if _tfid_vectorizer is None or _pac is None:
        _tfid_vectorizer, _pac = load_models()
    return _tfid_vectorizer, _pac


def get_rake():
    """Lazy load Rake - cached per session."""
    global _rake
    if _rake is None:
        _rake = Rake()
    return _rake


def get_analyzer():
    """Lazy load SentimentIntensityAnalyzer - cached per session."""
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer


@st.cache_data(show_spinner=False)
def compute_model_report():
    df = load_dataset_snapshot()
    if df.empty or not {"text", "label"}.issubset(df.columns):
        return {}

    _, test_x, _, test_y = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    tfid_vectorizer, pac_model = get_models()
    X_eval = tfid_vectorizer.transform(test_x)
    preds = pac_model.predict(X_eval)
    accuracy = float((preds == test_y).mean())
    labels = sorted(set(test_y))
    cm = confusion_matrix(test_y, preds, labels=labels)
    report = classification_report(test_y, preds, output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy,
        "labels": labels,
        "confusion": cm,
        "report": report,
    }


def sigmoid(x):
    try:
        return 1 / (1 + exp(-x))
    except:
        return 1 if x > 0 else 0


def get_confidence(x):
    _, pac_model = get_models()
    df = pac_model.decision_function(x)
    if isinstance(df[0], np.ndarray):
        out = []
        for row in df:
            ex = np.exp(row - np.max(row))
            soft = ex / ex.sum()
            out.append(soft.max())
        return np.array(out)
    else:
        return np.array([sigmoid(abs(i)) for i in df])


def extract_keywords(text, top_k=6):
    _ensure_nltk_data()  # Ensure NLTK data is available
    rake_instance = get_rake()
    rake_instance.extract_keywords_from_text(text)
    return rake_instance.get_ranked_phrases()[:top_k]


def analyze_sentiment(text):
    analyzer_instance = get_analyzer()
    s = analyzer_instance.polarity_scores(text)
    tone = "Positive" if s["compound"] >= 0.55 else "Negative" if s["compound"] <= -0.55 else "Neutral"
    emo = "Fear/Anger" if s["neg"] > 0.4 else "Joy" if s["pos"] > 0.4 else "Neutral"
    return s, tone, emo


sector_map = {
    "politics": ["election","minister","government","pm","president","parliament","policy"],
    "business": ["market","stock","company","profit","loss","industry","economic","trade"],
    "sports": ["match","football","cricket","tournament","player","team","goal"],
    "technology": ["technology","software","ai","internet","data","hacker","robot"],
    "health": ["health","virus","covid","doctor","hospital","disease","vaccine"],
    "science": ["research","scientist","space","nasa","experiment","physics"],
    "environment": ["climate","pollution","global warming","forest","rainfall"],
    "crime": ["murder","robbery","police","crime","attack","arrest"],
    "entertainment": ["movie","film","actor","actress","series","bollywood","hollywood"]
}


def detect_sector(text):
    t = text.lower()
    for sector, keys in sector_map.items():
        for w in keys:
            if w in t:
                return sector
    return "general"


def extract_real_url(url):
    try:
        if "url=" in url:
            return url.split("url=")[-1].split("&")[0]
        return url
    except:
        return url


def get_domain(url):
    try:
        return url.split("/")[2]
    except:
        return "google.com"


def get_real_news_google_rss(text):
    words = re.findall(r'\w+', text.lower())
    kw = "+".join(words[:5])
    url = f"https://news.google.com/rss/search?q={kw}&hl=en-IN&gl=IN&ceid=IN:en"

    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        xml_data = resp.text
        root = ET.fromstring(xml_data)
        out = []
        for item in root.findall(".//item")[:3]:
            title = item.find("title").text
            raw_link = item.find("link").text
            desc = item.find("description").text
            real_url = extract_real_url(raw_link)
            domain = get_domain(real_url)
            img = f"https://logo.clearbit.com/{domain}"
            out.append({"title": title, "description": desc, "link": real_url, "image": img})
        return out
    except (requests.RequestException, ET.ParseError):
        return []


def get_real_news_currents(text, api_key=None):
    words = re.findall(r'\w+', text.lower())
    kw = "+".join(words[:5])
    key = (api_key or CURRENTS_API_KEY).strip()
    url = f"https://api.currentsapi.services/v1/search?apiKey={key}&keywords={kw}&language=en"

    if not key:
        return []

    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        r = resp.json()
        news_list = r.get("news", [])
        out = []
        for n in news_list[:3]:
            img = n.get("image") or ""
            domain = get_domain(n.get("url", "google.com"))
            if not img:
                img = f"https://logo.clearbit.com/{domain}"
            out.append({
                "title": n.get("title", ""),
                "description": n.get("description", ""),
                "link": n.get("url", ""),
                "image": img
            })
        return out
    except requests.RequestException:
        return []


def get_real_news(text, providers, max_items=3, api_key=None):
    results = []
    providers = [p.lower() for p in providers]

    if "currents api" in providers or "currents" in providers:
        results.extend(get_real_news_currents(text, api_key=api_key))
    if "google rss" in providers or "google news" in providers or "google" in providers:
        results.extend(get_real_news_google_rss(text))

    dedup = []
    seen = set()
    for item in results:
        key = item.get("link") or item.get("title")
        if key and key not in seen:
            dedup.append(item)
            seen.add(key)
        if len(dedup) >= max_items:
            break
    return dedup[:max_items]


@st.cache_data(show_spinner=False)
def get_fact_checks(text, api_key=None, max_items=3):
    key = (api_key or FACTCHECK_API_KEY).strip()
    if not key or not text.strip():
        return []

    params = {
        "query": text[:500],
        "languageCode": "en",
        "pageSize": max_items,
        "key": key,
    }

    try:
        resp = requests.get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        claims = resp.json().get("claims", [])
        results = []
        for claim in claims[:max_items]:
            review = (claim.get("claimReview") or [{}])[0]
            publisher = review.get("publisher", {}).get("name", "Fact-check source")
            rating = review.get("textualRating") or review.get("title") or "See source"
            results.append(
                {
                    "claim": claim.get("text", ""),
                    "publisher": publisher,
                    "rating": rating,
                    "url": review.get("url", ""),
                    "title": review.get("title", ""),
                }
            )
        return results
    except requests.RequestException:
        return []


HI_FI_CSS = """
<style>
.main .block-container {
    padding-top: 1.2rem;
}
.hero-card {
    background: linear-gradient(120deg, #08152f 0%, #0f3057 50%, #1f6aa5 100%);
    color: #e8f1ff;
    border-radius: 22px;
    padding: 28px 32px;
    margin-bottom: 1.5rem;
    box-shadow: 0 15px 45px rgba(8,21,47,0.35);
}
.metric-card {
    background: #0b1f3d;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 18px;
    color: #f7fbff;
    text-align: center;
    box-shadow: inset 0 0 0 1px rgba(255,255,255,0.04);
}
.metric-card h3 {
    margin-bottom: 6px;
    font-size: 0.95rem;
    color: #9cc2ff;
}
.metric-value {
    font-size: 1.9rem;
    font-weight: 700;
}
.news-card {
    background: #051129;
    border-radius: 20px;
    padding: 22px;
    border: 1px solid rgba(74,163,255,0.25);
    margin-bottom: 1.2rem;
    box-shadow: 0 20px 40px rgba(0,0,0,0.25);
}
.news-card h4 {
    color: #bcd8ff;
    margin-bottom: 0.3rem;
}
.badge {
    display: inline-flex;
    align-items: center;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-right: 8px;
    margin-bottom: 6px;
}
.badge.success {background: rgba(76,175,80,0.15); color: #4caf50;}
.badge.danger {background: rgba(255,82,82,0.15); color: #ff5252;}
.chip {
    background: rgba(255,255,255,0.08);
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.82rem;
    margin-right: 8px;
    margin-bottom: 6px;
    display: inline-block;
}
.related-card {
    background: #0e223f;
    border-radius: 14px;
    padding: 14px;
    border: 1px solid rgba(255,255,255,0.05);
    margin-bottom: 10px;
}
.related-card img {
    border-radius: 8px;
    margin-bottom: 8px;
}
.section-label {
    text-transform: uppercase;
    letter-spacing: 0.18em;
    font-size: 0.68rem;
    color: #7aa5ff;
}
</style>
"""
st.markdown(HI_FI_CSS, unsafe_allow_html=True)

# Lazy load dataset and model report - only when needed
dataset_snapshot = None
model_report = None

with st.sidebar:
    st.header("🛠 Control Center")
    simple_mode = st.toggle("Simple mode", value=True, help="Hide advanced options.")

    custom_api_key = st.text_input(
        "Currents API Key",
        value=CURRENTS_API_KEY,
        type="password",
        help="Needed only if you want Currents API matches.",
        disabled=simple_mode,
    ).strip()
    active_api_key = (custom_api_key or CURRENTS_API_KEY).strip()

    factcheck_api_input = st.text_input(
        "Fact Check API Key",
        value=FACTCHECK_API_KEY,
        type="password",
        help="Google Fact Check Tools API key (optional).",
        disabled=simple_mode,
    ).strip()
    active_factcheck_key = (factcheck_api_input or FACTCHECK_API_KEY).strip()

    if simple_mode:
        providers = ["Google RSS"]
        if active_api_key:
            providers.append("Currents API")
        max_articles = 5
        max_related_news = 3
        top_k_keywords = 5
        confidence_alert = 70
        show_keywords = True
        show_sentiment = True
        show_sector = True
        show_real_cards = True
        fact_check_limit = 2
    else:
        provider_options = ["Currents API", "Google RSS"]
        default_providers = (
            ["Currents API", "Google RSS"] if active_api_key else ["Google RSS"]
        )
        providers = st.multiselect(
            "Real News Providers",
            provider_options,
            default=default_providers,
            help="At least one provider is required.",
        )
        if not providers:
            providers = ["Google RSS"]
        if "Currents API" in providers and not active_api_key:
            st.info("Add your Currents API key to enable that feed.")

        st.divider()
        st.subheader("Analysis Options")
        max_articles = st.slider("Articles per run", 1, 25, 8)
        max_related_news = st.slider("Real news matches/article", 1, 6, 3)
        top_k_keywords = st.slider("Keywords per article", 3, 10, 6)
        confidence_alert = st.slider("Low-confidence alert (%)", 50, 95, 70)
        fact_check_limit = st.slider("Fact-check matches/article", 1, 5, 3)

        show_keywords = st.toggle("Show keyword extraction", value=True)
        show_sentiment = st.toggle("Show sentiment & emotion", value=True)
        show_sector = st.toggle("Show sector tagging", value=True)
        show_real_cards = st.toggle("Show matched real news", value=True)

    st.caption(
        "Tip: separate multiple articles with a blank line or upload a CSV column."
    )

providers = list(dict.fromkeys(providers))

last_update = datetime.now().strftime("%b %d, %Y • %H:%M")
hero_cols = st.columns([3, 1])
with hero_cols[0]:
    st.markdown(
        """
        <div class="hero-card">
            <h1>Sentinel News Intelligence</h1>
            <p>Multi-layer fake news detection blended with real-world verification, sentiment, sector tagging, and keyword intelligence — all in one mission console.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hero_cols[1]:
    if dataset_snapshot is None:
        dataset_snapshot = load_dataset_snapshot()
    sample_total = len(dataset_snapshot)
    sample_labels = dataset_snapshot["label"].nunique() if not dataset_snapshot.empty else 0
    st.markdown(
        f"""
        <div class="metric-card">
            <h3>Dataset Articles</h3>
            <div class="metric-value">{sample_total:,}</div>
            <div class="section-label">Unique labels: {sample_labels}</div>
            <div class="section-label">Updated {last_update}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

step_cols = st.columns(3)
step_cols[0].markdown("**1. Add articles**  \nPaste text or upload a CSV column.")
step_cols[1].markdown("**2. Click Analyze**  \nWe score, tag, match and fact-check.")
step_cols[2].markdown("**3. Review actions**  \nSee verdicts, confidence, and trusted sources.")

tab_detect, tab_insights, tab_about = st.tabs(
    ["🔍 Detector", "📊 Dataset & Model Insights", "📚 Playbook"]
)

with tab_detect:
    st.subheader("Input Articles")
    st.caption("Paste multiple articles separated by a blank line or upload a CSV.")
    user_input = st.text_area(
        "Paste or type articles",
        height=200,
        placeholder="Article 1...\n\nArticle 2...",
    )

    upload_articles = []
    uploaded_file = st.file_uploader(
        "Optional: Upload CSV containing article text", type=["csv"], key="uploader"
    )
    if uploaded_file:
        upload_df = pd.read_csv(uploaded_file)
        column_choice = st.selectbox(
            "Which column has the article text?",
            upload_df.columns.tolist(),
            key="upload_column_selector",
        )
        upload_articles = upload_df[column_choice].dropna().astype(str).tolist()
        st.success(f"Loaded {len(upload_articles)} articles from upload.")

    manual_articles = [a.strip() for a in user_input.split("\n\n") if a.strip()]
    combined_articles = (manual_articles + upload_articles)[:max_articles]

    st.info(f"Prepared {len(combined_articles)} article(s) for analysis (max {max_articles}).")
    analyze_button = st.button("🚀 Run Intelligence Suite", use_container_width=True)

    if analyze_button:
        if not combined_articles:
            st.warning("Add article text or upload a CSV before running the analysis.")
        else:
            with st.spinner("Scoring articles, extracting intelligence, and looking for real matches..."):
                df_input = pd.DataFrame({"News": combined_articles})
                tfid_vectorizer, pac_model = get_models()
                X_new = tfid_vectorizer.transform(df_input["News"])
                preds = pac_model.predict(X_new)
                confs = get_confidence(X_new)
                df_input["Prediction"] = preds
                df_input["Confidence"] = (confs * 100).round(2)

        summary_cols = st.columns(4)
        counts = df_input["Prediction"].value_counts()
        avg_conf = float(df_input["Confidence"].mean())
        dominant_label = counts.idxmax() if not counts.empty else "N/A"
        high_conf_ratio = float((df_input["Confidence"] >= confidence_alert).mean() * 100)

        summary_cols[0].metric("Articles analyzed", len(df_input))
        summary_cols[1].metric("Avg confidence", f"{avg_conf:.1f}%")
        summary_cols[2].metric("Top label", dominant_label)
        summary_cols[3].metric("High-confidence", f"{high_conf_ratio:.1f}%")

        chart_data = counts.reset_index()
        chart_data.columns = ["label", "count"]
        if not chart_data.empty:
            chart = (
                alt.Chart(chart_data)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("label:N", title="Prediction"),
                    y=alt.Y("count:Q", title="Articles"),
                    color=alt.Color("label:N", legend=None),
                    tooltip=["label", "count"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart, use_container_width=True)

        csv_bytes = df_input.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download results as CSV",
            csv_bytes,
            file_name="news_intel_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if (df_input["Confidence"] < confidence_alert).any():
            st.warning(
                f"{(df_input['Confidence'] < confidence_alert).sum()} article(s) fall below the {confidence_alert}% confidence threshold. Review them manually."
            )

        for idx, (news, pred, conf_value) in enumerate(
            zip(df_input["News"], df_input["Prediction"], df_input["Confidence"])
        ):
            pred_lower = str(pred).lower()
            badge_class = "success" if pred_lower.startswith("real") else "danger"
            with st.container():
                st.markdown(
                    f"""
                    <div class="news-card">
                        <h4>Article {idx + 1}</h4>
                        <div class="badge {badge_class}">{pred} • {conf_value:.2f}% confidence</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.write(news)
                st.progress(min(int(conf_value), 100))

                if conf_value < confidence_alert:
                    st.info("Confidence below threshold — suggested for manual verification.")

                detail_cols = st.columns(3)
                if show_keywords:
                    kw = extract_keywords(news, top_k=top_k_keywords)
                    detail_cols[0].markdown("**Keywords**")
                    if kw:
                        detail_cols[0].markdown(
                            "".join([f"<span class='chip'>{k}</span>" for k in kw]),
                            unsafe_allow_html=True,
                        )
                    else:
                        detail_cols[0].caption("No key phrases detected.")

                if show_sentiment:
                    _, tone, emo = analyze_sentiment(news)
                    detail_cols[1].markdown("**Sentiment & Emotion**")
                    detail_cols[1].markdown(
                        f"<span class='chip'>Tone: {tone}</span><span class='chip'>Emotion: {emo}</span>",
                        unsafe_allow_html=True,
                    )

                if show_sector:
                    sector = detect_sector(news)
                    detail_cols[2].markdown("**Sector**")
                    detail_cols[2].markdown(
                        f"<span class='chip'>{sector.title()}</span>",
                        unsafe_allow_html=True,
                    )

                if show_real_cards and providers:
                    st.markdown("**Matched Real Coverage**")
                    real_list = get_real_news(
                        news,
                        providers=providers,
                        max_items=max_related_news,
                        api_key=active_api_key,
                    )
                    if not real_list:
                        st.caption("No corroborating articles surfaced.")
                    else:
                        for item in real_list:
                            st.markdown(
                                f"""
                                <div class="related-card">
                                    <img src="{item['image']}" width="90">
                                    <div><strong>{item['title']}</strong></div>
                                    <div style="font-size:0.85rem;color:#dbe8ff;">{item['description']}</div>
                                    <a href="{item['link']}" target="_blank">Read more ↗</a>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                fact_checks = []
                if active_factcheck_key:
                    fact_checks = get_fact_checks(
                        news,
                        api_key=active_factcheck_key,
                        max_items=fact_check_limit,
                    )
                if fact_checks:
                    st.markdown("**Fact-check verdicts**")
                    for fc in fact_checks:
                        label = fc["rating"]
                        source = fc["publisher"]
                        link = fc["url"] or fc["title"]
                        st.markdown(
                            f"- {label} · {source}  "
                            + (f"[Open ↗]({link})" if link else "")
                        )
                elif not active_factcheck_key and not simple_mode:
                    st.caption(
                        "Add a Fact Check API key in the sidebar to fetch verdicts from trusted partners."
                    )


with tab_insights:
    st.subheader("Training Dataset Snapshot")
    if dataset_snapshot is None:
        dataset_snapshot = load_dataset_snapshot()
    if dataset_snapshot.empty:
        st.info("`combined.csv` not found yet. Add the dataset to unlock insights.")
    else:
        if {"text", "label"}.issubset(dataset_snapshot.columns):
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Total samples", f"{len(dataset_snapshot):,}")
            col_b.metric("Unique labels", dataset_snapshot["label"].nunique())
            col_c.metric(
                "Avg text length", int(dataset_snapshot["text"].astype(str).str.len().mean())
            )

            label_counts = dataset_snapshot["label"].value_counts().reset_index()
            label_counts.columns = ["label", "count"]
            if not label_counts.empty:
                label_chart = (
                    alt.Chart(label_counts)
                    .mark_arc(innerRadius=60)
                    .encode(theta="count:Q", color="label:N", tooltip=["label", "count"])
                    .properties(height=300)
                )
                st.altair_chart(label_chart, use_container_width=True)
        else:
            st.warning("Dataset needs `text` and `label` columns for full insights.")

        with st.expander("Peek dataset head", expanded=False):
            st.dataframe(dataset_snapshot.head(10))

    st.subheader("Model Diagnostics")
    if model_report is None:
        model_report = compute_model_report()
    if not model_report:
        st.caption("Model metrics become available once `combined.csv` is present.")
    else:
        diag_cols = st.columns([1, 1])
        diag_cols[0].metric("Validation accuracy", f"{model_report['accuracy']*100:.2f}%")

        cm_df = pd.DataFrame(
            model_report["confusion"],
            index=model_report["labels"],
            columns=model_report["labels"],
        )
        diag_cols[1].markdown("**Confusion Matrix**")
        diag_cols[1].dataframe(cm_df)

        report_df = pd.DataFrame(model_report["report"]).T
        st.dataframe(
            report_df.style.format(
                {"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}"}
            )
        )


with tab_about:
    st.subheader("Playbook & Tips")
    st.markdown(
        """
        - **Data hygiene**: refresh `combined.csv` frequently and delete the cached `.joblib` files to force retraining when the dataset changes drastically.
        - **Currents API key**: keep it in environment variables or enter it in the sidebar for per-session usage. Without it, the Currents feed is disabled automatically.
        - **Batch vetting**: upload newsroom spreadsheets, pick the correct text column, and run them through the detector in one click.
        - **Manual QA**: low-confidence items are flagged automatically. Cross-check with the attached real news cards and sentiment profile.
        - **Extendability**: plug in new models or additional APIs by reusing the existing helper functions and caching strategy.
        """
    )
