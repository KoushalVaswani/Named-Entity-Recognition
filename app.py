import time
from collections import Counter, defaultdict

import pandas as pd
import plotly.express as px
import spacy
import streamlit as st
from spacy import displacy

st.set_page_config(page_title="Named Entity Extractor", layout="wide")

MODEL_NAMES = {"Small (sm)": "en_core_web_sm", "Medium (md)": "en_core_web_md"}
MODEL_COLORS = {"Small (sm)": "#FF6B6B", "Medium (md)": "#4D96FF"}
STATUS_COLORS = {
    "Both agree": "#2ECC71",
    "Label differs": "#F39C12",
    "Only sm": "#FF6B6B",
    "Only md": "#4D96FF",
}


@st.cache_resource
def load_model(model_name):
    try:
        return spacy.load(model_name)
    except OSError:
        from spacy.cli import download
        download(model_name)
        return spacy.load(model_name)


def render_result(doc):
    st.markdown("**Highlighted text**")
    st.markdown(displacy.render(doc, style="ent", jupyter=False), unsafe_allow_html=True)

    st.markdown("**Entities by type**")
    grouped = defaultdict(list)
    for ent in doc.ents:
        if ent.text not in grouped[ent.label_]:
            grouped[ent.label_].append(ent.text)
    if not grouped:
        st.info("No entities found.")
    for label, items in grouped.items():
        st.markdown(f"**{label}** ({spacy.explain(label)}): " + ", ".join(items))


def entity_counts(text):
    rows = []
    for label, name in MODEL_NAMES.items():
        doc = load_model(name)(text)
        for ent_type, n in Counter(e.label_ for e in doc.ents).items():
            rows.append({"Model": label, "Entity type": ent_type, "Count": n})
    return pd.DataFrame(rows, columns=["Model", "Entity type", "Count"])


def counts_chart(df):
    fig = px.bar(
        df, x="Entity type", y="Count", color="Model", barmode="group",
        text="Count", color_discrete_map=MODEL_COLORS, template="plotly_white",
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    fig.update_layout(plot_bgcolor="#F7F9FC", yaxis=dict(dtick=1, gridcolor="#E3E8EF"), bargap=0.25)
    return fig


def compare_entities(text):
    sm = {e.text: e.label_ for e in load_model("en_core_web_sm")(text).ents}
    md = {e.text: e.label_ for e in load_model("en_core_web_md")(text).ents}
    rows = []
    for ent in sorted(set(sm) | set(md)):
        s, m = sm.get(ent), md.get(ent)
        if s and m:
            result = "Both agree" if s == m else "Label differs"
        else:
            result = "Only sm" if s else "Only md"
        rows.append({"Entity": ent, "Small (sm)": s or "-", "Medium (md)": m or "-", "Result": result})
    return pd.DataFrame(rows, columns=["Entity", "Small (sm)", "Medium (md)", "Result"])


def agreement_chart(df):
    counts = df["Result"].value_counts().reset_index()
    counts.columns = ["Result", "Count"]
    fig = px.pie(
        counts, names="Result", values="Count", hole=0.45,
        color="Result", color_discrete_map=STATUS_COLORS,
    )
    fig.update_traces(textinfo="label+value")
    return fig


def style_table(df):
    def colour(row):
        return [f"background-color: {STATUS_COLORS[row['Result']]}33"] * len(row)
    return df.style.apply(colour, axis=1)


def measure_speed(text, runs=10):
    rows = []
    for label, name in MODEL_NAMES.items():
        nlp_model = load_model(name)
        nlp_model(text)  # warm-up
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            nlp_model(text)
            times.append((time.perf_counter() - start) * 1000)
        rows.append({"Model": label, "Avg time (ms)": round(sum(times) / len(times), 2)})
    return pd.DataFrame(rows)


def speed_chart(df):
    fig = px.bar(
        df, x="Model", y="Avg time (ms)", color="Model", text="Avg time (ms)",
        color_discrete_map=MODEL_COLORS, template="plotly_white",
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    fig.update_layout(showlegend=False, plot_bgcolor="#F7F9FC", bargap=0.5)
    return fig


# ---------- UI ----------
st.title("Named Entity Extractor")
st.write(
    "Paste any English text, then extract entities with one model or compare "
    "how the small and medium spaCy models differ."
)

DEFAULT_TEXT = (
    "Prime Minister Narendra Modi inaugurated the new airport in Navi Mumbai "
    "on 8 October 2025. Tata Consultancy Services and Infosys reported revenue "
    "growth of 5 percent. ISRO launched Chandrayaan-3 from Sriharikota, and the "
    "mission cost around 600 crore rupees."
)
text = st.text_area("Your text", value=DEFAULT_TEXT, height=200)

tab_extract, tab_compare = st.tabs(["Extract entities", "Model comparison"])

with tab_extract:
    model_choice = st.selectbox("Choose Model", list(MODEL_NAMES.keys()))
    compare_mode = st.checkbox("Show both models side by side")

    if st.button("Extract entities", key="extract_btn"):
        if not text.strip():
            st.warning("Please enter some text first.")
        elif compare_mode:
            cols = st.columns(len(MODEL_NAMES))
            for col, (label, name) in zip(cols, MODEL_NAMES.items()):
                with col:
                    st.subheader(label)
                    render_result(load_model(name)(text))
        else:
            render_result(load_model(MODEL_NAMES[model_choice])(text))

with tab_compare:
    st.write("Run both models on the text above and see where they agree and disagree.")

    if st.button("Run comparison", key="compare_btn"):
        if not text.strip():
            st.warning("Please enter some text first.")
        else:
            df_counts = entity_counts(text)
            df_cmp = compare_entities(text)
            df_speed = measure_speed(text)

            st.subheader("Entities found per type")
            if df_counts.empty:
                st.info("No entities found by either model.")
            else:
                st.plotly_chart(counts_chart(df_counts), use_container_width=True)

            st.subheader("Agreement between models")
            if df_cmp.empty:
                st.info("Nothing to compare.")
            else:
                left, right = st.columns([1, 1])
                with left:
                    st.plotly_chart(agreement_chart(df_cmp), use_container_width=True)
                with right:
                    st.dataframe(style_table(df_cmp), use_container_width=True, hide_index=True)

            st.subheader("Processing speed")
            st.plotly_chart(speed_chart(df_speed), use_container_width=True)
            st.caption("Average over 10 runs on this server. Numbers vary slightly between runs.")