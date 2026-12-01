import streamlit as st
import spacy
from spacy import displacy
from collections import defaultdict

st.set_page_config(page_title="Named Entity Extractor", layout="wide")


@st.cache_resource
def load_model():
    try:
        return spacy.load("en_core_web_md")
    except OSError:
        from spacy.cli import download
        download("en_core_web_md")
        return spacy.load("en_core_web_md")


nlp = load_model()

st.title("Named Entity Extractor")
st.write(
    "Paste any English text below and click Extract to see the people, "
    "organizations, places, dates and other entities in it."
)

DEFAULT_TEXT = (
    "Prime Minister Narendra Modi inaugurated the new airport in Navi Mumbai "
    "on 8 October 2025. Tata Consultancy Services and Infosys reported revenue "
    "growth of 5 percent."
)
text = st.text_area("Your text", value=DEFAULT_TEXT, height=200)

if st.button("Extract entities"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        doc = nlp(text)

        st.subheader("Highlighted text")
        st.markdown(displacy.render(doc, style="ent", jupyter=False), unsafe_allow_html=True)

        st.subheader("Entities by type")
        grouped = defaultdict(list)
        for ent in doc.ents:
            if ent.text not in grouped[ent.label_]:
                grouped[ent.label_].append(ent.text)

        if not grouped:
            st.info("No entities found.")
        for label, items in grouped.items():
            st.markdown(f"**{label}** ({spacy.explain(label)}): " + ", ".join(items))
