from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import requests
import json
import pandas as pd
from PIL import Image

st.set_page_config(
    page_title="Invoice Parser",
    page_icon="🧾",
    layout="wide"
)

st.title("🧾 Agentic Invoice Parser")
st.caption("Upload an invoice → agent decides the best extraction strategy → structured JSON")

# Sidebar
with st.sidebar:
    st.header("About")
    st.write("Pipeline: EasyOCR → Groq Llama 3.3 → Pydantic validation")
    st.write("Agentic: auto-preprocesses low quality images, retries on validation failure")
    st.write("Built for SMAI Assignment 3 — IIIT Hyderabad")

    api_url = st.text_input("API URL", value="http://127.0.0.1:8000")

    try:
        health = requests.get(f"{api_url}/health", timeout=2)
        st.success("API online ✓")
    except:
        st.error("API offline — run: uvicorn api:app --reload")

# Main area
uploaded_file = st.file_uploader(
    "Upload invoice image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Uploaded Invoice")
        image = Image.open(uploaded_file)
        st.image(image, use_column_width=True)

    with col2:
        st.subheader("Extracted Data")

        with st.status("Processing invoice...", expanded=True) as status:
            st.write("Sending to agent pipeline...")
            uploaded_file.seek(0)

            try:
                response = requests.post(
                    f"{api_url}/parse",
                    files={"file": (
                        uploaded_file.name,
                        uploaded_file,
                        uploaded_file.type
                    )},
                    timeout=60
                )
                status.update(label="Done!", state="complete")
            except Exception as e:
                status.update(label="Failed", state="error")
                st.error(f"Request failed: {e}")
                st.stop()

        if response.status_code == 200:
            result = response.json()
            data = result["data"]

            # ── Agent Decision Log ──────────────────────────────────
            st.markdown("#### 🤖 Agent Decision Log")

            steps = data.get("agent_steps", [])
            quality = data.get("image_quality_score", "N/A")
            ocr_conf = data.get("ocr_confidence", "N/A")
            method = data.get("extraction_method", "N/A")

            STEP_LABELS = {
                "ocr_attempted":
                    "✓ Ran OCR on original image",
                "ocr_confidence_sufficient":
                    "✓ OCR confidence sufficient — proceeding normally",
                "preprocessing_applied":
                    "⚙️ Low OCR confidence — applied image preprocessing",
                "preprocessing_improved_ocr":
                    "✓ Preprocessing improved OCR quality",
                "vision_llm_fallback_after_preprocessing":
                    "⚠️ Preprocessing insufficient — switched to Vision LLM",
                "low_quality_image_vision_llm_fallback":
                    "⚠️ Image too blurry — used Vision LLM directly",
                "llm_extraction":
                    "✓ Extracted fields with Groq Llama 3.3",
            }

            for step in steps:
                st.write(STEP_LABELS.get(step, step))

            m1, m2, m3 = st.columns(3)
            m1.metric("Image Quality Score", quality)
            m2.metric("OCR Confidence", ocr_conf)
            m3.metric("Extraction Method",
                      method.replace("_", " ").title()
                      if isinstance(method, str) else method)

            st.divider()

            # ── Validation flags ────────────────────────────────────
            flags = data.get("confidence_flags", [])
            if flags:
                for flag in flags:
                    st.warning(f"⚠️ {flag}")
            else:
                st.success("✓ All validation checks passed")

            st.divider()

            # ── Invoice details ─────────────────────────────────────
            st.markdown("#### Invoice Details")

            d1, d2 = st.columns(2)
            with d1:
                st.metric("Vendor", data.get("vendor_name") or "—")
                st.metric("Invoice #", data.get("invoice_number") or "—")
                st.metric("Date", data.get("date") or "—")
            with d2:
                st.metric("Grand Total",
                          f"{data.get('currency', '')} "
                          f"{data.get('grand_total', '—')}")
                st.metric("Cashier", data.get("cashier") or "—")
                st.metric("Change",
                          f"{data.get('currency', '')} "
                          f"{data.get('change', '—')}")

            st.divider()

            # ── Line items ──────────────────────────────────────────
            if data.get("line_items"):
                st.markdown("#### Line Items")
                df = pd.DataFrame(data["line_items"])
                st.dataframe(df, use_container_width=True)

            st.divider()

            # ── Totals ──────────────────────────────────────────────
            st.markdown("#### Totals Summary")
            t1, t2, t3 = st.columns(3)
            t1.metric("Subtotal",
                      f"{data.get('currency', '')} {data.get('subtotal', '—')}")
            t2.metric("Rounding",
                      f"{data.get('currency', '')} "
                      f"{data.get('rounding_adjustment', '—')}")
            t3.metric("Grand Total",
                      f"{data.get('currency', '')} {data.get('grand_total', '—')}")

            st.divider()

            # ── Downloads ───────────────────────────────────────────
            st.markdown("#### Download")
            dl1, dl2 = st.columns(2)

            with dl1:
                st.download_button(
                    "⬇️ Download JSON",
                    json.dumps(data, indent=2),
                    file_name="invoice.json",
                    mime="application/json"
                )
            with dl2:
                if data.get("line_items"):
                    csv = pd.DataFrame(data["line_items"]).to_csv(index=False)
                    st.download_button(
                        "⬇️ Download Line Items CSV",
                        csv,
                        file_name="line_items.csv",
                        mime="text/csv"
                    )

            # ── Raw JSON expander ───────────────────────────────────
            with st.expander("View raw JSON response"):
                st.json(result)

        else:
            st.error(f"API error {response.status_code}: {response.text}")