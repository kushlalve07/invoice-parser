from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import requests
import json
import pandas as pd
from PIL import Image
from io import BytesIO
import zipfile

st.set_page_config(
    page_title="Invoice Parser",
    page_icon="🧾",
    layout="wide"
)

st.title("🧾 Agentic Invoice Parser")
st.caption("Upload an invoice → agent decides the best extraction strategy → structured JSON")

with st.sidebar:
    st.header("About")
    st.write("Pipeline: EasyOCR → Groq Llama 3.3 → Pydantic validation")
    st.write("Agentic: auto-preprocesses low quality images, retries on validation failure")
    st.write("Built for SMAI Assignment 3 — IIIT Hyderabad")

    api_url = st.text_input("API URL", value="http://127.0.0.1:8000")

    try:
        requests.get(f"{api_url}/health", timeout=2)
        st.success("API online ✓")
    except Exception:
        st.error("API offline — run: uvicorn api:app --reload")

# ── Tabs ───────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["Single Invoice", "Batch Processing"])


# ══════════════════════════════════════════════════════════════════
# TAB 1 — Single Invoice
# ══════════════════════════════════════════════════════════════════
with tab1:
    uploaded_file = st.file_uploader(
        "Upload invoice image",
        type=["jpg", "jpeg", "png"],
        key="single_upload"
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
                uploaded_file.seek(0)
                try:
                    response = requests.post(
                        f"{api_url}/parse",
                        files={"file": (
                            uploaded_file.name,
                            uploaded_file,
                            uploaded_file.type
                        )},
                        timeout=120
                    )
                    status.update(label="Done!", state="complete")
                except Exception as e:
                    status.update(label="Failed", state="error")
                    st.error(f"Request failed: {e}")
                    st.stop()

            if response.status_code == 200:
                result = response.json()
                data   = result["data"]

                # Agent decision log
                st.markdown("#### 🤖 Agent Decision Log")
                steps   = data.get("agent_steps", [])
                quality = data.get("image_quality_score", "N/A")
                ocr_conf = data.get("ocr_confidence", "N/A")
                method  = data.get("extraction_method", "N/A")

                STEP_LABELS = {
                    "ocr_attempted":
                        "✓ Ran OCR on original image",
                    "ocr_confidence_sufficient":
                        "✓ OCR confidence sufficient",
                    "preprocessing_applied":
                        "⚙️ Low confidence — preprocessing applied",
                    "preprocessing_improved_ocr":
                        "✓ Preprocessing improved OCR quality",
                    "vision_llm_fallback_after_preprocessing":
                        "⚠️ Switched to Vision LLM",
                    "low_quality_image_vision_llm_fallback":
                        "⚠️ Image too blurry — Vision LLM used",
                    "llm_extraction":
                        "✓ Extracted with Groq Llama 3.3",
                }

                for step in steps:
                    st.write(STEP_LABELS.get(step, step))

                m1, m2, m3 = st.columns(3)
                m1.metric("Image Quality",  quality)
                m2.metric("OCR Confidence", ocr_conf)
                m3.metric("Method", method.replace("_", " ").title()
                          if isinstance(method, str) else method)

                st.divider()

                # Validation flags
                flags = data.get("confidence_flags", [])
                if flags:
                    for flag in flags:
                        st.warning(f"⚠️ {flag}")
                else:
                    st.success("✓ All validation checks passed")

                st.divider()

                # Invoice details
                st.markdown("#### Invoice Details")
                d1, d2 = st.columns(2)
                with d1:
                    st.metric("Vendor",    data.get("vendor_name") or "—")
                    st.metric("Invoice #", data.get("invoice_number") or "—")
                    st.metric("Date",      data.get("date") or "—")
                with d2:
                    cur = data.get("currency", "")
                    st.metric("Grand Total",
                              f"{cur} {data.get('grand_total', '—')}")
                    st.metric("Cashier",   data.get("cashier") or "—")
                    st.metric("Change",
                              f"{cur} {data.get('change', '—')}")

                st.divider()

                # Line items
                if data.get("line_items"):
                    st.markdown("#### Line Items")
                    df = pd.DataFrame(data["line_items"])
                    st.dataframe(df, use_container_width=True)

                st.divider()

                # Totals
                st.markdown("#### Totals")
                t1, t2, t3 = st.columns(3)
                cur = data.get("currency", "")
                t1.metric("Subtotal",
                          f"{cur} {data.get('subtotal', '—')}")
                t2.metric("Rounding",
                          f"{cur} {data.get('rounding_adjustment', '—')}")
                t3.metric("Grand Total",
                          f"{cur} {data.get('grand_total', '—')}")

                st.divider()

                # Downloads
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

                with st.expander("View raw JSON"):
                    st.json(result)

            else:
                st.error(f"API error {response.status_code}: {response.text}")


# ══════════════════════════════════════════════════════════════════
# TAB 2 — Batch Processing
# ══════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Batch Invoice Processing")
    st.caption("Upload multiple invoices — all processed together, download as one file")

    uploaded_files = st.file_uploader(
        "Upload multiple invoice images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_upload"
    )

    if uploaded_files:
        st.info(f"{len(uploaded_files)} file(s) selected")

        if st.button("Process All", type="primary"):
            results      = []
            all_items    = []
            failed       = []

            progress_bar = st.progress(0)
            status_text  = st.empty()

            for i, f in enumerate(uploaded_files):
                status_text.text(f"Processing {f.name} ({i+1}/{len(uploaded_files)})...")

                try:
                    f.seek(0)
                    response = requests.post(
                        f"{api_url}/parse",
                        files={"file": (f.name, f, f.type)},
                        timeout=120
                    )

                    if response.status_code == 200:
                        data = response.json()["data"]

                        # Summary row for this invoice
                        summary = {
                            "filename":       f.name,
                            "vendor_name":    data.get("vendor_name"),
                            "invoice_number": data.get("invoice_number"),
                            "date":           data.get("date"),
                            "cashier":        data.get("cashier"),
                            "subtotal":       data.get("subtotal"),
                            "grand_total":    data.get("grand_total"),
                            "currency":       data.get("currency"),
                            "validation":     "flagged" if data.get("confidence_flags") else "passed",
                            "ocr_confidence": data.get("ocr_confidence"),
                            "extraction_method": data.get("extraction_method"),
                        }
                        results.append(summary)

                        # Line items with filename tag
                        for item in data.get("line_items", []):
                            item["source_file"] = f.name
                            all_items.append(item)

                    else:
                        failed.append({
                            "filename": f.name,
                            "error": response.text
                        })

                except Exception as e:
                    failed.append({"filename": f.name, "error": str(e)})

                progress_bar.progress((i + 1) / len(uploaded_files))

            status_text.text("Done!")

            # ── Results summary ────────────────────────────────────
            st.divider()
            st.markdown("#### Results")

            passed = sum(1 for r in results if r["validation"] == "passed")
            col1, col2, col3 = st.columns(3)
            col1.metric("Processed",  len(results))
            col2.metric("Passed validation", passed)
            col3.metric("Failed", len(failed))

            if results:
                st.markdown("#### Invoice Summary")
                df_summary = pd.DataFrame(results)
                st.dataframe(df_summary, use_container_width=True)

            if all_items:
                st.markdown("#### All Line Items")
                df_items = pd.DataFrame(all_items)
                st.dataframe(df_items, use_container_width=True)

            if failed:
                st.markdown("#### Failed Files")
                for f in failed:
                    st.error(f"{f['filename']}: {f['error']}")

            st.divider()

            # ── Download options ───────────────────────────────────
            st.markdown("#### Download Results")

            d1, d2, d3 = st.columns(3)

            # JSON — all results combined
            with d1:
                combined_json = json.dumps({
                    "total_processed": len(results),
                    "total_failed":    len(failed),
                    "invoices":        results,
                    "all_line_items":  all_items,
                    "failed":          failed
                }, indent=2)

                st.download_button(
                    "⬇️ All Results JSON",
                    combined_json,
                    file_name="batch_results.json",
                    mime="application/json"
                )

            # CSV — invoice summaries
            with d2:
                if results:
                    csv_summary = pd.DataFrame(results).to_csv(index=False)
                    st.download_button(
                        "⬇️ Invoices CSV",
                        csv_summary,
                        file_name="invoices_summary.csv",
                        mime="text/csv"
                    )

            # CSV — all line items
            with d3:
                if all_items:
                    csv_items = pd.DataFrame(all_items).to_csv(index=False)
                    st.download_button(
                        "⬇️ Line Items CSV",
                        csv_items,
                        file_name="all_line_items.csv",
                        mime="text/csv"
                    )