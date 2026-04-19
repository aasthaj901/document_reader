import csv
import json
import re
import tempfile
from datetime import datetime
from io import BytesIO
import zipfile
from copy import deepcopy
from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

from extract_bill_with_api import (
    BILL_SCHEMA_TEMPLATE,
    extract_with_groq,
    extract_with_openrouter,
    get_page_data_urls,
    normalize_to_bill_schema,
    normalized_result_to_csv_rows,
)

st.set_page_config(page_title="Zypher's Document Reader", layout="wide")


NUMERIC_COLUMNS = {
    "line_cost",
    "total_amount",
    "tax",
    "total",
    "cgst",
    "sgst",
    "debit",
    "credit",
    "running_balance",
    "closing_balance",
    "mrp",
    "rate_per_unit",
    "line_total",
    "discount",
    "taxable_value",
    "igst_rate",
    "igst_amount",
    "cgst_rate",
    "cgst_amount",
    "sgst_rate",
    "sgst_amount",
    "line_total_amount",
    "basic_amount",
    "discount_amount",
    "gst_amount",
    "final_order_amount",
}

PANEL_HEIGHT = 1200


CONFIDENCE_THRESHOLD = 75.0
DEFAULT_CONFIDENCE_HIGH = 90.0
DEFAULT_CONFIDENCE_LOW = 60.0


FIELD_CONFIDENCE_ALIASES = {
    "source_file": ["source_file"],
    "page_number": ["page_number"],
    "document_type": ["document_type"],
    "vendor_name": ["vendor_name", "seller_name", "seller.name"],
    "vendor_address": ["vendor_address", "seller_address", "seller.address"],
    "vendor_phone": ["vendor_phone", "seller_phone_numbers", "seller.phone_numbers"],
    "bill_to": ["bill_to", "customer_name", "bill.customer_name"],
    "bill_invoice_no": ["bill_invoice_no", "bill_number", "bill.bill_number"],
    "date": ["date", "bill_date", "bill.date"],
    "starting_date": ["starting_date", "starting_time_or_date", "work_rows.starting_time_or_date"],
    "closing_date": ["closing_date", "closing_time_or_date", "work_rows.closing_time_or_date"],
    "line_item": ["line_item", "earth_work", "work_rows.earth_work"],
    "quantity": ["quantity", "total_hours", "work_rows.total_hours"],
    "unit": ["unit"],
    "rate": ["rate", "rate_text", "rate_numeric", "work_rows.rate_text", "work_rows.rate_numeric"],
    "line_cost": ["line_cost", "line_amount", "work_rows.line_amount"],
    "cgst": ["cgst", "work_rows.cgst"],
    "sgst": ["sgst", "work_rows.sgst"],
    "tan": ["tan", "seller.tan", "work_rows.tan"],
    "mfg_code": ["mfg_code", "work_rows.mfg_code"],
    "batch_no": ["batch_no", "work_rows.batch_no"],
    "expiry_date": ["expiry_date", "work_rows.expiry_date"],
    "total_amount": ["total_amount", "total", "amounts.total"],
    "tax": ["tax", "seller_gst_or_tax_id", "seller.gst_or_tax_id"],
    "item_type": ["item_type"],
    "details": ["details"],
    "entry_date": ["entry_date", "ledger_entry_date", "ledger_entries.entry_date"],
    "particulars": ["particulars", "ledger_particulars", "ledger_entries.particulars"],
    "vch_type": ["vch_type", "ledger_voucher_type", "ledger_entries.voucher_type"],
    "vch_no": ["vch_no", "ledger_voucher_no", "ledger_entries.voucher_no"],
    "debit": ["debit", "ledger_debit", "ledger_entries.debit"],
    "credit": ["credit", "ledger_credit", "ledger_entries.credit"],
    "running_balance": ["running_balance", "ledger_running_balance", "ledger_entries.running_balance"],
    "closing_balance": ["closing_balance", "ledger_closing_balance", "ledger_summary.closing_balance"],
    "company_name": ["company_name", "po_header.company_name"],
    "company_address": ["company_address", "po_header.company_address", "po_header.address"],
    "company_gstin": ["company_gstin", "po_header.company_gstin", "po_header.gstin"],
    "company_pan": ["company_pan", "po_header.company_pan", "po_header.pan"],
    "company_cin": ["company_cin", "po_header.company_cin", "po_header.cin"],
    "company_dl_no": ["company_dl_no", "po_header.company_dl_no", "po_header.dl_no"],
    "company_fssai_no": ["company_fssai_no", "po_header.company_fssai_no", "po_header.fssai_no"],
    "po_no": ["po_no", "purchase_order_no", "po_header.po_no"],
    "quotation_ref": ["quotation_ref", "po_header.quotation_ref"],
    "company_email": ["company_email", "po_header.company_email", "po_header.email_id", "po_header.email"],
    "company_msme_no": ["company_msme_no", "po_header.company_msme_no", "po_header.msme_no"],
    "company_tel_no": ["company_tel_no", "po_header.company_tel_no", "po_header.tel_no"],
    "supplier_company_name": ["supplier_company_name", "supplier_details.company_name"],
    "supplier_tel_no": ["supplier_tel_no", "supplier_details.supplier_tel_no", "supplier_details.tel_no"],
    "supplier_state_code": ["supplier_state_code", "supplier_details.supplier_state_code", "supplier_details.state_code"],
    "supplier_gstin": ["supplier_gstin", "supplier_details.supplier_gstin", "supplier_details.gstin"],
    "supplier_pan": ["supplier_pan", "supplier_details.supplier_pan", "supplier_details.pan"],
    "supplier_dl_no_1": ["supplier_dl_no_1", "supplier_details.supplier_dl_no_1", "supplier_details.dl_no_1"],
    "supplier_dl_no_2": ["supplier_dl_no_2", "supplier_details.supplier_dl_no_2", "supplier_details.dl_no_2"],
    "bill_to_company_name": ["bill_to_company_name", "po_parties.bill_to_company_name"],
    "consignee_ship_to": ["consignee_ship_to", "po_parties.consignee_ship_to"],
    "order_delivery_date": ["order_delivery_date", "po_parties.order_delivery_date", "po_parties.delivery_date"],
    "transport_mode": ["transport_mode", "po_parties.transport_mode"],
    "transporter_name": ["transporter_name", "po_parties.transporter_name"],
    "payment_terms": ["payment_terms", "po_parties.payment_terms"],
    "sr_no": ["sr_no", "po_line_items.sr_no", "po_line_items.serial_no"],
    "material_description": ["material_description", "po_line_items.material_description"],
    "mrp": ["mrp", "po_line_items.mrp"],
    "pack_size": ["pack_size", "po_line_items.pack_size"],
    "line_delivery_date": ["line_delivery_date", "po_line_items.line_delivery_date", "po_line_items.delivery_date"],
    "hsn_code": ["hsn_code", "po_line_items.hsn_code"],
    "quantity": ["quantity", "po_line_items.quantity", "total_hours", "work_rows.total_hours"],
    "rate_per_unit": ["rate_per_unit", "po_line_items.rate_per_unit"],
    "line_total": ["line_total", "po_line_items.line_total", "po_line_items.total"],
    "discount": ["discount", "po_line_items.discount"],
    "taxable_value": ["taxable_value", "po_line_items.taxable_value", "po_line_items.taxable"],
    "igst_rate": ["igst_rate", "po_line_items.igst_rate"],
    "igst_amount": ["igst_amount", "po_line_items.igst_amount"],
    "cgst_rate": ["cgst_rate", "po_line_items.cgst_rate"],
    "cgst_amount": ["cgst_amount", "po_line_items.cgst_amount"],
    "sgst_rate": ["sgst_rate", "po_line_items.sgst_rate"],
    "sgst_amount": ["sgst_amount", "po_line_items.sgst_amount"],
    "line_total_amount": ["line_total_amount", "po_line_items.line_total_amount", "po_line_items.total_amount"],
    "basic_amount": ["basic_amount", "po_totals.basic_amount"],
    "discount_amount": ["discount_amount", "po_totals.discount_amount"],
    "gst_amount": ["gst_amount", "po_totals.gst_amount"],
    "final_order_amount": ["final_order_amount", "po_totals.final_order_amount"],
}


CONFIDENCE_METADATA_COLUMNS = {
    "raw_text_lines",
    "raw_text_with_confidence",
    "field_confidence",
    "low_confidence_fields",
}


LEDGER_DOC_KEYWORDS = {
    "ledger",
    "statement",
    "account",
}


PO_DOC_KEYWORDS = {
    "purchase order",
    "product order",
    "po",
}


BILL_TABLE_COLUMNS = [
    "source_file",
    "page_number",
    "document_type",
    "vendor_name",
    "vendor_address",
    "vendor_phone",
    "bill_to",
    "bill_invoice_no",
    "date",
    "starting_date",
    "closing_date",
    "line_item",
    "quantity",
    "unit",
    "rate",
    "line_cost",
    "cgst",
    "sgst",
    "tan",
    "mfg_code",
    "batch_no",
    "expiry_date",
    "total_amount",
    "tax",
    "item_type",
    "details",
]


LEDGER_TABLE_COLUMNS = [
    "source_file",
    "page_number",
    "document_type",
    "vendor_name",
    "bill_to",
    "date",
    "entry_date",
    "particulars",
    "vch_type",
    "vch_no",
    "debit",
    "credit",
    "running_balance",
    "closing_balance",
    "details",
]


PO_TABLE_COLUMNS = [
    "source_file",
    "page_number",
    "document_type",
    "company_name",
    "company_address",
    "company_gstin",
    "company_pan",
    "company_cin",
    "company_dl_no",
    "company_fssai_no",
    "po_no",
    "quotation_ref",
    "company_email",
    "company_msme_no",
    "company_tel_no",
    "supplier_company_name",
    "supplier_tel_no",
    "supplier_state_code",
    "supplier_gstin",
    "supplier_pan",
    "supplier_dl_no_1",
    "supplier_dl_no_2",
    "bill_to_company_name",
    "consignee_ship_to",
    "order_delivery_date",
    "transport_mode",
    "transporter_name",
    "payment_terms",
    "sr_no",
    "material_description",
    "mrp",
    "pack_size",
    "unit",
    "hsn_code",
    "line_delivery_date",
    "quantity",
    "rate_per_unit",
    "line_total",
    "discount",
    "taxable_value",
    "igst_rate",
    "igst_amount",
    "cgst_rate",
    "cgst_amount",
    "sgst_rate",
    "sgst_amount",
    "line_total_amount",
    "basic_amount",
    "discount_amount",
    "gst_amount",
    "final_order_amount",
]


UNIT_KEYWORDS = {
    "hours": ["hour", "hrs", "hr", "h"],
    "pits": ["pit", "pits"],
    "plants": ["plant", "plants", "saplings"],
    "laborers": ["laborer", "labourers", "labor", "labour", "workers", "worker"],
    "tractor": ["tractor", "tractor_hrs", "machine"],
    "units": ["unit", "units", "nos", "no", "pieces"],
}


ITEM_TYPE_KEYWORDS = {
    "pits": ["pit", "digging", "dig", "excavation"],
    "plants": ["plant", "plantation", "saplings", "sapling", "tree"],
    "laborers": ["labor", "laborer", "labour", "worker", "workers"],
    "tractor": ["tractor", "machine", "machinery", "jcb"],
    "soil": ["soil", "sand", "earth", "filling"],
}


def _save_upload_to_temp(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return Path(temp_file.name)


def _result_rows_for_file(file_name: str, temp_path: Path, provider: str):
    rows = []
    page_payloads = get_page_data_urls(temp_path)

    for page_number, image_data_url in page_payloads:
        try:
            if provider == "groq":
                raw_result = extract_with_groq(image_data_url)
            else:
                raw_result = extract_with_openrouter(image_data_url)
            result = normalize_to_bill_schema(raw_result if isinstance(raw_result, dict) else {})
        except Exception as exc:
            error_msg = f"{provider.upper()} extraction failed for {file_name} page {page_number}: {str(exc)}"
            st.error(error_msg)
            result = deepcopy(BILL_SCHEMA_TEMPLATE)
            result["low_confidence_fields"] = [
                {
                    "field": "page_processing",
                    "value": f"{file_name} page {page_number}",
                    "reason": str(exc),
                }
            ]

        rows.extend(normalized_result_to_csv_rows(result, file_name, page_number))

    return rows


def _rows_to_csv_text(rows):
    if not rows:
        return ""

    buffer = StringIO()
    fieldnames = _all_fieldnames(rows)
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _all_fieldnames(rows):
    fieldnames = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    return fieldnames


def _normalize_conf_key(value):
    key = str(value or "").strip().lower()
    key = re.sub(r"[^a-z0-9]+", "_", key)
    return key.strip("_")


def _parse_json_like(value, fallback):
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return fallback
    return fallback


def _value_exists(value):
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    if isinstance(value, str) and value.strip() == "":
        return False
    return True


def _column_aliases(column_name):
    aliases = set(FIELD_CONFIDENCE_ALIASES.get(column_name, []))
    aliases.add(column_name)
    return {_normalize_conf_key(alias) for alias in aliases}


def _extract_confidence_context(row):
    low_conf_list = _parse_json_like(row.get("low_confidence_fields"), [])
    low_conf_fields = set()
    low_conf_values = []
    for item in low_conf_list:
        if not isinstance(item, dict):
            continue
        field_name = _normalize_conf_key(item.get("field"))
        if field_name:
            low_conf_fields.add(field_name)
        item_value = str(item.get("value", "")).strip().lower()
        if item_value:
            low_conf_values.append(item_value)

    field_conf_map_raw = _parse_json_like(row.get("field_confidence"), {})
    field_conf_map = {}
    if isinstance(field_conf_map_raw, dict):
        for key, value in field_conf_map_raw.items():
            numeric = _to_numeric_clean(value)
            if numeric is None:
                continue
            field_conf_map[_normalize_conf_key(key)] = max(0.0, min(100.0, float(numeric)))

    return low_conf_fields, low_conf_values, field_conf_map


def _tokenize_for_confidence(text):
    return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _infer_confidence_from_raw_text(row, cell_value):
    raw_lines_with_conf = _parse_json_like(row.get("raw_text_with_confidence"), [])
    if not isinstance(raw_lines_with_conf, list) or not raw_lines_with_conf:
        return None

    cell_text = str(cell_value or "").strip().lower()
    if not cell_text:
        return None

    tokens = _tokenize_for_confidence(cell_text)
    candidate_scores = []

    for item in raw_lines_with_conf:
        if not isinstance(item, dict):
            continue
        line_text = str(item.get("text", "")).strip().lower()
        line_conf = _to_numeric_clean(item.get("confidence"))
        if not line_text or line_conf is None:
            continue

        line_tokens = _tokenize_for_confidence(line_text)
        overlap = len(tokens.intersection(line_tokens)) if tokens else 0
        text_direct_match = cell_text in line_text or line_text in cell_text

        if overlap > 0 or text_direct_match:
            coverage = overlap / max(1, len(tokens))
            score = float(line_conf) * max(0.5, min(1.0, coverage))
            candidate_scores.append((score, float(line_conf)))

    if not candidate_scores:
        return None

    candidate_scores.sort(key=lambda pair: pair[0], reverse=True)
    return max(0.0, min(100.0, candidate_scores[0][1]))


def _cell_confidence(row, column_name):
    cell_value = row.get(column_name)
    if not _value_exists(cell_value):
        return None

    low_conf_fields, low_conf_values, field_conf_map = _extract_confidence_context(row)
    aliases = _column_aliases(column_name)

    for alias in aliases:
        if alias in field_conf_map:
            return float(field_conf_map[alias])

    if aliases.intersection(low_conf_fields):
        return DEFAULT_CONFIDENCE_LOW

    cell_text = str(cell_value).strip().lower()
    if cell_text and any((cell_text in low_value) or (low_value in cell_text) for low_value in low_conf_values):
        return DEFAULT_CONFIDENCE_LOW

    inferred = _infer_confidence_from_raw_text(row, cell_value)
    if inferred is not None:
        return inferred

    # Do not assign synthetic high confidence when no evidence exists.
    return None


def _build_cell_confidence_dataframe(source_rows, visible_columns):
    confidence_rows = []
    for row in source_rows:
        row_conf = {}
        for col in visible_columns:
            row_conf[col] = _cell_confidence(row, col)
        confidence_rows.append(row_conf)
    return pd.DataFrame(confidence_rows, columns=visible_columns)


def _load_aggrid():
    try:
        import st_aggrid as aggrid
    except Exception:
        return None
    return aggrid


def _style_by_fill_and_confidence(table_df, confidence_df):
    GREEN   = "background-color: #1b3a1f; color: #a5d6a7;"
    RED     = "background-color: #3a0f0f; color: #ef9a9a;"
    AMBER   = "background-color: #3a2e00; color: #ffe082;"
    NEUTRAL = ""
    cols = list(table_df.columns)
    # Build styles as a list-of-lists to avoid pandas CoW chained-assignment silently failing
    style_data = []
    for ri in range(len(table_df)):
        row_styles = []
        for col in cols:
            conf = None
            if col in confidence_df.columns and ri < len(confidence_df):
                raw = confidence_df.iloc[ri][col]
                if raw is not None and not (isinstance(raw, float) and pd.isna(raw)):
                    conf = float(raw)
            if conf is not None:
                row_styles.append(GREEN if conf >= CONFIDENCE_THRESHOLD else RED)
                continue
            val = table_df.iloc[ri][col]
            row_styles.append(AMBER if not _value_exists(val) else NEUTRAL)
        style_data.append(row_styles)
    styles = pd.DataFrame(style_data, index=table_df.index, columns=cols)
    return table_df.style.apply(lambda _: styles, axis=None)


def _render_editable_confidence_table(table_df, confidence_df, key, height=900):
    styled = _style_by_fill_and_confidence(table_df, confidence_df)
    st.dataframe(styled, use_container_width=True, height=height)
    st.caption("✏️ Edit values below — changes are reflected in the export.")
    edited = st.data_editor(
        table_df,
        use_container_width=True,
        num_rows="fixed",
        key=key,
        height=height,
    )
    return _normalize_editor_output(edited)


def _confidence_style_dataframe(display_df, confidence_df):
    styles = pd.DataFrame("", index=display_df.index, columns=display_df.columns)
    for row_idx in range(len(display_df.index)):
        for col in display_df.columns:
            conf = confidence_df.iloc[row_idx][col] if col in confidence_df.columns else None
            if conf is None or (isinstance(conf, float) and pd.isna(conf)):
                continue
            if conf >= CONFIDENCE_THRESHOLD:
                styles.at[display_df.index[row_idx], col] = "background-color: #e8f5e9; color: #1b5e20;"
            else:
                styles.at[display_df.index[row_idx], col] = "background-color: #ffebee; color: #b71c1c;"
    return display_df.style.apply(lambda _: styles, axis=None)


def _build_detected_text_confidence_rows(source_rows):
    lines_output = []
    for row in source_rows:
        source_file = row.get("source_file")
        page_number = row.get("page_number")
        low_conf_fields, low_conf_values, _ = _extract_confidence_context(row)

        raw_lines_with_conf = _parse_json_like(row.get("raw_text_with_confidence"), [])
        if isinstance(raw_lines_with_conf, list) and raw_lines_with_conf:
            for item in raw_lines_with_conf:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                conf = _to_numeric_clean(item.get("confidence"))
                if conf is None:
                    conf = DEFAULT_CONFIDENCE_LOW if any(text.lower() in lv or lv in text.lower() for lv in low_conf_values) else None
                if conf is None:
                    continue
                conf = max(0.0, min(100.0, float(conf)))
                lines_output.append(
                    {
                        "source_file": source_file,
                        "page_number": page_number,
                        "text": text,
                        "confidence": conf,
                    }
                )
            continue

        raw_lines_text = str(row.get("raw_text_lines") or "")
        if not raw_lines_text.strip():
            continue

        for chunk in raw_lines_text.split("|"):
            line = chunk.strip()
            if not line:
                continue
            is_low = ("raw_text_lines" in low_conf_fields) or any(line.lower() in lv or lv in line.lower() for lv in low_conf_values)
            conf = DEFAULT_CONFIDENCE_LOW if is_low else None
            lines_output.append(
                {
                    "source_file": source_file,
                    "page_number": page_number,
                    "text": line,
                    "confidence": conf,
                }
            )

    return lines_output


def _build_all_detected_value_confidence_rows(source_rows, visible_columns):
    output = []
    for row_index, row in enumerate(source_rows, start=1):
        if not isinstance(row, dict):
            continue
        for col in visible_columns:
            value = row.get(col)
            if not _value_exists(value):
                continue
            conf = _cell_confidence(row, col)
            confidence_value = None if conf is None else max(0.0, min(100.0, float(conf)))
            output.append(
                {
                    "row_index": row_index,
                    "source_file": row.get("source_file"),
                    "page_number": row.get("page_number"),
                    "field": col,
                    "value": value,
                    "confidence": confidence_value,
                    "status": (
                        "unknown"
                        if confidence_value is None
                        else ("below_75" if confidence_value < CONFIDENCE_THRESHOLD else "above_or_equal_75")
                    ),
                }
            )
    return output


def _merge_with_confidence_metadata(original_rows, edited_rows):
    merged = []
    for idx, edited_row in enumerate(edited_rows):
        if not isinstance(edited_row, dict):
            continue
        new_row = dict(edited_row)
        if idx < len(original_rows) and isinstance(original_rows[idx], dict):
            original_row = original_rows[idx]
            for key in CONFIDENCE_METADATA_COLUMNS:
                if key not in new_row:
                    new_row[key] = original_row.get(key)
        merged.append(new_row)
    return merged


def _normalize_editor_output(editor_value):
    if isinstance(editor_value, pd.DataFrame):
        cleaned = editor_value.where(pd.notnull(editor_value), None)
        return cleaned.to_dict(orient="records")

    if isinstance(editor_value, list):
        normalized_rows = []
        for row in editor_value:
            if isinstance(row, dict):
                normalized_rows.append({k: (None if pd.isna(v) else v) for k, v in row.items()})
        return normalized_rows

    return []


def _persist_csv_to_disk(rows, output_path: str):
    target = Path(output_path)
    if target.suffix.lower() != ".csv":
        target = target.with_suffix(".csv")

    fieldnames = _all_fieldnames(rows)
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return target


def _guess_mime(file_name: str) -> str:
    suffix = Path(file_name).suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    return "application/octet-stream"


def _render_document_preview(file_bytes: bytes, file_name: str):
    mime = _guess_mime(file_name)
    if mime.startswith("image/"):
        with st.container(height=PANEL_HEIGHT, border=True):
            st.image(file_bytes, caption=file_name, use_container_width=True)
        return

    if mime == "application/pdf":
        if fitz is None:
            st.error("PDF preview needs PyMuPDF. Install with: pip install pymupdf")
            return

        zoom = st.slider("Preview zoom", min_value=1.0, max_value=3.0, value=1.8, step=0.1, key=f"zoom_{file_name}")
        page_images = _pdf_to_page_images(file_bytes)
        st.caption(f"Total pages: {len(page_images)}")

        with st.container(height=PANEL_HEIGHT, border=True):
            for page_idx, image_bytes in enumerate(page_images, start=1):
                display_width = int(800 * zoom)
                st.image(image_bytes, caption=f"Page {page_idx}", width=display_width)
        return

    st.info("Preview is not available for this file type.")


@st.cache_data(show_spinner=False)
def _pdf_to_page_images(file_bytes: bytes):
    if fitz is None:
        return []

    images = []
    pdf = fitz.open(stream=file_bytes, filetype="pdf")
    try:
        matrix = fitz.Matrix(2.0, 2.0)
        for page in pdf:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            images.append(pix.tobytes("png"))
    finally:
        pdf.close()

    return images


def _replace_rows_for_source(all_rows, source_file: str, replacement_rows):
    retained = [row for row in all_rows if row.get("source_file") != source_file]
    retained.extend(replacement_rows)
    return retained


def _first_non_empty(*values):
    for value in values:
        if value not in (None, "", []):
            return value
    return None


def _extract_labeled_value(raw_lines_text, labels):
    if not raw_lines_text:
        return None
    text = str(raw_lines_text)
    for label in labels:
        pattern = rf"(?:^|\b){label}\s*[:\-]?\s*([A-Za-z0-9\-/ ]{{3,}})"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            value = re.split(r"\s{2,}|\||,", value)[0].strip()
            if value:
                return value
    return None


def _extract_vendor_from_raw_lines(raw_lines_text):
    return _extract_labeled_value(raw_lines_text, [r"from"])


def _extract_customer_from_raw_lines(raw_lines_text):
    return _extract_labeled_value(raw_lines_text, [r"to"])


def _extract_gstin_from_raw_lines(raw_lines_text, party_label=None):
    if raw_lines_text is None:
        return None

    if isinstance(raw_lines_text, list):
        lines = [str(line) for line in raw_lines_text if str(line).strip()]
    else:
        lines = [line for line in str(raw_lines_text).splitlines() if line.strip()]

    if party_label:
        party_index = None
        for idx, line in enumerate(lines):
            if re.search(rf"\b{party_label}\b", line, flags=re.IGNORECASE):
                party_index = idx
                break
        if party_index is not None:
            window = lines[party_index: min(party_index + 6, len(lines))]
            for line in window:
                if re.search(r"\bgstin\b", line, flags=re.IGNORECASE):
                    value = _extract_labeled_value(line, [r"gstin", r"gst\s*no", r"gst"])
                    return _clean_identifier(value)

    value = _extract_labeled_value(raw_lines_text, [r"gstin", r"gst\s*no", r"gst"])
    return _clean_identifier(value)


def _clean_identifier(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^A-Za-z0-9\-/]", "", text)
    return text or None


def _to_numeric_clean(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value

    text = str(value).strip()
    if not text:
        return None

    text = text.replace(",", "")
    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not matches:
        return None

    number = float(matches[0])
    return int(number) if number.is_integer() else number


def _post_process_for_export(rows, selected_columns):
    processed = []
    for row in rows:
        if not isinstance(row, dict):
            continue

        if selected_columns:
            out_row = {col: row.get(col) for col in selected_columns}
        else:
            out_row = dict(row)

        for col in NUMERIC_COLUMNS:
            if col in out_row:
                out_row[col] = _to_numeric_clean(out_row.get(col))

        processed.append(out_row)

    return processed


def _is_ledger_doc_type(doc_type_value):
    doc_text = str(doc_type_value or "").strip().lower()
    if not doc_text:
        return False
    return any(keyword in doc_text for keyword in LEDGER_DOC_KEYWORDS)


def _is_po_doc_type(doc_type_value):
    doc_text = str(doc_type_value or "").strip().lower()
    if not doc_text:
        return False
    return bool(
        re.search(
            r"\bpurchase[\s_-]*order\b|\bproduct[\s_-]*order\b|\bp\s*\.?\s*o\b|\bpo\b",
            doc_text,
        )
    )


def _looks_like_po_row(row):
    if not isinstance(row, dict):
        return False
    po_markers = [
        "po_no",
        "supplier_company_name",
        "material_description",
        "hsn_code",
        "rate_per_unit",
        "final_order_amount",
    ]
    return any(_value_exists(row.get(key)) for key in po_markers)


def _table_columns_for_rows(rows):
    if not rows:
        return []

    ledger_rows = sum(1 for row in rows if _is_ledger_doc_type(row.get("document_type")))
    po_rows = sum(1 for row in rows if _is_po_doc_type(row.get("document_type")))
    po_like_rows = sum(1 for row in rows if _looks_like_po_row(row))
    bill_rows = len(rows) - ledger_rows - po_rows

    if po_rows > 0 or po_like_rows > 0:
        preferred = PO_TABLE_COLUMNS
    elif ledger_rows > bill_rows:
        preferred = LEDGER_TABLE_COLUMNS
    else:
        preferred = BILL_TABLE_COLUMNS

    available = _all_fieldnames(rows)
    return [c for c in preferred if c in available]


def _extract_quantity(row):
    candidates = [
        row.get("total_hours"),
        row.get("qty"),
        row.get("quantity"),
    ]
    
    for val in candidates:
        cleaned = _to_numeric_clean(val)
        if cleaned is not None:
            return cleaned
    
    text_sources = [
        str(row.get("earth_work", "")),
        str(row.get("rate_text", "")),
        str(row.get("details", "")),
    ]
    combined_text = " | ".join(text_sources).lower()

    if re.search(r"\b\d+\s*[*x]\s*\d+\b", combined_text):
        return None

    labeled_patterns = [
        r"(?:total\s*hours?|hours?|hrs?|quantity|qty|loads?|units?|pieces?|nos?)\s*[:\-]?\s*(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*(?:total\s*hours?|hours?|hrs?|quantity|qty|loads?|units?|pieces?|nos?)\b",
    ]

    for pattern in labeled_patterns:
        match = re.search(pattern, combined_text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))

    return None


def _infer_unit(line_item_text, rate_text):
    # Unit should be inferred from line item description only.
    combined_text = f"{line_item_text}".lower()
    for unit, keywords in UNIT_KEYWORDS.items():
        for keyword in keywords:
            if keyword in combined_text:
                return unit
    return "any"


def _infer_from_details(details_text):
    if not details_text:
        return None, None
    text = str(details_text).lower()
    
    inferred_unit = None
    inferred_item_type = None
    
    if re.search(r"replant", text):
        inferred_unit = "plants"
        inferred_item_type = "plants"

    # Any dimension-like pattern such as 2x2x2 should be treated as pits work.
    if re.search(r"\b\d+\s*x\s*\d+\s*x\s*\d+\b", text) or re.search(r"\bpitting\b|\bpit\b", text):
        inferred_item_type = "pits"
        if inferred_unit is None:
            inferred_unit = "pits"
    
    return inferred_unit, inferred_item_type


def _infer_item_type(line_item_text):
    if not line_item_text:
        return "other"
    text = str(line_item_text).lower()
    for item_type, keywords in ITEM_TYPE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text:
                return item_type
    return "other"


def _compute_row_diff(original, edited):
    def _is_empty_like(value):
        if value is None:
            return True
        if isinstance(value, float) and pd.isna(value):
            return True
        if isinstance(value, str) and value.strip() == "":
            return True
        return False

    def _normalize_for_compare(value):
        if _is_empty_like(value):
            return None

        if isinstance(value, bool):
            return value

        if isinstance(value, (int, float)):
            numeric = float(value)
            if numeric.is_integer():
                return int(numeric)
            return numeric

        if isinstance(value, str):
            return value.strip()

        if isinstance(value, list):
            return [None if _is_empty_like(v) else v for v in value]

        if isinstance(value, dict):
            normalized = {}
            for k, v in value.items():
                normalized[k] = None if _is_empty_like(v) else v
            return normalized

        return value

    def _values_equal(left, right):
        left_norm = _normalize_for_compare(left)
        right_norm = _normalize_for_compare(right)

        if isinstance(left_norm, (int, float)) and isinstance(right_norm, (int, float)):
            return abs(float(left_norm) - float(right_norm)) < 1e-9

        return left_norm == right_norm

    diff = {}
    for key in set(list(original.keys()) + list(edited.keys())):
        orig_val = original.get(key)
        edit_val = edited.get(key)
        if not _values_equal(orig_val, edit_val):
            diff[key] = {"original": orig_val, "edited": edit_val}
    return diff


def _create_export_bundle(raw_rows, inferred_rows, edited_rows, edit_log, extraction_timestamp):
    safe_edit_log = edit_log if isinstance(edit_log, list) else []

    excel_buffer = BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        raw_df = pd.DataFrame(raw_rows)
        raw_df.to_excel(writer, sheet_name="raw_extracted", index=False)

        inferred_df = pd.DataFrame(inferred_rows)
        inferred_only_cols = ["item_type", "unit", "quantity", "bill_to"]
        inferred_only = inferred_df[[c for c in inferred_only_cols if c in inferred_df.columns]].copy()

        combined_df = raw_df.copy()
        # Add extraction_timestamp as first column for visibility
        combined_df.insert(0, "extraction_timestamp", extraction_timestamp)
        
        for col in inferred_only.columns:
            if col in combined_df.columns:
                combined_df[f"inferred_{col}"] = inferred_only[col].values[: len(combined_df)]
            else:
                combined_df[col] = inferred_only[col].values[: len(combined_df)]

        combined_df.to_excel(writer, sheet_name="inferred_assumptions", index=False)

        edited_df = pd.DataFrame(edited_rows)
        edited_df.to_excel(writer, sheet_name="user_edits", index=False)
    excel_buffer.seek(0)

    log_lines = []
    if safe_edit_log:
        for idx, entry in enumerate(safe_edit_log, start=1):
            ts = entry.get("timestamp", "")
            src = entry.get("source_file", "")
            row_idx = entry.get("row_index", "")
            log_lines.append(f"Edit #{idx} | time={ts} | source={src} | row={row_idx}")
            changes = entry.get("changes", {}) if isinstance(entry.get("changes", {}), dict) else {}
            for field, diff in changes.items():
                if not isinstance(diff, dict):
                    continue
                before = diff.get("original")
                after = diff.get("edited")
                log_lines.append(f"  {field}: {before} -> {after}")
            log_lines.append("")
    else:
        log_lines.append("No edits were made by the user.")

    log_text = "\n".join(log_lines)
    
    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("invoice_data_3_sheets.xlsx", excel_buffer.getvalue())
        zf.writestr("edit_log_timestamped.txt", log_text)
    
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def _row_to_details(row):
    parts = []
    for label, key in [
        ("line_item", "earth_work"),
        ("from", "starting_time_or_date"),
        ("to", "closing_time_or_date"),
        ("hours", "total_hours"),
        ("rate_text", "rate_text"),
        ("rate", "rate_numeric"),
        ("line_amount", "line_amount"),
        ("cgst", "cgst"),
        ("sgst", "sgst"),
        ("tan", "tan"),
        ("mfg_code", "mfg_code"),
        ("batch_no", "batch_no"),
        ("expiry_date", "expiry_date"),
    ]:
        value = row.get(key)
        if value not in (None, ""):
            parts.append(f"{label}: {value}")

    return " | ".join(parts)


def _build_standard_rows(raw_rows):
    standard_rows = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue

        doc_type = _first_non_empty(row.get("document_type"))
        is_ledger = _is_ledger_doc_type(doc_type)
        is_po = _is_po_doc_type(doc_type)

        if is_po:
            standard_rows.append(
                {
                    "source_file": row.get("source_file"),
                    "page_number": row.get("page_number"),
                    "document_type": doc_type,
                    "company_name": _first_non_empty(row.get("company_name")),
                    "company_address": _first_non_empty(row.get("company_address")),
                    "company_gstin": _first_non_empty(row.get("company_gstin")),
                    "company_pan": _first_non_empty(row.get("company_pan")),
                    "company_cin": _first_non_empty(row.get("company_cin")),
                    "company_dl_no": _first_non_empty(row.get("company_dl_no")),
                    "company_fssai_no": _first_non_empty(row.get("company_fssai_no")),
                    "po_no": _first_non_empty(row.get("po_no")),
                    "quotation_ref": _first_non_empty(row.get("quotation_ref")),
                    "company_email": _first_non_empty(row.get("company_email")),
                    "company_msme_no": _first_non_empty(row.get("company_msme_no")),
                    "company_tel_no": _first_non_empty(row.get("company_tel_no")),
                    "supplier_company_name": _first_non_empty(row.get("supplier_company_name")),
                    "supplier_tel_no": _first_non_empty(row.get("supplier_tel_no")),
                    "supplier_state_code": _first_non_empty(row.get("supplier_state_code")),
                    "supplier_gstin": _first_non_empty(row.get("supplier_gstin")),
                    "supplier_pan": _first_non_empty(row.get("supplier_pan")),
                    "supplier_dl_no_1": _first_non_empty(row.get("supplier_dl_no_1")),
                    "supplier_dl_no_2": _first_non_empty(row.get("supplier_dl_no_2")),
                    "bill_to_company_name": _first_non_empty(row.get("bill_to_company_name")),
                    "consignee_ship_to": _first_non_empty(row.get("consignee_ship_to")),
                    "order_delivery_date": _first_non_empty(row.get("order_delivery_date")),
                    "transport_mode": _first_non_empty(row.get("transport_mode")),
                    "transporter_name": _first_non_empty(row.get("transporter_name")),
                    "payment_terms": _first_non_empty(row.get("payment_terms")),
                    "sr_no": _first_non_empty(row.get("sr_no")),
                    "material_description": _first_non_empty(row.get("material_description")),
                    "mrp": _to_numeric_clean(_first_non_empty(row.get("mrp"))),
                    "pack_size": _first_non_empty(row.get("pack_size")),
                    "unit": _first_non_empty(row.get("unit")),
                    "hsn_code": _first_non_empty(row.get("hsn_code")),
                    "line_delivery_date": _first_non_empty(row.get("line_delivery_date")),
                    "quantity": _to_numeric_clean(_first_non_empty(row.get("quantity"))),
                    "rate_per_unit": _to_numeric_clean(_first_non_empty(row.get("rate_per_unit"))),
                    "line_total": _to_numeric_clean(_first_non_empty(row.get("line_total"))),
                    "discount": _to_numeric_clean(_first_non_empty(row.get("discount"))),
                    "taxable_value": _to_numeric_clean(_first_non_empty(row.get("taxable_value"))),
                    "igst_rate": _to_numeric_clean(_first_non_empty(row.get("igst_rate"))),
                    "igst_amount": _to_numeric_clean(_first_non_empty(row.get("igst_amount"))),
                    "cgst_rate": _to_numeric_clean(_first_non_empty(row.get("cgst_rate"))),
                    "cgst_amount": _to_numeric_clean(_first_non_empty(row.get("cgst_amount"))),
                    "sgst_rate": _to_numeric_clean(_first_non_empty(row.get("sgst_rate"))),
                    "sgst_amount": _to_numeric_clean(_first_non_empty(row.get("sgst_amount"))),
                    "line_total_amount": _to_numeric_clean(_first_non_empty(row.get("line_total_amount"))),
                    "basic_amount": _to_numeric_clean(_first_non_empty(row.get("basic_amount"))),
                    "discount_amount": _to_numeric_clean(_first_non_empty(row.get("discount_amount"))),
                    "gst_amount": _to_numeric_clean(_first_non_empty(row.get("gst_amount"))),
                    "final_order_amount": _to_numeric_clean(_first_non_empty(row.get("final_order_amount"))),
                    "details": _first_non_empty(
                        row.get("details"),
                        " | ".join(
                            [
                                f"material: {row.get('material_description')}" if row.get("material_description") else "",
                                f"qty: {row.get('quantity')}" if row.get("quantity") is not None else "",
                                f"rate: {row.get('rate_per_unit')}" if row.get("rate_per_unit") is not None else "",
                            ]
                        ).strip(" |"),
                    ),
                    "raw_text_lines": row.get("raw_text_lines"),
                    "raw_text_with_confidence": row.get("raw_text_with_confidence"),
                    "field_confidence": row.get("field_confidence"),
                    "low_confidence_fields": row.get("low_confidence_fields"),
                }
            )
            continue

        if is_ledger:
            labeled_vendor = _extract_vendor_from_raw_lines(row.get("raw_text_lines"))
            labeled_customer = _extract_customer_from_raw_lines(row.get("raw_text_lines"))
            entry_date = _first_non_empty(row.get("ledger_entry_date"), row.get("bill_date"))
            particulars = _first_non_empty(row.get("ledger_particulars"), row.get("customer_name"), row.get("earth_work"))
            voucher_type = _first_non_empty(row.get("ledger_voucher_type"))
            voucher_no = _first_non_empty(row.get("ledger_voucher_no"))
            debit = _to_numeric_clean(_first_non_empty(row.get("ledger_debit")))
            credit = _to_numeric_clean(_first_non_empty(row.get("ledger_credit")))
            running_balance = _to_numeric_clean(_first_non_empty(row.get("ledger_running_balance"), row.get("balance")))
            closing_balance = _to_numeric_clean(_first_non_empty(row.get("ledger_closing_balance")))

            details_parts = []
            for label, value in [
                ("particulars", particulars),
                ("vch_type", voucher_type),
                ("vch_no", voucher_no),
                ("debit", debit),
                ("credit", credit),
                ("running_balance", running_balance),
                ("closing_balance", closing_balance),
            ]:
                if value not in (None, ""):
                    details_parts.append(f"{label}: {value}")

            standard_rows.append(
                {
                    "source_file": row.get("source_file"),
                    "page_number": row.get("page_number"),
                    "document_type": doc_type,
                    "vendor_name": _first_non_empty(labeled_vendor, row.get("seller_name")),
                    "bill_to": _first_non_empty(labeled_customer, row.get("customer_name")),
                    "date": _first_non_empty(row.get("bill_date")),
                    "entry_date": entry_date,
                    "particulars": particulars,
                    "vch_type": voucher_type,
                    "vch_no": voucher_no,
                    "debit": debit,
                    "credit": credit,
                    "running_balance": running_balance,
                    "closing_balance": closing_balance,
                    "details": " | ".join(details_parts),
                    "raw_text_lines": row.get("raw_text_lines"),
                    "raw_text_with_confidence": row.get("raw_text_with_confidence"),
                    "field_confidence": row.get("field_confidence"),
                    "low_confidence_fields": row.get("low_confidence_fields"),
                }
            )
            continue

        earth_work = row.get("earth_work", "")
        rate_text = row.get("rate_text", "")
        quantity = _extract_quantity(row)
        unit = _infer_unit(str(earth_work), str(rate_text))
        item_type = _infer_item_type(str(earth_work))
        details_text = _row_to_details(row)
        raw_lines_text = row.get("raw_text_lines")
        details_unit, details_item_type = _infer_from_details(details_text)
        if details_unit:
            unit = details_unit
        if details_item_type:
            item_type = details_item_type

        labeled_vendor = _extract_vendor_from_raw_lines(raw_lines_text)
        labeled_customer = _extract_customer_from_raw_lines(raw_lines_text)
        standard_rows.append(
            {
                "source_file": row.get("source_file"),
                "page_number": row.get("page_number"),
                "document_type": doc_type,
                "vendor_name": _first_non_empty(labeled_vendor, row.get("seller_name")),
                "vendor_address": _first_non_empty(row.get("seller_address")),
                "vendor_phone": _first_non_empty(row.get("seller_phone_numbers")),
                "bill_to": _first_non_empty(labeled_customer, row.get("customer_name")),
                "bill_invoice_no": _first_non_empty(row.get("bill_number")),
                "date": _first_non_empty(row.get("bill_date")),
                "starting_date": _first_non_empty(row.get("starting_time_or_date")),
                "closing_date": _first_non_empty(row.get("closing_time_or_date")),
                "line_item": _first_non_empty(row.get("earth_work")),
                "quantity": quantity,
                "unit": unit,
                "rate": _first_non_empty(row.get("rate_numeric"), row.get("rate_text")),
                "line_cost": _first_non_empty(row.get("line_amount"), row.get("rate_numeric")),
                "cgst": _to_numeric_clean(_first_non_empty(row.get("cgst"))),
                "sgst": _to_numeric_clean(_first_non_empty(row.get("sgst"))),
                "tan": _first_non_empty(row.get("tan"), row.get("seller_tan")),
                "mfg_code": _first_non_empty(row.get("mfg_code")),
                "batch_no": _first_non_empty(row.get("batch_no")),
                "expiry_date": _first_non_empty(row.get("expiry_date")),
                "total_amount": _first_non_empty(row.get("total")),
                "tax": _first_non_empty(row.get("tax"), row.get("seller_gst_or_tax_id")),
                "item_type": item_type,
                "details": _row_to_details(row),
                "raw_text_lines": row.get("raw_text_lines"),
                "raw_text_with_confidence": row.get("raw_text_with_confidence"),
                "field_confidence": row.get("field_confidence"),
                "low_confidence_fields": row.get("low_confidence_fields"),
            }
        )

    return standard_rows


st.title("Zypher's Document Reader")
st.caption("Upload invoice files, run extraction, edit rows, and export CSV.")

# Top-centered controls
_top_left, top_center, _top_right = st.columns([1, 2, 1], gap="large")

with top_center:
    provider = st.selectbox("Provider", options=["groq", "openrouter"], index=0)
    uploads = st.file_uploader(
        "Upload invoice files (PDF/JPEG/PNG)",
        type=["pdf", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    run_clicked = st.button("Run analysis", type="primary", use_container_width=True)

    if run_clicked:
        if not uploads:
            st.warning("Please upload at least one file before running analysis.")
        else:
            all_rows = []
            uploaded_docs = {}
            with st.spinner("Extracting invoice data..."):
                for uploaded_file in uploads:
                    file_bytes = uploaded_file.getvalue()
                    uploaded_docs[uploaded_file.name] = {
                        "bytes": file_bytes,
                        "mime": _guess_mime(uploaded_file.name),
                    }
                    temp_path = _save_upload_to_temp(uploaded_file)
                    try:
                        all_rows.extend(_result_rows_for_file(uploaded_file.name, temp_path, provider))
                    finally:
                        temp_path.unlink(missing_ok=True)

            st.session_state["rows"] = all_rows
            st.session_state["standard_rows"] = _build_standard_rows(all_rows)
            st.session_state["baseline_standard_rows"] = deepcopy(st.session_state["standard_rows"])
            st.session_state["uploaded_docs"] = uploaded_docs
            st.session_state["edit_log"] = []
            st.session_state["extraction_timestamp"] = datetime.now().isoformat()
            st.success(f"Analysis complete. Extracted {len(all_rows)} row(s).")

st.divider()

current_rows = st.session_state.get("rows", [])
standard_rows = st.session_state.get("standard_rows", [])
uploaded_docs = st.session_state.get("uploaded_docs", {})

if standard_rows and uploaded_docs:
    source_files = sorted({row.get("source_file", "") for row in standard_rows if row.get("source_file")})
    if not source_files:
        source_files = sorted(uploaded_docs.keys())

    selector_col, _ = st.columns([2, 3])
    with selector_col:
        selected_source = st.selectbox("Select document for validation", options=source_files, key="selected_source")

    # ── side-by-side panel: give the table slightly more horizontal room ──
    preview_col, table_col = st.columns([5, 7], gap="large")

    with preview_col:
        st.subheader("Document preview")
        selected_doc = uploaded_docs.get(selected_source)
        if selected_doc and isinstance(selected_doc.get("bytes"), bytes):
            _render_document_preview(selected_doc["bytes"], selected_source)
        else:
            st.info("Preview not available for selected document.")

    with table_col:
        st.subheader("Editable extracted rows")
        selected_rows = [row for row in standard_rows if row.get("source_file") == selected_source]
        table_columns = _table_columns_for_rows(selected_rows)
        table_df = pd.DataFrame(selected_rows)
        rows_for_confidence = selected_rows
        if table_columns:
            table_df = table_df[[c for c in table_columns if c in table_df.columns]]

        if table_df.empty:
            all_columns = _table_columns_for_rows(standard_rows)
            table_df = pd.DataFrame(standard_rows)
            rows_for_confidence = standard_rows
            if all_columns:
                table_df = table_df[[c for c in all_columns if c in table_df.columns]]

        st.caption(f"🟢 Green = confidence ≥{int(CONFIDENCE_THRESHOLD)}%  🔴 Red = confidence <{int(CONFIDENCE_THRESHOLD)}%  🟡 Amber = field is empty/missing")
        visible_columns = list(table_df.columns)
        confidence_df = _build_cell_confidence_dataframe(rows_for_confidence, visible_columns)

        # TABLE HEIGHT: scale with row count so a 1-row result doesn't leave a
        # giant blank area.  Each data row ~35px; header ~40px; add padding.
        ROW_PX = 35
        HEADER_PX = 40
        MIN_HEIGHT = 200
        MAX_HEIGHT = PANEL_HEIGHT
        dynamic_height = HEADER_PX + max(1, len(table_df)) * ROW_PX + 10
        TABLE_HEIGHT = max(MIN_HEIGHT, min(MAX_HEIGHT, dynamic_height))

        edited_rows = _render_editable_confidence_table(
            table_df,
            confidence_df,
            key=f"editable_table_{selected_source}",
            height=TABLE_HEIGHT,
        )

        if selected_rows:
            edited_rows_with_meta = _merge_with_confidence_metadata(selected_rows, edited_rows)
            updated_standard_rows = _replace_rows_for_source(standard_rows, selected_source, edited_rows_with_meta)
            st.session_state["standard_rows"] = updated_standard_rows

            for idx, (orig, new) in enumerate(zip(selected_rows, edited_rows_with_meta)):
                changes = _compute_row_diff(orig, new)
                if changes:
                    edit_entry = {
                        "timestamp": datetime.now().isoformat(),
                        "row_index": idx + 1,
                        "source_file": selected_source,
                        "changes": changes,
                    }
                    if "edit_log" not in st.session_state:
                        st.session_state["edit_log"] = []
                    st.session_state["edit_log"].append(edit_entry)
        else:
            st.session_state["standard_rows"] = edited_rows

        export_rows = st.session_state.get("standard_rows", [])

        all_export_columns = _all_fieldnames(export_rows)
        default_export_columns = [c for c in table_columns if c in all_export_columns] or all_export_columns
        selected_export_columns = st.multiselect(
            "Choose columns for export",
            options=all_export_columns,
            default=default_export_columns,
            key=f"export_columns_{selected_source}",
        )

        processed_export_rows = _post_process_for_export(export_rows, selected_export_columns)

        st.subheader("Export options")
        col1, col2 = st.columns(2)
        
        with col1:
            csv_bytes = _rows_to_csv_text(processed_export_rows).encode("utf-8")
            st.download_button(
                label="📥 Export as CSV",
                data=csv_bytes,
                file_name="all_uploaded_invoices.csv",
                mime="text/csv",
                use_container_width=True,
            )
        
        with col2:
            inferred_rows = st.session_state.get("baseline_standard_rows", export_rows)
            edited_full_rows = st.session_state.get("standard_rows", export_rows)
            bundle_bytes = _create_export_bundle(
                current_rows,
                inferred_rows,
                edited_full_rows,
                st.session_state.get("edit_log", []),
                st.session_state.get("extraction_timestamp", datetime.now().isoformat()),
            )
            st.download_button(
                label="📦 Export Excel + Edit Log (ZIP)",
                data=bundle_bytes,
                file_name="invoice_excel_and_log_bundle.zip",
                mime="application/zip",
                use_container_width=True,
            )

        save_path = st.text_input("Optional local save path", value="all_uploaded_invoices.csv")
        if st.button("Save CSV to project", use_container_width=True):
            output_file = _persist_csv_to_disk(processed_export_rows, save_path)
            st.success(f"Saved: {output_file}")

elif standard_rows:
    st.subheader("Editable extracted table")
    table_df = pd.DataFrame(standard_rows)
    default_table_columns = _table_columns_for_rows(standard_rows)
    if default_table_columns:
        table_df = table_df[[c for c in default_table_columns if c in table_df.columns]]

    st.caption(f"🟢 Green = confidence ≥{int(CONFIDENCE_THRESHOLD)}%  🔴 Red = confidence <{int(CONFIDENCE_THRESHOLD)}%  🟡 Amber = field is empty/missing")
    fallback_conf_df = _build_cell_confidence_dataframe(standard_rows, list(table_df.columns))
    edited_rows = _render_editable_confidence_table(
        table_df,
        fallback_conf_df,
        key="editable_table_all",
        height=1200,
    )

    st.session_state["standard_rows"] = _merge_with_confidence_metadata(standard_rows, edited_rows)

    all_export_columns = _all_fieldnames(st.session_state.get("standard_rows", []))
    default_export_columns = [c for c in default_table_columns if c in all_export_columns] or all_export_columns
    selected_export_columns = st.multiselect(
        "Choose columns for export",
        options=all_export_columns,
        default=default_export_columns,
        key="export_columns_all",
    )

    processed_export_rows = _post_process_for_export(st.session_state.get("standard_rows", []), selected_export_columns)

    st.subheader("Export options")
    col1, col2 = st.columns(2)
    
    with col1:
        csv_bytes = _rows_to_csv_text(processed_export_rows).encode("utf-8")
        st.download_button(
            label="📥 Export as CSV",
            data=csv_bytes,
            file_name="all_uploaded_invoices.csv",
            mime="text/csv",
            use_container_width=True,
        )
    
    with col2:
        inferred_rows = st.session_state.get("baseline_standard_rows", standard_rows)
        edited_full_rows = st.session_state.get("standard_rows", standard_rows)
        bundle_bytes = _create_export_bundle(
            current_rows,
            inferred_rows,
            edited_full_rows,
            st.session_state.get("edit_log", []),
            st.session_state.get("extraction_timestamp", datetime.now().isoformat()),
        )
        st.download_button(
            label="📦 Export Excel + Edit Log (ZIP)",
            data=bundle_bytes,
            file_name="invoice_excel_and_log_bundle.zip",
            mime="application/zip",
            use_container_width=True,
        )

    save_path = st.text_input("Optional local save path", value="all_uploaded_invoices.csv")
    if st.button("Save CSV to project", use_container_width=True):
        output_file = _persist_csv_to_disk(processed_export_rows, save_path)
        st.success(f"Saved: {output_file}")
else:
    st.info("Run analysis to populate the table.")