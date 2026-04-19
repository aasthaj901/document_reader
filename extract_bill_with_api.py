import argparse
import ast
import base64
import csv
import json
import re
from copy import deepcopy
from io import BytesIO
from pathlib import Path

import requests
from groq import Groq
from PIL import Image

try:
    import fitz  # PyMuPDF
except ImportError:  # Optional until PDF input is used
    fitz = None

from config import (
    GROQ_API_KEY,
    GROQ_MODEL_NAME,
    MAX_TOKENS_GROQ,
    MAX_TOKENS_OPENROUTER,
    OPENROUTER_API_KEY2,
    OPENROUTER_MODEL_NAME,
    TEMPERATURE,
)

PROMPT = """You are an expert OCR + data extraction engine for handwritten and printed Indian cash bills.
Read all visible text, including handwritten notes, and return ONLY valid JSON.

Return JSON using EXACTLY this schema and key names:
{
    "document_type": string|null,
    "seller": {
        "name": string|null,
        "address": string|null,
        "phone_numbers": [string],
        "gst_or_tax_id": string|null,
        "tan": string|null
    },
    "bill": {
        "bill_number": string|null,
        "date": string|null,
        "customer_name": string|null,
        "customer_place_or_branch": string|null,
        "customer_code": string|null
    },
    "work_rows": [
        {
            "earth_work": string|null,
            "starting_time_or_date": string|null,
            "closing_time_or_date": string|null,
            "total_hours": number|null,
            "rate_text": string|null,
            "rate_numeric": number|null,
            "line_amount": number|null,
            "cgst": number|null,
            "sgst": number|null,
            "tan": string|null,
            "mfg_code": string|null,
            "batch_no": string|null,
            "expiry_date": string|null
        }
    ],
    "ledger_entries": [
        {
            "entry_date": string|null,
            "particulars": string|null,
            "voucher_type": string|null,
            "voucher_no": string|null,
            "debit": number|null,
            "credit": number|null,
            "running_balance": number|null
        }
    ],
    "ledger_summary": {
        "closing_balance": number|null
    },
    "amounts": {
        "amount_in_words": string|null,
        "advance": number|null,
        "driver_bata_or_badi": number|null,
        "balance": number|null,
        "total": number|null
    },
    "po_header": {
        "company_name": string|null,
        "address": string|null,
        "gstin": string|null,
        "pan": string|null,
        "cin": string|null,
        "dl_no": string|null,
        "fssai_no": string|null,
        "po_no": string|null,
        "quotation_ref": string|null,
        "email_id": string|null,
        "msme_no": string|null,
        "tel_no": string|null
    },
    "supplier_details": {
        "company_name": string|null,
        "tel_no": string|null,
        "state_code": string|null,
        "gstin": string|null,
        "pan": string|null,
        "dl_no_1": string|null,
        "dl_no_2": string|null
    },
    "po_parties": {
        "bill_to_company_name": string|null,
        "consignee_ship_to": string|null,
        "delivery_date": string|null,
        "transport_mode": string|null,
        "transporter_name": string|null,
        "payment_terms": string|null
    },
    "po_line_items": [
        {
            "sr_no": string|null,
            "material_description": string|null,
            "mrp": number|null,
            "pack_size": string|null,
            "unit": string|null,
            "hsn_code": string|null,
            "delivery_date": string|null,
            "quantity": number|null,
            "rate_per_unit": number|null,
            "total": number|null,
            "discount": number|null,
            "taxable_value": number|null,
            "igst_rate": number|null,
            "igst_amount": number|null,
            "cgst_rate": number|null,
            "cgst_amount": number|null,
            "sgst_rate": number|null,
            "sgst_amount": number|null,
            "total_amount": number|null
        }
    ],
    "po_totals": {
        "basic_amount": number|null,
        "discount_amount": number|null,
        "gst_amount": number|null,
        "final_order_amount": number|null
    },
    "extra_handwritten_notes": [string],
    "signature_present": boolean|null,
    "raw_text_lines": [string],
    "raw_text_with_confidence": [
        {
            "text": string,
            "confidence": number
        }
    ],
    "field_confidence": {
        "document_type": number,
        "seller_name": number,
        "seller_address": number,
        "seller_phone": number,
        "seller_gst": number,
        "bill_number": number,
        "date": number,
        "customer_name": number,
        "earth_work": number,
        "starting_date": number,
        "closing_date": number,
        "total_hours": number,
        "rate": number,
        "line_amount": number,
        "total": number,
        "cgst": number,
        "sgst": number,
        "entry_date": number,
        "particulars": number,
        "debit": number,
        "credit": number,
        "running_balance": number,
        "company_name": number,
        "company_address": number,
        "company_gstin": number,
        "company_pan": number,
        "company_cin": number,
        "company_dl_no": number,
        "company_fssai_no": number,
        "po_no": number,
        "quotation_ref": number,
        "company_email": number,
        "company_msme_no": number,
        "company_tel_no": number,
        "supplier_company_name": number,
        "supplier_tel_no": number,
        "supplier_state_code": number,
        "supplier_gstin": number,
        "supplier_pan": number,
        "supplier_dl_no_1": number,
        "supplier_dl_no_2": number,
        "bill_to_company_name": number,
        "consignee_ship_to": number,
        "order_delivery_date": number,
        "transport_mode": number,
        "transporter_name": number,
        "payment_terms": number,
        "sr_no": number,
        "material_description": number,
        "mrp": number,
        "pack_size": number,
        "unit": number,
        "hsn_code": number,
        "line_delivery_date": number,
        "quantity": number,
        "rate_per_unit": number,
        "line_total": number,
        "discount": number,
        "taxable_value": number,
        "igst_rate": number,
        "igst_amount": number,
        "cgst_rate": number,
        "cgst_amount": number,
        "sgst_rate": number,
        "sgst_amount": number,
        "line_total_amount": number,
        "basic_amount": number,
        "discount_amount": number,
        "gst_amount": number,
        "final_order_amount": number
    },
    "low_confidence_fields": [
        {
            "field": string,
            "value": string,
            "reason": string
        }
    ]
}

MANDATORY CONFIDENCE SCORING — YOU MUST DO THIS:
For every field in "field_confidence", assign a score from 0 to 100 based on how clearly you can read it:
- 90-100: Text is perfectly clear, printed, unambiguous
- 75-89: Text is mostly clear, minor uncertainty (slight blur, small font)
- 50-74: Text is handwritten or partially obscured, your best guess
- 0-49: Text is very unclear, crossed out, smudged, or heavily guessed

Rules:
- ALWAYS populate "field_confidence" — never return an empty object {}.
- If a field is null because it does not exist in this document, set its confidence to 0.
- If a field value exists but you are unsure, set confidence between 30-65 AND add it to "low_confidence_fields".
- Printed/typed text = high confidence (80+). Handwritten text = lower confidence (40-75).
- If `document_type` is purchase order / product order / PO, you MUST populate confidence for all PO fields listed in `field_confidence`.

Example of correct field_confidence output for a printed invoice:
"field_confidence": {
    "document_type": 95,
    "seller_name": 90,
    "seller_address": 85,
    "seller_phone": 80,
    "seller_gst": 88,
    "bill_number": 92,
    "date": 91,
    "customer_name": 78,
    "earth_work": 70,
    "starting_date": 0,
    "closing_date": 0,
    "total_hours": 65,
    "rate": 82,
    "line_amount": 90,
    "total": 93,
    "cgst": 88,
    "sgst": 88,
    "entry_date": 0,
    "particulars": 0,
    "debit": 0,
    "credit": 0,
    "running_balance": 0
}

Extraction behavior requirements:
- Capture every visible field, including handwritten values in columns and bottom notes.
- Set `document_type` clearly. Use values like `bill` / `invoice` for bills and `ledger` for ledger account statements.
- For purchase orders (PO/Product Order), populate `po_header`, `supplier_details`, `po_parties`, `po_line_items`, and `po_totals` with all visible values.
- **GSTIN**: Extract vendor GSTIN only when explicitly prefixed by label `GSTIN` (or clear GST label) and put it in seller.gst. Extract GSTIN that appears under `From` label as vendor GSTIN.
- **From/To rule**: `From` denotes vendor/seller details. `To` denotes customer/billed company details (not vendor).
- If the document is a ledger statement (table headers like Date, Particulars, Vch Type, Vch No., Debit, Credit), prioritize `ledger_entries` and leave bill-specific row fields empty when not present.
- For ledger documents, also extract final/summary closing balance into `ledger_summary.closing_balance`.
- For this type of cash bill, prioritize extraction of: bill no, date, customer line, earth work row(s), start/close entries, total hours, @ rate note, amount in words, advance, driver badi/bata, balance, total, signature presence.
- Treat shorthand rate notation carefully: when `@` is followed by a number in a line item or row, interpret that number as the line-item rate unless the surrounding text clearly indicates something else. Capture the shorthand in `rate_text` and normalize the number into `rate_numeric` when possible.
- When a row has separate numeric columns, map them by meaning: the explicit rate/unit price column belongs in `rate_text` or `rate_numeric`, and the final row total belongs in `line_amount`.
- Do NOT copy the line amount into the rate field just because it is the clearest number. If the rate column is present but the exact value is uncertain, leave `rate_numeric` null or low confidence rather than reusing `line_amount`.
- If both a rate and an amount are visible, prefer the value under the explicit rate column/header over any amount-like number elsewhere in the row.
- For medicine invoices, if columns are present, extract `mfg_code` (short alphanumeric manufacturer code like `505` or `AA`), `batch_no` (B.No), and `expiry_date` per item row.
- Extract `cgst` and `sgst` when visible. Extract `tan` when available (document-level or row-level).
- **CRITICAL for total_hours field**: Extract the QUANTITY METRIC only when it is clearly indicated by quantity-like labels/context such as total hours, quantity, qty, loads, units, pieces, nos, count. Do NOT guess quantity from multiplication-like expressions such as `2*4000`, `2x4000`, `100 x 2`, or other arithmetic-looking text. If not clearly a quantity metric, leave total_hours null.
- Keep text as written when unsure; do not hallucinate.
- If a value is uncertain, keep best guess and add a low_confidence_fields entry.
- Scalars not found must be null. Missing arrays must be [].
- Numeric fields must be numbers only (no Rs symbols, no units, no text).
- Return JSON only. No markdown and no explanation.
"""


BILL_SCHEMA_TEMPLATE = {
        "document_type": None,
        "seller": {
                "name": None,
                "address": None,
                "phone_numbers": [],
            "gst_or_tax_id": None,
            "tan": None,
        },
        "bill": {
                "bill_number": None,
                "date": None,
                "customer_name": None,
                "customer_place_or_branch": None,
                "customer_code": None,
        },
        "work_rows": [],
        "ledger_entries": [],
        "ledger_summary": {
            "closing_balance": None,
        },
        "amounts": {
                "amount_in_words": None,
                "advance": None,
                "driver_badi": None,
                "balance": None,
                "total": None,
        },
        "po_header": {
            "company_name": None,
            "company_address": None,
            "company_gstin": None,
            "company_pan": None,
            "company_cin": None,
            "company_dl_no": None,
            "company_fssai_no": None,
            "po_no": None,
            "quotation_ref": None,
            "company_email": None,
            "company_msme_no": None,
            "company_tel_no": None,
        },
        "supplier_details": {
            "supplier_company_name": None,
            "supplier_tel_no": None,
            "supplier_state_code": None,
            "supplier_gstin": None,
            "supplier_pan": None,
            "supplier_dl_no_1": None,
            "supplier_dl_no_2": None,
        },
        "po_parties": {
            "bill_to_company_name": None,
            "consignee_ship_to": None,
            "order_delivery_date": None,
            "transport_mode": None,
            "transporter_name": None,
            "payment_terms": None,
        },
        "po_line_items": [],
        "po_totals": {
            "basic_amount": None,
            "discount_amount": None,
            "gst_amount": None,
            "final_order_amount": None,
        },
        "extra_handwritten_notes": [],
        "signature_present": None,
        "raw_text_lines": [],
        "raw_text_with_confidence": [],
        "field_confidence": {},
        "low_confidence_fields": [],
}


# Maps app.py column names → field_confidence keys returned by the LLM
FIELD_CONFIDENCE_KEY_MAP = {
    "vendor_name":      ["seller_name", "seller.name"],
    "vendor_address":   ["seller_address", "seller.address"],
    "vendor_phone":     ["seller_phone", "seller.phone"],
    "tax":              ["seller_gst", "seller.gst"],
    "bill_invoice_no":  ["bill_number"],
    "date":             ["date", "bill_date"],
    "bill_to":          ["customer_name"],
    "line_item":        ["earth_work"],
    "starting_date":    ["starting_date"],
    "closing_date":     ["closing_date"],
    "quantity":         ["total_hours"],
    "rate":             ["rate"],
    "line_cost":        ["line_amount"],
    "total_amount":     ["total"],
    "cgst":             ["cgst"],
    "sgst":             ["sgst"],
    "entry_date":       ["entry_date"],
    "particulars":      ["particulars"],
    "debit":            ["debit"],
    "credit":           ["credit"],
    "running_balance":  ["running_balance"],
    "document_type":    ["document_type"],
    "po_no":            ["po_no", "purchase_order_no"],
    "quotation_ref":    ["quotation_ref"],
    "company_name":     ["company_name"],
    "supplier_company_name": ["supplier_company_name"],
    "material_description": ["material_description"],
    "hsn_code":         ["hsn_code"],
    "rate_per_unit":    ["rate_per_unit"],
    "line_total_amount": ["line_total_amount"],
    "igst_amount":      ["igst_amount"],
    "cgst_amount":      ["cgst_amount"],
    "sgst_amount":      ["sgst_amount"],
    "basic_amount":     ["basic_amount"],
    "discount_amount":  ["discount_amount"],
    "gst_amount":       ["gst_amount"],
    "final_order_amount": ["final_order_amount"],
    "company_address": ["company_address", "po_header_address", "address"],
    "company_gstin": ["company_gstin", "gstin", "po_header_gstin"],
    "company_pan": ["company_pan", "pan", "po_header_pan"],
    "company_cin": ["company_cin", "cin", "po_header_cin"],
    "company_dl_no": ["company_dl_no", "dl_no", "po_header_dl_no"],
    "company_fssai_no": ["company_fssai_no", "fssai_no", "po_header_fssai_no"],
    "company_email": ["company_email", "email_id", "email"],
    "company_msme_no": ["company_msme_no", "msme_no"],
    "company_tel_no": ["company_tel_no", "tel_no", "phone"],
    "supplier_tel_no": ["supplier_tel_no"],
    "supplier_state_code": ["supplier_state_code", "state_code"],
    "supplier_gstin": ["supplier_gstin"],
    "supplier_pan": ["supplier_pan"],
    "supplier_dl_no_1": ["supplier_dl_no_1", "dl_no_1"],
    "supplier_dl_no_2": ["supplier_dl_no_2", "dl_no_2"],
    "bill_to_company_name": ["bill_to_company_name", "buyer_company_name"],
    "consignee_ship_to": ["consignee_ship_to", "ship_to"],
    "order_delivery_date": ["order_delivery_date", "delivery_date"],
    "transport_mode": ["transport_mode"],
    "transporter_name": ["transporter_name"],
    "payment_terms": ["payment_terms"],
    "sr_no": ["sr_no", "serial_no"],
    "mrp": ["mrp"],
    "pack_size": ["pack_size"],
    "unit": ["unit"],
    "line_delivery_date": ["line_delivery_date"],
    "line_total": ["line_total", "total"],
    "discount": ["discount"],
    "taxable_value": ["taxable_value", "taxable"],
    "igst_rate": ["igst_rate"],
    "cgst_rate": ["cgst_rate"],
    "sgst_rate": ["sgst_rate"],
}


PO_DOC_KEYWORDS = {
    "purchase order",
    "po",
    "product order",
}


def _bytes_to_data_url(image_bytes: bytes, mime: str) -> str:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def _image_file_to_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    if suffix == ".png":
        return _bytes_to_data_url(image_path.read_bytes(), "image/png")

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=95)
    return _bytes_to_data_url(buf.getvalue(), "image/jpeg")


def get_page_data_urls(input_path: Path):
    suffix = input_path.suffix.lower()

    if suffix != ".pdf":
        return [(1, _image_file_to_data_url(input_path))]

    if fitz is None:
        raise ImportError("PyMuPDF is required for PDF input. Install with: pip install pymupdf")

    page_payloads = []
    pdf_doc = fitz.open(input_path)
    try:
        if pdf_doc.page_count == 0:
            raise ValueError("PDF has no pages")

        for page_index in range(pdf_doc.page_count):
            page = pdf_doc.load_page(page_index)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            page_payloads.append((page_index + 1, _bytes_to_data_url(pix.tobytes("png"), "image/png")))
    finally:
        pdf_doc.close()

    return page_payloads


def _extract_balanced_json_block(text: str) -> str:
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model output")

    depth = 0
    end = -1
    for idx in range(start, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                end = idx
                break

    if end == -1:
        raise ValueError("Unbalanced JSON braces in model output")
    return text[start:end + 1]


def _coerce_model_text(text) -> str:
    if text is None:
        return ""

    if isinstance(text, str):
        return text

    if isinstance(text, list):
        parts = []
        for item in text:
            if isinstance(item, dict):
                for key in ("text", "content", "value"):
                    value = item.get(key)
                    if value not in (None, ""):
                        parts.append(str(value))
                        break
            elif item not in (None, ""):
                parts.append(str(item))
        return "\n".join(parts)

    if isinstance(text, dict):
        for key in ("text", "content", "value"):
            value = text.get(key)
            if value not in (None, ""):
                return str(value)
        return json.dumps(text, ensure_ascii=False)

    return str(text)


def parse_json_from_text(text: str) -> dict:
    cleaned = _coerce_model_text(text).strip()
    if not cleaned:
        raise ValueError("Model returned empty response")
    if "```" in cleaned:
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    candidate = _extract_balanced_json_block(cleaned)
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    repaired = candidate
    repaired = repaired.replace("\u201c", '"').replace("\u201d", '"')
    repaired = repaired.replace("\u2018", "'").replace("\u2019", "'")
    repaired = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)", r'\1"\2"\3', repaired)
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)

    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    python_like = repaired
    python_like = re.sub(r"\bnull\b", "None", python_like)
    python_like = re.sub(r"\btrue\b", "True", python_like, flags=re.IGNORECASE)
    python_like = re.sub(r"\bfalse\b", "False", python_like, flags=re.IGNORECASE)

    try:
        parsed = ast.literal_eval(python_like)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    raise ValueError(f"Could not parse model output as JSON. Snippet: {candidate[:500]}")


def _to_number(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        return None

    text = text.replace(",", "")
    text = re.sub(r"[^0-9.\-]", "", text)
    if text in {"", "-", ".", "-."}:
        return None

    try:
        return float(text)
    except ValueError:
        return None


def _first_value(dct: dict, keys):
    for key in keys:
        if key in dct and dct[key] not in (None, "", []):
            return dct[key]
    return None


def _to_text_blob(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " | ".join(str(v) for v in value if str(v).strip())
    return str(value)


def _extract_medical_row_fields(row: dict, global_text: str = "") -> dict:
    row_parts = []
    if isinstance(row, dict):
        for val in row.values():
            if isinstance(val, (str, int, float)):
                row_parts.append(str(val))
            elif isinstance(val, list):
                row_parts.extend(str(v) for v in val if str(v).strip())

    text = " | ".join(row_parts).strip()
    search_text = text if text else (global_text or "")

    def _match_group(patterns):
        for pattern in patterns:
            match = re.search(pattern, search_text, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None

    mfg_code = _match_group([
        r"\b(?:mfg|mfr|manufacturer)\s*(?:code)?\s*[:\-]?\s*([A-Za-z0-9]{1,10})\b",
    ])

    batch_no = _match_group([
        r"\b(?:batch\s*no|batch|b\.?\s*no)\s*[:\-]?\s*([A-Za-z0-9\-/]{2,20})\b",
    ])

    expiry_date = _match_group([
        r"\b(?:exp(?:iry)?(?:\s*date)?|use\s*before)\s*[:\-]?\s*((?:\d{1,2}[/-]\d{2,4})|(?:[A-Za-z]{3,9}[/-]\d{2,4}))\b",
    ])

    cgst = _match_group([
        r"\bcgst\s*(?:@|:)??\s*([0-9]+(?:\.[0-9]+)?)\b",
        r"\bcgst\s*([0-9]+(?:\.[0-9]+)?)\s*%",
    ])

    sgst = _match_group([
        r"\bsgst\s*(?:@|:)??\s*([0-9]+(?:\.[0-9]+)?)\b",
        r"\bsgst\s*([0-9]+(?:\.[0-9]+)?)\s*%",
    ])

    return {
        "mfg_code": mfg_code,
        "batch_no": batch_no,
        "expiry_date": expiry_date,
        "cgst": cgst,
        "sgst": sgst,
    }


def _is_ledger_doc_type(value) -> bool:
    text = str(value or "").strip().lower()
    return "ledger" in text


def _is_po_doc_type(value) -> bool:
    text = str(value or "").strip().lower()
    if not text:
        return False
    return bool(
        re.search(
            r"\bpurchase[\s_-]*order\b|\bproduct[\s_-]*order\b|\bp\s*\.?\s*o\b|\bpo\b",
            text,
        )
    )


def _remap_field_confidence(raw_field_conf: dict) -> dict:
    """
    The LLM returns field_confidence with its own key names (seller_name, date, etc.).
    This remaps them to the column names used in app.py so _cell_confidence() can find them.
    Also keeps the original keys so existing alias lookups still work.
    """
    if not isinstance(raw_field_conf, dict):
        return {}

    # Normalize all keys: lowercase, underscores
    def _norm(k):
        return re.sub(r"[^a-z0-9]+", "_", str(k).strip().lower()).strip("_")

    normed = {_norm(k): v for k, v in raw_field_conf.items() if v is not None}

    remapped = dict(normed)  # keep originals
    for app_col, llm_keys in FIELD_CONFIDENCE_KEY_MAP.items():
        if app_col in remapped:
            continue
        for lk in llm_keys:
            lk_norm = _norm(lk)
            if lk_norm in normed:
                remapped[app_col] = normed[lk_norm]
                break

    return remapped


BILL_CSV_FIELDS = [
    "source_file",
    "page_number",
    "document_type",
    "seller_name",
    "seller_address",
    "seller_phone_numbers",
    "seller_gst_or_tax_id",
    "bill_number",
    "bill_date",
    "customer_name",
    "customer_place_or_branch",
    "customer_code",
    "earth_work",
    "starting_time_or_date",
    "closing_time_or_date",
    "total_hours",
    "rate_text",
    "rate_numeric",
    "line_amount",
    "cgst",
    "sgst",
    "tan",
    "mfg_code",
    "batch_no",
    "expiry_date",
    "amount_in_words",
    "advance",
    "driver_bata_or_badi",
    "balance",
    "total",
    "extra_handwritten_notes",
    "signature_present",
    "raw_text_lines",
    "raw_text_with_confidence",
    "field_confidence",
    "low_confidence_fields",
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


LEDGER_CSV_FIELDS = [
    "source_file",
    "page_number",
    "document_type",
    "seller_name",
    "seller_address",
    "seller_phone_numbers",
    "seller_gst_or_tax_id",
    "customer_name",
    "ledger_entry_date",
    "ledger_particulars",
    "ledger_voucher_type",
    "ledger_voucher_no",
    "ledger_debit",
    "ledger_credit",
    "ledger_running_balance",
    "ledger_closing_balance",
    "extra_handwritten_notes",
    "signature_present",
    "raw_text_lines",
    "raw_text_with_confidence",
    "field_confidence",
    "low_confidence_fields",
]


def normalize_to_bill_schema(raw: dict) -> dict:
    out = deepcopy(BILL_SCHEMA_TEMPLATE)

    out["document_type"] = _first_value(raw, ["document_type", "doc_type", "type", "invoice_type", "bill_type"])

    seller = raw.get("seller", {}) if isinstance(raw.get("seller"), dict) else {}
    out["seller"]["name"] = _first_value(seller, ["name", "seller_name", "company_name"]) or _first_value(raw, ["seller_name", "company_name"])
    out["seller"]["address"] = _first_value(seller, ["address", "seller_address"]) or _first_value(raw, ["seller_address", "address"])
    out["seller"]["gst_or_tax_id"] = _first_value(seller, ["gst_or_tax_id", "gst", "tax_id", "gstin"]) or _first_value(raw, ["gst", "gstin", "tax_id"])
    out["seller"]["tan"] = _first_value(seller, ["tan", "tan_no", "tax_deduction_account_number"]) or _first_value(raw, ["tan", "tan_no"])

    phones = _first_value(seller, ["phone_numbers", "phones", "mobile_numbers"]) or _first_value(raw, ["phone_numbers", "phones", "mobile_numbers"])
    if isinstance(phones, list):
        out["seller"]["phone_numbers"] = [str(p).strip() for p in phones if str(p).strip()]
    elif isinstance(phones, str) and phones.strip():
        out["seller"]["phone_numbers"] = [phones.strip()]

    bill = raw.get("bill", {}) if isinstance(raw.get("bill"), dict) else {}
    out["bill"]["bill_number"] = _first_value(bill, ["bill_number", "invoice_number", "number", "no"]) or _first_value(raw, ["bill_number", "invoice_number", "number", "no"])
    out["bill"]["date"] = _first_value(bill, ["date", "invoice_date", "bill_date"]) or _first_value(raw, ["date", "invoice_date", "bill_date"])
    out["bill"]["customer_name"] = _first_value(bill, ["customer_name", "party_name", "m_s", "ms"]) or _first_value(raw, ["customer_name", "party_name", "m_s", "ms"])
    out["bill"]["customer_place_or_branch"] = _first_value(bill, ["customer_place_or_branch", "branch", "location", "place"]) or _first_value(raw, ["customer_place_or_branch", "branch", "location", "place"])
    out["bill"]["customer_code"] = _first_value(bill, ["customer_code", "code", "customer_id"]) or _first_value(raw, ["customer_code", "code", "customer_id"])

    work_rows = raw.get("work_rows") if isinstance(raw.get("work_rows"), list) else []
    if not work_rows and isinstance(raw.get("items"), list):
        work_rows = raw.get("items")

    raw_lines_value = _first_value(raw, ["raw_text_lines", "ocr_lines", "all_lines"])
    global_text = _to_text_blob(raw_lines_value)

    for row in work_rows:
        if not isinstance(row, dict):
            continue
        medical_fallback = _extract_medical_row_fields(row, global_text=global_text)
        out["work_rows"].append(
            {
                "earth_work": _first_value(row, ["earth_work", "work", "description", "item_name"]),
                "starting_time_or_date": _first_value(row, ["starting_time_or_date", "start", "starting_time", "from"]),
                "closing_time_or_date": _first_value(row, ["closing_time_or_date", "close", "closing_time", "to"]),
                "total_hours": _to_number(_first_value(row, ["total_hours", "hours", "qty", "quantity"])),
                "quantity": _to_number(_first_value(row, ["total_quantity", "quantity", "qty", "quantity"])),
                "rate_text": _first_value(row, ["rate_text", "rate", "rate_note"]),
                "rate_numeric": _to_number(_first_value(row, ["rate_numeric", "rate_per_hour", "unit_price", "rate_value"])),
                "line_amount": _to_number(_first_value(row, ["line_amount", "amount", "total_amount"])),
                "cgst": _to_number(_first_value(row, ["cgst", "cgst_amount", "cgst_value"]) or medical_fallback.get("cgst")),
                "sgst": _to_number(_first_value(row, ["sgst", "sgst_amount", "sgst_value"]) or medical_fallback.get("sgst")),
                "tan": _first_value(row, ["tan", "tan_no"]),
                "mfg_code": _first_value(row, ["mfg_code", "mfg", "manufacturer_code", "mfr"]) or medical_fallback.get("mfg_code"),
                "batch_no": _first_value(row, ["batch_no", "bno", "batch", "batch_number"]) or medical_fallback.get("batch_no"),
                "expiry_date": _first_value(row, ["expiry_date", "expiry", "exp", "exp_date"]) or medical_fallback.get("expiry_date"),
            }
        )

    ledger_entries = raw.get("ledger_entries") if isinstance(raw.get("ledger_entries"), list) else []
    if not ledger_entries and isinstance(raw.get("entries"), list):
        ledger_entries = raw.get("entries")
    if not ledger_entries and isinstance(raw.get("transactions"), list):
        ledger_entries = raw.get("transactions")

    for entry in ledger_entries:
        if not isinstance(entry, dict):
            continue
        out["ledger_entries"].append(
            {
                "entry_date": _first_value(entry, ["entry_date", "date", "txn_date"]),
                "particulars": _first_value(entry, ["particulars", "description", "narration", "party"]),
                "voucher_type": _first_value(entry, ["voucher_type", "vch_type", "type"]),
                "voucher_no": _first_value(entry, ["voucher_no", "vch_no", "voucher_number", "ref_no"]),
                "debit": _to_number(_first_value(entry, ["debit", "dr", "debit_amount"])),
                "credit": _to_number(_first_value(entry, ["credit", "cr", "credit_amount"])),
                "running_balance": _to_number(_first_value(entry, ["running_balance", "balance", "closing_balance"])),
            }
        )

    ledger_summary = raw.get("ledger_summary", {}) if isinstance(raw.get("ledger_summary"), dict) else {}
    out["ledger_summary"]["closing_balance"] = _to_number(
        _first_value(ledger_summary, ["closing_balance", "final_closing_balance"]) or _first_value(raw, ["ledger_closing_balance", "closing_balance"])
    )

    amounts = raw.get("amounts", {}) if isinstance(raw.get("amounts"), dict) else {}
    out["amounts"]["amount_in_words"] = _first_value(amounts, ["amount_in_words", "in_words", "total_in_words"]) or _first_value(raw, ["amount_in_words", "in_words", "total_in_words"])
    out["amounts"]["advance"] = _to_number(_first_value(amounts, ["advance", "advance_amount"]) or _first_value(raw, ["advance", "advance_amount"]))
    out["amounts"]["driver_bata_or_badi"] = _to_number(_first_value(amounts, ["driver_bata_or_badi", "driver_badi", "driver_bata", "driver_bata_badi"]) or _first_value(raw, ["driver_bata_or_badi", "driver_badi", "driver_bata", "driver_bata_badi"]))
    out["amounts"]["balance"] = _to_number(_first_value(amounts, ["balance", "balance_amount"]) or _first_value(raw, ["balance", "balance_amount"]))
    out["amounts"]["total"] = _to_number(_first_value(amounts, ["total", "grand_total", "final_total"]) or _first_value(raw, ["total", "grand_total", "final_total"]))

    po_header = raw.get("po_header", {}) if isinstance(raw.get("po_header"), dict) else {}
    supplier = raw.get("supplier_details", {}) if isinstance(raw.get("supplier_details"), dict) else {}
    po_parties = raw.get("po_parties", {}) if isinstance(raw.get("po_parties"), dict) else {}
    po_totals = raw.get("po_totals", {}) if isinstance(raw.get("po_totals"), dict) else {}
    po_items = raw.get("po_line_items") if isinstance(raw.get("po_line_items"), list) else []

    out["po_header"] = {
        "company_name": _first_value(po_header, ["company_name"]) or _first_value(raw, ["company_name"]),
        "company_address": _first_value(po_header, ["address", "company_address"]) or _first_value(raw, ["company_address", "address"]),
        "company_gstin": _first_value(po_header, ["gstin", "company_gstin"]),
        "company_pan": _first_value(po_header, ["pan", "company_pan"]),
        "company_cin": _first_value(po_header, ["cin", "company_cin"]),
        "company_dl_no": _first_value(po_header, ["dl_no", "company_dl_no"]),
        "company_fssai_no": _first_value(po_header, ["fssai_no", "company_fssai_no"]),
        "po_no": _first_value(po_header, ["po_no", "purchase_order_no"]) or _first_value(raw, ["po_no", "purchase_order_no"]),
        "quotation_ref": _first_value(po_header, ["quotation_ref"]),
        "company_email": _first_value(po_header, ["email", "email_id", "company_email"]),
        "company_msme_no": _first_value(po_header, ["msme_no", "company_msme_no"]),
        "company_tel_no": _first_value(po_header, ["tel_no", "phone", "company_tel_no"]),
    }

    out["supplier_details"] = {
        "supplier_company_name": _first_value(supplier, ["company_name", "supplier_company_name", "name"]),
        "supplier_tel_no": _first_value(supplier, ["tel_no", "phone", "supplier_tel_no"]),
        "supplier_state_code": _first_value(supplier, ["state_code", "supplier_state_code"]),
        "supplier_gstin": _first_value(supplier, ["gstin", "supplier_gstin"]),
        "supplier_pan": _first_value(supplier, ["pan", "supplier_pan"]),
        "supplier_dl_no_1": _first_value(supplier, ["dl_no_1", "supplier_dl_no_1"]),
        "supplier_dl_no_2": _first_value(supplier, ["dl_no_2", "supplier_dl_no_2"]),
    }

    out["po_parties"] = {
        "bill_to_company_name": _first_value(po_parties, ["bill_to_company_name", "bill_to", "buyer_company_name"]),
        "consignee_ship_to": _first_value(po_parties, ["consignee_ship_to", "ship_to"]),
        "order_delivery_date": _first_value(po_parties, ["delivery_date", "order_delivery_date"]),
        "transport_mode": _first_value(po_parties, ["transport_mode"]),
        "transporter_name": _first_value(po_parties, ["transporter_name"]),
        "payment_terms": _first_value(po_parties, ["payment_terms"]),
    }

    normalized_po_items = []
    for item in po_items:
        if not isinstance(item, dict):
            continue
        normalized_po_items.append(
            {
                "sr_no": _first_value(item, ["sr_no", "serial_no"]),
                "material_description": _first_value(item, ["material_description", "description", "item_name"]),
                "mrp": _to_number(_first_value(item, ["mrp"])),
                "pack_size": _first_value(item, ["pack_size"]),
                "unit": _first_value(item, ["unit"]),
                "hsn_code": _first_value(item, ["hsn_code", "hsn"]),
                "line_delivery_date": _first_value(item, ["delivery_date", "line_delivery_date"]),
                "quantity": _to_number(_first_value(item, ["quantity", "qty"])),
                "rate_per_unit": _to_number(_first_value(item, ["rate_per_unit", "rate", "unit_rate"])),
                "line_total": _to_number(_first_value(item, ["total", "line_total"])),
                "discount": _to_number(_first_value(item, ["discount"])),
                "taxable_value": _to_number(_first_value(item, ["taxable", "taxable_value"])),
                "igst_rate": _to_number(_first_value(item, ["igst_rate"])),
                "igst_amount": _to_number(_first_value(item, ["igst_amount"])),
                "cgst_rate": _to_number(_first_value(item, ["cgst_rate"])),
                "cgst_amount": _to_number(_first_value(item, ["cgst_amount"])),
                "sgst_rate": _to_number(_first_value(item, ["sgst_rate"])),
                "sgst_amount": _to_number(_first_value(item, ["sgst_amount"])),
                "line_total_amount": _to_number(_first_value(item, ["total_amount", "line_total_amount"])),
            }
        )
    out["po_line_items"] = normalized_po_items

    out["po_totals"] = {
        "basic_amount": _to_number(_first_value(po_totals, ["basic_amount"])),
        "discount_amount": _to_number(_first_value(po_totals, ["discount_amount"])),
        "gst_amount": _to_number(_first_value(po_totals, ["gst_amount"])),
        "final_order_amount": _to_number(_first_value(po_totals, ["final_order_amount", "order_amount", "grand_total"])),
    }

    notes = _first_value(raw, ["extra_handwritten_notes", "notes", "handwritten_notes"])
    if isinstance(notes, list):
        out["extra_handwritten_notes"] = [str(n).strip() for n in notes if str(n).strip()]
    elif isinstance(notes, str) and notes.strip():
        out["extra_handwritten_notes"] = [notes.strip()]

    raw_lines = _first_value(raw, ["raw_text_lines", "ocr_lines", "all_lines"])
    if isinstance(raw_lines, list):
        out["raw_text_lines"] = [str(line).strip() for line in raw_lines if str(line).strip()]

    raw_lines_conf = _first_value(raw, ["raw_text_with_confidence", "ocr_lines_with_confidence"])
    if isinstance(raw_lines_conf, list):
        sanitized_lines_conf = []
        for item in raw_lines_conf:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            confidence = _to_number(item.get("confidence"))
            if not text:
                continue
            if confidence is not None:
                confidence = max(0.0, min(100.0, float(confidence)))
            sanitized_lines_conf.append({"text": text, "confidence": confidence})
        out["raw_text_with_confidence"] = sanitized_lines_conf

    # Parse, sanitize, AND remap field_confidence keys so app.py column lookups work
    raw_field_conf = _first_value(raw, ["field_confidence", "confidence_by_field"])
    if isinstance(raw_field_conf, dict):
        sanitized = {}
        for key, value in raw_field_conf.items():
            if key is None:
                continue
            conf = _to_number(value)
            if conf is None:
                continue
            sanitized[str(key).strip()] = max(0.0, min(100.0, float(conf)))
        out["field_confidence"] = _remap_field_confidence(sanitized)
    else:
        out["field_confidence"] = {}

    signature = _first_value(raw, ["signature_present", "has_signature", "signed"])
    if isinstance(signature, bool):
        out["signature_present"] = signature
    elif isinstance(signature, str):
        s = signature.strip().lower()
        if s in {"true", "yes", "present", "signed"}:
            out["signature_present"] = True
        elif s in {"false", "no", "absent", "not signed"}:
            out["signature_present"] = False

    low_conf = _first_value(raw, ["low_confidence_fields", "uncertain_fields"])
    if isinstance(low_conf, list):
        sanitized = []
        for item in low_conf:
            if isinstance(item, dict):
                sanitized.append(
                    {
                        "field": str(item.get("field", "")).strip(),
                        "value": str(item.get("value", "")).strip(),
                        "reason": str(item.get("reason", "")).strip(),
                    }
                )
        out["low_confidence_fields"] = sanitized

    return out


def extract_with_groq(image_data_url: str) -> dict:
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing in .env")
    if not GROQ_MODEL_NAME:
        raise ValueError("GROQ_MODEL_NAME is missing in .env")

    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_TOKENS_GROQ,
    )
    content = getattr(response.choices[0].message, "content", None)
    return parse_json_from_text(content)


def extract_with_openrouter(image_data_url: str) -> dict:
    api_key = (OPENROUTER_API_KEY2 or "").strip()
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing in .env")

    model_name = (OPENROUTER_MODEL_NAME or "nvidia/nemotron-nano-12b-v2-vl:free").strip()
    model_name = model_name.replace("🆓", ":free")

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost",
                "X-Title": "InvoiceReader",
            },
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "Return only valid JSON."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT},
                            {"type": "image_url", "image_url": {"url": image_data_url}},
                        ],
                    },
                ],
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS_OPENROUTER,
            },
            timeout=60,
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        if getattr(e, "response", None) is not None and e.response.status_code == 401:
            raise ValueError(
                "OpenRouter returned 401 Unauthorized. "
                "Your OPENROUTER_API_KEY is invalid or deleted. "
                "Create a new key at https://openrouter.ai/keys, update .env, then restart Streamlit."
            ) from e
        error_msg = f"OpenRouter API error with model {model_name}: {str(e)}"
        if hasattr(e.response, "text"):
            error_msg += f"\nResponse: {e.response.text}"
        raise ValueError(error_msg) from e

    try:
        response_json = response.json()
        choices = response_json.get("choices", []) if isinstance(response_json, dict) else []
        message = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        content = message.get("content")
        return parse_json_from_text(content)
    except (KeyError, json.JSONDecodeError, IndexError) as e:
        raise ValueError(f"Failed to parse OpenRouter response: {str(e)}\nResponse: {response.text}") from e


def _as_text_list(value):
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def normalized_result_to_csv_rows(result: dict, source_file: str, page_number: int):
    seller = result.get("seller", {}) if isinstance(result.get("seller"), dict) else {}
    bill = result.get("bill", {}) if isinstance(result.get("bill"), dict) else {}
    amounts = result.get("amounts", {}) if isinstance(result.get("amounts"), dict) else {}
    work_rows = result.get("work_rows") if isinstance(result.get("work_rows"), list) else []
    ledger_entries = result.get("ledger_entries") if isinstance(result.get("ledger_entries"), list) else []
    ledger_summary = result.get("ledger_summary", {}) if isinstance(result.get("ledger_summary"), dict) else {}
    po_header = result.get("po_header", {}) if isinstance(result.get("po_header"), dict) else {}
    supplier = result.get("supplier_details", {}) if isinstance(result.get("supplier_details"), dict) else {}
    po_parties = result.get("po_parties", {}) if isinstance(result.get("po_parties"), dict) else {}
    po_line_items = result.get("po_line_items") if isinstance(result.get("po_line_items"), list) else []
    po_totals = result.get("po_totals", {}) if isinstance(result.get("po_totals"), dict) else {}
    doc_type = result.get("document_type")
    is_ledger_doc = _is_ledger_doc_type(doc_type)
    is_po_doc = _is_po_doc_type(doc_type)
    closing_balance = _to_number(_first_value(ledger_summary, ["closing_balance"]))

    if not work_rows:
        work_rows = [{}]

    extra_notes = " | ".join(_as_text_list(result.get("extra_handwritten_notes")))
    raw_text_lines = " | ".join(_as_text_list(result.get("raw_text_lines")))
    raw_text_with_confidence_json = json.dumps(result.get("raw_text_with_confidence", []), ensure_ascii=False)
    field_confidence_json = json.dumps(result.get("field_confidence", {}), ensure_ascii=False)
    low_conf = result.get("low_confidence_fields", [])
    low_conf_json = json.dumps(low_conf, ensure_ascii=False)

    rows = []

    if is_po_doc:
        if not po_line_items:
            po_line_items = [{}]

        for item in po_line_items:
            item = item if isinstance(item, dict) else {}
            rows.append(
                {
                    "source_file": source_file,
                    "page_number": page_number,
                    "document_type": result.get("document_type"),
                    "company_name": po_header.get("company_name"),
                    "company_address": po_header.get("company_address"),
                    "company_gstin": po_header.get("company_gstin"),
                    "company_pan": po_header.get("company_pan"),
                    "company_cin": po_header.get("company_cin"),
                    "company_dl_no": po_header.get("company_dl_no"),
                    "company_fssai_no": po_header.get("company_fssai_no"),
                    "po_no": po_header.get("po_no"),
                    "quotation_ref": po_header.get("quotation_ref"),
                    "company_email": po_header.get("company_email"),
                    "company_msme_no": po_header.get("company_msme_no"),
                    "company_tel_no": po_header.get("company_tel_no"),
                    "supplier_company_name": supplier.get("supplier_company_name"),
                    "supplier_tel_no": supplier.get("supplier_tel_no"),
                    "supplier_state_code": supplier.get("supplier_state_code"),
                    "supplier_gstin": supplier.get("supplier_gstin"),
                    "supplier_pan": supplier.get("supplier_pan"),
                    "supplier_dl_no_1": supplier.get("supplier_dl_no_1"),
                    "supplier_dl_no_2": supplier.get("supplier_dl_no_2"),
                    "bill_to_company_name": po_parties.get("bill_to_company_name"),
                    "consignee_ship_to": po_parties.get("consignee_ship_to"),
                    "order_delivery_date": po_parties.get("order_delivery_date"),
                    "transport_mode": po_parties.get("transport_mode"),
                    "transporter_name": po_parties.get("transporter_name"),
                    "payment_terms": po_parties.get("payment_terms"),
                    "sr_no": item.get("sr_no"),
                    "material_description": item.get("material_description"),
                    "mrp": item.get("mrp"),
                    "pack_size": item.get("pack_size"),
                    "unit": item.get("unit"),
                    "hsn_code": item.get("hsn_code"),
                    "line_delivery_date": item.get("line_delivery_date"),
                    "quantity": item.get("quantity"),
                    "rate_per_unit": item.get("rate_per_unit"),
                    "line_total": item.get("line_total"),
                    "discount": item.get("discount"),
                    "taxable_value": item.get("taxable_value"),
                    "igst_rate": item.get("igst_rate"),
                    "igst_amount": item.get("igst_amount"),
                    "cgst_rate": item.get("cgst_rate"),
                    "cgst_amount": item.get("cgst_amount"),
                    "sgst_rate": item.get("sgst_rate"),
                    "sgst_amount": item.get("sgst_amount"),
                    "line_total_amount": item.get("line_total_amount"),
                    "basic_amount": po_totals.get("basic_amount"),
                    "discount_amount": po_totals.get("discount_amount"),
                    "gst_amount": po_totals.get("gst_amount"),
                    "final_order_amount": po_totals.get("final_order_amount"),
                    "raw_text_lines": raw_text_lines,
                    "raw_text_with_confidence": raw_text_with_confidence_json,
                    "field_confidence": field_confidence_json,
                    "low_confidence_fields": low_conf_json,
                }
            )
        return rows

    if is_ledger_doc and ledger_entries:
        for entry in ledger_entries:
            entry = entry if isinstance(entry, dict) else {}
            rows.append(
                {
                    "source_file": source_file,
                    "page_number": page_number,
                    "document_type": result.get("document_type"),
                    "seller_name": seller.get("name"),
                    "seller_address": seller.get("address"),
                    "seller_phone_numbers": " | ".join(_as_text_list(seller.get("phone_numbers"))),
                    "seller_gst_or_tax_id": seller.get("gst_or_tax_id"),
                    "customer_name": bill.get("customer_name"),
                    "ledger_entry_date": entry.get("entry_date"),
                    "ledger_particulars": entry.get("particulars"),
                    "ledger_voucher_type": entry.get("voucher_type"),
                    "ledger_voucher_no": entry.get("voucher_no"),
                    "ledger_debit": entry.get("debit"),
                    "ledger_credit": entry.get("credit"),
                    "ledger_running_balance": entry.get("running_balance"),
                    "ledger_closing_balance": None,
                    "extra_handwritten_notes": extra_notes,
                    "signature_present": result.get("signature_present"),
                    "raw_text_lines": raw_text_lines,
                    "raw_text_with_confidence": raw_text_with_confidence_json,
                    "field_confidence": field_confidence_json,
                    "low_confidence_fields": low_conf_json,
                }
            )

        if closing_balance is None:
            for entry in reversed(ledger_entries):
                if not isinstance(entry, dict):
                    continue
                maybe_balance = _to_number(entry.get("running_balance"))
                if maybe_balance is not None:
                    closing_balance = maybe_balance
                    break

        if closing_balance is not None:
            rows.append(
                {
                    "source_file": source_file,
                    "page_number": page_number,
                    "document_type": result.get("document_type"),
                    "seller_name": seller.get("name"),
                    "seller_address": seller.get("address"),
                    "seller_phone_numbers": " | ".join(_as_text_list(seller.get("phone_numbers"))),
                    "seller_gst_or_tax_id": seller.get("gst_or_tax_id"),
                    "customer_name": bill.get("customer_name"),
                    "ledger_entry_date": None,
                    "ledger_particulars": "Closing Balance",
                    "ledger_voucher_type": None,
                    "ledger_voucher_no": None,
                    "ledger_debit": None,
                    "ledger_credit": None,
                    "ledger_running_balance": closing_balance,
                    "ledger_closing_balance": closing_balance,
                    "extra_handwritten_notes": extra_notes,
                    "signature_present": result.get("signature_present"),
                    "raw_text_lines": raw_text_lines,
                    "raw_text_with_confidence": raw_text_with_confidence_json,
                    "field_confidence": field_confidence_json,
                    "low_confidence_fields": low_conf_json,
                }
            )
        return rows

    for row in work_rows:
        row = row if isinstance(row, dict) else {}
        rows.append(
            {
                "source_file": source_file,
                "page_number": page_number,
                "document_type": result.get("document_type"),
                "seller_name": seller.get("name"),
                "seller_address": seller.get("address"),
                "seller_phone_numbers": " | ".join(_as_text_list(seller.get("phone_numbers"))),
                "seller_gst_or_tax_id": seller.get("gst_or_tax_id"),
                "bill_number": bill.get("bill_number"),
                "bill_date": bill.get("date"),
                "customer_name": bill.get("customer_name"),
                "customer_place_or_branch": bill.get("customer_place_or_branch"),
                "customer_code": bill.get("customer_code"),
                "earth_work": row.get("earth_work"),
                "starting_time_or_date": row.get("starting_time_or_date"),
                "closing_time_or_date": row.get("closing_time_or_date"),
                "total_hours": row.get("total_hours"),
                "rate_text": row.get("rate_text"),
                "rate_numeric": row.get("rate_numeric"),
                "line_amount": row.get("line_amount"),
                "cgst": row.get("cgst"),
                "sgst": row.get("sgst"),
                "tan": _first_value(row, ["tan"]) or seller.get("tan"),
                "mfg_code": row.get("mfg_code"),
                "batch_no": row.get("batch_no"),
                "expiry_date": row.get("expiry_date"),
                "ledger_entry_date": None,
                "ledger_particulars": None,
                "ledger_voucher_type": None,
                "ledger_voucher_no": None,
                "ledger_debit": None,
                "ledger_credit": None,
                "ledger_running_balance": None,
                "ledger_closing_balance": None,
                "amount_in_words": amounts.get("amount_in_words"),
                "advance": amounts.get("advance"),
                "driver_bata_or_badi": amounts.get("driver_bata_or_badi"),
                "balance": amounts.get("balance"),
                "total": amounts.get("total"),
                "extra_handwritten_notes": extra_notes,
                "signature_present": result.get("signature_present"),
                "raw_text_lines": raw_text_lines,
                "raw_text_with_confidence": raw_text_with_confidence_json,
                "field_confidence": field_confidence_json,
                "low_confidence_fields": low_conf_json,
            }
        )
    return rows


def write_csv_output(rows, output_path: Path, append: bool = False) -> None:
    ledger_rows = [r for r in rows if _is_ledger_doc_type((r or {}).get("document_type"))]
    bill_rows = [r for r in rows if not _is_ledger_doc_type((r or {}).get("document_type"))]

    if rows and len(ledger_rows) == len(rows):
        fieldnames = LEDGER_CSV_FIELDS
    elif rows and len(bill_rows) == len(rows):
        fieldnames = BILL_CSV_FIELDS
    else:
        fieldnames = []
        for col in BILL_CSV_FIELDS + LEDGER_CSV_FIELDS:
            if col not in fieldnames:
                fieldnames.append(col)
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)

    file_exists = output_path.exists()
    should_append = append and file_exists
    mode = "a" if should_append else "w"

    with output_path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not should_append or output_path.stat().st_size == 0:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract bill details using Groq or OpenRouter")
    parser.add_argument("--provider", choices=["groq", "openrouter"], required=True)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image", help="Path to one bill image or PDF")
    input_group.add_argument("--input-folder", help="Folder containing PDF files")
    parser.add_argument("--output", default="output_invoice.csv", help="Output CSV file path")
    parser.add_argument("--append", action="store_true", help="Append rows to existing output CSV if it exists")
    args = parser.parse_args()

    input_files = []
    if args.input_folder:
        folder_path = Path(args.input_folder)
        if not folder_path.exists() or not folder_path.is_dir():
            raise FileNotFoundError(f"Input folder not found: {folder_path}")

        input_files = sorted(
            [p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"],
            key=lambda p: p.name.lower(),
        )

        if not input_files:
            raise ValueError(f"No PDF files found in folder: {folder_path}")
    else:
        image_path = Path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        input_files = [image_path]

    all_rows = []
    total_pages = 0
    failed_pages = 0

    for input_file in input_files:
        page_payloads = get_page_data_urls(input_file)
        total_pages += len(page_payloads)
        print(f"Processing file: {input_file.name} ({len(page_payloads)} page(s))")

        for page_number, image_data_url in page_payloads:
            try:
                if args.provider == "groq":
                    raw_result = extract_with_groq(image_data_url)
                else:
                    raw_result = extract_with_openrouter(image_data_url)

                result = normalize_to_bill_schema(raw_result)
            except Exception as exc:
                failed_pages += 1
                print(f"Failed: {input_file.name} page {page_number}: {exc}")
                result = deepcopy(BILL_SCHEMA_TEMPLATE)
                result["low_confidence_fields"] = [
                    {
                        "field": "page_processing",
                        "value": f"{input_file.name} page {page_number}",
                        "reason": str(exc),
                    }
                ]

            all_rows.extend(normalized_result_to_csv_rows(result, input_file.name, page_number))

    output_path = Path(args.output)
    if output_path.suffix.lower() != ".csv":
        output_path = output_path.with_suffix(".csv")

    write_csv_output(all_rows, output_path, append=args.append)
    print(f"Processed {len(input_files)} file(s), {total_pages} page(s) total")
    if failed_pages:
        print(f"Warning: {failed_pages} page(s) failed.")
    print(f"Wrote {len(all_rows)} row(s) to CSV: {output_path}")


if __name__ == "__main__":
    main()