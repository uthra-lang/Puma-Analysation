import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Input Analyzation Dashboard", layout="wide", page_icon="📊")

st.markdown("""
<style>
    .main-header {
        font-size: 2rem; font-weight: 700; color: #1a1a2e;
        padding: 1rem 0; border-bottom: 3px solid #4361ee; margin-bottom: 2rem;
    }
    .upload-card {
        background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 10px;
        padding: 1.2rem; margin-bottom: 1rem;
    }
    .card-title { font-size: 1rem; font-weight: 600; color: #343a40; margin-bottom: 0.5rem; }
    .success-msg { color: #198754; font-size: 0.85rem; }
    .stButton > button {
        background: #4361ee; color: white; font-weight: 600;
        border: none; border-radius: 8px; padding: 0.6rem 2rem;
    }
    .stButton > button:hover { background: #3451d1; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">📊 Input Analyzation Dashboard</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────
# Generic helpers
# ──────────────────────────────────────────────────────────────────────────

def clean_df(df):
    """Force all columns to string, strip, and normalize NaN-like text."""
    df = df.astype(str)
    df = df.replace(['nan', 'None', 'NaT'], '')
    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_file(uploaded_file):
    """Read a single-sheet/first-sheet tabular file (csv or excel) with plain header on row 1."""
    if uploaded_file is None:
        return None
    uploaded_file.seek(0)
    if uploaded_file.name.lower().endswith('.csv'):
        df = pd.read_csv(uploaded_file, dtype=str)
    else:
        df = pd.read_excel(uploaded_file, dtype=str)
    return clean_df(df)


def find_real_header_row(raw_df, max_scan=15, min_fields=5):
    """
    Detects the row index (0-based, within raw_df which has header=None)
    that is most likely the *real* header row: the row with the MOST
    non-blank text cells among the first `max_scan` rows (instead of
    naively taking the first row that merely clears a low bar of
    `min_fields` non-blank cells, which incorrectly matches stray title
    rows like 'AO 04.05.26').
    """
    best_row = 0
    best_count = -1
    limit = min(max_scan, len(raw_df))
    for i in range(limit):
        row_vals = [str(v).strip() for v in raw_df.iloc[i].values
                    if str(v).strip() not in ('', 'nan', 'None')]
        if len(row_vals) > best_count:
            best_count = len(row_vals)
            best_row = i
    if best_count < min_fields:
        return 0
    return best_row


def read_excel_smart(uploaded_file, sheet_name=0, max_scan=15, min_fields=5):
    """
    Reads one sheet, auto-detecting the real header row by picking the row
    (within the first `max_scan` rows) with the most non-blank cells.
    """
    if uploaded_file is None:
        return None
    uploaded_file.seek(0)
    raw = pd.read_excel(uploaded_file, sheet_name=sheet_name, dtype=str, header=None)
    header_row = find_real_header_row(raw, max_scan=max_scan, min_fields=min_fields)
    df = raw.copy()
    df.columns = [str(v).strip() if v is not None else '' for v in df.iloc[header_row].values]
    df = df.iloc[header_row + 1:].reset_index(drop=True)
    return clean_df(df)


def read_excel_all_sheets_smart(uploaded_file, max_scan=15, min_fields=5):
    """Reads ALL sheets, auto-detecting the real header row per sheet."""
    if uploaded_file is None:
        return None
    uploaded_file.seek(0)
    raw_sheets = pd.read_excel(uploaded_file, sheet_name=None, dtype=str, header=None)
    result = {}
    for name, raw in raw_sheets.items():
        header_row = find_real_header_row(raw, max_scan=max_scan, min_fields=min_fields)
        df = raw.copy()
        df.columns = [str(v).strip() if v is not None else '' for v in df.iloc[header_row].values]
        df = df.iloc[header_row + 1:].reset_index(drop=True)
        result[name] = clean_df(df)
    return result


def normalize_col(df, possible_names):
    cols = list(df.columns)
    # exact (case-insensitive, whitespace-insensitive) match first
    for name in possible_names:
        target = str(name).strip().lower()
        for c in cols:
            if str(c).strip().lower() == target:
                return c
    # fallback: substring match
    for name in possible_names:
        target = str(name).strip().lower()
        for c in cols:
            if target in str(c).strip().lower():
                return c
    return None


def find_col(df, *names):
    return normalize_col(df, list(names))


def col_letter_to_index(letter):
    """Convert Excel column letter (e.g. 'BO') to 0-based index."""
    letter = letter.strip().upper()
    result = 0
    for ch in letter:
        result = result * 26 + (ord(ch) - ord('A') + 1)
    return result - 1


def safe_str(val):
    if val is None:
        return ''
    try:
        s = str(val).strip()
        return '' if s in ('nan', 'None', 'NaT', '') else s
    except Exception:
        return ''


DUAL_SIZES = {'S/M', 'L/XL', 'M/L', 'XXS/S', 'XS/S', 'S/S', 'M/S', 'L/S', 'XL/S', 'XXL/S',
              'XXS/L', 'XS/L', 'S/L', 'L/L', 'XL/L', 'XXL/L'}
INVALID_SIZES = {'12-2', '1-12', '10-11', '9-11.5', '12-1.5', '9-1.5'}

FUTURE_LAUNCH_MONTHS = {(2026, 7), (2026, 8), (2026, 9), (2026, 10), (2026, 11), (2026, 12)}
NO_STOCK_YEARS = {2019, 2020, 2021, 2022, 2023, 2024, 2025}


def parse_launch_date(val):
    val = safe_str(val)
    if not val:
        return None
    try:
        dt = pd.to_datetime(val, errors='coerce')
        if pd.isna(dt):
            return None
        return dt
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────────────────
# Main processing pipeline
# ──────────────────────────────────────────────────────────────────────────

def process_files(content_file, ecom_file, inventory_file, lazada_file, shopee_file, zalora_file):
    progress = st.progress(0)
    status = st.empty()

    # ── 1. Content File ───────────────────────────────────────────────────
    status.info("📂 Reading Content File…")
    content_sheets = read_excel_all_sheets_smart(content_file)
    content_df = None
    content_color_col = content_ean_col = None
    for sname, sdf in content_sheets.items():
        color_col = find_col(sdf, 'Color No', 'Color Number', 'ColorNo')
        ean_col = find_col(sdf, 'EAN', 'EAN Code', 'EAN Number')
        if color_col and ean_col:
            content_df = sdf
            content_color_col = color_col
            content_ean_col = ean_col
            break
    if content_df is None:
        raise ValueError("Content File: could not find Color No / EAN columns.")
    progress.progress(12)

    # ── 2. Ecom / Tracking File ───────────────────────────────────────────
    status.info("📂 Reading Ecom File…")
    ecom_sheets = read_excel_all_sheets_smart(ecom_file, max_scan=10, min_fields=5)
    ecom_df = None
    ecom_pim_col = None
    for sname, sdf in ecom_sheets.items():
        pim_col = find_col(sdf, 'PIM Article#', 'PIM Article', 'Article#', 'PIM', 'Style', 'Style No')
        if pim_col:
            ecom_df = sdf
            ecom_pim_col = pim_col
            break
    if ecom_df is None:
        raise ValueError("Ecom File: could not find PIM Article / Article column.")

    ecom_launch_col = find_col(ecom_df, 'Launch Dates', 'Launch Date', 'LaunchDate')
    ecom_lazada_col = find_col(ecom_df, 'LAZADA', 'Lazada')
    ecom_shopee_col = find_col(ecom_df, 'SHOPEE', 'Shopee')
    ecom_zalora_col = find_col(ecom_df, 'ZALORA', 'Zalora')

    # RRP must come specifically from Column BO per spec. The sheet has TWO
    # columns both literally named "PH EC RRP" (one earlier, one at BO), so we
    # resolve by POSITION and then rename that specific column to a unique,
    # internal-only label to avoid pandas treating duplicate-labeled columns
    # as ambiguous (which would return a DataFrame/Series instead of a scalar).
    bo_idx = col_letter_to_index('BO')
    ecom_rrp_col = None
    if bo_idx < len(ecom_df.columns):
        candidate_label = str(ecom_df.columns[bo_idx]).strip()
        if 'rrp' in candidate_label.lower():
            unique_label = '__RRP_BO__'
            new_cols = list(ecom_df.columns)
            new_cols[bo_idx] = unique_label
            ecom_df.columns = new_cols
            ecom_rrp_col = unique_label
    if ecom_rrp_col is None:
        rrp_candidates = [c for c in ecom_df.columns if 'rrp' in str(c).strip().lower()]
        ecom_rrp_col = rrp_candidates[-1] if rrp_candidates else find_col(ecom_df, 'RRP')
    progress.progress(28)

    # ── 3. Inventory File ─────────────────────────────────────────────────
    status.info("📂 Reading Inventory File…")
    inv_df = read_excel_smart(inventory_file, max_scan=10, min_fields=2)
    inv_color_col = find_col(inv_df, 'Color No', 'Color Number', 'ColorNo', 'Row Labels', 'Color')
    inv_qty_col = find_col(inv_df, 'Avail_Qty', 'Sum of Avail_Qty', 'Available Qty', 'Qty', 'Quantity', 'Stock')
    if not inv_color_col or not inv_qty_col:
        raise ValueError("Inventory File: could not find Color No or Avail_Qty columns.")
    progress.progress(40)

    # ── 4. Marketplace SC Reports ─────────────────────────────────────────
    status.info("📂 Reading Marketplace files…")

    def get_ean_set(file, sheet_keywords=None):
        sheets = read_excel_all_sheets_smart(file, max_scan=10, min_fields=3)
        for sname, sdf in sheets.items():
            if sheet_keywords and not any(k.lower() in sname.lower() for k in sheet_keywords):
                continue
            col = find_col(sdf, 'Seller SKU', 'SellerSKU', 'SellerSku', 'SKU', 'EAN')
            if col:
                vals = sdf[col].apply(safe_str)
                vals = vals[vals != '']
                return set(vals)
        # fallback: scan any sheet for a matching column
        for sname, sdf in sheets.items():
            col = find_col(sdf, 'Seller SKU', 'SellerSKU', 'SellerSku', 'SKU', 'EAN')
            if col:
                vals = sdf[col].apply(safe_str)
                vals = vals[vals != '']
                return set(vals)
        return set()

    lazada_eans = get_ean_set(lazada_file, sheet_keywords=['template'])
    shopee_eans = get_ean_set(shopee_file)
    zalora_eans = get_ean_set(zalora_file)
    progress.progress(52)

    # ── 5. Base data from Content File (Color No + EAN, no records skipped) ─
    status.info("⚙️ Building Input Analyzation Sheet…")
    base = content_df[[content_color_col, content_ean_col]].copy()
    base.columns = ['Color No', 'EAN']
    base['Color No'] = base['Color No'].apply(safe_str)
    base['EAN'] = base['EAN'].apply(safe_str)
    base = base[base['EAN'] != ''].reset_index(drop=True)

    # ── 6. Inventory quantity (sum by Color No) ───────────────────────────
    inv_df = inv_df.copy()
    inv_df[inv_color_col] = inv_df[inv_color_col].apply(safe_str)
    inv_df[inv_qty_col] = pd.to_numeric(inv_df[inv_qty_col], errors='coerce').fillna(0)
    inv_qty = inv_df.groupby(inv_color_col)[inv_qty_col].sum().reset_index()
    inv_qty.columns = ['Color No', 'Quantity']
    base = base.merge(inv_qty, on='Color No', how='left')
    base['Quantity'] = base['Quantity'].fillna(0).astype(int)

    # ── 7. Ecom lookups (Launch Date, Lazada, Shopee, Zalora) by PIM Article ─
    ecom_df = ecom_df.copy()
    ecom_df[ecom_pim_col] = ecom_df[ecom_pim_col].apply(safe_str)
    ecom_map = ecom_df.drop_duplicates(subset=[ecom_pim_col]).set_index(ecom_pim_col)

    def zval(color, col):
        if col and color in ecom_map.index:
            return safe_str(ecom_map.at[color, col])
        return ''

    base['Launch Date'] = base['Color No'].apply(lambda c: zval(c, ecom_launch_col))
    base['Lazada'] = base['Color No'].apply(lambda c: zval(c, ecom_lazada_col))
    base['Shopee'] = base['Color No'].apply(lambda c: zval(c, ecom_shopee_col))
    base['Zalora'] = base['Color No'].apply(lambda c: zval(c, ecom_zalora_col))
    progress.progress(62)

    # ── 8. Platform Status: cross-check EAN vs Seller SKU ─────────────────
    # Rule: if EAN matches the SC report -> 'Listed' (regardless of the raw
    # YES/NO/OFF flag). If it does NOT match and the raw flag is NO/OFF,
    # that flag is a deliberate "not listed on this platform" marker and is
    # RETAINED as-is (it must NOT be reclassified by the Launch Date/Stock
    # rules below). Only a YES flag (or a blank) that fails to match
    # continues on to the Launch Date/Stock check.
    def platform_status(ean, ecom_val, ean_set):
        ean = safe_str(ean)
        ev = safe_str(ecom_val)
        in_report = ean in ean_set
        if in_report:
            return 'Listed'
        ev_upper = ev.upper()
        if ev_upper in ('NO', 'OFF'):
            return ev_upper  # retained as final status, bypasses Launch Date/Stock logic
        return ev  # YES or blank -> passed through to classify_status

    base['Lazada Status'] = base.apply(lambda r: platform_status(r['EAN'], r['Lazada'], lazada_eans), axis=1)
    base['Shopee Status'] = base.apply(lambda r: platform_status(r['EAN'], r['Shopee'], shopee_eans), axis=1)
    base['Zalora Status'] = base.apply(lambda r: platform_status(r['EAN'], r['Zalora'], zalora_eans), axis=1)

    # ── 9. Launch Date / Stock validation ──────────────────────────────────
    # 'Listed', 'NO', and 'OFF' are final and pass through untouched.
    # Everything else (YES that didn't match, or blank) funnels through the
    # Launch Date/Stock rules; anything that doesn't hit "Future Launch" or
    # "No Stock Listing" becomes "To List".
    def classify_status(row, col):
        current = safe_str(row[col])
        if current in ('Listed', 'NO', 'OFF'):
            return current

        qty = row['Quantity']
        ld = parse_launch_date(row['Launch Date'])

        if ld is not None:
            ld_year, ld_month = ld.year, ld.month
            if (ld_year, ld_month) in FUTURE_LAUNCH_MONTHS:
                return 'Future Launch'
            if qty == 0 and ld_year in NO_STOCK_YEARS:
                return 'No Stock Listing'
        else:
            if qty == 0:
                return 'No Stock Listing'

        return 'To List'

    base['Lazada Status'] = base.apply(lambda r: classify_status(r, 'Lazada Status'), axis=1)
    base['Shopee Status'] = base.apply(lambda r: classify_status(r, 'Shopee Status'), axis=1)
    base['Zalora Status'] = base.apply(lambda r: classify_status(r, 'Zalora Status'), axis=1)

    cols_order = ['Color No', 'EAN', 'Launch Date', 'Lazada', 'Shopee', 'Zalora',
                  'Quantity', 'Lazada Status', 'Shopee Status', 'Zalora Status']
    analyzation_df = base[cols_order].reset_index(drop=True)
    progress.progress(72)

    # ── 10. Input Sheet: To List EANs (deduplicated) ──────────────────────
    status.info("⚙️ Building Input Sheet…")
    to_list_mask = (
        (analyzation_df['Lazada Status'] == 'To List') |
        (analyzation_df['Shopee Status'] == 'To List') |
        (analyzation_df['Zalora Status'] == 'To List')
    )
    to_list_eans = analyzation_df.loc[to_list_mask, 'EAN'].drop_duplicates()

    input_df = content_df[content_df[content_ean_col].apply(safe_str).isin(to_list_eans)].copy()
    input_df = input_df.drop_duplicates(subset=[content_ean_col]).reset_index(drop=True)
    progress.progress(80)

    # ── 11. Missing Details Validation ─────────────────────────────────────
    status.info("⚙️ Validating Missing Details…")

    title_col = find_col(input_df, 'Regional Display Name (English)', 'Display Name', 'Title')
    desc_col = find_col(input_df, 'Long Description (English)', 'Long Description', 'Description')
    size_col = find_col(input_df, 'Print Size Code (UK)', 'Size Code', 'Size')
    division_col = find_col(input_df, 'Product Division', 'Division')
    color_col_in = find_col(input_df, 'Color No', 'Color Number', 'ColorNo')

    rrp_map = {}
    if ecom_rrp_col:
        for _, row in ecom_df.iterrows():
            key = safe_str(row[ecom_pim_col])
            val = safe_str(row[ecom_rrp_col])
            if key:
                rrp_map[key] = val

    def get_missing(row):
        issues = []
        if title_col and safe_str(row.get(title_col, '')) == '':
            issues.append('Missing : Title')
        if desc_col and safe_str(row.get(desc_col, '')) == '':
            issues.append('Missing : Long Desc')
        if size_col and safe_str(row.get(size_col, '')) in ('', '-'):
            issues.append('Missing : Size')
        color_key = safe_str(row.get(color_col_in, '')) if color_col_in else ''
        rrp = rrp_map.get(color_key, '')
        if safe_str(rrp) == '':
            issues.append('Missing : RRP')
        return issues

    def get_size_status(row):
        size_val = safe_str(row.get(size_col, '')) if size_col else ''
        division = safe_str(row.get(division_col, '')) if division_col else ''
        if size_val in DUAL_SIZES and 'apparel' in division.lower():
            return 'Skipped : Dual Size'
        if size_val in INVALID_SIZES:
            return 'To List, Skipped : Invalid Size'
        return None

    def final_missing(row):
        size_status = get_size_status(row)
        if size_status:
            return size_status
        missing = get_missing(row)
        if missing:
            return ', '.join(missing)
        return 'To List'

    input_df['Missing Details'] = input_df.apply(final_missing, axis=1)
    progress.progress(90)

    # ── 12. Update Analyzation Sheet with Input status ─────────────────────
    status.info("⚙️ Finalizing output…")
    ean_missing_map = dict(zip(
        input_df[content_ean_col].apply(safe_str),
        input_df['Missing Details']
    ))

    def update_platform_status(row, col):
        cur = row[col]
        if cur != 'To List':
            return cur
        ean = safe_str(row['EAN'])
        return ean_missing_map.get(ean, 'To List')

    analyzation_df['Lazada Status'] = analyzation_df.apply(lambda r: update_platform_status(r, 'Lazada Status'), axis=1)
    analyzation_df['Shopee Status'] = analyzation_df.apply(lambda r: update_platform_status(r, 'Shopee Status'), axis=1)
    analyzation_df['Zalora Status'] = analyzation_df.apply(lambda r: update_platform_status(r, 'Zalora Status'), axis=1)
    progress.progress(96)

    # ── 13. Write Excel output ──────────────────────────────────────────────
    output_buf = BytesIO()
    with pd.ExcelWriter(output_buf, engine='openpyxl') as writer:
        analyzation_df.to_excel(writer, sheet_name='Input Analyzation', index=False)
        input_df.to_excel(writer, sheet_name='Input', index=False)

        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        wb = writer.book

        header_font = Font(bold=True, color='FFFFFF', name='Arial', size=10)
        header_fill = PatternFill('solid', start_color='4361EE')
        thin = Side(style='thin', color='D0D0D0')
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        for sheet_name in ['Input Analyzation', 'Input']:
            ws = wb[sheet_name]
            for cell in ws[1]:
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                cell.border = border
            for col in ws.columns:
                max_len = max((len(str(c.value or '')) for c in col), default=10)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 40)
            ws.freeze_panes = 'A2'

    output_buf.seek(0)
    progress.progress(100)
    status.success("✅ Processing complete!")
    return output_buf


# ── UI Layout ─────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="upload-card"><div class="card-title">📄 1. Content File</div>', unsafe_allow_html=True)
    content_file = st.file_uploader("Upload Content File", type=['xlsx', 'xls', 'csv'], key='content', label_visibility='collapsed')
    if content_file:
        st.markdown(f'<span class="success-msg">✓ {content_file.name}</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="upload-card"><div class="card-title">📄 2. Ecom File</div>', unsafe_allow_html=True)
    ecom_file = st.file_uploader("Upload Ecom File", type=['xlsx', 'xls', 'csv'], key='ecom', label_visibility='collapsed')
    if ecom_file:
        st.markdown(f'<span class="success-msg">✓ {ecom_file.name}</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="upload-card"><div class="card-title">📄 3. Inventory File</div>', unsafe_allow_html=True)
    inventory_file = st.file_uploader("Upload Inventory File", type=['xlsx', 'xls', 'csv'], key='inventory', label_visibility='collapsed')
    if inventory_file:
        st.markdown(f'<span class="success-msg">✓ {inventory_file.name}</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="upload-card"><div class="card-title">🛒 4. Lazada SC Report</div>', unsafe_allow_html=True)
    lazada_file = st.file_uploader("Upload Lazada File", type=['xlsx', 'xls', 'csv'], key='lazada', label_visibility='collapsed')
    if lazada_file:
        st.markdown(f'<span class="success-msg">✓ {lazada_file.name}</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="upload-card"><div class="card-title">🛒 5. Shopee SC Report</div>', unsafe_allow_html=True)
    shopee_file = st.file_uploader("Upload Shopee File", type=['xlsx', 'xls', 'csv'], key='shopee', label_visibility='collapsed')
    if shopee_file:
        st.markdown(f'<span class="success-msg">✓ {shopee_file.name}</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="upload-card"><div class="card-title">🛒 6. Zalora SC Report</div>', unsafe_allow_html=True)
    zalora_file = st.file_uploader("Upload Zalora File", type=['xlsx', 'xls', 'csv'], key='zalora', label_visibility='collapsed')
    if zalora_file:
        st.markdown(f'<span class="success-msg">✓ {zalora_file.name}</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.divider()

all_files = [content_file, ecom_file, inventory_file, lazada_file, shopee_file, zalora_file]
file_names = ['Content File', 'Ecom File', 'Inventory File', 'Lazada SC Report', 'Shopee SC Report', 'Zalora SC Report']
missing = [name for f, name in zip(all_files, file_names) if f is None]

col_btn, col_status = st.columns([1, 3])
with col_btn:
    generate = st.button("🚀 Generate Output", use_container_width=True, disabled=bool(missing))

if missing and not generate:
    st.warning(f"⚠️ Please upload: {', '.join(missing)}")

if generate and not missing:
    try:
        output = process_files(content_file, ecom_file, inventory_file, lazada_file, shopee_file, zalora_file)
        fname = f"Input_Analyzation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        st.download_button(
            label="⬇️ Download Output Excel",
            data=output,
            file_name=fname,
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            use_container_width=False
        )
    except Exception as e:
        logger.exception("Processing failed")
        st.error(f"❌ Error during processing: {e}")
