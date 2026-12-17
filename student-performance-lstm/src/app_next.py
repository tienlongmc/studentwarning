"""Streamlit UI for the next-semester warning models (next_*.keras / next_*.joblib / next_meta.joblib)."""
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from data_loader import load_csv
from predict_next import load_next_models, predict_next_df, backtest_df, required_columns, MODEL_KEYS
from utils import evaluate_binary, plot_roc, plot_confusion

MODEL_LABELS = {'mean': 'Trung bình 3 mô hình', 'lstm': 'LSTM', 'logistic': 'Logistic Regression', 'rf': 'Random Forest'}
LEVEL_HIGH, LEVEL_WATCH, LEVEL_LOW = '🔴 Nguy cơ cao', '🟠 Cần theo dõi', '🟢 Thấp'
WATCH_RATIO = 0.6  # "cần theo dõi" = từ 60% ngưỡng đến dưới ngưỡng

CSS = """
<style>
.block-container {padding-top: 2.5rem; max-width: 1200px;}
.sw-hero h1 {font-size: 2.1rem; margin-bottom: .2rem;}
.sw-hero p {color: #6b7280; margin-top: 0;}
.sw-result {border-radius: 12px; padding: 1.1rem 1.3rem; border: 1px solid;}
.sw-result .big {font-size: 2.4rem; font-weight: 700; line-height: 1.1;}
.sw-high  {background: #fef2f2; border-color: #fecaca; color: #991b1b;}
.sw-watch {background: #fffbeb; border-color: #fde68a; color: #92400e;}
.sw-low   {background: #f0fdf4; border-color: #bbf7d0; color: #166534;}
</style>
"""


@st.cache_resource(show_spinner='Đang tải mô hình...')
def _load(models_dir, model_name, _mtime):
    return load_next_models(models_dir, model_name)


def _level(p, threshold):
    if p >= threshold:
        return LEVEL_HIGH
    return LEVEL_WATCH if p >= threshold * WATCH_RATIO else LEVEL_LOW


def _pick_scores(res, choice):
    return res['proba_mean'] if choice == 'mean' else res[f'proba_{choice}']


def _template(meta):
    """Small example CSV users can download and fill in."""
    cols = required_columns(meta) + [meta['label_col']]
    ex = pd.DataFrame([{c: '' for c in cols} for _ in range(3)])
    ex[meta['id_col']] = ['SV001', 'SV001', 'SV002']
    ex[meta['sem_col']] = [1, 2, 1]
    ex[meta['label_col']] = [0, 1, 0]
    return ex


def render(models_dir, model_name='next'):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="sw-hero"><h1>🎓 Cảnh báo học tập kỳ tới</h1>'
                '<p>Dự báo khả năng sinh viên bị cảnh báo ở học kỳ kế tiếp, dựa trên các học kỳ đã học '
                '(1 kỳ hay nhiều kỳ đều được).</p></div>', unsafe_allow_html=True)

    meta_path = os.path.join(models_dir, f'{model_name}_meta.joblib')
    if not os.path.exists(meta_path):
        st.warning('Chưa có mô hình dự báo kỳ tới trong thư mục `models/`. Huấn luyện trước bằng lệnh:')
        st.code('python -m src.train --data data\\long.csv --next-semester --student-id MSSV --semester-col "Học kỳ"', language='powershell')
        return
    try:
        meta, models = _load(models_dir, model_name, os.path.getmtime(meta_path))
    except Exception as e:
        st.error(f'Không tải được mô hình: {e}')
        return

    id_col, sem_col, label_col = meta['id_col'], meta['sem_col'], meta['label_col']

    # ---------- Sidebar ----------
    with st.sidebar:
        st.subheader('⚙️ Thiết lập dự báo')
        options = ['mean'] + [k for k in MODEL_KEYS if k in models]
        choice = st.selectbox('Mô hình', options, format_func=MODEL_LABELS.get)
        threshold = st.slider('Ngưỡng nguy cơ cao', 0.05, 0.95, 0.5, 0.05,
                              help='Xác suất từ ngưỡng này trở lên được xếp "Nguy cơ cao". '
                                   'Hạ ngưỡng để bỏ sót ít sinh viên hơn (đổi lại nhiều báo nhầm hơn).')
        st.caption(f'{LEVEL_HIGH}: ≥ {threshold:.0%}  \n{LEVEL_WATCH}: {threshold * WATCH_RATIO:.0%} – {threshold:.0%}  \n{LEVEL_LOW}: < {threshold * WATCH_RATIO:.0%}')
        with st.expander('ℹ️ Thông tin mô hình'):
            st.markdown('**Cột theo kỳ**  \n' + ', '.join(meta['seq_cols']))
            st.markdown('**Cột cố định**  \n' + (', '.join(meta['static_cols']) or '—'))
            st.markdown(f'**Số kỳ tối đa xét:** {meta["max_timesteps"]}')
        st.divider()
        st.caption('Kết quả dùng để cố vấn học tập ưu tiên hỗ trợ sinh viên, không dùng để xử lý kỷ luật.')

    tab_batch, tab_manual = st.tabs(['📄 Dự báo theo file CSV', '✍️ Nhập 1 sinh viên'])

    # ---------- Batch ----------
    with tab_batch:
        with st.expander('📋 Định dạng file cần tải lên'):
            st.markdown(f'Mỗi dòng là **1 sinh viên × 1 học kỳ đã hoàn thành**. Cột `{label_col}` là cảnh báo của chính kỳ đó '
                        '(nên có; nếu không có thì coi như chưa từng bị cảnh báo).')
            tpl = _template(meta)
            st.dataframe(tpl, hide_index=True, width='stretch')
            st.download_button('⬇️ Tải file mẫu', tpl.to_csv(index=False).encode('utf-8-sig'),
                               file_name='mau_du_lieu.csv', mime='text/csv')

        up = st.file_uploader('Tải lên file CSV', type=['csv'], key='next_csv')
        if up is None:
            st.info('Tải lên file CSV để xem danh sách sinh viên có nguy cơ.', icon='📤')
        else:
            df = load_csv(up, label_col=label_col)
            with st.expander(f'👀 Xem dữ liệu đã tải ({len(df):,} dòng)'):
                st.dataframe(df.head(100), hide_index=True, width='stretch')
            try:
                with st.spinner('Đang dự báo...'):
                    res = predict_next_df(df, meta, models, threshold)
            except Exception as e:
                st.error(f'Không dự báo được: {e}')
                st.stop()

            res['Nguy cơ'] = _pick_scores(res, choice)
            res['Mức độ'] = res['Nguy cơ'].apply(lambda p: _level(p, threshold))
            if pd.api.types.is_numeric_dtype(res['Kỳ gần nhất']):
                res['Kỳ dự báo'] = res['Kỳ gần nhất'] + 1
            res = res.sort_values('Nguy cơ', ascending=False).reset_index(drop=True)
            counts = res['Mức độ'].value_counts()

            c = st.columns(4)
            c[0].metric('👥 Tổng sinh viên', f'{len(res):,}', '100%', delta_color='off', delta_arrow='off', border=True)
            for col, lv in zip(c[1:], (LEVEL_HIGH, LEVEL_WATCH, LEVEL_LOW)):
                n = int(counts.get(lv, 0))
                col.metric(lv, f'{n:,}', f'{n / max(len(res), 1):.1%}', delta_color='off', delta_arrow='off', border=True)

            st.markdown('#### 📋 Danh sách sinh viên')
            f1, f2 = st.columns([3, 2])
            level_filter = f1.segmented_control('Lọc', ['Tất cả', LEVEL_HIGH, LEVEL_WATCH, LEVEL_LOW],
                                                default=LEVEL_HIGH, required=True, label_visibility='collapsed')
            show_all_models = f2.toggle('Hiện xác suất từng mô hình')
            view = res if level_filter in (None, 'Tất cả') else res[res['Mức độ'] == level_filter]

            cols = [id_col, 'Mức độ', 'Nguy cơ', 'Số kỳ đã học'] + (['Kỳ dự báo'] if 'Kỳ dự báo' in res else [])
            cfg = {'Nguy cơ': st.column_config.ProgressColumn('Nguy cơ', min_value=0.0, max_value=1.0, format='percent', width='medium'),
                   'Kỳ dự báo': st.column_config.NumberColumn('Kỳ dự báo', format='HK%d')}
            if show_all_models:
                for k in models:
                    cols.append(f'proba_{k}')
                    cfg[f'proba_{k}'] = st.column_config.NumberColumn(MODEL_LABELS[k], format='percent')
            st.dataframe(view[cols], hide_index=True, width='stretch', height=min(420, 38 + 35 * max(len(view), 1)), column_config=cfg)

            export = res.drop(columns=[c for c in res.columns if c.startswith('proba_') and c != 'proba_mean'])
            st.download_button('⬇️ Tải toàn bộ kết quả (CSV)', export.to_csv(index=False).encode('utf-8-sig'),
                               file_name='du_bao_ky_toi.csv', mime='text/csv', type='primary')

            st.markdown('#### 📊 Theo số kỳ đã học')
            by_len = res.groupby('Số kỳ đã học').agg(**{'Số SV': ('Nguy cơ', 'size'),
                                                         'Nguy cơ cao': ('Mức độ', lambda s: int((s == LEVEL_HIGH).sum()))}).reset_index()
            by_len['Tỉ lệ nguy cơ cao'] = by_len['Nguy cơ cao'] / by_len['Số SV']
            st.dataframe(by_len, hide_index=True, width='stretch', column_config={
                'Số kỳ đã học': st.column_config.NumberColumn(format='%d kỳ'),
                'Tỉ lệ nguy cơ cao': st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format='percent')})

            # Backtest on semesters whose outcome is already known
            if label_col in df.columns:
                st.markdown('#### 🧪 Đánh giá mô hình trên dữ liệu này')
                if st.toggle('Chạy backtest trên các kỳ đã biết kết quả',
                             help='Dùng kỳ 1..t của từng sinh viên để đoán kỳ t+1 đã có nhãn, rồi so với thực tế.'):
                    bt = backtest_df(df, meta, models)
                    if bt is None:
                        st.info('Không có sinh viên nào học từ 2 kỳ trở lên để đánh giá.')
                    else:
                        y, lengths, scores = bt
                        s = np.mean(list(scores.values()), axis=0) if choice == 'mean' else scores[choice]
                        m = evaluate_binary(y, s, threshold)
                        mc = st.columns(5)
                        for col, (k, label) in zip(mc, [('accuracy', 'Accuracy'), ('precision', 'Precision'), ('recall', 'Recall'),
                                                        ('f1', 'F1'), ('roc_auc', 'ROC-AUC')]):
                            col.metric(label, f'{m[k]:.3f}', border=True)
                        rows = [{'Số kỳ đã học': int(L), 'Số mẫu': int((lengths == L).sum()),
                                 **{k: float(v) for k, v in evaluate_binary(y[lengths == L], s[lengths == L], threshold).items()}}
                                for L in np.unique(lengths)]
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch',
                                     column_config={k: st.column_config.NumberColumn(format='%.3f')
                                                    for k in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc')})
                        with tempfile.TemporaryDirectory() as tmp:
                            g1, g2 = st.columns(2)
                            plot_roc(y, s, title='ROC', out_path=os.path.join(tmp, 'roc.png'))
                            g1.image(plt.imread(os.path.join(tmp, 'roc.png')))
                            plot_confusion(y, (s >= threshold).astype(int), out_path=os.path.join(tmp, 'cm.png'))
                            g2.image(plt.imread(os.path.join(tmp, 'cm.png')))

    # ---------- Manual single student ----------
    with tab_manual:
        int_cols = set(meta.get('int_cols', []))
        st_means = dict(zip(meta['static_cols'], meta['static_scaler'].mean_)) if meta['static_scaler'] is not None else {}

        with st.container(border=True):
            st.markdown('**1. Thông tin sinh viên**')
            static_vals = {}
            cols = st.columns(min(4, max(len(meta['static_cols']), 1)))
            for i, c in enumerate(meta['static_cols']):
                with cols[i % len(cols)]:
                    if c in meta['categories']:
                        static_vals[c] = st.selectbox(c, meta['categories'][c], key=f'st_{c}')
                    elif c in int_cols:
                        static_vals[c] = st.number_input(c, value=int(round(st_means.get(c, 0))), step=1, key=f'st_{c}')
                    else:
                        static_vals[c] = st.number_input(c, value=round(float(st_means.get(c, 0)), 2), step=0.25,
                                                         format='%.2f', key=f'st_{c}')

        with st.container(border=True):
            h1, h2 = st.columns([3, 1])
            h1.markdown('**2. Kết quả các học kỳ đã học**')
            n_sem = int(h2.number_input('Số kỳ đã học', min_value=1, max_value=20, value=2, step=1))
            seq_template = pd.DataFrame({sem_col: list(range(1, n_sem + 1)),
                                         **{c: pd.Series([np.nan] * n_sem, dtype='float') for c in meta['seq_cols']},
                                         label_col: [False] * n_sem})
            ed_cfg = {sem_col: st.column_config.NumberColumn(sem_col, disabled=True, format='HK%d'),
                      label_col: st.column_config.CheckboxColumn('Bị cảnh báo kỳ này?')}
            for c in meta['seq_cols']:
                if c in meta['categories']:
                    ed_cfg[c] = st.column_config.SelectboxColumn(c, options=meta['categories'][c], required=True)
                else:
                    ed_cfg[c] = st.column_config.NumberColumn(c, min_value=0, step=1 if c in int_cols else 0.01,
                                                              format='%d' if c in int_cols else '%.2f', required=True)
            st.caption('Bấm vào ô để nhập số liệu từng học kỳ; tick ô cuối nếu sinh viên đã bị cảnh báo ở kỳ đó.')
            edited = st.data_editor(seq_template, hide_index=True, width='stretch', column_config=ed_cfg,
                                    key=f'seq_{n_sem}')

        if st.button('🔮 Dự báo kỳ tới', type='primary', width='stretch'):
            if edited[meta['seq_cols']].isna().any().any():
                st.error('Vui lòng nhập đủ số liệu cho tất cả học kỳ.')
            else:
                one = edited.copy()
                one[label_col] = one[label_col].astype(int)
                one[id_col] = 'SV'
                for c, v in static_vals.items():
                    one[c] = v
                try:
                    r = predict_next_df(one, meta, models, threshold).iloc[0]
                except Exception as e:
                    st.error(f'Không dự báo được: {e}')
                else:
                    p = float(r['proba_mean'] if choice == 'mean' else r[f'proba_{choice}'])
                    lv = _level(p, threshold)
                    css = {LEVEL_HIGH: 'sw-high', LEVEL_WATCH: 'sw-watch', LEVEL_LOW: 'sw-low'}[lv]
                    advice = {LEVEL_HIGH: 'Nên được cố vấn học tập liên hệ và hỗ trợ sớm.',
                              LEVEL_WATCH: 'Nên theo dõi kết quả giữa kỳ của sinh viên.',
                              LEVEL_LOW: 'Chưa có dấu hiệu nguy cơ.'}[lv]
                    st.markdown(f'<div class="sw-result {css}"><div>Xác suất bị cảnh báo ở <b>HK{n_sem + 1}</b></div>'
                                f'<div class="big">{p:.1%}</div><div><b>{lv}</b>: {advice}</div></div>', unsafe_allow_html=True)
                    st.caption(' · '.join(f'{MODEL_LABELS[k]}: {r[f"proba_{k}"]:.1%}' for k in models))
