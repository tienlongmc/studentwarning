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

MODEL_LABELS = {'mean': 'Trung bình các mô hình', 'lstm': 'LSTM', 'logistic': 'Logistic Regression', 'rf': 'Random Forest'}


@st.cache_resource(show_spinner='Đang tải mô hình...')
def _load(models_dir, model_name, _mtime):
    return load_next_models(models_dir, model_name)


def _proba_col(choice):
    return 'proba_mean' if choice == 'mean' else f'proba_{choice}'


def render(models_dir, model_name='next'):
    st.title('Cảnh báo học tập kỳ tới')
    st.caption('Dùng các học kỳ sinh viên đã học (1 kỳ hay nhiều kỳ đều được) để dự báo khả năng bị cảnh báo ở học kỳ kế tiếp.')

    meta_path = os.path.join(models_dir, f'{model_name}_meta.joblib')
    if not os.path.exists(meta_path):
        st.warning('Chưa có mô hình dự báo kỳ tới trong thư mục models/. Huấn luyện trước bằng lệnh:')
        st.code('python -m src.train --data data\\long.csv --next-semester --student-id MSSV --semester-col "Học kỳ"', language='powershell')
        return
    try:
        meta, models = _load(models_dir, model_name, os.path.getmtime(meta_path))
    except Exception as e:
        st.error(f'Không tải được mô hình: {e}')
        return

    id_col, sem_col, label_col = meta['id_col'], meta['sem_col'], meta['label_col']
    with st.sidebar:
        st.subheader('Thiết lập dự báo')
        options = ['mean'] + [k for k in MODEL_KEYS if k in models]
        choice = st.selectbox('Mô hình', options, format_func=MODEL_LABELS.get)
        threshold = st.slider('Ngưỡng cảnh báo', 0.05, 0.95, 0.5, 0.05,
                              help='Hạ ngưỡng để bắt được nhiều sinh viên có nguy cơ hơn (recall cao hơn, nhưng nhiều báo nhầm hơn).')
        with st.expander('Thông tin mô hình'):
            st.write('Cột theo kỳ:', meta['seq_cols'])
            st.write('Cột cố định:', meta['static_cols'])
            st.write('Số kỳ tối đa mô hình xét:', meta['max_timesteps'])

    tab_batch, tab_manual = st.tabs(['Dự báo theo file CSV', 'Nhập 1 sinh viên'])

    # ---------- Batch ----------
    with tab_batch:
        st.markdown(f'File dạng **long**: mỗi dòng là 1 sinh viên × 1 học kỳ **đã hoàn thành**. '
                    f'Cần các cột: `{", ".join(required_columns(meta))}`. Cột `{label_col}` (cảnh báo các kỳ đã qua) nên có nếu biết.')
        up = st.file_uploader('Tải lên CSV', type=['csv'], key='next_csv')
        if up is not None:
            df = load_csv(up, label_col=label_col)
            st.dataframe(df.head(), width='stretch')
            try:
                res = predict_next_df(df, meta, models, threshold)
            except Exception as e:
                st.error(f'Không dự báo được: {e}')
                st.stop()
            pcol = _proba_col(choice)
            res['Cảnh báo kỳ tới (dự đoán)'] = (res[pcol] >= threshold).astype(int)
            res = res.sort_values(pcol, ascending=False).reset_index(drop=True)
            res.insert(3, 'Kỳ dự báo', res['Kỳ gần nhất'] + 1 if pd.api.types.is_numeric_dtype(res['Kỳ gần nhất']) else '')

            n_flag = int(res['Cảnh báo kỳ tới (dự đoán)'].sum())
            c1, c2, c3 = st.columns(3)
            c1.metric('Số sinh viên', len(res))
            c2.metric('Có nguy cơ bị cảnh báo', n_flag)
            c3.metric('Tỉ lệ', f'{n_flag / max(len(res), 1):.1%}')

            only_flag = st.checkbox('Chỉ hiện sinh viên có nguy cơ', value=True)
            view = res[res['Cảnh báo kỳ tới (dự đoán)'] == 1] if only_flag else res
            st.dataframe(view, width='stretch',
                         column_config={c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format='%.2f')
                                        for c in res.columns if c.startswith('proba_')})
            st.download_button('Tải kết quả CSV', res.to_csv(index=False).encode('utf-8-sig'), file_name='du_bao_ky_toi.csv')

            by_len = res.groupby('Số kỳ đã học')['Cảnh báo kỳ tới (dự đoán)'].agg(['count', 'sum']).rename(
                columns={'count': 'Số SV', 'sum': 'Có nguy cơ'})
            st.write('Theo số kỳ đã học:')
            st.dataframe(by_len, width='stretch')

            # Backtest: if past labels exist, check how well the model forecast semesters we already know
            if label_col in df.columns and st.checkbox('Đánh giá mô hình trên dữ liệu này (backtest các kỳ đã biết kết quả)'):
                bt = backtest_df(df, meta, models)
                if bt is None:
                    st.info('Không có sinh viên nào học từ 2 kỳ trở lên để đánh giá.')
                else:
                    y, lengths, scores = bt
                    s = np.mean(list(scores.values()), axis=0) if choice == 'mean' else scores[choice]
                    st.json({k: round(float(v), 4) for k, v in evaluate_binary(y, s, threshold).items()})
                    rows = [{'Số kỳ đã học': int(L), 'n': int((lengths == L).sum()),
                             **{k: round(float(v), 3) for k, v in evaluate_binary(y[lengths == L], s[lengths == L], threshold).items()}}
                            for L in np.unique(lengths)]
                    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
                    with tempfile.TemporaryDirectory() as tmp:
                        c1, c2 = st.columns(2)
                        plot_roc(y, s, title='ROC', out_path=os.path.join(tmp, 'roc.png'))
                        c1.image(plt.imread(os.path.join(tmp, 'roc.png')))
                        plot_confusion(y, (s >= threshold).astype(int), out_path=os.path.join(tmp, 'cm.png'))
                        c2.image(plt.imread(os.path.join(tmp, 'cm.png')))

    # ---------- Manual single student ----------
    with tab_manual:
        st.markdown('Nhập thông tin cố định và kết quả **từng học kỳ đã học** của sinh viên.')
        static_vals = {}
        cols = st.columns(3)
        for i, c in enumerate(meta['static_cols']):
            with cols[i % 3]:
                if c in meta['categories']:
                    static_vals[c] = st.selectbox(c, meta['categories'][c], key=f'st_{c}')
                else:
                    static_vals[c] = st.number_input(c, value=0.0, key=f'st_{c}')

        n_sem = st.number_input('Số kỳ đã học', min_value=1, max_value=20, value=2, step=1)
        seq_template = pd.DataFrame({sem_col: list(range(1, int(n_sem) + 1)),
                                     **{c: [None] * int(n_sem) for c in meta['seq_cols']},
                                     label_col: [0] * int(n_sem)})
        edited = st.data_editor(seq_template, width='stretch', hide_index=True, key=f'seq_{int(n_sem)}')

        if st.button('Dự báo kỳ tới', type='primary'):
            if edited[meta['seq_cols']].isna().any().any():
                st.error('Vui lòng nhập đủ số liệu cho tất cả học kỳ.')
            else:
                one = edited.copy()
                one[id_col] = 'SV'
                for c, v in static_vals.items():
                    one[c] = v
                for c in meta['seq_cols']:
                    if c not in meta['categories']:
                        one[c] = pd.to_numeric(one[c].astype(str).str.replace(',', '.'), errors='coerce')
                try:
                    r = predict_next_df(one, meta, models, threshold).iloc[0]
                except Exception as e:
                    st.error(f'Không dự báo được: {e}')
                else:
                    p = float(r[_proba_col(choice)])
                    c1, c2 = st.columns(2)
                    c1.metric(f'Xác suất bị cảnh báo kỳ {int(n_sem) + 1}', f'{p:.1%}')
                    if p >= threshold:
                        c2.error('Có nguy cơ bị cảnh báo: nên được cố vấn học tập liên hệ hỗ trợ.')
                    else:
                        c2.success('Chưa có dấu hiệu nguy cơ.')
                    st.caption(' · '.join(f'{MODEL_LABELS[k]}: {r[f"proba_{k}"]:.1%}' for k in models))
