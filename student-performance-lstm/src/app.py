
# --- REFACTORED APP.PY ---
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os
import tempfile
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from data_loader import load_csv, prepare_sequences_for_prediction
from utils import evaluate_binary, plot_roc, plot_precision_recall, plot_confusion, plot_training_history

st.set_page_config(page_title='Cảnh báo học tập', page_icon='🎓', layout='wide')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
models_dir = os.path.join(BASE_DIR, "models")

mode = st.sidebar.radio('Chế độ', ['Dự báo cảnh báo kỳ tới', 'Mô hình cũ (cùng học kỳ)'])
if mode == 'Dự báo cảnh báo kỳ tới':
    from app_next import render as render_next
    render_next(models_dir)
    st.stop()

st.title('Student Performance Prediction - LSTM + Baselines')

# --- Model selection ---
available_models = []
exclude_files = {'encoders.joblib', 'scaler.joblib', 'metadata.joblib', 'metadata.json'}
if os.path.exists(models_dir):
    raw = [f for f in os.listdir(models_dir) if not f.startswith('.')]
    available_models = [
        f for f in raw
        if f.endswith(('.keras', '.h5', '.hdf5', '.joblib')) and f not in exclude_files and not f.startswith(('next_', 'oulad_'))
    ]
if not available_models:
    st.warning('No models found in models/. Please train or add model files.')
model_choice = st.selectbox('Choose model', available_models) if available_models else None
# Load exactly the model file the user selected
model_path = os.path.join(models_dir, model_choice) if model_choice else None


def _first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


# train.py saves scaler.joblib; keep scaler.pkl for backward compatibility
scaler_path = _first_existing(os.path.join(models_dir, 'scaler.joblib'), os.path.join(models_dir, 'scaler.pkl'))
encoders_path = os.path.join(models_dir, 'encoders.joblib')
if scaler_path is None:
    st.warning('Scaler (models/scaler.joblib) not found: a scaler fitted on the uploaded data will be used, predictions may be inaccurate.')


def load_scaler():
    return joblib.load(scaler_path) if scaler_path else None


def load_encoders():
    return joblib.load(encoders_path) if os.path.exists(encoders_path) else None


def detect_model_type(filename):
    name = os.path.basename(filename).lower()
    if name.endswith(('.keras', '.h5', '.hdf5')):
        return 'lstm'
    if 'rf' in name or 'forest' in name:
        return 'rf'
    return 'logistic'


def predict_scores(path, model_type, X):
    if model_type == 'lstm':
        return load_model(path).predict(X).ravel()
    model = joblib.load(path)
    Xf = X.reshape(X.shape[0], -1)
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(Xf)[:, 1]
    return model.predict(Xf).astype(float)


# --- Metadata loading ---
metadata = None
meta_path_joblib = os.path.join(models_dir, 'metadata.joblib')
meta_path_json = os.path.join(models_dir, 'metadata.json')
if os.path.exists(meta_path_joblib):
    try:
        metadata = joblib.load(meta_path_joblib)
    except Exception:
        metadata = None
elif os.path.exists(meta_path_json):
    try:
        metadata = pd.read_json(meta_path_json).to_dict()
    except Exception:
        metadata = None

# --- CSV column detection ---
detected_csv_columns = None
csv_found = None
try:
    cwd = os.getcwd()
    possible = [os.path.join(cwd, 'data'), os.path.join(cwd, '..', 'data'), os.path.join(cwd, '..', '..', 'data')]
    for d in possible:
        if os.path.exists(d) and os.path.isdir(d):
            for f in os.listdir(d):
                if f.lower().endswith('.csv'):
                    csv_found = os.path.join(d, f)
                    break
        if csv_found:
            break
    if csv_found:
        detected_csv_columns = list(pd.read_csv(csv_found, nrows=0).columns)
except Exception:
    detected_csv_columns = None

st.markdown('---')
st.header('1. Upload CSV for batch prediction')
uploaded_file = st.file_uploader('Upload CSV', type=['csv'])

if uploaded_file is not None:
    df = load_csv(uploaded_file)
    st.write('Preview:')
    st.dataframe(df.head())

    # Optional long format settings
    student_id = st.text_input('Student ID column (optional)', value='')
    semester_col = st.text_input('Semester column (optional)', value='')
    feature_cols = st.text_input('Comma-separated per-semester feature columns when using long format (optional)', value='')
    label_col = st.text_input('Label column (optional)', value='Cảnh báo học tập (0/1)')

    if st.button('Predict'):
        try:
            # copy: prepare_sequences_for_prediction label-encodes categorical columns in place
            X, scaler, encoders = prepare_sequences_for_prediction(df.copy(), scaler=load_scaler(), encoders=load_encoders(), metadata=metadata)
        except Exception as e:
            st.error(f'Failed to prepare input: {e}')
            st.stop()

        if not model_choice:
            st.warning('No model selected. Please train or move a model file into the models directory.')
            st.stop()
        if not os.path.exists(model_path):
            st.error(f'Model {model_path} not found. Please ensure models are trained and saved in the models directory.')
            st.stop()
        try:
            y_scores = predict_scores(model_path, detect_model_type(model_choice), X)
        except Exception as e:
            st.error(f'Failed to load or predict with the selected model: {e}')
            st.stop()

        preds = (y_scores >= 0.5).astype(int)
        res_df = df.copy()
        res_df['prediction_proba'] = y_scores
        res_df['prediction'] = preds
        st.write('Predictions:')
        st.dataframe(res_df.head(50))

        # If label column present, compute metrics
        if label_col and label_col in df.columns:
            y_true = df[label_col].astype(int).values
            metrics = evaluate_binary(y_true, y_scores)
            st.write('Metrics:')
            st.json(metrics)
            st.write('ROC curve:')
            # Plots go to a temp dir instead of tmp_*.png in the working directory
            with tempfile.TemporaryDirectory() as tmpdir:
                roc_p = os.path.join(tmpdir, 'roc.png')
                pr_p = os.path.join(tmpdir, 'pr.png')
                cm_p = os.path.join(tmpdir, 'cm.png')
                plot_roc(y_true, y_scores, title='ROC', out_path=roc_p)
                st.image(plt.imread(roc_p))
                plot_precision_recall(y_true, y_scores, title='PR', out_path=pr_p)
                st.image(plt.imread(pr_p))
                plot_confusion(y_true, preds, out_path=cm_p)
                st.image(plt.imread(cm_p))

        # Allow download
        csv_buf = res_df.to_csv(index=False).encode('utf-8')
        st.download_button('Download predictions CSV', csv_buf, file_name='predictions.csv')
        # Display training history if available
        try:
            history_log = os.path.join(BASE_DIR, 'outputs', 'training.log')
            if os.path.exists(history_log):
                plots = plot_training_history(history_log, out_dir=os.path.join(BASE_DIR, 'outputs'))
                for k, p in plots.items():
                    img = plt.imread(p)
                    st.image(img, caption=f'Training {k}')
        except Exception as e:
            st.warning(f'Could not load training history: {e}')
        # Display selected model metadata if present
        if os.path.exists(meta_path_json):
            try:
                mdf = pd.read_json(meta_path_json)
                st.write('Model metadata:')
                st.json(mdf.to_dict())
            except Exception:
                st.write('Could not load metadata JSON')

st.markdown('---')
st.header('2. Manual single-student input')
with st.expander('Enter a single student (manual)'):
    # Build form fields from metadata or CSV columns
    base_vals = {}
    seq_prefix = 'Điểm TB HK'
    seq_input = ''
    seq_cols = []
    # Always add 'Giới tính' selectbox
    gender_options = ['Nam', 'Nữ', 'Khác']
    gender_value = st.selectbox('Giới tính', gender_options)
    base_vals['Giới tính'] = gender_value
    # Always add 'Xếp loại học lực' selectbox
    # Try to get valid options from encoder or metadata
    xeploai_options = None
    # Try encoder first
    try:
        if os.path.exists(encoders_path):
            xeploai_encoders = joblib.load(encoders_path)
            if 'Xếp loại học lực' in xeploai_encoders and hasattr(xeploai_encoders['Xếp loại học lực'], 'classes_'):
                xeploai_options = list(xeploai_encoders['Xếp loại học lực'].classes_)
    except Exception:
        xeploai_options = None
    # Try metadata
    if xeploai_options is None and metadata and 'xeploai_options' in metadata:
        xeploai_options = metadata['xeploai_options']
    # Fallback default
    if xeploai_options is None:
        xeploai_options = ['Xuất sắc', 'Giỏi', 'Khá', 'Trung bình', 'Yếu', 'Kém']
    xeploai_value = st.selectbox('Xếp loại học lực', xeploai_options)
    base_vals['Xếp loại học lực'] = xeploai_value
    if metadata and 'base_cols' in metadata:
        st.write('Detected model metadata. Fill values for these fields:')
        for c in metadata['base_cols']:
            if c not in ['Giới tính', 'Xếp loại học lực']:
                base_vals[c] = st.text_input(f'{c}', value='')
        seq_cols = metadata.get('seq_cols', []) or []
        if seq_cols:
            st.write(f'Nhập điểm từng học kỳ (dấu phẩy):')
            seq_input = st.text_input('Per-semester values (comma-separated)', value='')
    elif detected_csv_columns:
        st.write('Detected CSV columns from data folder. Please fill all fields:')
        for c in detected_csv_columns:
            if c not in ['Giới tính', 'Xếp loại học lực']:
                base_vals[c] = st.text_input(f'{c}', value='')
        seq_prefix = st.text_input('Per-semester feature prefix', value='Điểm TB HK')
        seq_input = st.text_input('Per-semester values (comma-separated)', value='')
    else:
        st.write('No metadata or CSV columns found. Provide column names and values.')
        base_cols_input = st.text_input('Base columns (comma-separated names)', value='')
        if base_cols_input:
            for c in [x.strip() for x in base_cols_input.split(',') if x.strip()]:
                if c not in ['Giới tính', 'Xếp loại học lực']:
                    base_vals[c] = st.text_input(f'{c}', value='')
        seq_prefix = st.text_input('Per-semester feature prefix', value='Điểm TB HK')
        seq_input = st.text_input('Per-semester values (comma-separated)', value='')

    alg_choice = st.selectbox('Algorithm', ['auto', 'lstm', 'rf', 'logistic'])

    submit_manual = st.button('Predict single student')
    if submit_manual:
        # Require all fields
        if (metadata and 'base_cols' in metadata) or detected_csv_columns:
            missing = [k for k, v in base_vals.items() if str(v).strip() == '']
            if missing:
                st.error(f'Missing values for fields: {missing}. Please fill all fields before predicting.')
                st.stop()
        row = {}
        for k, v in base_vals.items():
            try:
                row[k] = float(str(v).replace(',', '.')) if v != '' else np.nan
            except Exception:
                row[k] = v
        seq_vals = [s.strip() for s in seq_input.split(',')] if seq_input else []
        if seq_cols:
            for i, col in enumerate(seq_cols):
                if i < len(seq_vals) and seq_vals[i] != '':
                    try:
                        row[col] = float(seq_vals[i].replace(',', '.'))
                    except Exception:
                        row[col] = seq_vals[i]
                else:
                    row[col] = np.nan
        elif seq_input:
            for i, v in enumerate(seq_vals):
                colname = f"{seq_prefix}_{i+1}"
                try:
                    row[colname] = float(v.replace(',', '.'))
                except Exception:
                    row[colname] = v
        manual_df = pd.DataFrame([row])
        st.write('Constructed input:')
        st.dataframe(manual_df)

        # Predict
        # A specific algorithm uses its default model file; 'auto' uses the model chosen at the top
        default_files = {'lstm': ['lstm_model.keras', 'lstm_model.h5'], 'rf': ['rf_model.joblib'], 'logistic': ['logistic_model.joblib']}
        if alg_choice == 'auto':
            manual_model_path = model_path
        else:
            manual_model_path = _first_existing(*[os.path.join(models_dir, f) for f in default_files[alg_choice]])
        if not manual_model_path or not os.path.exists(manual_model_path):
            st.error('No model file found for this algorithm. Choose a model from the models directory to run predictions.')
        else:
            try:
                X_manual, scaler_used, encoders_used = prepare_sequences_for_prediction(manual_df, scaler=load_scaler(), encoders=load_encoders(), metadata=metadata)
            except Exception as e:
                st.error(f'Failed to prepare input for prediction: {e}')
                X_manual = None
            if X_manual is not None:
                try:
                    y_scores = predict_scores(manual_model_path, detect_model_type(manual_model_path), X_manual)
                    pred = int((y_scores[0] >= 0.5))
                    st.write('Prediction probability:', float(y_scores[0]))
                    st.write('Predicted class:', pred)
                except Exception as e:
                    st.error(f'Prediction failed: {e}')
