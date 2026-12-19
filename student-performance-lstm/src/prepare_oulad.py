"""Turn the REAL Open University Learning Analytics Dataset (OULAD) into the long format used by
the next-period pipeline.

OULAD: 32,593 enrolments of 28,785 students in 7 modules (2013-2014), with daily clicks on the
online learning platform (VLE), assessment scores, and withdrawals. Licence CC BY 4.0.
Download: https://archive.ics.uci.edu/dataset/349 (unzip into data/raw/oulad/).

Each enrolment (student x module x presentation) is cut into 4-week periods ("Giai đoạn").
One row per (enrolment, period). Warning label of a period = 1 when, during that period, the
student
  - withdrew from the module, or
  - had an average assessment score < 40 (OU pass mark), or
  - missed an assessment that was due (not submitted).
The model then forecasts the warning of the NEXT period from all periods seen so far, exactly
like "next-semester warning" in the university setting.

Time-based split (no future data in training):
  train = presentations 2013B, 2013J, 2014B   ->  data/oulad_train.csv
  test  = presentation  2014J                 ->  data/oulad_test.csv

  python -m src.prepare_oulad --raw data/raw/oulad --out data
"""
import os
import argparse
import numpy as np
import pandas as pd

PERIOD_DAYS = 28
ID, PERIOD, LABEL = 'Mã ghi danh', 'Giai đoạn', 'Cảnh báo (0/1)'
TEST_PRESENTATIONS = ('2014J',)

STATIC_RENAME = {
    'code_module': 'Mã môn',
    'gender': 'Giới tính',
    'region': 'Khu vực',
    'highest_education': 'Trình độ học vấn',
    'imd_band': 'Chỉ số thiếu thốn khu vực (IMD)',
    'age_band': 'Nhóm tuổi',
    'num_of_prev_attempts': 'Số lần học lại',
    'studied_credits': 'Số tín chỉ đăng ký',
    'disability': 'Khuyết tật',
}


def _period(day):
    """Day offset from module start -> period number (days before the start count as period 1)."""
    return (np.maximum(day, 0) // PERIOD_DAYS + 1).astype(int)


def build_oulad(raw_dir):
    info = pd.read_csv(os.path.join(raw_dir, 'studentInfo.csv'), na_values='?')
    reg = pd.read_csv(os.path.join(raw_dir, 'studentRegistration.csv'), na_values='?')
    courses = pd.read_csv(os.path.join(raw_dir, 'courses.csv'), na_values='?')
    assess = pd.read_csv(os.path.join(raw_dir, 'assessments.csv'), na_values='?')
    s_assess = pd.read_csv(os.path.join(raw_dir, 'studentAssessment.csv'), na_values='?')
    keys = ['code_module', 'code_presentation', 'id_student']

    # ---- skeleton: every enrolment x every period until it ends (module end or withdrawal)
    enr = info.merge(reg, on=keys, how='left').merge(courses, on=['code_module', 'code_presentation'])
    enr['n_periods'] = np.ceil(enr['module_presentation_length'] / PERIOD_DAYS).astype(int)
    withdrew = enr['date_unregistration'].notna() & (enr['date_unregistration'] >= 0)
    enr['withdraw_period'] = np.where(withdrew, _period(enr['date_unregistration'].fillna(0)), 0)
    # students who unregistered before the start never studied -> drop them
    enr = enr[~(enr['date_unregistration'] < 0)]
    last = np.where(enr['withdraw_period'] > 0, np.minimum(enr['withdraw_period'], enr['n_periods']), enr['n_periods'])
    enr = enr.assign(last_period=last)
    sk = enr.loc[enr.index.repeat(enr['last_period'])].copy()
    sk[PERIOD] = sk.groupby(keys).cumcount() + 1

    # ---- VLE clicks (453 MB file: read only the needed columns)
    print('Reading studentVle.csv (large, ~1 min)...')
    vle = pd.read_csv(os.path.join(raw_dir, 'studentVle.csv'),
                      usecols=['code_module', 'code_presentation', 'id_student', 'date', 'sum_click'],
                      dtype={'code_module': 'category', 'code_presentation': 'category',
                             'id_student': 'int32', 'date': 'int16', 'sum_click': 'int32'})
    vle[PERIOD] = _period(vle['date'].to_numpy())
    daily = vle.groupby(keys + ['date', PERIOD], observed=True)['sum_click'].sum().reset_index()
    clicks = daily.groupby(keys + [PERIOD], observed=True).agg(
        clicks=('sum_click', 'sum'), active_days=('date', 'nunique')).reset_index()
    for c in ('code_module', 'code_presentation'):
        clicks[c] = clicks[c].astype(str)
    del vle, daily

    # ---- assessments: submitted (score, late) and missed (due in period, not submitted)
    a = assess[assess['assessment_type'] != 'Exam'].dropna(subset=['date'])
    sa = s_assess.merge(a, on='id_assessment')
    sa[PERIOD] = _period(sa['date'].to_numpy())  # period of the DUE date
    sa['late'] = (sa['date_submitted'] > sa['date']).astype(int)
    subm = sa.groupby(keys + [PERIOD]).agg(
        n_submitted=('id_assessment', 'count'), score=('score', 'mean'), n_late=('late', 'sum')).reset_index()

    due = a.assign(**{PERIOD: _period(a['date'].to_numpy())})
    due = sk[keys + [PERIOD]].merge(due[['code_module', 'code_presentation', 'id_assessment', PERIOD]],
                                    on=['code_module', 'code_presentation', PERIOD])
    done = s_assess[['id_assessment', 'id_student']].assign(done=1)
    due = due.merge(done, on=['id_assessment', 'id_student'], how='left')
    missed = (due.assign(missed=due['done'].isna().astype(int))
              .groupby(keys + [PERIOD])['missed'].sum().reset_index(name='n_missed'))

    df = (sk.merge(clicks, on=keys + [PERIOD], how='left')
            .merge(subm, on=keys + [PERIOD], how='left')
            .merge(missed, on=keys + [PERIOD], how='left'))
    for c in ('clicks', 'active_days', 'n_submitted', 'n_late', 'n_missed'):
        df[c] = df[c].fillna(0).astype(int)

    df = df.sort_values(keys + [PERIOD])
    g = df.groupby(keys)
    # cumulative average score so far (carried forward; 0 + "no submission yet" count if none)
    df['cum_score'] = (g['score'].transform(lambda s: s.expanding().mean().ffill())).fillna(0).round(1)
    df['cum_submitted'] = g['n_submitted'].cumsum()

    withdrew_now = (df['withdraw_period'] == df[PERIOD]).astype(int)
    low_score = (df['score'] < 40).astype(int)
    df[LABEL] = ((withdrew_now + low_score + (df['n_missed'] > 0)) > 0).astype(int)

    df[ID] = df['id_student'].astype(str) + '_' + df['code_module'] + '_' + df['code_presentation']
    out = df.rename(columns={
        **STATIC_RENAME,
        'clicks': 'Số lượt click', 'active_days': 'Số ngày hoạt động',
        'n_submitted': 'Số bài nộp', 'score': 'Điểm TB bài nộp', 'n_late': 'Số bài nộp trễ',
        'n_missed': 'Số bài bỏ nộp', 'cum_score': 'Điểm TB tích lũy', 'cum_submitted': 'Số bài đã nộp (tích lũy)',
    })
    out['Điểm TB bài nộp'] = out['Điểm TB bài nộp'].fillna(0).round(1)
    out['Chỉ số thiếu thốn khu vực (IMD)'] = out['Chỉ số thiếu thốn khu vực (IMD)'].fillna('Unknown')
    cols = [ID, PERIOD, *STATIC_RENAME.values(),
            'Số lượt click', 'Số ngày hoạt động', 'Số bài nộp', 'Điểm TB bài nộp', 'Số bài nộp trễ',
            'Số bài bỏ nộp', 'Điểm TB tích lũy', 'Số bài đã nộp (tích lũy)', LABEL]
    return out[cols + ['code_presentation']].reset_index(drop=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='data/raw/oulad')
    ap.add_argument('--out', default='data')
    a = ap.parse_args()
    df = build_oulad(a.raw)
    is_test = df['code_presentation'].isin(TEST_PRESENTATIONS)
    os.makedirs(a.out, exist_ok=True)
    for name, part in (('oulad_train.csv', df[~is_test]), ('oulad_test.csv', df[is_test])):
        p = os.path.join(a.out, name)
        part.drop(columns='code_presentation').to_csv(p, index=False, encoding='utf-8-sig')
        print(f'{p}: {len(part)} rows, {part[ID].nunique()} enrolments, warning rate {part[LABEL].mean():.3f}')
