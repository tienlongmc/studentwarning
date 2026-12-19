"""Generate SYNTHETIC long-format student data to try the next-semester pipeline.

The data is fake (random students), only for demo/testing. Do not use it for real warnings.

  python -m src.make_demo_data            -> data/demo_long.csv (training) + data/demo_current.csv (to predict)
"""
import os
import argparse
import numpy as np
import pandas as pd


def make_demo(n_students=1500, max_semesters=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(n_students):
        n_sem = int(rng.integers(1, max_semesters + 1))
        ability = rng.normal(0, 1)          # latent ability
        trend = rng.normal(0, 0.15)         # improving / declining over time
        static = {
            'MSSV': f'SV{sid:05d}',
            'Năm sinh': int(rng.integers(2000, 2007)),
            'Giới tính': str(rng.choice(['Nam', 'Nữ'])),
            'Điểm đầu vào': round(float(20 + 3 * ability + rng.normal(0, 1.5)), 2),
            'Hoàn cảnh gia đình (0-Nghèo,1-Trung lưu,2-Khá giả)': int(rng.integers(0, 3)),
        }
        for k in range(1, n_sem + 1):
            a = ability + trend * k + rng.normal(0, 0.5)
            gpa10 = float(np.clip(6.5 + 1.3 * a, 0, 10))
            registered = int(rng.integers(14, 25))
            failed = int(np.clip(rng.poisson(max(0.1, 2 - 1.2 * a)), 0, 8))
            rows.append({
                **static,
                'Học kỳ': k,
                'Điểm TB (hệ 10)': round(gpa10, 2),
                'Điểm TB (hệ 4)': round(gpa10 * 0.4, 2),
                'Tín chỉ đăng ký': registered,
                'Tín chỉ rớt': min(registered, failed * 3),
                'Số môn rớt': failed,
                'Cảnh báo học tập (0/1)': int(gpa10 < 5 or failed >= 4),
            })
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='data')
    ap.add_argument('--students', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    df = make_demo(a.students, seed=a.seed)
    long_path = os.path.join(a.out_dir, 'demo_long.csv')
    df.to_csv(long_path, index=False, encoding='utf-8-sig')

    # "Current students": a different set of fake students, all semesters they have completed so far
    cur = make_demo(300, seed=a.seed + 1)
    cur['MSSV'] = cur['MSSV'].str.replace('SV', 'HV', regex=False)
    cur_path = os.path.join(a.out_dir, 'demo_current.csv')
    cur.to_csv(cur_path, index=False, encoding='utf-8-sig')

    print(f'Saved {len(df)} rows ({df["MSSV"].nunique()} students) -> {long_path}')
    print(f'Saved {len(cur)} rows ({cur["MSSV"].nunique()} students) -> {cur_path}')
