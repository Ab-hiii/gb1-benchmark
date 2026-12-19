import sys
import pandas as pd

# usage: python check_gb1.py data/gb1_raw.csv

path = sys.argv[1] if len(sys.argv) > 1 else 'data/gb1_raw.csv'

df = pd.read_csv(path)
print("rows:", df.shape[0], "cols:", list(df.columns))

WT_SEQ = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
SITES = [38, 39, 40, 53]  # 0-based indices for positions 39,40,41,54

df['variant'] = df['protein'].apply(lambda s: ''.join(s[i] for i in SITES))

wt_code = ''.join(WT_SEQ[i] for i in SITES)
print("WT code:", wt_code)

wt_row = df[df['variant'] == wt_code]
print("WT fitness:", wt_row['label'].values)

print("Global max:", df['label'].max())
print("Variant at max:", df.loc[df['label'].idxmax(), 'variant'])

print("Fraction exactly zero:", (df['label'] == 0).mean())

print("Unique variants:", df['variant'].nunique(), "of", len(df), "rows")

# save the clean oracle: just variant code + fitness
oracle = df[['variant', 'label']].rename(columns={'label': 'fitness'})
oracle = oracle.drop_duplicates(subset='variant')
oracle.to_csv('outputs/gb1_oracle.csv', index=False)
print("saved outputs/gb1_oracle.csv with", len(oracle), "rows")