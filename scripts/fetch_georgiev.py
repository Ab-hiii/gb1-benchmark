"""
Build data/georgiev_params.csv - the 19 Georgiev physicochemical parameters
for each of the 20 amino acids.

Provenance, so nobody has to wonder whether these numbers were invented:

  Georgiev 2009, "Interpretable numerical descriptors of amino acid space",
  J Comput Biol, doi:10.1089/cmb.2008.0173 - 19 principal components of
  AAindex. Transcribed by ProFET (Ofer & Linial 2015,
  doi:10.1093/bioinformatics/btv345), and taken here from the copy in
  Wittmann et al.'s MLDE repository, which is the same table their paper
  used:
  https://raw.githubusercontent.com/fhalab/MLDE/master/code/encode/georgiev_params.py

The downloaded file is parsed as data - each dict literal through
ast.literal_eval - and never imported or executed.

usage: python scripts/fetch_georgiev.py
"""
import ast
import csv
import re
import urllib.request

URL = ("https://raw.githubusercontent.com/fhalab/MLDE/master/"
       "code/encode/georgiev_params.py")
OUT = "data/georgiev_params.csv"
AAS = "ACDEFGHIKLMNPQRSTVWY"


def main():
    print(f"fetching {URL}")
    with urllib.request.urlopen(URL, timeout=60) as r:
        src = r.read().decode("utf-8")

    params = {}
    for m in re.finditer(r"^gg_(\d+)\s*=\s*(\{[^}]*\})", src, re.M):
        params[int(m.group(1))] = ast.literal_eval(m.group(2))

    assert len(params) == 19, f"expected 19 components, parsed {len(params)}"
    for i, d in params.items():
        assert set(d) == set(AAS), f"gg_{i} does not cover all 20 amino acids"
        assert all(isinstance(v, (int, float)) for v in d.values()), \
            f"gg_{i} holds a non-numeric value"

    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["aa"] + [f"gg{i}" for i in range(1, 20)])
        for aa in AAS:
            w.writerow([aa] + [params[i][aa] for i in range(1, 20)])

    print(f"wrote {OUT}: 20 amino acids x 19 parameters")


if __name__ == "__main__":
    main()
