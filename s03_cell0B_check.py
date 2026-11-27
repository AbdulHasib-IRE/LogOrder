# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 3 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 0B-CHECK — Explain the raw-template-string mismatch, then save only if
# it is purely a CSV write/read artefact. Uses variables still in memory from 0B.
# ================================================================================
import io, os
import pandas as pd

try:
    raw_dict, old_raw, full, tr, checks
except NameError:
    raise SystemExit("Variables from Cell 0B are gone (runtime restarted). Re-run Cell 0B first.")

new_s = raw_dict['template_str'].fillna('').astype(str).values
old_s = old_raw['template_str'].fillna('').astype(str).values
diff_idx = [i for i in range(len(new_s)) if new_s[i] != old_s[i]]
print("="*90)
print(f"STEP 1: {len(diff_idx)} of {len(new_s)} template strings differ (IDs identical: "
      f"{(raw_dict['template_id'].values == old_raw['template_id'].values).all()})")
print("="*90)
for i in diff_idx[:15]:
    print(f"  id={raw_dict['template_id'].iloc[i]}")
    print(f"     rebuilt : {new_s[i]!r}"[:220])
    print(f"     saved   : {old_s[i]!r}"[:220])

# ---------------- STEP 2: round-trip the rebuilt dict through CSV exactly as journal Cell 5 saved it ----------------
buf = io.StringIO()
raw_dict.to_csv(buf, index=False)
buf.seek(0)
rt = pd.read_csv(buf)
rt_s = rt['template_str'].fillna('').astype(str).values
roundtrip_identical = ((rt['template_id'].values == old_raw['template_id'].values).all()
                       and all(rt_s[i] == old_s[i] for i in range(len(old_s))))
print()
print("="*90)
print(f"STEP 2: rebuilt dict after the same CSV write/read == saved file: {roundtrip_identical}")
print("="*90)

# ---------------- STEP 3: save only if the mismatch is purely the CSV artefact ----------------
other_checks_pass = all(v for k, v in checks.items() if not k.startswith('raw template dict'))
print(f"All other Cell 0B gates passed: {other_checks_pass}")
if roundtrip_identical and other_checks_pass:
    full.to_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_full.pkl'))
    tr.to_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_train.pkl'))
    print("\nMismatch is a CSV write/read artefact only -- saved bgl_sessions_full.pkl and bgl_sessions_train.pkl")
else:
    print("\nSTOP: mismatch is NOT explained by the CSV round trip -- nothing saved. Paste this output back.")
