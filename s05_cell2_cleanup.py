# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 5 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# Clean up partial output from the old Cell 2 (v1) before running v2
import os, glob
REV_DIR = '/content/drive/MyDrive/Research/LogOrderAblation/For Journal/revision_R2'
for p in [os.path.join(REV_DIR, 'R2_02_orderfree_baselines.csv'),
          os.path.join(REV_DIR, 'R2_02_orderfree_baselines_summary.csv')]:
    if os.path.exists(p):
        os.remove(p); print("Removed:", p)
n = 0
for p in glob.glob(os.path.join(REV_DIR, 'preds', '*.npz')):
    os.remove(p); n += 1
print(f"Removed {n} per-session prediction files from preds/")
print("Remaining in revision_R2:", sorted(os.listdir(REV_DIR)))
