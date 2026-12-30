# Recording guide

**Before:** signed consent, dog code (D01), place code (L01), phone charged, horizontal video, 1080p is enough.
**During:** stay 2-4 metres away and keep the phone still. Record normal life for 2-5 minutes; clips are cut later. Never provoke, scare, isolate or withhold food. Stop if the dog moves away, growls, hides or the owner asks. Only record owned dogs whose owner is present; do not approach stray dogs.
**After:** copy the original file to `data/raw/` as `D01_S01_01.mp4`, keep a second copy on a private Drive or USB, and add rows to `clips.csv` the same day.

## clips.csv columns
| Column | Example | Meaning |
|---|---|---|
| clip_id | C0001 | Never reused |
| dog_id | D01 | Never a name |
| session_id | D01S01 | One visit |
| source_file | D01_S01_01.mp4 | File in data/raw |
| start_s, end_s | 12.5, 18.0 | Seconds inside that file |
| context | play | First student's label, or the agreed label |
| context_2 | play | Second student's own label |
| location_id | L01 | Place code |
| recorded_on | 2027-01-20 | Date |
| device | phoneA | Which phone |
| consent_ref | CF01 | Number on the signed form |
| quality | good | good, fair or poor |
| notes | barking at gate | No names |

Example row: `C0001,D01,D01S01,D01_S01_01.mp4,12.5,18.0,play,play,L01,2027-01-20,phoneA,CF01,good,`

Then run `python -m faunasense cut`. If you change a time in `clips.csv` later, run `cut` and `features` again; `cut` redoes only the changed clips. Cutting also removes the phone's location data from the clip.
