# Start here

## 1. Install once
You need [Python 3.10-3.13](https://www.python.org/downloads/) (tick "Add Python to PATH"), [Git](https://git-scm.com/downloads), [GitHub CLI](https://cli.github.com/) and Claude Code. Everything else is free; Claude Code uses the limits of your Claude plan.

Unzip the folder somewhere simple, such as `C:\faunasense`, and open a terminal inside it.

**Windows (PowerShell)**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -e .
```
If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

**Mac or Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
```

## 2. Test it
```
python -m pytest -q
python -m faunasense demo
streamlit run app/streamlit_app.py
```
The demo uses **fake** clips. It proves the code works; its scores mean nothing.

## 3. Connect GitHub (Umer does this once)
```
git init -b main
git add .
git status
```
Look at the list. There must be no videos, sounds or signed forms. Then:
```
git commit -m "FaunaSense starting point"
gh auth login
gh repo create faunasense --private --source . --push
```
Add Shahzaib on GitHub: repository > Settings > Collaborators. He then runs `gh repo clone <your-username>/faunasense` and does steps 1 and 2.

## 4. Start Claude Code
Always activate the environment first (the `Activate` line above), then:
```
claude
```
Accept the trust question, then type `/fyp-status`.

## 5. Your controls
| Type this | What happens |
|---|---|
| `/fyp-status` | Where are we? Changes nothing |
| `/fyp-next` | Does one task, then stops |
| `/fyp-next T11` | Does that task |
| `/fyp-research dog pose in video` | Finds and checks sources |
| `/fyp-data` | Checks recordings and labels |
| `/fyp-experiment does pose beat basic video?` | One experiment, explained |
| `/fyp-review` | Independent critic looks for mistakes |
| `/fyp-gate G1` | Opens the next phase, only if the conditions are met |
| `/fyp-save add pilot data table` | Saves to GitHub, asking at each step |
| `/fyp-viva` | Practice examiner |

Press **Esc** to stop Claude at any moment.

## 6. How it fits together
```
You choose  ->  /fyp-next  ->  one agent works  ->  you check  ->  /fyp-save
                                                          |
                                  phase done?  ->  /fyp-gate  ->  next phase
```
| Agent | Job | Can edit files? |
|---|---|---|
| researcher | Papers, datasets, licences | Yes |
| data-steward | Checks clips, labels, balance | No |
| ml-engineer | Code and tests | Yes |
| experimenter | Runs and explains experiments | Yes |
| reviewer | Finds mistakes | No |
| writer | Report and viva text | Yes |

Claude asks before commits, pushes, installs, and changes to gates, labels or main settings. A guard blocks access to consent forms, changes to raw recordings, and saving videos to GitHub.

## 7. A normal working day
1. `git pull` on main, activate the environment, run `claude`
2. `/fyp-status`, then `/fyp-next`
3. Read what changed. Ask "explain this simply" until you could teach it
4. `/fyp-save`. Your partner reviews and merges on GitHub

**With new recordings:** copy videos to `data/raw`, fill `data/metadata/clips.csv`, then run
```
python -m faunasense check --table-only
python -m faunasense cut
python -m faunasense features
python -m faunasense evaluate
```
Videos are not on GitHub, so share them with each other by private Drive or USB.

## 8. What only you can do
Supervisor approval, consent, recording dogs, labelling, and understanding the work well enough to defend it. Also ask Dr. Najia what the university allows for AI help, and follow it.

## 9. If something breaks
| Problem | Fix |
|---|---|
| `python` or `faunasense` not found | Activate the environment again |
| `/fyp-...` commands missing | Start `claude` inside the project folder, then restart it |
| "Hook error" about python | Activate the environment before starting `claude` |
| Clip files not found | Run `python -m faunasense cut` |
| Anything else | Paste the error into Claude Code |

**First three things today:** steps 1 and 2, send `docs/PROPOSAL_FIXES.md` changes to Dr. Najia, and write a list of every dog owner you know.
