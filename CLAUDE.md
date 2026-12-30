# FaunaSense

Final year project, The Islamia University of Bahawalpur. Students: Muhammad Umer and Shahzaib Ajmal Abbasi. Supervisor: Prof. Dr. Najia Saher.
Question: does combining a dog's sound and movement estimate its situation (play, alert, attention, food, rest) better than the best single signal, on dogs the model never saw?

## How to work here
- The students are in control. Do one task from `tasks/BOARD.md`, show the result, then stop.
- Read `docs/GATES.md` before starting a task. Never start a task whose gate is not marked PASSED. Only `/fyp-gate`, typed by a student, may pass a gate.
- Reply in simple English. Explain any new term in one line.
- Free tools only. Ask before adding a library, a dataset or a large download.
- Record every real decision in `docs/DECISIONS.md`: date, choice, reason.

## Commands
- `python -m pytest -q` runs the tests
- `python -m faunasense demo` tests the full pipeline on fake clips
- `python -m faunasense check | cut | agreement | features | evaluate | train`
- `streamlit run app/streamlit_app.py` opens the app

## Rules that protect the research
1. Test only on dogs that were not in training. Never split clips at random.
2. Never invent a number, a source, a label or a clip. Every number in the report comes from a saved `runs/<id>/results.md`.
3. Results in `runs/demo` come from fake data and never go in the report.
4. `primary_fusion`, the labels and `abstain_below` in `configs/default.yaml` are fixed before the final evaluation. Do not pick whichever scores best afterwards.
5. Report bad results as they are. "Fusion did not win" is a valid finding.
6. Labels come from people. Claude may point out suspicious labels but never fills or changes `context` or `context_2`.
7. The system estimates context. Never write that it translates barks, reads emotions or diagnoses.

## Privacy
- Videos, sounds and consent forms never go to GitHub. `data/raw` is read-only, and `data/consent` must not be opened.
- Use dog codes (D01) and place codes (L01). No owner names, phone numbers or addresses in any file.

## Map
`configs/` settings, `src/faunasense/` code, `app/` demo, `data/metadata/clips.csv` clip table, `docs/` research documents, `tasks/BOARD.md` plan.
