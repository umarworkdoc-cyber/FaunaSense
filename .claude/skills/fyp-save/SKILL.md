---
name: fyp-save
description: Save work to GitHub safely
disable-model-invocation: true
argument-hint: "[short description]"
---

Description: $ARGUMENTS
1. Run python -m pytest -q. If it fails, stop and explain.
2. Show git status and list the files that would be saved. Stop if any video, sound or consent file appears.
3. If on main, create a branch named task/<short-name>.
4. Ask before committing, before pushing, and before opening a pull request with gh pr create.
5. The other student reviews and merges. Never merge for them.
