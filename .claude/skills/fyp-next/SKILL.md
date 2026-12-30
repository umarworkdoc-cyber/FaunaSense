---
name: fyp-next
description: Do the next task on the board, then stop
disable-model-invocation: true
argument-hint: "[task id, optional]"
---

Task requested: $ARGUMENTS (if empty, take the first open task whose gate is PASSED and whose needs are done).
1. Say which task, which agent will do it, and which files will change. Wait for the student to say yes.
2. If the owner is a student (recording, labelling, meetings), do not pretend to do it. Explain exactly what they must do and stop.
3. Use the named subagent.
4. Run python -m pytest -q if any code changed.
5. Show the result, tick the task in tasks/BOARD.md, and stop. Never continue to another task.
