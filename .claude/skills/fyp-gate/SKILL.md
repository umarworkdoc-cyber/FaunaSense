---
name: fyp-gate
description: Pass a gate after checking its conditions
disable-model-invocation: true
argument-hint: "[G0-G7]"
---

Gate: $ARGUMENTS
1. Read its conditions in docs/GATES.md. Check yourself everything a file or command can prove.
2. For conditions only people can confirm (supervisor approval, consent), ask the student directly.
3. For G3, G5 and G7, run the reviewer subagent first. Any MUST FIX item blocks the gate.
4. If anything is missing, list it and leave the gate closed.
5. If all is met, ask the student 'Pass this gate?'. Only after yes, change its line to 'PASSED <date> by <student name>'.
