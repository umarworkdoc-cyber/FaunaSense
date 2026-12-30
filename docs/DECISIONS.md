# Decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-12-30 | Test with leave-one-dog-out | With 10-20 dogs, one fixed test set would hold only 2-4 dogs |
| 2026-12-30 | Compare fusion with the BEST single system | "Better than at least one" is too easy to pass |
| 2026-12-30 | Main fusion is late fusion (average of the two models) | Simple and suited to little data; fixed before seeing results |
| 2026-12-30 | "Unclear" is not trained as a class | Low confidence gives "insufficient evidence" instead |
| 2026-12-30 | Measure movement between frames always 0.08 s apart | Before, a longer clip had bigger gaps, so clip length changed the score. 0.08 s kept slow and fast in the right order on made-up videos; check it again on the pilot |
| 2026-12-30 | Report results with and without "rest" | Rest is nearly silent, so it can make scores look better than they are |

These are starting proposals. Discuss them with Dr. Najia and change any before gate G3.
