# Fixes for the proposal

Copy the replacement text into your original document. Read each one first and change the wording to your own.

**1. Section 3.4, hypothesis.** Replace H1 with:
> H1: For the selected canine behavioural-context categories, the audio-video fusion model will achieve a higher macro-F1 score than the better of the two single-modality models, when tested on dogs not used in training.

**2. Section 8.2, testing.** Replace the held-out test set points with:
> Because the dataset is expected to include only 10-20 dogs, a single test set would contain very few animals. The study will therefore use leave-one-dog-out cross-validation: each dog is used once for testing while the models are trained on all the others. Model settings are chosen using the training dogs only. The fusion method and labels are fixed before the final evaluation. Results will include per-dog variation and a 95% interval calculated by resampling whole dogs.

Also change "held-out test set" in 3.4, 8.5 and 11.3 so that it matches.

**3. Section 8.3, add a table row:**
> Shortcut check | All contexts, and again without "rest" | Tests whether silence in rest clips makes the scores look better than they are.

**4. Sections 6.3 and 7.4, unclear.** Add:
> "Unclear" is an annotation outcome, not a trained class. Unclear clips are counted and reported but excluded from training. At prediction time, the system returns "insufficient evidence" when its confidence is below a limit fixed in advance.

**5. Section 2.2, closest earlier work.** Add:
> The closest earlier studies each cover part of this idea. Tran (2025) combined pretrained audio and video encoders to recognise dog social signals in YouTube videos labelled by animal experts. Baek et al. (2026) built CREMD, 923 clips made from online videos, to study how sound and background change the way people label dog emotions; their findings about sound were inconclusive. Yaghoubi and Haselbeck (2026) classified barks from ten dogs into three contexts by combining two forms of the same sound, without video. They tested on two dogs not used in training, and simply joining the two forms scored lower than the better one alone, so an improvement from fusion cannot be assumed.
>
> FaunaSense brings these ideas together in one small study: it combines sound and video, uses observable contexts instead of emotion labels, collects its own recordings with owner permission, and tests on each dog in turn while training only on the others.

The Tran sentence comes from search extracts of the abstract. Open the thesis and check it before submitting. We do not know how Tran split the data, so the text does not claim that testing on unseen dogs is a difference from Tran.

**6. Section 10.1, plan.** Start owner contact in week 1 and record in weeks 4-7. Add:
> Minimum acceptable dataset: 8 dogs and 200 usable clips in three contexts (play, alert, attention-seeking). If this is not reached by week 7, the study continues with three contexts.

**7. Formatting.** Section 05 begins at 5.1 although Section 04 used 3.x, so there is no 4.x. Renumber so section and subsection numbers match. Waller et al. (2013) is in the references but never cited; cite it in 5.1 or remove it. Replace each "[Link]" with the visible address, because links do not work on paper.
