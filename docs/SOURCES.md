# Sources

"Checked" says how much was really read on 2026-12-30. Open the full source before citing it.

## Closest earlier work
| Source | What it did | Why it matters | Checked |
|---|---|---|---|
| Tran, A. T. (2025), JAIST master's thesis, [full text](https://dspace02.jaist.ac.jp/dspace/bitstream/10119/20033/5/paper.pdf) | Audio (AST) + video (S3D) fusion for dog emotions, small set of online videos | **Closest to our idea.** We must explain the difference | Abstract only |
| Yaghoubi & Haselbeck (2026), [arXiv 2608.02104](https://arxiv.org/pdf/2608.02104) | Fused two audio forms; dogs: 693 clips, 10 dogs, 3 contexts; 71.5% macro-F1 on 2 unseen dogs | Shows random splits give inflated scores | Machine summary of the paper |
| Abzaliev et al. (2024), [arXiv 2404.18739](https://arxiv.org/pdf/2404.18739v1.pdf) | Speech model (Wav2Vec2) on barks from 74 dogs, 14 contexts | Audio context baseline; very unbalanced contexts | Search extract |
| "Automatic Classification of Context in Induced Barking" (2015), [PDF](https://rcs.cic.ipn.mx/2015_100/Automatic%20Classification%20of%20Context%20in%20Induced%20Barking.pdf) | 7 bark contexts, 6,614 barks | Leave-one-dog-out scores fell to about 0.20-0.57 per context | Search extract; check the table |
| Kim & Moon (2022), [MDPI](https://www.mdpi.com/2076-3417/12/6/3199/xml) | Camera + wearable sensor, 7 behaviours | Fusion helped, but not with sound | Search extract |
| Hantke et al. (2018), [PDF](https://opus.bibliothek.uni-augsburg.de/opus4/files/45056/45056.pdf) | Context and emotion of dog barks (EmoDog) | Labels similar to ours | Search extract |

**What to expect:** on unseen dogs, honest scores are often much lower than published random-split scores. With 5 contexts, guessing gives about 0.20 accuracy. A modest score with a fair test is a good project.

## Free data
| Data | Use | Licence | Limits |
|---|---|---|---|
| Your own recordings | Main dataset | Owner consent | The only synchronised data with our labels |
| [Dog-Pose](https://docs.ultralytics.com/datasets/pose/dog-pose), 8,476 images, 24 points, about 337 MB | Train the pose model | Ultralytics code is AGPL-3.0; check the image terms | Photos, not videos |
| [DogSpeak](https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset), 77,202 bark sequences, 156 dogs, about 3.8 GB | Optional audio practice | CC BY-NC-SA 4.0: non-commercial, credit, same licence | No context labels, no video |
| [DogBark raw](https://archive.org/details/dog-barks-raw), Yin & McCowan (2004) | Optional: test the audio branch on real contexts | Check the page before use | Audio only; page not opened yet |

Do not download YouTube clips as training data without checking the platform rules and asking Dr. Najia.

## Free tools
| Tool | Used for |
|---|---|
| Python, librosa, OpenCV, scikit-learn | Laptop pipeline |
| imageio-ffmpeg | Cutting video; brings its own ffmpeg |
| Google Colab or Kaggle | Free GPU with changing limits; only for the pose model |
| AST `MIT/ast-finetuned-audioset-10-10-0.4593` | Optional pretrained audio features; check its licence on Hugging Face |
| Streamlit | App |
| GitHub Free | Private code, automatic tests |
