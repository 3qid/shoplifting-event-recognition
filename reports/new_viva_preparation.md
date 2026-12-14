# Viva Preparation — Current Implementation

This document replaces the stale Phase 9 viva notes for oral preparation. It follows the **current frozen temporal-model project**, not the historical LinearSVC baseline.

Evidence note: this is a proposed division of **viva explanation responsibilities only**. It does **not** claim that any named student implemented a particular component. The written report and documentation are separate project deliverables and are **not** assigned to Haitham, Hamdan, or Mohammed Talha.

## Team Responsibilities and Individual Viva Preparation

### Team members and final assigned topics

| Student | Final assigned topic | Difficulty | Approximate oral time |
|---|---|---|---:|
| **Hamdan** | Project introduction, problem, CCTV dataset, classes and labels, basic pipeline, train/validation/testing concepts, simple metrics, overall limitations, and a small technical slice: 32-frame sampling and ResNet-50 feature idea | **Easy** | 5–6 minutes |
| **Haitham** | Video processing, feature extraction, temporal model architecture, training methodology, augmentation, and validation threshold selection | **Hard** | 7–8 minutes |
| **Mohammed Talha** | Model comparison, evaluation method, final held-out results, error analysis, v2 repeated group-CV experiments, application inference, and limitations | **Hard** | 7–8 minutes |

### Shared-project summary — all three students must know

- The project is a binary **Pattern Recognition / Classification** task on CCTV clips.
- The two classes are **Normal** and **Shoplifting**.
- The local dataset contains **794 videos**, **363 Normal** and **431 Shoplifting**, from **268 source groups**.
- The locked split is **562 train / 114 validation / 118 test** videos, with **193 / 40 / 35 groups** respectively. Whole source groups never cross splits.
- The selected model is `r50_32_gru_aug`. It uses **32 uniformly sampled frames**, a frozen ImageNet-pretrained **ResNet-50** producing **2048-dimensional** per-frame features, then a **bidirectional GRU** with **gated attention pooling**.
- The validation-selected decision threshold is **0.735**.
- Validation accuracy was **0.850877**, but the single final held-out test accuracy was **0.720339**. The **85% objective was not met**.
- The final test had **33 errors out of 118 videos**: **21 false positives** and **12 false negatives**.
- Group-aware CV for the selected feature/model family averaged about **0.726 accuracy**, showing that the clean validation result was optimistic.
- The v2 experiments use repeated group-CV, not a new held-out test. The v2 best pipeline `E1b` has mean nested-CV accuracy **0.699254** and macro F1 **0.691560**.
- Older documents mention a LinearSVC baseline with test accuracy `0.7373`. That belongs to the **historical baseline**, not the current selected temporal model. Do not mix the two sets of results.
- The model is a research classifier only. It must not be used for surveillance, accusation, or automated decisions about people.

### Comparison of expected difficulty

| Student | Difficulty | Reason |
|---|---|---|
| **Hamdan** | **Easy** | Explains concrete, visible facts: the problem, dataset, two classes, pipeline stages, basic definitions, and headline limitations. His only technical slice is the simple idea of sampling frames and extracting features, without GRU mathematics or detailed experiment design. |
| **Haitham** | **Hard** | Must explain implementation-specific details: decoding, frame sampling, normalisation, ResNet-50 embeddings, temporal model internals, training settings, augmentation, and threshold selection. |
| **Mohammed Talha** | **Hard** | Must explain selection logic, validation versus CV versus held-out testing, metric interpretation, final error analysis, nested v2 CV, and inference behaviour. This requires careful statistical reasoning. |

Hamdan's material is simpler, but it is still academically meaningful and bounded. His presentation time is close enough to the other two to keep the team balanced.

---

### Team responsibility table

| Student name | Assigned topic | Exact concepts they must understand | Relevant source files | Expected difficulty | Approximate oral presentation time | Likely examiner questions | Key points they must be able to explain |
|---|---|---|---|---|---|---|---|
| **Hamdan** | Introduction, problem, dataset, labels, basic workflow, simple concepts and limitations; small technical slice on frame sampling and features | Problem definition; **Normal** vs **Shoplifting**; video-level folder labels; source groups; 794 videos; 562/114/118 split; difference between a raw **video** and extracted **features**; basic pipeline: video → frames → features → classifier → label; **Pattern Recognition**, **Training**, **Validation**, **Testing**, **Accuracy**, **Recall**; main limitations and ethical boundary; 32 sampled frames and ResNet-50 at a high level | `README.md`; `src/config.py`; `data/processed/splits.json`; `data/processed/splits.csv`; `src/accuracy_runner.py` (`decode_uniform_frames`); `app.py`; `results/final_test_metrics.json`; `CCTV_Submission/reports/split_report.md`; `CCTV_Submission/reports/final_test_report.md` | **Easy** | 5–6 min | What problem does the project solve? What is the purpose of the CCTV dataset? What are the two classes? What is Pattern Recognition? How is a video different from its features? What is the pipeline? What are training, validation and testing? What do accuracy and recall mean? What are the limitations? | The project predicts a **video-level label**, not exact event times. The dataset provides examples for learning visual patterns. Labels come from source folders and are not frame-level annotations. Groups are kept in one split. The current result is below the target, so the system is not deployable. |
| **Haitham** | Video processing, feature extraction, temporal architecture, training methodology and threshold selection | OpenCV decoding; evenly spaced frame indices; BGR→RGB; `Resize(256)` + `CenterCrop(224)`; ImageNet mean/std normalisation; ResNet-50 with identity head; **2048-d** embeddings for **32 frames**; NPZ feature cache fields; projection layer; **bidirectional GRU**, hidden width **256**, **1 layer**, dropout **0.3**; gated attention pooling; 2-class linear head; class-weighted **CrossEntropyLoss** with label smoothing **0.05**; AdamW `lr=0.001`, `weight_decay=0.0001`, cosine annealing, early stopping patience **10**, seed **42**; feature noise **0.02**, frame dropout **0.1**, temporal shift **1**, mixup **0.1**; validation-only threshold search over `0.05–0.95`, selected **0.735** | `src/accuracy_runner.py`; `src/temporal_model.py`; `src/config.py`; `results/selected_model.json`; `results/experiments.csv`; `results/features/`; `results/models/r50_32_gru_aug.pt`; `README.md` | **Hard** | 7–8 min | How are 32 frames chosen? What preprocessing is applied? Why ResNet-50 and 2048 dimensions? What is stored in the NPZ file? How does the GRU use frame order? Why bidirectional GRU and gated attention? What do the dropout and augmentation settings do? How is the threshold chosen without using the test set? How does this differ from the old ResNet-18/LinearSVC baseline? | Features are extracted once with a frozen backbone, then the temporal model learns over the sequence. The GRU models order; attention aggregates important frames. The selected model is `r50_32_gru_aug`. Augmentation is applied to features to reduce overfitting. The threshold was chosen only from validation predictions. |
| **Mohammed Talha** | Model comparison, evaluation, final results, error analysis, v2 repeated group-CV and application inference | Validation-only selection from `results/experiments.csv`; top validation candidates; group-aware 5-fold CV on train+validation; clean validation versus CV versus held-out test; confusion matrix; accuracy, balanced accuracy, macro precision/recall/F1, ROC-AUC, FPR/FNR, group-balanced error; final metrics and per-class results; high-confidence errors and mixed-label groups; v2 protocol: 5 folds × 3 repeats, frozen folds, inner folds for threshold/temperature and epoch selection; `E1b` result; difference between CV and a held-out test; Streamlit inference path; softmax output versus calibrated probability; historical baseline distinction | `results/experiments.csv`; `results/selected_model.json`; `results/final_test_metrics.json`; `results/final_test_lock.json`; `results/final_test_predictions.csv`; `results/final_error_analysis.csv`; `results/figures/final_confusion_matrix.png`; `experiments/v2/results/best_pipeline.json`; `experiments/v2/results/metrics_E1b.json`; `experiments/v2/results/folds.csv`; `src/v2/threshold.py`; `src/v2/report.py`; `src/v2/inference.py`; `app.py`; `CCTV_Submission/reports/final_test_report.md` | **Hard** | 7–8 min | Why was `r50_32_gru_aug` selected? Why is 85.09% validation not the final result? Interpret the final confusion matrix. What do FPR and FNR mean here? What did error analysis find? Why is the test split spent? What does v2 change? Why is v2 not a new held-out test? What does the app actually show? Can we call the score a probability or evidence of theft? | Model selection never used the test set. Final test accuracy was **0.720339**, with **21 FP** and **12 FN**, so the target failed. CV was a better estimate than clean validation. v2 uses repeated group-CV only. The app performs local inference and does not retrain or tune. Outputs are not proof, calibrated probabilities, or legal evidence. |

---

### Individual revision checklists

#### Hamdan — Easy checklist

- [ ] State the problem in one sentence: classify CCTV videos as **Normal** or **Shoplifting**.
- [ ] Know the dataset source, the local counts, and the fact that labels are video-level folder labels.
- [ ] Explain the difference between a raw **video** and extracted **features**.
- [ ] Draw the pipeline verbally: **Video → Frames → Features → Model → Label**.
- [ ] Explain **Training**, **Validation**, and **Testing** in simple terms.
- [ ] Know the definitions of **Accuracy** and **Recall**.
- [ ] Know the split counts: **562 / 114 / 118**.
- [ ] Know that whole recording groups stay in one split.
- [ ] Mention that the selected model samples **32 frames** and uses **ResNet-50** features at a high level.
- [ ] State the headline final result: **0.720339** accuracy; the target was not met.
- [ ] State the main limitations: small dataset, noisy labels, high false-positive rate, one camera/source, no deployment use.
- [ ] Do not present the old LinearSVC `0.7373` as the current result.

#### Haitham — Hard checklist

- [ ] Reconstruct the full extraction path: decode, evenly spaced indices, RGB conversion, resize/crop, normalisation, ResNet-50, 2048-d features.
- [ ] Know why features are cached in compressed NPZ files and what metadata is stored.
- [ ] Explain the temporal model: projection → bidirectional GRU → gated attention → linear classifier.
- [ ] Know the exact selected configuration: hidden **256**, **1 layer**, dropout **0.3**, best epoch **10**.
- [ ] Explain the loss, optimiser, scheduler, early stopping and class weighting.
- [ ] Explain each augmentation: noise, frame dropout, temporal shift and mixup.
- [ ] Explain validation-only threshold search and the selected threshold **0.735**.
- [ ] Distinguish extraction, validation training, CV and final evaluation.
- [ ] Be ready to contrast this with the historical ResNet-18 mean/std + LinearSVC baseline.
- [ ] Mention the limitation of uniform sampling: short events may be missed between sampled frames.

#### Mohammed Talha — Hard checklist

- [ ] Know why `r50_32_gru_aug` was selected and that selection used validation only.
- [ ] Be able to read the final confusion matrix: **TN=33, FP=21, FN=12, TP=52**.
- [ ] Calculate or explain accuracy, recall, FPR and FNR from that matrix.
- [ ] Explain the validation-to-test drop: **0.850877 → 0.720339**, about **13.05 percentage points**.
- [ ] Explain why CV around **0.726** was closer to the final test than clean validation.
- [ ] Summarise error analysis: 21 false positives, 12 false negatives, 24/33 errors with confidence ≥ 0.9, mixed-label groups 26/64 errors.
- [ ] Explain the v2 nested protocol and why it produces CV estimates, not a fresh held-out test.
- [ ] Know the v2 best pipeline: `E1b`, transform `diff`, threshold about `0.523`, mean nested accuracy **0.699254**, macro F1 **0.691560**.
- [ ] Explain the app inference path and the difference between a softmax score and calibrated probability.
- [ ] State the ethical boundary: no surveillance, accusation, or automated decisions.

---

### Individual viva questions and answers

The answers below are written in simple Arabic. The English technical terms in parentheses are the terms that should be used during the viva.

#### Hamdan — straightforward questions with Arabic answers

**H1. What problem does the project solve?**

المشكلة هي تصنيع نظام يصنف فيديوهات المراقبة إلى فئتين: **Normal** و **Shoplifting**. نحن نستخدم **Pattern Recognition** و **Classification** ليساعد النظام على التعرف على نمط سرقة المتجر من الفيديو.

**H2. What is the purpose of the CCTV dataset?**

مجموعة بيانات **CCTV** توفر أمثلة من الفيديوهات لكل فئة، حتى يتعلم النموذج الخصائص المرئية التي قد تميز **Normal** عن **Shoplifting**. بدون هذه البيانات لا يوجد ما يكفي لتدريب **Model**.

**H3. What are the two classes?**

الفئتان هما **Normal** و **Shoplifting**. **Normal** يعني فيديو طبيعي، و **Shoplifting** يعني فيديو مصنف كسرقة متجر. التصنيف على مستوى الفيديو كامل، وليس على مستوى إطار منفرد (Frame).

**H4. What is Pattern Recognition?**

**Pattern Recognition** هو أن يتعلم الحاسوب تمييز الأنماط أو الخصائص المتكررة في البيانات. في مشروعنا، يحاول النظام التعرف على خصائص في الفيديو ثم اختيار التصنيف المناسب باستخدام **Classification**.

**H5. What is the difference between a video and its extracted features?**

الفيديو هو ملف يحتوي على إطارات **Frames** متحركة. الخصائص أو **Features** هي أرقام تمثل معلومات مهمة من هذه الإطارات. النموذج لا يتعلم مباشرة من ملف الفيديو، بل يتعلم من الـ **Features**.

**H6. What is the general pipeline of the project?**

الخطوات باختصار: **Video → Frames → Features → Temporal Model → Prediction**. أي نقرأ الفيديو، نختار إطارات، نستخرج خصائص، ثم يدخل النموذج ويخرج تصنيف **Normal** أو **Shoplifting**.

**H7. What is the difference between training, validation, and testing?**

**Training** هي البيانات التي يتعلم منها النموذج. **Validation** نستخدمها لاختيار الإعدادات مثل العتبة **Threshold** دون لمس الاختبار النهائي. **Testing** مجموعة منفصلة نستخدمها مرة واحدة في النهاية لقياس الأداء الحقيقي.

**H8. What do accuracy and recall mean?**

**Accuracy** تعني نسبة التصنيفات الصحيحة من كل الفيديوهات. **Recall** تعني من كل فيديوهات **Shoplifting** الحقيقية، كم فيديو وجده النظام. الـ **Recall** مهم لأنه يوضح هل النظام يفوت أحداث سرقة المتجر أم لا.

**H9. What are the main limitations of the system?**

النظام ليس جاهزًا للاستخدام الحقيقي. الدقة النهائية كانت **0.720339** فقط، والهدف كان **85%**. هناك أيضاً بيانات صغيرة، وlabels من اسم المجلد وليست معلنة بإطار بإطار، ونسبة **False Positives** عالية. لذلك لا يجوز استخدام النظام للاتهام أو المراقبة الآلية.

**H10. What is a source group and why is it important?**

مجموعة المصدر **Source Group** هي فيديوهات قادمة من نفس التسجيل الأصلي، مثل نفس `mainID`. يجب أن تبقى هذه الفيديوهات في نفس الـ **Split**، لأن وجودها في التدريب والاختبار معاً قد يجعل النتيجة أعلى من الواقع بسبب حفظ المشهد.

**H11. What is a label in this project?**

الـ **Label** هنا يأتي من مجلد الفيديو. إذا الفيديو في مجلد `Normal` فتصنيفه **Normal**، وإذا في مجلد `shoplifting` فتصنيفه **Shoplifting**. هذا **Video-level Label**، وليس **Frame-level Annotation**.

**H12. How many frames does the selected model sample and what extracts features?**

النموذج المختار يختار **32 frame** موزعة بالتساوي من الفيديو. الخصائص تستخرج باستخدام **ResNet-50**، وكل إطار يعطي تمثيلاً حجمه **2048 dimensions**. أنا أشرح الفكرة العامة، والتفاصيل التقنية يشرحها **Haitham**.

**H13. Follow-up: Why can you not say the system proves shoplifting?**

لأن النظام مجرد **Research Classifier**. النتيجة احتمال أو قرار تصنيفي، وليست دليلاً قانونياً. قد يحدث **False Positive**، لذلك يجب أن يكون هناكreview بشري ولا يجوز اتهام أي شخص بناءً على النظام.

**H14. Follow-up: Was the final result good?**

لا. نتيجة الاختبار النهائي كانت **0.720339**، بينما نتيجة الـ **Validation** كانت **0.850877**. الفرق كبير، لذلك نقول إن الـ **Validation** كان متفائلاً، والهدف لم يتحقق.

---

#### Haitham — detailed technical questions and Arabic answers

**T1. Describe the selected model end to end.**

النموذج المختار هو `r50_32_gru_aug`. أولاً نأخذ **32 frame** من الفيديو، ونحضرها إلى الحجم **224×224** بعد **Resize** و **CenterCrop**، ثم نطبق **Normalization** بمتوسط وانحراف ImageNet. بعد ذلك نمرر الإطارات عبر **ResNet-50** مجمد لاستخراج **2048-dimensional features** لكل إطار. هذه المتتالية تدخل إلى **Projection layer** ثم **Bidirectional GRU** و **Gated Attention Pooling**، وأخيراً **Linear head** يخرج درجتين للفئتين **Normal** و **Shoplifting**.

**T2. How are the 32 frames selected?**

يتم فتح الفيديو باستخدام **OpenCV**، ثم حساب عدد الإطارات، ثم اختيار فهارس متباعدة بالتساوي عبر دالة `evenly_spaced_indices`. إذا كان الفيديو قصيراً أو حدث خطأ في القراءة، تكرر آخر إطار متاح لتكملة العدد. الهدف هو تغطية أكبر جزء ممكن من الفيديو دون قراءة كل الإطارات.

**T3. What preprocessing is applied to each frame?**

كل إطار يتحول من **BGR** إلى **RGB**، ثم يتم تغيير حجمه إلى **256**، بعدها **CenterCrop** إلى **224×224**، ثم تحويله إلى `float32` وقسمته على **255**. أخيراً نطبق **ImageNet mean** و **ImageNet std**. هذا يجعل الإدخال متوافقاً مع_weights الخاصة بـ **ResNet-50**.

**T4. Why ResNet-50 and why 2048 dimensions?**

**ResNet-50** backbone قوي ومألوف، وله أوزان جاهزة من **ImageNet-1K**. نحذف رأس التصنيف باستخدام `Identity head`، فتكون النتيجة لكل إطار **2048 features** قبل الـ **Classifier**. هذه الخصائص تستخدم كتمثيل بصري عام، ثم يتعلم الـ **Temporal Model** الترتيب والزمن فوقها.

**T5. What is stored in the feature NPZ file?**

يتم تخزين المصفوفات `X`, `y`, `splits`, `groups`, `paths`, `frames_per_video` و `config_hash`. الـ `X` يحتوي على الخصائص، و `y` يحتوي على التصنيفات، و `splits` يحدد Train/Validation/Test، و `groups` يحدد مجموعة المصدر. الـ `config_hash` يساعد على التأكد من أن الخصائص جاءت من نفس إعدادات الاستخراج. الملف المختار هو `resnet50_32f_c77883d3ab85d0b2.npz`.

**T6. How does the temporal model use frame order?**

المتتالية من **2048-d features** تدخل أولاً في **Projection layer** لتقليل البعد إلىHidden size. ثم يعمل **GRU** خطوة بخطوة على الإطارات، لذلك يرى الترتيب الزمني. بما أن الـ **GRU** ثنائي الاتجاه **Bidirectional**، فإنه يقرأ المتتالية من البداية للنهاية ومن النهاية للبداية، وبذلك يستفيد من السياق قبل وبعد كل إطار.

**T7. Why gated attention pooling instead of simple averaging?**

المتوسط البسيط يعطي كل إطار نفس الأهمية. الـ **Gated Attention Pooling** يتعلم أوزاناً مختلفة للإطارات، فيستطيع التركيز على الإطارات المهمة. هذا مفيد لأن سرقة المتجر قد تظهر في جزء قصير من الفيديو فقط، وليس في كل الإطارات.

**T8. What is the exact architecture configuration?**

الإعداد المختار: `input_dim=2048`، `hidden_dim=256`، `num_layers=1`، `dropout=0.3`، و `architecture=gru`. عدد الفئات اثنان. أفضل حقبة محفوظة هي الحقبة **10**. هذه القيم موجودة في `results/selected_model.json` و `README.md` وسجل التجارب.

**T9. What loss and optimiser were used?**

استخدمنا **CrossEntropyLoss** مع **class weighting** و **label smoothing=0.05**. الـ **Optimizer** هو **AdamW** بمعدل تعلم **0.001** و **weight decay=0.0001**. جدول **CosineAnnealingLR** يقلل معدل التعلم، و **Early stopping** مع **patience=10** يوقف التدريب إذا لم يتحسن الأداء. الـ **Seed=42** لضمان التكرار.

**T10. What augmentation was applied and why?**

أربع عمليات: **feature noise** بانحراف **0.02**، **frame dropout=0.1**، **temporal shift=1**، و **mixup=0.1**. الهدف هو تقليل الاعتماد على ضجيج معين أو إطار معين، وتحسين **Generalization**. هذه العمليات تطبق على الخصائص، وليس على الفيديو الخام.

**T11. What does label smoothing do?**

**Label smoothing** يمنع النموذج من أن يصبح واثقاً أكثر من اللازم في تسمية واحدة. بدلاً من هدف حاد مثل `[0,1]`، يستخدم هدفاً أكثر نعومة. هذا قد يحسن **Generalization**، لكنه لا يحل مشكلة البيانات أو التسميات الخاطئة.

**T12. How was the decision threshold chosen?**

بعد التدريب على **Training**، حسبنا احتمالات الـ **Validation** فقط، وجربنا عتبات من **0.05** إلى **0.95** بخطوة صغيرة. اخترنا العتبة التي أعطت أفضل مجموعة من **Accuracy** و **Macro F1** و **Balanced Accuracy**. العتبة النهائية هي **0.735**. لم نستخدم الـ **Test** لاختيار العتبة.

**T13. What is the difference between validation training and CV here?**

في التدريب العادي نستخدم الـ **Training split** ونختار على الـ **Validation**. أما الـ **Group-aware Cross-Validation** فتشمل Train+Validation فقط وتقسمها إلى **5 folds** بحيث لا تتداخل المجموعات. الهدف من الـ **CV** هو تقدير أفضل لـ **Generalization** قبل لمس الاختبار النهائي. متوسط CV للنموذج المختار حوالي **0.726 accuracy**.

**T14. How is this different from the historical LinearSVC baseline?**

الbaseline القديم كان يستخدم **8 frames** و **ResNet-18**، ثم **mean + std pooling** ليحصل على **1024 features**، وأخيراً **LinearSVC**. النموذج الحالي يستخدم **32 frame** و **ResNet-50** و **2048 features** و **GRU attention**. لذلك لا يجوز نقل نتائج الbaseline القديم إلى النموذج الحالي.

**T15. How does a new video get a prediction in the app?**

في `app.py`، يرفع المستخدم فيديو محلياً، ثم يقرأ التطبيق **32 frame** بنفس طريقة الاستخراج، ويطبق نفس الـ **Resize/Crop/Normalization**، ويستخرج **ResNet-50 features**، ثم يستخدم النموذج المحفوظ والعتبة **0.735** لإخراج **Normal** أو **Shoplifting**. التطبيق لا يعيد التدريب ولا يغير العتبة.

**T16. What is a key limitation of your extraction method?**

أخذ **32 frame** بشكل متساوٍ قد يفوت حدثاً قصيراً بين الإطارات المختارة. كما أن الخصائص تأتي من نموذج عام على **ImageNet**، وليست مدربة خصيصاً على سلوك سرقة المتجر. لذلك الـ **Features** قد تحتوي على معلومات عن المشهد أكثر من المعلومات عن الحدث نفسه.

---

#### Mohammed Talha — detailed technical questions and Arabic answers

**M1. Why was `r50_32_gru_aug` selected?**

لأنه حصل على أعلى **Validation accuracy** بين التجارب المسجلة في `results/experiments.csv`: **0.850877**، مع **Macro F1=0.849942** و **ROC-AUC=0.875620**. كان هناك نماذج أخرى قريبة، لكن هذا النموذج كان أفضل من ناحية **Accuracy** وله ملف نموذج محفوظ. القرار استخدم الـ **Validation** فقط.

**M2. What were the main comparison models?**

من أهم النماذج: `r50_gru_16_32` بدقة validation **0.842105**، و `r50_convnext32_gru` بدقة **0.842105**، و `combined32_gru_aug` بدقة **0.833333**، و `r50_32_three_heads` بدقة **0.833333**. النموذج المختار `r50_32_gru_aug` كان الأعلى validation. هذه مقارنة validation، وليست نتائج اختبار نهائي.

**M3. Why is 85.09% validation not the final accuracy?**

لأن الـ **Validation** مجموعة صغيرة، **114 video** فقط، وربما لا تمثل كل المشاهد. عند تقييم same model family باستخدام **5-fold group CV**، متوسط الدقة كان حوالي **0.726**. ثم عند التقييم النهائي على **118 video** لم تكن الدقة إلا **0.720339**. لذلك نقول إن الـ **Validation** كان متفائلاً.

**M4. Interpret the final confusion matrix.**

المصفوفة هي `[[33,21],[12,52]]`. أي **33 True Negative**، و **21 False Positive**، و **12 False Negative**، و **52 True Positive**. **False Positive** يعني فيديو **Normal** تنبأ النظام أنه **Shoplifting**. **False Negative** يعني فيديو **Shoplifting** تنبأ النظام أنه **Normal**.

**M5. Calculate or explain accuracy, recall, FPR and FNR.**

**Accuracy** = `(33+52)/118 = 0.720339`. **Recall** لفئة **Shoplifting** = `52/(52+12) = 0.8125`. **FPR** = `21/(21+33) = 0.388889`، أي حوالي 39% من فيديوهات **Normal** تم إعلامها خطأً. **FNR** = `12/(12+52) = 0.1875`، أي حوالي 19% من أحداث **Shoplifting** فُوتت.

**M6. What do balanced accuracy, macro F1 and ROC-AUC mean here?**

**Balanced Accuracy** متوسط استرجاع الفئتين، وقيمته **0.711806**. **Macro F1** متوسط الـ **F1** للفئتين بالتساوي، وقيمته **0.712895**، لذلك يعطي وزناً متساوياً لـ **Normal** و **Shoplifting**. **ROC-AUC** يقيس إلى أي مدى الترتيب بين درجات النموذج يفصل بين الفئتين، وقيمته **0.760417**، لكنه لا يعني أن العتبة النهائية جيدة بالضرورة.

**M7. What was the final result and was the objective met?**

الهدف كان **85% accuracy** على اختبار غير مرئي. النتيجة النهائية كانت **0.720339**، والفرق حوالي **13.05 percentage points** عن الـ **Validation**. إذن الهدف لم يتحقق. لا يجوز إعادة تشغيل الاختبار بحثاً عن نتيجة أفضل، لأن الـ **Test split** أصبح **spent**.

**M8. What did the per-class results show?**

لفئة **Normal**: precision **0.733333**، recall **0.611111**، F1 **0.666667**، support **54**. لفئة **Shoplifting**: precision **0.712329**، recall **0.812500**، F1 **0.759124**، support **64**. النظام يجد معظم أحداث **Shoplifting**، لكنه ينتج أيضاً العديد من **False Positives**.

**M9. What did error analysis find?**

كان هناك **33 خطأ**؛ **21 False Positive** و **12 False Negative**. **24 من 33** خطأ كانت بثقة **0.9** أو أكثر، أي أنها ليست كلها قريبة من العتبة. فيديوهات المجموعات مختلطة التسمية **Mixed-label groups** سجلت **26 خطأ من 64 فيديو**، بينما المجموعات ذات التسمية الواحدة سجلت **7 أخطاء من 54 فيديو**. هذا يشير إلى صعوبة التمييز بين مشاهد متشابهة، لكنه ليس تفسيراً سببياً مؤكداً.

**M10. What does v2 change and why is it not a new held-out test?**

في v2 تم دمج الـ **Train/Validation/Test** القديمة في مجموعة واحدة فيها **794 video**، ثم استخدمنا **Repeated Group Cross-Validation**: **5 folds × 3 repeats** بالبذور **42/43/44**. البداية والنهاية موجودة في `experiments/v2/results/folds.csv`. لا توجد مجموعة لم تُستخدم بعد، لذلك النتائج هي تقديرات **CV** فقط، وليست اختباراً نهائياً جديداً.

**M11. What is nested validation in v2?**

داخل كل **Outer fold**، نستخدم **3 Inner folds** لإنتاج **Out-of-Fold probabilities**، ونختار منها الـ **Threshold** ونضبط الـ **Temperature**. كما نختار عدد الحقبات أو نقطة التوقف من inner validation منفصل. بعدها ندرّب النموذج على كامل الـ **Outer training fold** ونقيّم الـ **Outer fold** مرة واحدة. هذا يمنع اختيار الإعدادات من نفس بيانات التقييم.

**M12. What is the best v2 pipeline?**

أفضل تجربة هي `E1b`، وتستخدم نفس خصائص **ResNet-50** مع تحويل `diff`. العتبة حوالي **0.523333**. متوسط **Nested CV accuracy** هو **0.699254**، ومتوسط **Macro F1** هو **0.691560**. هذا أعلى من baseline v2 `B0`، لكنه يظل CV وليس held-out test.

**M13. Why were R3D-18 and MViT features not selected?**

تم تقييمها في group CV. متوسط دقة `r3d16_gru_10ep_cv` كان **0.676102**، و `mvit16_gru_10ep_cv` كان **0.690818**، بينما نماذج **ResNet-50** و **ConvNeXt** كانت أعلى. لذلك لم تكن هذه الـ **Video backbones** أفضل في هذه البيانات. هذا لا يعني أنها ضعيفة بشكل عام، بل غير مناسبة لهذا الإعداد.

**M14. What does the Streamlit app show during inference?**

التطبيق يعرض النموذج المختار، والتشخيصات، ومقاييس الاختبار النهائي، وسجل التجارب، ومسار لتجربة فيديو محلي. عند رفع فيديو، يستخرج خصائصه ويطبق النموذج المحفوظ والعتبة. يمكنه أيضاً تحميل v2 best pipeline إذا وجد، لكنه يوضح أن النتيجة **repeated CV model** وليست نهائياً جديداً. التطبيق لا يعدل النموذج أو الـ **Test split**.

**M15. Are the app scores calibrated probabilities?**

لا. مخرج النموذج هو درجة **Softmax** أو احتمال شكلي، لكننا لم نقم بـ **Probability Calibration** موثوقة للنموذج النهائي. لذلك لا يجوز تقديمه كاحتمال حقيقي أو دليل. العتبة **0.735** هي قرار تصنيفي تم اختياره على الـ **Validation**، وليست حداً قانونياً أو طبياً.

**M16. What is the difference between the old baseline result and the current result?**

النموذج القديم **LinearSVC** كان له test accuracy **0.7373**، لكنه نموذج تاريخي بخصائص **ResNet-18** و **8 frames**. النموذج الحالي المختار هو **r50_32_gru_aug** وله test accuracy **0.720339**. يجب ذكر المرحلة أو اسم النموذج دائماً حتى لا يختلط الرقمان.

**M17. What are the limitations you must report?**

الاختبار النهائي فشل في الهدف، والـ **Validation**كان صغيراً ومتفائلاً، والبيانات من مصدر واحد، والتسميات **video-level** وغير تحققت مستقلياً، والـ **False Positive Rate** مرتفع، وبعض الأخطاء ذات ثقة عالية. لا يوجد **External validation**، ولا تحليل عدالة، ولا معايرة احتمالات موثوقة. لذلك النظام للبحث فقط.

---

### Team presentation plan

Total suggested technical talk: approximately **20 minutes**, followed by questions.

#### 1. Hamdan — introduction and shared understanding, 5–6 minutes

**What he says**

1. Introduce the project title and problem: binary CCTV video classification into **Normal** and **Shoplifting**.
2. Describe the dataset purpose, the local counts, the two classes, and video-level folder labels.
3. Explain source groups and why groups must remain in the same split.
4. Present the basic pipeline verbally: **Video → Frames → Features → Model → Prediction**.
5. Define **Training**, **Validation**, **Testing**, **Accuracy**, and **Recall** in simple terms.
6. Give a small technical preview: the selected model samples **32 frames** and uses **ResNet-50** features.
7. State the headline final result and the main limitations.

**Figures or results**

- Dataset/split table: **794** videos; **363/431** classes; **562/114/118** split.
- Simple pipeline diagram.
- Final headline: **0.720339 accuracy**, **33/118 errors**.

**Handover to Haitham**

> "Now that we know what the data looks like and how a video becomes features, Haitham will explain the exact extraction process and the temporal model that learns from those features."

#### 2. Haitham — implementation and methodology, 7–8 minutes

**What he says**

1. Start from the 32-frame sampling and preprocessing details.
2. Explain frozen **ResNet-50** extraction and the **2048-d** per-frame embeddings.
3. Describe the NPZ cache and why `config_hash` matters.
4. Walk through the architecture: projection → bidirectional GRU → gated attention → classifier.
5. Give the selected hyperparameters and explain loss, optimiser, scheduler and early stopping.
6. Explain feature augmentation and the validation-only threshold search.
7. Mention the key implementation limitation: uniform sampling and generic ImageNet features.

**Figures or results**

- Architecture diagram for the temporal model.
- Configuration table: `r50_32_gru_aug`, hidden **256**, 1 layer, dropout **0.3**, threshold **0.735**, best epoch **10**.
- Optionally the validation metric row from `results/experiments.csv`.

**Handover to Mohammed Talha**

> "This model was trained and selected without using the test split. Mohammed Talha will now explain how the models were compared, what the final held-out evaluation showed, and what the v2 experiments add."

#### 3. Mohammed Talha — evaluation, results and limitations, 7–8 minutes

**What he says**

1. Explain validation-only model comparison and why `r50_32_gru_aug` was selected.
2. Contrast validation **0.850877** with group-aware CV about **0.726** and final test **0.720339**.
3. Interpret the final confusion matrix and per-class metrics.
4. Summarise error analysis: false positives, false negatives, confidence and mixed-label groups.
5. Explain v2 repeated group-CV and the `E1b` best pipeline without calling it a new test.
6. Explain the app inference path and the meaning of its score.
7. Close with limitations and the ethical boundary.

**Figures or results**

- Top validation experiments table.
- CV comparison table, especially `r50_32_gru_aug_cv` mean accuracy **0.726365**.
- Final confusion matrix figure: `results/figures/final_confusion_matrix.png`.
- Final metrics table: accuracy **0.720339**, macro F1 **0.712895**, ROC-AUC **0.760417**.
- v2 summary: `E1b` mean nested accuracy **0.699254**, macro F1 **0.691560**.

**Closing handover**

> "Together, these results show that the pipeline is academically complete but not accurate enough for deployment. We are ready to answer questions, with Hamdan covering the project basics, Haitham the implementation, and Talha the evaluation and results."

### Continuity rules to avoid repetition or contradiction

- Hamdan gives the **simple story and definitions**; he does not derive the GRU.
- Haitham gives the **implementation details**; he does not spend time repeating dataset counts except the 32-frame/ResNet-50 preview.
- Mohammed Talha gives the **selection, results and interpretation**; he does not re-explain the GRU internals.
- Always say **validation result**, **CV estimate**, and **held-out test result** explicitly. Never use one term for another.
- Always distinguish the current `r50_32_gru_aug` model from the historical LinearSVC baseline.
- No student should say the 85% target was achieved.
- No student should describe the output as proof of theft, a calibrated probability, or a basis for automated action.
- The written report is a separate deliverable and is not a responsibility assigned to any of the three students.
