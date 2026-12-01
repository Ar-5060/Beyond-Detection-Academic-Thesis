# মূল ফলাফল (বাংলায় সারাংশ)

সব সংখ্যা `04_Results/tables/`-এর ফাইল থেকে নেওয়া; ইংরেজি auto-summary আছে `results_summary.md`-এ। Pipeline আবার চালালে একই সংখ্যা আসবে (seed 2026)।

## RQ1: Prevalence ও cut-off

| নিয়ম | আক্রান্ত | হার (95% CI) |
|---|---|---|
| Polythetic, ৬টির ≥৪টি component (প্রধান) | ২১২/৭২০ | ২৯.৪% (২৬.২–৩২.৯) |
| Component-mean (১৮ item) | ১০০/৭২০ | ১৩.৯% (১১.৬–১৬.৬) |
| Monothetic, ৬টির ৬টিই | ৫০/৭২০ | ৬.৯% (৫.৩–৯.০) |

শুধু cut-off বদলালে prevalence চার গুণের বেশি বদলায়, তাই H1 সমর্থিত।

Measurement: BFAS-18 alpha ০.৯১; ৬-factor CFA: CFI ০.৯২১, TLI ০.৮৯৯, RMSEA ০.০৭১, SRMR ০.০৪৯। এটা গ্রহণযোগ্য, তবে চমৎকার নয়। ১-factor model অনেক খারাপ (CFI ০.৭৩৮), তাই ৬টি component আলাদা করে phenotyping-এ ব্যবহার করা যৌক্তিক।

## RQ4: Phenotype (LPA, k = 5)

| Profile | n (%) | বৈশিষ্ট্য | Problematic (polythetic) |
|---|---|---|---|
| P1 Low-risk casual users | ১৩৩ (১৮.৫%) | সব component অনেক কম | ০% |
| P2 Moderate users | ৩০২ (৪১.৯%) | সব component গড়ের সামান্য নিচে | ৭.৬% |
| P3 Preoccupied users | ৫৩ (৭.৪%) | Salience খুব বেশি (z +১.২৬), কিন্তু conflict কম | ৫৬.৬% |
| P4 Compulsive-conflict users | ১৬২ (২২.৫%) | Relapse (+০.৮৮) ও conflict (+০.৯৩) বেশি, salience গড় | ৫৭.৪% |
| P5 Pervasive high-risk users | ৭০ (৯.৭%) | সব component বেশি, withdrawal সবচেয়ে (+১.৭৫) | ৯৪.৩% |

* P3 ও P4-এ problematic হার প্রায় সমান (~৫৭%), কিন্তু ধরন একেবারে আলাদা: একদল Facebook নিয়ে ভাবে (preoccupation), আরেকদল কমাতে চেয়ে পারে না ও পড়াশোনা/সম্পর্কে ক্ষতি হয়। "Addicted/not addicted" দুই ভাগ এই পার্থক্য লুকিয়ে ফেলে, এটাই থিসিসের মূল যুক্তি (G2)।
* Profile তৈরিতে mental health ব্যবহার হয়নি, তবু P1 থেকে P5-এ ধাপে ধাপে PHQ-9 (৫.১ → ১২.৩), GAD-7 (৫.০ → ১০.৭), stress ও ঘুমের সমস্যা বাড়ে (সব FDR p < .001)। একাকীত্ব কাটাতে ব্যবহার: ৩৫% → ৬৯%।
* H4 (৩–৪টি profile) আংশিক সমর্থিত: ৫টি পাওয়া গেছে। Mood-modification-প্রধান আলাদা profile আসেনি; mood modification P4 ও P5-এ বেশি।
* সীমাবদ্ধতা: entropy ০.৭৮৩ (লক্ষ্য ০.৮০); bootstrap stability মাঝারি (গড় ARI ০.৭৭); k-means-এর সাথে মিল ARI ০.৬৯।

## RQ2: ML model (nested 5×5 CV, ৩ বার)

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Random forest | ০.৮০৪ (95% CI ০.৭৭৭–০.৮৪৫) | ০.৬২৭ | ০.১৬০ |
| SVM (RBF) | ০.৭৯২ | ০.৫৯৫ | ০.১৬১ |
| XGBoost | ০.৭৮৭ | ০.৬১১ | ০.১৭৭ |
| L1 logistic regression | ০.৭৮২ | ০.৫৬৫ | ০.১৯০ |

* H2 আংশিক সমর্থিত: random forest logistic regression-এর চেয়ে সামান্য কিন্তু significantly ভালো (ΔAUC +০.০২৭, 95% CI +০.০০৭ থেকে +০.০৪৭)। XGBoost-এর পার্থক্য significant নয়।
* সতর্কতা: threshold ০.৫-এ random forest-এর sensitivity কম (০.৩৫)। Prevalence threshold (০.২৯৪) নিলে sensitivity ০.৮১, specificity ০.৬৬, F1 ০.৬২। Screening-এর জন্য এটাই বেশি উপযোগী (`T09`)।

## RQ3: SHAP (random forest)

শীর্ষ ফ্যাক্টর: ১) stress (PSS helplessness), ২) anxiety (GAD-7), ৩) depression (PHQ-9), ৪) একাকীত্ব কাটাতে ব্যবহার, ৫) ঘুমের মান (PSQI), ৬) Facebook friend সংখ্যা, ৭) দৈনিক internet ঘণ্টা, ৮) পোস্টে reaction, ৯) দেরিতে ঘুমানো।

* H3 আংশিক সমর্থিত: stress সবার উপরে; "গভীর রাতে ব্যবহার" নিজে দুর্বল, কিন্তু দেরিতে ঘুমানো (bedtime) ও ঘুমের মান top-10-এ আছে।
* Fold জুড়ে ranking খুব স্থির (Spearman ρ = ০.৯০); stress, anxiety, depression, একাকীত্ব, friend সংখ্যা, PSQI, bedtime পাঁচটি fold-এই top-10-এ ছিল।
* সবচেয়ে বড় interaction: stress × anxiety, stress × depression।
* মনে রাখবেন: SHAP দেখায় model কী ব্যবহার করে (association), কারণ (cause) নয়।

## Profile-level SHAP (ML + phenotype জোড়া)

* P3 Preoccupied: একাকীত্ব, বেশি friend, সারাদিন ব্যবহার, reaction, দেরিতে ঘুম। অর্থাৎ **সামাজিক/reward-চালিত** ধরন।
* P4 Compulsive-conflict: stress, anxiety, depression, একাকীত্ব। অর্থাৎ **distress-চালিত** ধরন।
* P5 Pervasive: একই distress driver, আরও তীব্র (PHQ-9 sample গড়ের চেয়ে ~১ SD বেশি)।
* P1–P2: কোনো modifiable driver উঁচু নয়।

## RQ5: Intervention matrix

বিস্তারিত: `04_Results/intervention_matrix.md`।

* P1: Universal, অর্থাৎ digital-wellbeing সচেতনতা।
* P2: Selective, অর্থাৎ self-monitoring ও goal setting।
* P3: Notification বন্ধ, নির্দিষ্ট সময়ে check করা (stimulus control), network curate করা, offline সামাজিক সংযোগ (peer/buddy group), ঘুমের আগে phone দূরে রাখা।
* P4: Stress-management ও coping planning, relapse-এর জন্য implementation intention, পড়ার সময় app blocker।
* P5: Indicated counselling + PHQ-9/GAD-7 screening ও referral; ধীরে ধীরে কমানো (abrupt abstinence নয়)।

## External check (Mosharrafa)

Depression → addiction সম্পর্ক দুই dataset-এই ধনাত্মক ও significant: Karim β = ০.৪০ (০.৩৩–০.৪৮), Mosharrafa β = ০.৭১ (০.৬৪–০.৭৮)। দিক একই, Mosharrafa-তে মাত্রা বেশি (সব social media মাপে, ভিন্ন জনগোষ্ঠী)। এটা consistency check, পূর্ণ external validation নয়।

## Sensitivity

* Label বদলালেও শীর্ষ SHAP ফ্যাক্টর প্রায় একই (stress, anxiety, depression, PSQI)। ফলাফল label-এর উপর নির্ভরশীল নয়।
* CIAS যোগ করলে AUC ০.৮৬৬-এ ওঠে, কিন্তু CIAS নিজেও addiction scale (overlap), তাই এটা মূল model নয়।
* Continuous BFAS score: R² ≈ ০.৩৫–০.৩৬।
