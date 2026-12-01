# ডেটার সমস্যা ও সিদ্ধান্ত (supervisor-কে দেখানোর জন্য)

Analysis চালাতে গিয়ে Karim 2022 dataset-এ কয়েকটা গুরুত্বপূর্ণ সমস্যা পাওয়া গেছে। প্রতিটির প্রমাণ `04_Results/tables/T00_*.csv` ফাইলে আছে, আর code-এ (`02_Code/01_data_cleaning.py`) মন্তব্য করে ব্যাখ্যা দেওয়া আছে।

## ১. Yes/No column-এর coding (গুরুত্বপূর্ণ)

Codebook বলে "0 = Yes, 1 = No"। কিন্তু data দেখে বোঝা যায় আসলে **1 = Yes**:

* `fake_ID = 0` যাদের, তাদের ৯৫%-এর "কয়টা fake ID" প্রশ্নের উত্তর "প্রযোজ্য নয় (999)"। অর্থাৎ 0 মানে "নেই"।
* `Personal_Income = 0` যাদের, তাদের ৯৮%-এর আয়ের পরিমাণ "আয় নেই (999)"।
* `Device_Mobile = 1` ৯৫% ছাত্রের, যা "মোবাইলে internet ব্যবহার করে = হ্যাঁ" হলেই যুক্তিসঙ্গত।

সিদ্ধান্ত: value উল্টানো হয়নি, 1 = Yes ধরে রাখা হয়েছে। (থিসিস ফ্রেমওয়ার্ক doc-এ "উল্টে 1 = Yes করা" লেখা ছিল; data দেখে বোঝা গেল উল্টানোর দরকার নেই, শুধু codebook-এর label ভুল।) labelled CSV-ও এই ভুল label ব্যবহার করে, তাই ওটা থেকে yes/no পড়বেন না।

## ২. PSS-10 এর total ভুলভাবে গণনা করা

মূল `PSS_total_score` হলো ১০টি item-এর সরল যোগফল (১০০% মিল), অথচ item 4, 5, 7, 8 উল্টো করে (reverse) score করার কথা। Code ঠিকভাবে আবার গণনা করেছে।

আরও একটা বিষয়: এই নমুনায় ৪টি positive item নিজেদের মধ্যে মেলে না (alpha < 0), ফলে PSS-10-এর alpha মাত্র ০.৫৮। ৬টি negative item ("perceived helplessness") এর alpha ০.৮১। তাই ML model-এ stress হিসেবে **PSS helplessness sub-scale** ব্যবহার করা হয়েছে; PSS-10 total দিয়ে sensitivity analysis (S5) করা হয়েছে, ফলাফল প্রায় একই (AUC 0.807 বনাম 0.810)।

## ৩. PSQI-এর Q7–Q9 এর scale

Codebook-এ 0–3, কিন্তু data 1–4 scale-এ রাখা মনে হয়। 0–3 ধরলে মাত্র ৪.৬% ছাত্র গত মাসে কখনো ঘুমের ওষুধ খায়নি, যা অবিশ্বাস্য; 1–4 ধরলে এটি ৫৫%। তাই Q7–Q9 থেকে ১ বিয়োগ করা হয়েছে (stray 0 → missing)। এই সিদ্ধান্ত `config.py`-তে `PSQI_Q7_Q9_SHIFTED = True` দিয়ে বন্ধ-চালু করা যায়।

## ৪. Label column-গুলো

* `FA_4_CFA` (২১২ জন) = ৬টি component item-এর অন্তত ৪টিতে ≥৩। Code এটা হুবহু পুনরায় বানায় → **প্রধান label (polythetic, ২৯.৪%)**।
* `Bergen_avg_addiction_4` (১০০ জন) = ৬টি component-এর গড়ের অন্তত ৪টি ≥৩। হুবহু পুনরায় বানানো যায় → sensitivity label।
* `Facebook_4addiction` (২০৮) ও `Facebook_6_addiction` (৪৬) কোনো standard নিয়মে item থেকে বানানো যায় না (মিল ৮৬% ও ৯৬%)। তাই এগুলো বাদ। এর বদলে monothetic নিয়ম (৬টির ৬টিতে ≥৩) = ৫০ জন (৬.৯%) ব্যবহার করা হয়েছে।
* পরিভাষা: Andreassen (2012) অনুযায়ী "৬টির অন্তত ৪টিতে" = **polythetic**, "৬টির ৬টিতে" = **monothetic**। ফ্রেমওয়ার্ক doc-এ ৪৬ জনের নিয়মকে "polythetic" বলা হয়েছিল; থিসিসে Andreassen-এর পরিভাষা ব্যবহার করাই ঠিক।

## ৫. অন্যান্য cleaning

* 999 → missing সব column-এ; scale-এর বাইরের উত্তর → missing (BFAS 11/12/13, CIAS 0/8/32/43 ইত্যাদি)।
* দৈনিক internet > ২৪ ঘণ্টা (৩০, ৫০০) → missing; ২০-এর বেশি account (৫০) → missing; দিনে ৫০-এর বেশি post → missing।
* Q4a (ঘুমের ঘণ্টা) ও bedtime "ঘণ্টা.মিনিট" আকারে লেখা (৫.৩০ = সাড়ে ৫ ঘণ্টা), সেভাবে পড়া হয়েছে।

## ৬. Phenotyping-এর পদ্ধতিগত সিদ্ধান্ত

* প্রতি profile-এ আলাদা variance (sklearn-এর সাধারণ Gaussian mixture) দিলে floor effect-এর কারণে (১১–২৪% ছাত্র কোনো component-এ সর্বনিম্ন score দিয়েছে) likelihood ভেঙে পড়ে। তাই standard LPA "model 1" (সমান variance, covariance 0) নিজে implement করা হয়েছে (`02_Code/lpa.py`)।
* Profile সংখ্যা বাছাইয়ের নিয়ম আগে থেকে ঠিক করা: ছোট profile ≥৫%, প্রতিটির গড় posterior ≥০.৮০, BLRT significant, তারপর সবচেয়ে কম BIC → **k = 5**। Entropy ০.৭৮৩, প্ল্যানের ০.৮০ লক্ষ্যের সামান্য নিচে; এটা limitation হিসেবে লিখুন। কঠোর entropy > ০.৮০ নিয়ম নিলে k = 3 হতো (শুধু low/medium/high), সেটা sensitivity হিসেবে `T08b`-তে আছে। Supervisor চাইলে `config.py`-তে `FORCE_K = 3` দিয়ে পুরো pipeline k = 3-এ চালানো যায়।

## ৭. External dataset (Mosharrafa)

* Questionnaire PDF দেখে নিশ্চিত হওয়া গেছে: "BSMAS1" আসলে PHQ-9-এর শেষ প্রশ্ন (সমস্যাগুলো কাজে কতটা বাধা দেয়), BSMAS item নয়; আর BSMAS-এর conflict item নেই। তাই BSMAS2–6 (৫টি component) নেওয়া হয়েছে এবং Karim-এর সমতুল্য ৫টি BFAS item (1, 5, 7, 11, 13) দিয়ে মিলানো হয়েছে।
* Mosharrafa-তে usage behavior নেই, তাই ML model transfer সম্ভব নয়; শুধু depression–addiction সম্পর্কের দিক তুলনা।

## ৮. যা data-তে নেই

FOMO, self-esteem (Karim-এ), personality। এগুলো নিয়ে কোনো দাবি করা যাবে না; future work-এ রাখুন।
