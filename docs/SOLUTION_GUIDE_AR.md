# دليل تنفيذ محرك تسعير القروض حسب المخاطر

## النتيجة التنفيذية

المشروع يبني نموذج Probability of Default ثم يحول ترتيب المخاطر إلى ثلاث شرائح وتسعير نسبي. التسعير الناتج ليس سعرًا ربحيًا؛ لأن البيانات لا تحتوي على تكلفة التمويل أو LGD أو تكلفة الخدمة أو رأس المال أو هدف الربح.

النسخة الحالية اختارت Logistic Regression لأن أداءها على Validation كان قريبًا بأقل من 0.01 AUC من Random Forest. الاختيار يحافظ على سهولة الشرح والمراجعة في سياق Credit Risk.

نتائج Test النهائية:

| المقياس | النتيجة |
|---|---:|
| ROC AUC | 0.6610 |
| Gini | 0.3220 |
| Average Precision | 0.0737 |
| Brier Score | 0.0284 |
| Log Loss | 0.1277 |

هذه نتائج متوسطة وليست مناسبة لاعتماد Production، لكنها أفضل من baseline وتكشف قدرة ترتيب محدودة ومفيدة للـprototype.

## الترتيب الصحيح وسبب كل خطوة

### 1 فحص الجداول والمفاتيح

نبدأ بالمفاتيح قبل التحليل حتى لا ينتج الـjoin صفوفًا مكررة أو عقودًا بلا أصل. يوجد صف Loan بدون Contract No، لذلك يُستبعد من الجداول النهائية ويسجل كـCritical Data Quality Issue.

### 2 إنشاء قاعدة SQLite

يتم إنشاء جداول بأنواع صريحة وPrimary Keys وForeign Keys وIndexes. قاعدة البيانات تجعل النتائج قابلة لإعادة الإنتاج وتثبت أن العلاقات بين Loan وContract Terms وRepayment Status سليمة.

### 3 منع مشكلة عدم نضج القروض

الـdefault_flag يساوي واحدًا عندما days_past_due أكبر من أو يساوي 91. كل حالات الـdefault ظهرت في قروض يناير إلى مارس، بينما أبريل إلى يونيو لا تحتوي على defaults. لذلك تُستبعد القروض التي لم تكمل 90 يومًا حتى تاريخ آخر بيانات متاح.

هذا يمنع الموديل من اعتبار القرض الجديد منخفض المخاطر لمجرد أنه لم يحصل على وقت كافٍ للتأخر.

### 4 تحديد نطاق المنتج

يتم تدريب الموديل فقط على المنتجات التي تحتوي على عدد كافٍ من حالات default. البيانات الحالية تدعم Consumers Goods فقط. المنتجات الأخرى لا تحتوي outcomes إيجابية كافية لاختبار قدرة الموديل عليها.

### 5 تنظيف الخصائص المسموح بها

الخصائص الوحيدة المستخدمة هي Credit Score وDBR وIncome Band وLoan Term وPrior Contracts وiScore.

- Score يساوي صفرًا أو أكبر من 850 يتحول إلى missing.
- DBR خارج 0 إلى 100 يتحول إلى missing لأن العمود يبدو مختلط الوحدات.
- iScore بتاريخ بعد Application لا يُستخدم.
- Missing values تعالج داخل Pipeline اعتمادًا على Training data فقط.

لا يتم استخدام interest rate أو region أو loan status أو DPD أو repayment balances أو NPL flags داخل الموديل.

### 6 تقسيم البيانات حسب العميل

نستخدم StratifiedGroupKFold مع cust_id. نفس العميل لا يظهر في Training وValidation أو Test. هذا مهم لأن نسبة كبيرة من القروض تخص عملاء متكررين، وأي random row split سيعطي نتيجة متفائلة بصورة غير صحيحة.

### 7 مقارنة الموديلات

نقارن Dummy baseline وLogistic Regression وRandom Forest. إذا كان Logistic Regression قريبًا من أفضل challenger بفارق لا يزيد على 0.01 AUC، نختاره لأنه أبسط وأسهل في التفسير والمراجعة.

### 8 معايرة Probability of Default

يتم تدريب Platt calibrator على Validation منفصلة. Test لا يدخل في اختيار الموديل أو المعايرة أو تحديد حدود الشرائح.

### 9 إنشاء Risk Tiers

حدود الشرائح تؤخذ من توزيع PD في Validation:

- Low: أقل من percentile 60.
- Medium: من percentile 60 إلى 90.
- High: أعلى من percentile 90.

النتيجة الحالية تحقق ترتيبًا منطقيًا:

| الشريحة | عدد القروض | Default Rate |
|---|---:|---:|
| Low | 22,351 | 1.83% |
| Medium | 11,261 | 3.87% |
| High | 3,879 | 7.04% |

### 10 إنشاء التسعير النسبي

Rate Card تستخدم positive-rate contracts من Training فقط. داخل product وterm cohort مناسب، يتم تحويل PD percentile إلى نفس percentile من توزيع الـinterest rates.

يتم حساب:

`pricing_gap_pp = actual_interest_rate - recommended_rate`

- أكبر من +5 نقاط: Over-priced نسبيًا.
- أقل من -5 نقاط: Under-priced نسبيًا.
- بينهما: Aligned.
- Interest rate صفر: Zero-rate review ولا يدخل في متوسط gap.

الـ5 نقاط إعداد قابل للتعديل في `Settings` وليست حقيقة مالية ثابتة.

### 11 Fairness Monitoring

Region وEmployment Type لا يدخلان الموديل. يتم استخدامهما بعد التنبؤ لمراقبة Average PD وHigh Risk Share وCalibration Gap وRecommended Rate.

لا يمكن تأكيد العدالة على Gender أو Age أو Religion أو Marital Status لأن هذه الخصائص غير موجودة في الملف.

### 12 Dashboard والتسليم

الـDashboard يعرض الملخص التنفيذي وجودة البيانات وأداء الموديل والـcalibration والشرائح والتسعير والـfairness، ويوفر Borrower Simulator وLoan Explorer وتنزيل CSV بعد الفلترة.

## ما يحتاجه Production

قبل الاستخدام الفعلي يجب توفير default event history، وتاريخ snapshot واضح، ونافذة أداء 6 أو 12 شهرًا، وتأكيد وحدة DBR، وتحديد عقود العروض ذات الفائدة الصفرية، وإثبات أن كل feature كانت متاحة لحظة تقديم الطلب، ثم تنفيذ model validation مستقلة وموافقة Credit Policy وCompliance.
