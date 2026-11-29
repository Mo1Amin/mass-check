# Mass Check

Describe a breast mass the way a mammography report does, and get the chance it is malignant, with the reasons behind the number.

**Live:** https://mo1amin.github.io/mass-check/ · **Download:** [latest release](https://github.com/Mo1Amin/mass-check/releases/latest)

![Mass Check](docs/screenshot.jpg)

> For learning and second opinions only. This is not a diagnostic tool.

## What it does

You enter three things a radiologist writes in the report: the patient's **age**, the mass **shape** (round, oval, lobular, irregular) and its **margin** (circumscribed, microlobulated, obscured, ill defined, spiculated). A logistic regression trained on 887 biopsy confirmed cases returns the probability of malignancy, and the page shows how much each descriptor pushed it up or down.

- A live "film" redraws the mass as you change the description.
- Two decision thresholds: **50%** (best overall accuracy) and **14%** (catches 95% of cancers, more false alarms).
- A gallery of ten common breast masses with **real mammograms**, what the model says about each textbook look, and where it gets them wrong.
- **Dot**, a small guide. Press **Demo** and he fills in the tool, flips gallery cards and answers a question in the FAQ.
- English and Arabic (RTL), light and dark, works on phones.
- Everything runs in the browser. Nothing you enter is sent anywhere.

## Model and results

Data: [Mammographic Mass, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/161/mammographic+mass), 961 masses read at the University of Erlangen–Nuremberg between 2003 and 2006, each confirmed by biopsy.

Scores from 10 fold stratified cross validation (every case scored by a model that never saw it):

| | 50% threshold | 14% threshold |
|---|---|---|
| Accuracy | 80.8% | 70.6% |
| Cancers caught (sensitivity) | 83.1% (348 / 419) | 95.2% (399 / 419) |
| Benign cleared (specificity) | 78.8% (369 / 468) | 48.5% (227 / 468) |

AUC is **0.87**. The radiologist's own BI‑RADS score reaches 0.82 on the same cases. Random forest, SVM, KNN and gradient boosting were tried on the same splits and none did better.

### Cleaning decisions

- **BI‑RADS is not an input.** It is the radiologist's final verdict, made from the same descriptors, and UCI lists it as non predictive. Using it lifts accuracy to about 84% but the model then copies the doctor. It also contains a typo (55).
- **Density is dropped.** 91% of masses share one value and its weight is close to zero. Dropping it keeps 57 cases that only lacked density.
- **Rows missing age, shape or margin are dropped:** 961 → 887. The common "drop every row with a gap" version keeps 830, and the rows it throws away are only 32% malignant against 49% overall, so it skews the data.
- **Shape and margin are one hot encoded.** They are category codes, not quantities.

## Run it

```bash
pip install pandas scikit-learn
python run.py
```

`run.py` trains the model (prints the cross validation scores and saves `model/model.json`), starts a small local server and opens the page in your browser. The page reads `model/model.json`, so it uses the weights you just trained. Press Ctrl+C to stop.

Without pandas and scikit-learn installed, `run.py` skips training and opens the page with the saved model. Fonts (Google Fonts) and GSAP load from a CDN, so the page needs an internet connection.

In VS Code, press Run on `run.py` or on `model/train.py`, or press F5: both train the model and open the page.

## Deploy

- **GitHub Pages:** this repository is served from the `main` branch root.
- **cPanel or any static host:** download `mass-check-site.zip` from the [latest release](https://github.com/Mo1Amin/mass-check/releases/latest), upload it to `public_html` with File Manager and extract it. `index.html` and the `img` folder must stay side by side.

## Project layout

```
run.py              train the model, then open the site in the browser
index.html          the whole site (HTML, CSS, JS)
img/                real mammograms for the gallery, cropped to the mass
model/train.py      cleaning, cross validation, export of model.json
model/model.json    trained weights and scores
model/*.data/.names original UCI files
model/Cleaned_data.csv  the earlier cleaned file (830 rows), kept for comparison
```

## Image credits

| Mass | Source | License |
|---|---|---|
| Simple cyst | [MedPix MPX1196, Erik S Storm (NLM)](https://openi.nlm.nih.gov/detailedresult?img=MPX1196_synpic26189&req=4) | CC BY‑NC‑ND, shown uncropped |
| Fibroadenoma | [S Bhimji MD, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Fibroadenoma.jpg) | CC BY‑SA 4.0 |
| Lipoma | [Hellerhoff, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Grosses_Lipom_der_Mamma_50W_-_MR_axial_T2_T1FSKM_und_Mammographie_-_001.jpg) | CC BY‑SA 4.0 |
| Phyllodes tumour | [Hellerhoff, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Phylloidestumor_der_Mamma_-_Mammographie.jpg) | CC BY‑SA 3.0 |
| Intraductal papilloma* | [SCiardullo, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:N%C3%B3dulo_BR_3_Magnificaci%C3%B3n_en_incidencia_CC.JPG) | CC BY‑SA 4.0 |
| Fat necrosis | [Hellerhoff, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Postoperative_Liponekrose_der_Mamma_86W_-_MG_-_001.jpg) | CC BY‑SA 4.0 |
| Radial scar | [Trombadori et al., La Radiologia Medica 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8154762/) | CC BY 4.0 |
| Invasive ductal carcinoma | [SCiardullo, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:N%C3%B3dulo_BR_5_proyecci%C3%B3n_CC.JPG) | CC BY‑SA 4.0 |
| Invasive lobular carcinoma* | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Mammogram_with_subtle_cancer.jpg) | Public domain |
| Mucinous carcinoma* | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Mammo_breast_cancer.jpg) | Public domain |

\* The source does not name the exact type; the image shows the typical look and the card says so. Images under CC BY‑SA are cropped and keep their license.

## License

Code: MIT (see `LICENSE`). Data: UCI Mammographic Mass, CC BY 4.0. Images: their own licenses, listed above.

---

## بالعربي

**Mass Check** أداة بتاخد وصف الكتلة من تقرير الماموجرام (السن، والشكل، والحافة) وتطلّع احتمال إنها خبيثة، وتوضح كل وصف أثّر في الرقم قد إيه.

- الموديل Logistic Regression اتدرب على **887** حالة اتأكدت بالعينة من داتا UCI.
- على حالات مشافهاش: الدقة **80.8%**، و AUC **0.87**، وبيمسك **83.1%** من الحالات الخبيثة عند حد 50%.
- BI‑RADS مش من المدخلات، لأنه حكم الدكتور نفسه، والموديل لو اتعلم منه هيقلّد الدكتور.
- فيه معرض لعشر أنواع كتل بصور ماموجرام حقيقية، وشخصية اسمها **دوت** بتعمل جولة في الصفحة لما تدوس **Demo**.
- الصفحة شغالة بالعربي والإنجليزي، وفاتح وداكن، وعلى الموبايل.

**التشغيل:** `python run.py`، وده بيدرّب الموديل ويفتح الصفحة في المتصفح على طول. **الرفع على cPanel:** نزّل `mass-check-site.zip` من آخر Release، وارفعه على `public_html` وفكّه هناك.

> للتعلم ولمقارنة الرأي بس. مش أداة تشخيص.
