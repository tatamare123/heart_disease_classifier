# Predicția Afecțiunilor Cardiace folosind XGBoost

Acest proiect utilizează algoritmul **XGBoost (Extreme Gradient Boosting)** pentru antrenarea unui model de clasificare binară, având ca scop predicția prezenței afecțiunilor cardiace pe baza unui set de date clinice complexe (setul de date *Heart Disease* de la UCI Machine Learning Repository). Proiectul acoperă întregul pipeline de Machine Learning: preprocesare, imputare adaptivă, encodare, optimizarea hiperparametrilor și analiza importanței caracteristicilor.

---

## 📊 Structura și Fluxul Proiectului

### 1. Preluarea Datelor & Analiza Exploratorie (EDA)
* **Sursa**: Setul de date Heart Disease (ID: 45 din `ucimlrepo`).
* **Transformare Binară**: Variabila țintă originală `num` (valori de la 0 la 4 indicând severitatea bolii) este transformată într-o problemă binară:
  * `0` — **Sănătos**
  * `1` (provenit din fostele clase 1-4) — **Bolnav**
* **Evaluare**: Setul de date de test conține 61 de instanțe, fiind destul de echilibrat (33 persoane sănătoase și 28 bolnave).

### 2. Preprocesarea Datelor
* **Train/Test Split**: Împărțirea datelor s-a realizat în proporție de **80% pentru antrenare** și **20% pentru testare**, utilizând tehnica de stratificare (`stratify=y_binary`) din biblioteca `scikit-learn` pentru a păstra proporția nativă a claselor în ambele seturi.
* **Imputarea Valorilor Lipsă**:
  * Pentru **coloanele numerice**, valorile lipsă sunt înlocuite cu *valorile mediane* calculate strict pe intervalul de vârstă 35-55 de ani (unde au fost identificate omisiunile).
  * Pentru **coloanele categoriale**, s-a utilizat *Moda* (`mode()`), înlocuind valorile nule cu cele mai frecvente apariții.
* **Encodare**: S-a aplicat procedura `LabelEncoding` pentru transformarea variabilelor categoriale în format numeric. Deoarece XGBoost se bazează pe arbori de decizie, **nu a fost necesară scalarea datelor**.

---

## ⚙️ Modelare și Evaluare

Proiectul a evaluat atât o variantă de bază (Baseline), cât și o rețea extinsă de combinații prin tehnica de tuning a hiperparametrilor pe următoarele intervale:
* `max_depth`: `[3, 4, 6, 8, 10]`
* `n_estimators`: `[50, 100, 150, 200, 300]`
* `learning_rate`: `[0.01, 0.05, 0.1, 0.2, 0.3]`

### 📈 Comparație Rezultate Performanță

| Model | Configurație | Acuratețe Test | Precizie (Bolnav) | Recall (Bolnav) | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Model Baseline** | Parametri impliciți | 85.00% | 79.00% | 93.00% | 85.00% |
| **Cel Mai Bun Model**| `Depth: 3`, `N_est: 50`, `LR: 0.2` | **88.52%** | **84.00%** | **93.00%** | **89.00%** |

### 🔍 Interpretarea Medicală a Matricelor de Confuzie
* **Modelul Baseline**: A clasificat corect 26 din 28 de bolnavi, dar a generat 7 alarme false (persoane sănătoase clasificate drept bolnave).
* **Cel Mai Bun Model**: Păstrează un **Recall excelent de 93.00%** (esențial în medicină pentru a nu rata pacienții reali), reducând în același timp numărul de alarme false de la 7 la **doar 5 cazuri** (creșterea preciziei la 84.00%).

> 💡 *Concluzie:* Algoritmul este optimizat implicit pentru siguranță medicală, preferând o investigație suplimentară în cazul unui rezultat fals pozitiv decât ignorarea unui pacient real (doar 2 cazuri de Fals Negativ).

---

## 🔑 Importanța Caracteristicilor (Feature Importance)

Analiza realizată pe modelul de bază utilizând metrica **Gain** indică topul celor mai relevante trăsături clinice în stabilirea diagnosticului de către XGBoost:

1. **`thal`** (Thalassemia) — De departe cea mai dominantă caracteristică din model.
2. **`ca`** (Numărul de vase majore colorate prin fluoroscopie).
3. **`cp`** (Tipul durerii în piept - Chest Pain).
4. **`sex`** (Sexul pacientului).

*Observație metodologică:* Spre deosebire de coeficientul de corelație clasic (care surprinde doar dependențele liniare), modelul XGBoost reușește să scoată în evidență importanța unor trăsături precum `thal` și `cp` datorită capacității sale native de a procesa interacțiuni neliniare și complexe între variabile. La polul opus, caracteristicile `fbs` (glicemia à jeun), `restecg` și `chol` au avut cel mai scăzut impact în deciziile modelului.

---

## 🛠️ Ghid de Rulare și Dependențe

### Cerințe Preremediate
Asigurați-vă că aveți Python instalat împreună cu următoarele biblioteci software:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost ucimlrepo
