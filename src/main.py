import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
# 1. Fetch dataset
heart_disease = fetch_ucirepo(id=45)

# 2. Date (ca pandas dataframes)
X = heart_disease.data.features
y = heart_disease.data.targets

print("--- INFO DATASET ---")
X.info()  # Afișează tipurile de date și n

print("\n--- TIPURI DE DATE (DTYPES) ---")
print(X.dtypes)

sns.set_style("whitegrid", {'axes.grid': True, 'grid.linestyle': '-'})
multi_stats = y['num'].value_counts().sort_index().reset_index()
multi_stats.columns = ['Clasa', 'Număr Instanțe']
multi_stats['Procent (%)'] = (y['num'].value_counts(normalize=True).sort_index().values * 100).round(2)

print("\nDistribuția Detaliată a Claselor:")
print(multi_stats.to_string(index=False))

# Grafic Multi-clasă
plt.figure(figsize=(10, 6))
ax1 = sns.countplot(x='num', data=y, palette='viridis', edgecolor='black')

# Adăugare etichete (doar numărul de instanțe)
for p in ax1.patches:
    ax1.annotate(f'{int(p.get_height())}',
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', xytext=(0, 5), textcoords='offset points')

plt.title('Distribuția Claselor (0 = Sănătos, 1-4 = Boală Cardiacă)')
plt.xlabel('Clasa (Severitate)')
plt.ylabel('Număr de Instanțe')
plt.ylim(0, max(y['num'].value_counts()) + 20)
plt.show()



y_binary = (y['num'] > 0).astype(int)

bin_counts = y_binary.value_counts().sort_index()
binary_stats = pd.DataFrame({
    'Etichetă': ['Sănătoși', 'Bolnavi'],
    'Număr Instanțe': bin_counts.values,
    'Procent (%)': (bin_counts.values / bin_counts.sum() * 100).round(2)
})

print("\nDistribuția Binară (Sănătoși vs Bolnavi):")
print(binary_stats.to_string(index=False))

# Grafic Binar
plt.figure(figsize=(8, 6))
# Culori similare cu cele din imagine: Albastru deschis și Roz
ax2 = sns.barplot(x='Etichetă', y='Număr Instanțe', data=binary_stats, palette=['#66b3ff', '#ff9999'], edgecolor='black')

# Adăugare etichete (Număr și Procent în paranteză)
for i, p in enumerate(ax2.patches):
    height = p.get_height()
    perc = binary_stats.loc[i, 'Procent (%)']
    ax2.annotate(f'{int(height)} ({perc}%)',
                (p.get_x() + p.get_width() / 2., height),
                ha='center', va='bottom', xytext=(0, 5),
                textcoords='offset points', fontweight='bold')

plt.title('Distribuția Claselor: Sănătoși vs. Bolnavi', fontsize=14)
plt.xlabel('Etichetă')
plt.ylabel('Număr de Instanțe')
plt.ylim(0, max(binary_stats['Număr Instanțe']) + 30)
plt.show()

duplicatedExists = X.duplicated().any()
print("\nDuplicates exists:", duplicatedExists)

duplicatedValues = X[X.duplicated()]
print("\nDuplicated Values:")
print(duplicatedValues.to_string(index=False))
nullValues = X.isnull()
print("\nNull Values:")
print(nullValues)

null_rows = X[X.isnull().any(axis=1)]
print("\nRows with null values:")
print(null_rows)

print("\nNumber of rows with null values:", null_rows.shape[0])

subset = X[(X['age'] >= 35) & (X['age'] <= 55)]
medians = subset.median(numeric_only=True)
X = X.fillna(medians)
print("\nValori nule", X.isnull().any())

stats = X.describe()
print("\nStatistics:", stats)
print(stats)

coloane_numerice = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']
numeric_X = X[coloane_numerice]
numericStats = numeric_X.describe(percentiles=[0.25, 0.5, 0.75])
numericStats = numericStats.T
numericStats = numericStats[['mean', 'std', 'min', '25%', '50%', '75%', 'max']]

print("\nTabel de statistici descriptive pentru trăsături numerice:")
print(numericStats)
numericStatsAll = numeric_X.describe()
print(numericStatsAll)
numeric_X.hist(figsize=(13, 10))
plt.show()



Q1 = numeric_X.quantile(0.25)
Q3 = numeric_X.quantile(0.75)
IQR = Q3 - Q1


lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = (numeric_X < lower_bound) | (numeric_X > upper_bound)

outlier_counts = outliers.sum()

print("Număr de outlier-i pe fiecare coloană:")
print(outlier_counts)

rows_with_outliers = numeric_X[outliers.any(axis=1)]
print("\nRânduri cu cel puțin un outlier:")
print(rows_with_outliers)
print("\nnr rows with outliers", rows_with_outliers.shape[0])
plt.figure()
plt.hist(outlier_counts)
plt.title("Histogramă pentru numărul de outlieri pe trăsătură")
plt.xlabel("Număr outlieri")
plt.ylabel("Frecvență")
plt.show()

coloane_categoriale = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']

for col in coloane_categoriale:
    count = X[col].value_counts()
    percent = X[col].value_counts(normalize= True) * 100

    statistici_categoriale = pd.DataFrame({'Nr.': count, 'Procent %': percent.round(2)})

    print(f"--- Distribuția pentru trăsătura: {col} ---")
    print(statistici_categoriale)
    print("\n")


date_analiza = pd.concat([numeric_X, y], axis=1)
matriceCorelatie = abs(date_analiza.corr())
print("\nMatricea de corelatie", matriceCorelatie)

target = y.columns[0]
corelatii_target = matriceCorelatie[target].sort_values(ascending=False)

print("Corelația trăsăturilor cu Target-ul:")
print(corelatii_target)
plt.figure(figsize=(12, 8))
sns.heatmap(matriceCorelatie, annot=True, fmt=".2f", cmap='RdBu_r', center=0)
plt.title('Matricea de Corelație a trasaturilor cu Target')
plt.show()

top_2_features = corelatii_target.abs().sort_values(ascending=False).index[1:3]
print(f"\nCele mai informative 2 trăsături identificate: {list(top_2_features)}")


bottom_2_features = corelatii_target.abs().sort_values(ascending=True).head(2).index
print(f"Trăsături puțin relevante: {list(bottom_2_features)}")

for col in top_2_features:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=date_analiza, x=target, y=col, palette='Set2')
    plt.title(f'Distribuția {col} în funcție de Target')
    plt.grid(axis='y', alpha=0.3)
    plt.show()


date_analiza_mod = date_analiza.copy()


date_analiza_mod['target_binar'] = date_analiza_mod[target].replace([1, 2, 3, 4], 1)


for col in top_2_features:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=date_analiza_mod, x='target_binar', y=col, palette='Set2')

    plt.title(f'Distribuția {col} (Sănătos vs Bolnav)')
    plt.xlabel('Categorie')
    plt.ylabel(col)

    plt.xticks([0, 1], ['Sănătos', 'Bolnav'])

    plt.grid(axis='y', alpha=0.3)
    plt.show()


#Aici incepe efectiv parte a 2 a
print("=" * 30)
print("Partea a 2 a si a 3 a")
#Preprocesare
#train/test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary,
    test_size=0.2,
    random_state=42,
    stratify=y_binary   # păstrăm proporția claselor în ambele seturi
)
print(f"Train size: {X_train.shape[0]} instanțe")
print(f"Test size:  {X_test.shape[0]} instanțe")
print(f"\nDistribuție clase în train:\n{y_train.value_counts()}")
print(f"\nDistribuție clase în test:\n{y_test.value_counts()}")

#Imputare
subset_train = X_train[(X_train['age'] >= 35) & (X_train['age'] <= 55)]
medians_train = subset_train[coloane_numerice].median()


modes_train = X_train[coloane_categoriale].mode().iloc[0]


X_train[coloane_numerice] = X_train[coloane_numerice].fillna(medians_train)
X_train[coloane_categoriale] = X_train[coloane_categoriale].fillna(modes_train)


X_test[coloane_numerice] = X_test[coloane_numerice].fillna(medians_train)
X_test[coloane_categoriale] = X_test[coloane_categoriale].fillna(modes_train)

print("\nNull values după imputare (train):", X_train.isnull().any().any())
print("Null values după imputare (test): ", X_test.isnull().any().any())

#Encodare
le = LabelEncoder()

for col in coloane_categoriale:

    le.fit(X_train[col])
    X_train[col] = le.transform(X_train[col])
    X_test[col]  = le.transform(X_test[col])

print("\nTipuri de date după encoding:")
print(X_train.dtypes)

#Functii pentru evaluarea modelului

print("\n--- X_train (primele 5 rânduri) ---")
print(X_train.head())

print(f"\nShape X_train: {X_train.shape}")
print(f"Shape X_test:  {X_test.shape}")
print(f"Shape y_train: {y_train.shape}")
print(f"Shape y_test:  {y_test.shape}")



def evalueaza_model(model, X_tr, X_te, y_tr, y_te, nume_experiment=""):
    y_pred_train = model.predict(X_tr)
    y_pred_test  = model.predict(X_te)

    acc_train = accuracy_score(y_tr, y_pred_train)
    acc_test  = accuracy_score(y_te, y_pred_test)
    prec      = precision_score(y_te, y_pred_test)
    rec       = recall_score(y_te, y_pred_test)
    f1        = f1_score(y_te, y_pred_test)

    print(f"\n{'='*55}")
    print(f"  {nume_experiment}")
    print(f"{'='*55}")
    print(f"  Accuracy  TRAIN : {acc_train:.4f}")
    print(f"  Accuracy  TEST  : {acc_test:.4f}")
    print(f"  Precision TEST  : {prec:.4f}")
    print(f"  Recall    TEST  : {rec:.4f}")
    print(f"  F1-Score  TEST  : {f1:.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_te, y_pred_test,
                                target_names=["Sănătos", "Bolnav"]))

    # Matrice de confuzie
    cm = confusion_matrix(y_te, y_pred_test)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Sănătos", "Bolnav"],
                yticklabels=["Sănătos", "Bolnav"])
    plt.title(f'Matrice de Confuzie – {nume_experiment}')
    plt.ylabel('Valoare Reală')
    plt.xlabel('Valoare Prezisă')
    plt.tight_layout()
    plt.show()

    return {
        'experiment': nume_experiment,
        'acc_train': acc_train,
        'acc_test': acc_test,
        'precision': prec,
        'recall': rec,
        'f1': f1
    }


rezultate = []


# EXPERIMENT 0 – Baseline (parametri impliciți)


model_0 = XGBClassifier(
    random_state=42,
    eval_metric='logloss',
    use_label_encoder=False
)
model_0.fit(X_train, y_train)
rez_0 = evalueaza_model(model_0, X_train, X_test, y_train, y_test,
                        "Exp 0 – Baseline")
rezultate.append(rez_0)

best_model_data = None
worst_model_data = None

v_max_depth = [3, 4, 6, 8, 10]

v_n_estimators = [50, 100, 150, 200, 300]

v_learning_rate = [0.01, 0.05, 0.1, 0.2, 0.3]

for depth in v_max_depth:
    for n_est in v_n_estimators:
        for lr in v_learning_rate:
            nume_experiment = f"Depth:{depth}, N_est:{n_est}, LR:{lr}"

            model = XGBClassifier(
                max_depth=depth,
                n_estimators=n_est,
                learning_rate=lr,
                random_state=42,
                eval_metric='logloss',

            )

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)


            acc = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)
            cr = classification_report(y_test, y_pred, target_names=['Sănătos', 'Bolnav'])

            date_curente = {
                'experiment': nume_experiment,
                'acc': acc,
                'cm': cm,
                'cr': cr,
                'params': {'Depth': depth, 'N_est': n_est, 'LR': lr}
            }

            # Logica de reținere pentru cel mai bun model (după acuratețe)
            if best_model_data is None or acc > best_model_data['acc']:
                best_model_data = date_curente

            # Logica de reținere pentru cel mai slab model
            if worst_model_data is None or acc < worst_model_data['acc']:
                worst_model_data = date_curente



def afiseaza_rezultat_final(date_model, titlu):
    print("\n" + "=" * 60)
    print(f"{titlu.upper()}")
    print(f"Configurație: {date_model['experiment']}")
    print(f"Acuratețe Test: {date_model['acc']:.4f}")
    print("-" * 30)
    print("CLASSIFICATION REPORT:")
    print(date_model['cr'])
    print("-" * 30)

    # Afișare Matrice de Confuzie vizuală
    plt.figure(figsize=(5, 4))
    sns.heatmap(date_model['cm'], annot=True, fmt='d', cmap='Blues',
                xticklabels=['Sănătos', 'Bolnav'],
                yticklabels=['Sănătos', 'Bolnav'])
    plt.title(f"Matrice Confuzie: {titlu}")
    plt.xlabel('Valoare Prezisă')
    plt.ylabel('Valoare Reală')
    plt.show()


# Printăm doar cel mai bun si cel mai slab model
afiseaza_rezultat_final(best_model_data, "Cel mai bun model")
afiseaza_rezultat_final(worst_model_data, "Cel mai slab model")


# IMPORTANȚA CARACTERISTICILOR (pe modelul de baza)

importante = pd.Series(
    model_0.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(x=importante.values, y=importante.index, palette='viridis')
plt.title('Importanța Caracteristicilor – Model Baseline XGBoost')
plt.xlabel('Importanță (gain)')
plt.tight_layout()
plt.show()

print("\nTop 5 caracteristici importante (XGBoost):")
print(importante.head(5))

