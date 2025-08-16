#!/usr/bin/env python
# coding: utf-8

# # Loading Data

# In[64]:


import pandas as pd
import numpy as np
import sys
assert sys.version_info >= (3, 5)
import sklearn
assert sklearn.__version__ >= "0.20"
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedShuffleSplit

get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.rc('axes', labelsize=14)
mpl.rc('xtick', labelsize=12)
mpl.rc('ytick', labelsize=12)

np.random.seed(42)


# CSV File Data from Data from

# In[65]:


file = 'BD FASE_IA - reducida.xlsx'
df = pd.read_excel(file, sheet_name='BD_IA')
df # Show All The Values From The File


# Intimate variables are the owner of a specific subject that exists in itself or within the subject
# Extrinsic variables are those not essential or inherent to the subject that is characterizing
# 

# In[66]:


# Convert number, where you can't
df['SEMANAS DL'] = pd.to_numeric(df['SEMANAS DL'], errors='coerce')

# Eliminate the ranks where the week_num is nan (that is, where it was not numerical)
df = df.dropna(subset=['SEMANAS DL'])

# (Optional) Eliminate the auxiliary column and stay alone with 'Week'
df = df.drop(columns=['SEMANAS DL'])
# I eliminate the ranks where the duration of the treatment of weeks is not number
df


# In[67]:


df.describe() # Show Information about Each Column Such As Name, Count, Mean, Std, Min


# In[68]:


# Responsible columns
cols_res = ["INTENSIDAD", "TOTAL_OSW", "%DISCAP", "NIVEL_OSW", "OP_PCTE"]
cols_res_tot = ["INTENSIDAD", "TOTAL_OSW", "%DISCAP", "NIVEL_OSW", "OP_PCTE", "OP_FISIO"]

# Responsions with Continuous Values
cols_res_conti = ["INTENSIDAD", "TOTAL_OSW", "%DISCAP"]

# Intrinsic Values
cols_intrin = [
    "EDAD(agrup)", "SEXO", "CONVIVENCIA", "N.EDUCATIVO", "SL",
    "IMC(agrup)", "COLUMNA", "ENF.CRÓNICA",
    "NIVEL_SBST", "NIVEL_TKS",
    "OP100", "TOTAL_TKS", "TOTAL_SBST"
]

# Extrinsic Values
cols_extrin = [
    "RESIDENCIA", "A.FISICA", "FÁRMACOS", "EDUCACIÓN", 
    "MODALIDAD", "TTO", "NºSESIONES", "NºCOLUMNA", "HTOX", "CALIDAD"
]

# Questionnaire type variables (total values)
# cols_cuestionarios = ["op100", "TKS Total", "Total_sbst"]


# # Data histograms

# In[69]:


df[cols_intrin + cols_extrin + cols_res_tot].hist(bins=50, figsize=(20, 15))
plt.suptitle("Histogramas de las variables selecciondas", fontsize=16)
plt.tight_layout()
plt.show()


# In[70]:


df.isnull().values.any()
df = df.fillna(0)


# # Results Histogram

# In[71]:


dfRes = df[cols_res].copy()
dfRes.hist(bins=50, figsize=(10,10))


# Labelecoder covides categorical values of text in integers. But as Labelencoder works with one column at the same time, so I create the multicolumnlallencoder where you can use labelite with several columns. For these data it is not necessary since all the variables are number a cell.

# In[72]:


from sklearn.preprocessing import LabelEncoder

class MultiColumnLabelEncoder:
    
    def __init__(self, columns = None):
        self.columns = columns # List of column to encode
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        '''
        Transforms columns of X specified in self.columns using
        LabelEncoder(). If no columns specified, transforms all
        columns in X.
        '''
        
        output = X.copy()
        
        if self.columns is not None:
            for col in self.columns:
                output[col] = LabelEncoder().fit_transform(output[col])
        else:
            for colname, col in output.iteritems():
                output[colname] = LabelEncoder().fit_transform(col)
        
        return output
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


# # Pipelines

# In[73]:


from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

pd.set_option('future.no_silent_downcasting', True)
df = df.replace('NO CONTESTA', np.nan) # I eliminate the cell does not answer that it is the only one with text.


cat_encoder = OneHotEncoder()

num_attribs = ['OP100','TOTAL_TKS','TOTAL_SBST','NºSESIONES','NºCOLUMNA']
cat_attribs = ['EDAD(agrup)','SEXO','CONVIVENCIA','N.EDUCATIVO','SL','IMC(agrup)',
               'COLUMNA','ENF.CRÓNICA','NIVEL_SBST','NIVEL_TKS','RESIDENCIA','A.FISICA',
               'FÁRMACOS','EDUCACIÓN','MODALIDAD','TTO','NºSESIONES','NºCOLUMNA','HTOX','CALIDAD'
               ]
num_pipeline = Pipeline([
        ('label_encoder', MultiColumnLabelEncoder(cat_attribs)),
        ('imputer', SimpleImputer(strategy="median")),
        ('scale', MinMaxScaler()),
    ])
num_pipeline_noescalado = Pipeline([
        ('label_encoder', MultiColumnLabelEncoder(cat_attribs)),
        ('imputer', SimpleImputer(strategy="median")),
        # ('STD_Scaler', Standardscaler (),
    ])
num_pipeline_norm = Pipeline([('scale', MinMaxScaler()),])
df_prepared_norm = pd.DataFrame(num_pipeline.fit_transform(df), columns=df.columns, index=df.index)

# DEFINE NEW DATAFRAMES FOR LABELS (Y)
df_prepared_y = []
df_prepared_intrin = []
df_prepared_extrin = []
df_prepared_both = []
for res in cols_res:
  df_prepared_y_1 = pd.DataFrame(num_pipeline_noescalado.fit_transform(df), columns=df.columns, index=df.index)
  df_prepared_tot = pd.DataFrame(num_pipeline.fit_transform(df), columns=df.columns, index=df.index)

  df_prepared_in = df_prepared_tot[cols_intrin].copy()
  df_prepared_ex = df_prepared_tot[cols_extrin].copy()
  df_prepared_bo = df_prepared_tot[cols_intrin+cols_extrin].copy()

  df_prepared_in[res] = df_prepared_y_1[res]
  df_prepared_ex[res] = df_prepared_y_1[res]
  df_prepared_bo[res] = df_prepared_y_1[res]

  df_prepared_y.append(df_prepared_y_1)
  df_prepared_intrin.append(df_prepared_in)
  df_prepared_extrin.append(df_prepared_ex)
  df_prepared_both.append(df_prepared_bo)

df_prepared = pd.DataFrame(num_pipeline.fit_transform(df), columns=df.columns, index=df.index)

print(cols_res)



# In[74]:


from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import KBinsDiscretizer

# We define dataframes with the appropriate columns
df_intrin = df[cols_intrin + cols_res].copy()
df_extrin = df[cols_extrin + cols_res].copy()
df_both = df[cols_intrin + cols_extrin + cols_res].copy()

df_prepared_intrin = [df_intrin] * len(cols_res)
df_prepared_extrin = [df_extrin] * len(cols_res)
df_prepared_both = [df_both] * len(cols_res)

X_train_in_l = []
X_test_in_l = []

X_train_ex_l = []
X_test_ex_l = []

X_train_bo_l = []
X_test_bo_l = []

y_train_in_l = []
y_test_in_l = []

y_train_ex_l = []
y_test_ex_l = []

y_train_bo_l = []
y_test_bo_l = []

cont = 0

for res in cols_res:
    df_in = df_prepared_intrin[cont]
    df_ex = df_prepared_extrin[cont]
    df_bo = df_prepared_both[cont]

    # Intrinsic
    X_in = df_in.drop(columns=[res])
    y_in = df_in[res]
    y_in_bin = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='quantile').fit_transform(y_in.values.reshape(-1, 1)).ravel()
    sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_idx, test_idx in sss_in.split(X_in, y_in_bin):
        X_train_in, X_test_in = X_in.iloc[train_idx], X_in.iloc[test_idx]
        y_train_in, y_test_in = y_in.iloc[train_idx], y_in.iloc[test_idx]

    # Extrinsic
    X_ex = df_ex.drop(columns=[res])
    y_ex = df_ex[res]
    y_ex_bin = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='quantile').fit_transform(y_ex.values.reshape(-1, 1)).ravel()
    sss_ex = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_idx, test_idx in sss_ex.split(X_ex, y_ex_bin):
        X_train_ex, X_test_ex = X_ex.iloc[train_idx], X_ex.iloc[test_idx]
        y_train_ex, y_test_ex = y_ex.iloc[train_idx], y_ex.iloc[test_idx]

    # Combined
    X_bo = df_bo.drop(columns=[res])
    y_bo = df_bo[res]
    y_bo_bin = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='quantile').fit_transform(y_bo.values.reshape(-1, 1)).ravel()
    sss_bo = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_idx, test_idx in sss_bo.split(X_bo, y_bo_bin):
        X_train_bo, X_test_bo = X_bo.iloc[train_idx], X_bo.iloc[test_idx]
        y_train_bo, y_test_bo = y_bo.iloc[train_idx], y_bo.iloc[test_idx]

    # Save results
    X_train_in_l.append(X_train_in)
    X_test_in_l.append(X_test_in)
    y_train_in_l.append(y_train_in)
    y_test_in_l.append(y_test_in)

    X_train_ex_l.append(X_train_ex)
    X_test_ex_l.append(X_test_ex)
    y_train_ex_l.append(y_train_ex)
    y_test_ex_l.append(y_test_ex)

    X_train_bo_l.append(X_train_bo)
    X_test_bo_l.append(X_test_bo)
    y_train_bo_l.append(y_train_bo)
    y_test_bo_l.append(y_test_bo)

    cont += 1


# # Selecting best features with selectkbest and extraratree

# In[75]:


from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

# Basic pipeline for normalization of numerical variables
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy="median")),
    ('scaler', MinMaxScaler()),
])

# === Prepare standardized sets ===
df_prepared_norm_intrin = pd.DataFrame(
    num_pipeline.fit_transform(df[cols_intrin]),
    columns=cols_intrin,
    index=df.index
)

df_prepared_norm_extrin = pd.DataFrame(
    num_pipeline.fit_transform(df[cols_extrin]),
    columns=cols_extrin,
    index=df.index
)

df_prepared_norm_both = pd.DataFrame(
    num_pipeline.fit_transform(df[cols_intrin + cols_extrin]),
    columns=cols_intrin + cols_extrin,
    index=df.index
)

# === Best features for intrinsic ===
print("\ nbest features for intrinsic \ n")
for res in cols_res:
    X = df_prepared_norm_intrin
    y = df[res].copy()

    bestfeatures = SelectKBest(score_func=f_regression, k=4)
    fit = bestfeatures.fit(X, y)

    dfscores = pd.DataFrame(fit.scores_, columns=["Score"])
    dfcolumns = pd.DataFrame(X.columns, columns=["Specs"])
    featureScores = pd.concat([dfcolumns, dfscores], axis=1)

    print(f"\nTop 10 intrinsic features for target: {res}")
    # print (featurescores.nlarges (10, 'score'))

# === Best features for extrinsic ===
print("\ nbest features for extrinsic \ n")
for res in cols_res:
    X = df_prepared_norm_extrin
    y = df[res].copy()

    bestfeatures = SelectKBest(score_func=f_regression, k=4)
    fit = bestfeatures.fit(X, y)

    dfscores = pd.DataFrame(fit.scores_, columns=["Score"])
    dfcolumns = pd.DataFrame(X.columns, columns=["Specs"])
    featureScores = pd.concat([dfcolumns, dfscores], axis=1)

    print(f"\nTop 10 extrinsic features for target: {res}")
    # print (featurescores.nlarges (10, 'score'))

# === Best features for bot ===
print("\ nbest features for that")
for res in cols_res:
    X = df_prepared_norm_both
    y = df[res].copy()

    bestfeatures = SelectKBest(score_func=f_regression, k=4)
    fit = bestfeatures.fit(X, y)

    dfscores = pd.DataFrame(fit.scores_, columns=["Score"])
    dfcolumns = pd.DataFrame(X.columns, columns=["Specs"])
    featureScores = pd.concat([dfcolumns, dfscores], axis=1)

    print(f"\nTop 10 combined features for target: {res}")
    print(featureScores.nlargest(10, 'Score'))


# In[76]:


from sklearn.ensemble import ExtraTreesRegressor
import matplotlib.pyplot as plt
import pandas as pd

# === intrinsa ===
print("\ nbest features for intrinsic \ n")
for res in cols_res:
    X = df_prepared_norm_intrin.copy()
    y = df[res].copy()

    model = ExtraTreesRegressor(random_state=42)
    model.fit(X, y)

    feat_importances = pd.Series(model.feature_importances_, index=X.columns)
    print(f"\nTop 10 intrinsic features for target: {res}")
    # print (feat_importances.nlarges (10))

    feat_importances.nlargest(10).plot(kind='barh')
    # PLT.title (F "Top 10 intrinsic features for {res}")
    # PLT.XLABEL ("feature importance")
    # Plt.tight_layout ()
    # Plt.show ()

# === Extrinsa ===
print("\ nbest features for extrinsic \ n")
for res in cols_res:
    X = df_prepared_norm_extrin.copy()
    y = df[res].copy()

    model = ExtraTreesRegressor(random_state=42)
    model.fit(X, y)

    feat_importances = pd.Series(model.feature_importances_, index=X.columns)
    print(f"\nTop 10 extrinsic features for target: {res}")
    # print (feat_importances.nlarges (10))

    feat_importances.nlargest(10).plot(kind='barh')
    plt.title(f"Top 10 Extrinsic Features for {res}")
    plt.xlabel("Feature Importance")
    plt.tight_layout()
    # Plt.show ()

# === Combined ===
print("\ nbest features for that")
for res in cols_res:
    X = df_prepared_norm_both.copy()
    y = df[res].copy()

    model = ExtraTreesRegressor(random_state=42)
    model.fit(X, y)

    feat_importances = pd.Series(model.feature_importances_, index=X.columns)
    print(f"\nTop 10 combined features for target: {res}")
    print(feat_importances.nlargest(10))

    # feat_importances.nlarges (10) .ploot (kind = 'barh')
    # PLT.title (F "Top 10 combined features for {res}")
    # PLT.XLABEL ("feature importance")
    # Plt.tight_layout ()
    # Plt.show ()


# In[77]:


print(cols_res)
labels_cat_res = []
for res in cols_res:
  df[res].unique()
  labels_cat_res.append(df[res].unique())


# In[78]:


labels_cat_res


# In[79]:


# We define a function to show the results
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report
import seaborn as sns; sns.set()

# The function receives 4 entry parameters that are intuited by their names

def mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, col_res_id, plot=True):
    from sklearn.metrics import classification_report
    import pandas as pd

    # Print metric
    print("\ n === metric train ===")
    print(classification_report(y_train, y_pred_train))

    print("\ n === metric test ===")
    print(classification_report(y_test, y_pred_test))

    # Convert Dataframe to save if you want
    df_train = pd.DataFrame({'true': y_train, 'pred': y_pred_train})
    df_test = pd.DataFrame({'true': y_test, 'pred': y_pred_test})

    if plot:
        labels = sorted(np.unique(np.concatenate((y_test, y_pred_test))))  # Ensure orderly labels
        cm = confusion_matrix(y_test, y_pred_test, labels=labels)
        plt.figure(figsize=(8, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="magma", square=True, 
                    xticklabels=labels, yticklabels=labels)
        plt.title("Confusion matrix (test)")
        plt.xlabel("Predicted class")
        plt.ylabel("True class")
        plt.show()

    return df_test, df_train


# In ACC_DF1 we will store the test data of the test data and at ACC_DF2 the tests
acc_df1 = pd.DataFrame(columns=['Classifier','df_intrin',  'df_extrin', 'df_both'])
acc_df2 = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin', 'df_both'])
acc_df1_f1 = pd.DataFrame(columns=['Classifier','df_intrin',  'df_extrin',  'df_both' ])
acc_df2_f1 = pd.DataFrame(columns=['Classifier','df_intrin',  'df_extrin',  'df_both'])
acc_df1_f1min = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin',  'df_both'])
acc_df2_f1min = pd.DataFrame(columns=['Classifier','df_intrin',  'df_extrin', 'df_both'])

acc_df_i = 0

# In ACC_DF1 we will store the test data of the test data and at ACC_DF2 the tests
acc_df1_2 = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin',  'df_both' ])
acc_df2_2 = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin',  'df_both'])
acc_df1_2_f1 = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin',  'df_both', ])
acc_df2_2_f1 = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin',  'df_both',])
acc_df1_2_f1min = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin',  'df_both', ])
acc_df2_2_f1min = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin', 'df_both', ])

# In ACC_DF1 we will store the test data of the test data and at ACC_DF2 the tests
acc_df1_3 = pd.DataFrame(columns=['Classifier','df_intrin',  'df_extrin',   'df_both' ])
acc_df2_3 = pd.DataFrame(columns=['Classifier','df_intrin',  'df_extrin',   'df_both' ])
acc_df1_3_f1 = pd.DataFrame(columns=['Classifier','df_intrin',  'df_extrin',   'df_both' ])
acc_df2_3_f1 = pd.DataFrame(columns=['Classifier','df_intrin',  'df_extrin',   'df_both' ])
acc_df1_3_f1min = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin',   'df_both' ])
acc_df2_3_f1min = pd.DataFrame(columns=['Classifier','df_intrin', 'df_extrin',   'df_both' ])

# In ACC_DF1 we will store the test data of the test data and at ACC_DF2 the tests
acc_df1_4 = pd.DataFrame(columns=['Classifier','df_intrin',   'df_extrin',   'df_both' ])
acc_df2_4 = pd.DataFrame(columns=['Classifier','df_intrin',   'df_extrin',   'df_both' ])
acc_df1_4_f1 = pd.DataFrame(columns=['Classifier','df_intrin',   'df_extrin',   'df_both' ])
acc_df2_4_f1 = pd.DataFrame(columns=['Classifier','df_intrin',   'df_extrin',   'df_both' ])
acc_df1_4_f1min = pd.DataFrame(columns=['Classifier','df_intrin',   'df_extrin',   'df_both' ])
acc_df2_4_f1min = pd.DataFrame(columns=['Classifier','df_intrin',   'df_extrin',   'df_both' ])

acc_df_i = 0


# # Models

# # 1 Gaussian

# In[80]:


import numpy as np
import pandas as pd
import seaborn as sns; sns.set()
import matplotlib.pyplot as plt

from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report
from sklearn.preprocessing import KBinsDiscretizer





# === Classification for an objective variable ===
# Cols_res = ['Intensity', 'Total_osw', '%disable

col_res_id = 4 # Variable to predict
y_train_raw = y_train_bo_l[col_res_id]
y_test_raw = y_test_bo_l[col_res_id]

discretizer = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='quantile')
y_train_cat = discretizer.fit_transform(y_train_raw.values.reshape(-1, 1)).ravel()
y_test_cat = discretizer.transform(y_test_raw.values.reshape(-1, 1)).ravel()

# === intrinsic ===
X_train_in = X_train_in_l[col_res_id]
X_test_in = X_test_in_l[col_res_id]
print("Used variables (intrinsic):", X_train_in.columns.tolist())
gnb_in = GaussianNB()
gnb_in.fit(X_train_in, y_train_cat)
y_pred_train_in = cross_val_predict(gnb_in, X_train_in, y_train_cat, cv=10)
y_pred_test_in = cross_val_predict(gnb_in, X_test_in, y_test_cat, cv=10)
report_in = classification_report(y_test_cat, y_pred_test_in, labels=[0, 1, 2], output_dict=True)

report_in_train = classification_report(y_train_cat, y_pred_train_in,labels=[0, 1, 2], output_dict=True)
print("== Naive Bayes model with intrinsic variables ==")
print('Precisión (train): {:.2f}'.format(gnb_in.score(X_train_in, y_train_cat)))
print('Precisión (test): {:.2f}'.format(gnb_in.score(X_test_in, y_test_cat)))

df_test_in, df_train_in = mostrar_resultados(
    y_test_cat, y_pred_test_in, y_train_cat, y_pred_train_in, "Intrínseco", True
)

# === Extrinso ===
X_train_ex = X_train_ex_l[col_res_id]
X_test_ex = X_test_ex_l[col_res_id]
print("Used variables (extrinsic):", X_train_ex.columns.tolist())
gnb_ex = GaussianNB()
gnb_ex.fit(X_train_ex, y_train_cat)
y_pred_train_ex = cross_val_predict(gnb_ex, X_train_ex, y_train_cat, cv=10)
y_pred_test_ex = cross_val_predict(gnb_ex, X_test_ex, y_test_cat, cv=10)
report_ex = classification_report(y_test_cat, y_pred_test_ex,labels=[0, 1, 2], output_dict=True)
report_ex_train = classification_report(y_train_cat, y_pred_train_ex,labels=[0, 1, 2], output_dict=True)
print("== Naive Bayes Model with extincial variables ==")
print('Precisión (train): {:.2f}'.format(gnb_ex.score(X_train_ex, y_train_cat)))
print('Precisión (test): {:.2f}'.format(gnb_ex.score(X_test_ex, y_test_cat)))

df_test_ex, df_train_ex = mostrar_resultados(
    y_test_cat, y_pred_test_ex, y_train_cat, y_pred_train_ex, "Extrínsecas", True
)

# === Combined ===
X_train_bo = X_train_bo_l[col_res_id]
X_test_bo = X_test_bo_l[col_res_id]
print("Used variables (combined):", X_train_bo.columns.tolist())
gnb_bo = GaussianNB()
gnb_bo.fit(X_train_bo, y_train_cat)
y_pred_train_bo = cross_val_predict(gnb_bo, X_train_bo, y_train_cat, cv=10)
y_pred_test_bo = cross_val_predict(gnb_bo, X_test_bo, y_test_cat, cv=10)
report_bo = classification_report(y_test_cat, y_pred_test_bo,labels=[0, 1, 2], output_dict=True)
report_bo_train = classification_report(y_train_cat, y_pred_train_bo,labels=[0, 1, 2], output_dict=True)
df_test_bo, df_train_bo = mostrar_resultados(
    y_test_cat, y_pred_test_bo, y_train_cat, y_pred_train_bo, "Combinadas", True
)

print("== Naive Bayes model with all the variables ==")
print('Precisión (train): {:.2f}'.format(gnb_bo.score(X_train_bo, y_train_cat)))
print('Precisión (test): {:.2f}'.format(gnb_bo.score(X_test_bo, y_test_cat))) 

# === Metric ===
acc_test = report_in['accuracy']
acc_train = report_in_train['accuracy']
acc_test_f1 = report_in['macro avg']['f1-score']
acc_train_f1 = report_in_train['macro avg']['f1-score']
acc_test_f1min = report_in.get(0, {}).get('f1-score', 0.0) or report_in.get('0', {}).get('f1-score', 0.0)
acc_train_f1min = report_in_train.get(0, {}).get('f1-score', 0.0) or report_in_train.get('0', {}).get('f1-score', 0.0)

acc_ex_test = report_ex['accuracy']
acc_ex_train = report_ex_train['accuracy']
acc_ex_test_f1 = report_ex['macro avg']['f1-score']
acc_ex_train_f1 = report_ex_train['macro avg']['f1-score']
acc_ex_test_f1min = report_ex.get(0, {}).get('f1-score', 0.0) or report_ex.get('0', {}).get('f1-score', 0.0)
acc_ex_train_f1min = report_ex_train.get(0, {}).get('f1-score', 0.0) or report_ex_train.get('0', {}).get('f1-score', 0.0)


acc_bo_test = report_bo['accuracy']
acc_bo_train = report_bo_train['accuracy']
acc_bo_test_f1 = report_bo['macro avg']['f1-score']
acc_bo_train_f1 = report_bo_train['macro avg']['f1-score']
acc_bo_test_f1min = report_bo.get(0, {}).get('f1-score', 0.0) or report_bo.get('0', {}).get('f1-score', 0.0)
acc_bo_train_f1min = report_bo_train.get(0, {}).get('f1-score', 0.0) or report_bo_train.get('0', {}).get('f1-score', 0.0)

# === Save in datafames ===
acc_df_i = 0  # or use += if there are more classifiers

acc_df1.loc[acc_df_i] = ["GaussianNB", str(acc_test), str(acc_ex_test), str(acc_bo_test)]
acc_df2.loc[acc_df_i] = ["GaussianNB", str(acc_train), str(acc_ex_train), str(acc_bo_train)]
acc_df1_f1.loc[acc_df_i] = ["GaussianNB", str(acc_test_f1), str(acc_ex_test_f1), str(acc_bo_test_f1)]
acc_df2_f1.loc[acc_df_i] = ["GaussianNB", str(acc_train_f1), str(acc_ex_train_f1), str(acc_bo_train_f1)]
acc_df1_f1min.loc[acc_df_i] = ["GaussianNB", str(acc_test_f1min), str(acc_ex_test_f1min), str(acc_bo_test_f1min)]
acc_df2_f1min.loc[acc_df_i] = ["GaussianNB", str(acc_train_f1min), str(acc_ex_train_f1min), str(acc_bo_train_f1min)]

acc_df_i += 1


# In[81]:


# === Save in datafames ===
# ACC_DF_I = 0 # O USA += If there are more classifiers

acc_df1.loc[acc_df_i] = ["GaussianNB", str(acc_test), str(acc_ex_test), str(acc_bo_test)]
acc_df2.loc[acc_df_i] = ["GaussianNB", str(acc_train), str(acc_ex_train), str(acc_bo_train)]
acc_df1_f1.loc[acc_df_i] = ["GaussianNB", str(acc_test_f1), str(acc_ex_test_f1), str(acc_bo_test_f1)]
acc_df2_f1.loc[acc_df_i] = ["GaussianNB", str(acc_train_f1), str(acc_ex_train_f1), str(acc_bo_train_f1)]
acc_df1_f1min.loc[acc_df_i] = ["GaussianNB", str(acc_test_f1min), str(acc_ex_test_f1min), str(acc_bo_test_f1min)]
acc_df2_f1min.loc[acc_df_i] = ["GaussianNB", str(acc_train_f1min), str(acc_ex_train_f1min), str(acc_bo_train_f1min)]

acc_df_i += 1


# In[82]:


acc_df1


# In[83]:


acc_df1_f1


# In[84]:


acc_df1_f1min


# In[85]:


acc_df2


# In[86]:


acc_df2_f1


# In[87]:


acc_df2_f1min


# # Complementnb

# In[88]:


from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report

# Evaluation function for complementnb
def evaluar_complementNB(X_train, X_test, y_train, y_test, nombre="Modelo", col_res_id=0):
    cnb = ComplementNB()
    cnb.fit(X_train, y_train)
    
    y_pred_train = cross_val_predict(cnb, X_train, y_train, cv=10)
    y_pred_test = cross_val_predict(cnb, X_test, y_test, cv=10)
    
    print(f"\n== ComplementNB con {nombre} ==")
    print("Precisión (train): {:.2f}".format(cnb.score(X_train, y_train)))
    print("Precisión (test): {:.2f}".format(cnb.score(X_test, y_test)))

    # Show metrics and confusion matrix
    mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, nombre, True)

    # Get test metrics
    report = classification_report(y_test, y_pred_test, labels=[0,1,2],zero_division=0, output_dict=True)

    acc = report["accuracy"]
    f1_macro = report["macro avg"]["f1-score"]
    f1_clase0 = report.get(0, {}).get("f1-score", 0.0) or report.get("0", {}).get("f1-score", 0.0)

    return acc, f1_macro, f1_clase0

# === Inputs ===
col_res_id = 4  # IU

y_train_raw = y_train_bo_l[col_res_id]
y_test_raw = y_test_bo_l[col_res_id]

discretizer = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='quantile')
y_train = discretizer.fit_transform(y_train_raw.values.reshape(-1, 1)).ravel()
y_test = discretizer.transform(y_test_raw.values.reshape(-1, 1)).ravel()

# Make sure you have made the discreetization if you need it:
# y_train_cat = ... / y_test_cat = ...

# === intrinsa ===
acc_in, f1_in, f1min_in = evaluar_complementNB(
    X_train_in_l[col_res_id],
    X_test_in_l[col_res_id],
    y_train,
    y_test,
    "Intrínseco",
    col_res_id
)

# === Extrinsa ===
acc_ex, f1_ex, f1min_ex = evaluar_complementNB(
    X_train_ex_l[col_res_id],
    X_test_ex_l[col_res_id],
    y_train,
    y_test,
    "Extrínseco",
    col_res_id
)

# === Combined ===
acc_bo, f1_bo, f1min_bo = evaluar_complementNB(
    X_train_bo_l[col_res_id],
    X_test_bo_l[col_res_id],
    y_train,
    y_test,
    "Combinado",
    col_res_id
)

# === Save in DataFrames (if you wish)
acc_df1.loc[acc_df_i] = ["ComplementNB", acc_in, acc_ex, acc_bo]
acc_df1_f1.loc[acc_df_i] = ["ComplementNB", f1_in, f1_ex, f1_bo]
acc_df1_f1min.loc[acc_df_i] = ["ComplementNB", f1min_in, f1min_ex, f1min_bo]
acc_df_i += 1


# In[89]:


acc_df1 


# In[90]:


acc_df1_f1 


# In[91]:


acc_df1_f1min 


# In[92]:


acc_df2 


# In[93]:


acc_df2_f1 


# In[94]:


acc_df2_f1min


# # KNN model

# In[ ]:


from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# Configuration
k = 5
col_res_id = 4  # 0 corresponds to intensity

# Intrinsic
X_train_in_KNN = X_train_in_l[col_res_id]
X_test_in_KNN = X_test_in_l[col_res_id]
X_best_train_in_KNN = X_train_in_KNN[['TOTAL_SBST', 'NIVEL_SBST', 'OP100']]
X_best_test_in_KNN = X_test_in_KNN[['TOTAL_SBST', 'NIVEL_SBST', 'OP100']]
y_train_in = y_train_in_l[col_res_id].astype(int)
y_test_in = y_test_in_l[col_res_id].astype(int)

# Extrinsic
X_train_ex_KNN = X_train_ex_l[col_res_id]
X_test_ex_KNN = X_test_ex_l[col_res_id]
X_best_train_ex_KNN = X_train_ex_KNN[['FÁRMACOS', 'CALIDAD', 'NºCOLUMNA']]
X_best_test_ex_KNN = X_test_ex_KNN[['FÁRMACOS', 'CALIDAD', 'NºCOLUMNA']]
y_train_ex = y_train_ex_l[col_res_id].astype(int)
y_test_ex = y_test_ex_l[col_res_id].astype(int)

# Combined
X_train_bo_KNN = X_train_bo_l[col_res_id]
X_test_bo_KNN = X_test_bo_l[col_res_id]
X_best_train_bo_KNN = X_train_bo_KNN[['TOTAL_SBST', 'NIVEL_SBST', 'FÁRMACOS']]
X_best_test_bo_KNN = X_test_bo_KNN[['TOTAL_SBST', 'NIVEL_SBST', 'FÁRMACOS']]
y_train_bo = y_train_bo_l[col_res_id].astype(int)
y_test_bo = y_test_bo_l[col_res_id].astype(int)

# === Unified function with visualization through `Show_Results` ====
def entrenar_y_evaluar_KNN(X_train, X_test, y_train, y_test, nombre, plot=True):
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_train, y_train)

    # Prediction on Test
    y_pred_test = clf.predict(X_test)

    # Cross validation on Train
    unique, counts = np.unique(y_train, return_counts=True)
    min_class_count = np.min(counts)
    n_splits = max(2, min(5, min_class_count))

    try:
        cv = StratifiedKFold(n_splits=n_splits)
        y_pred_train = cross_val_predict(clf, X_train, y_train, cv=cv)
    except ValueError as e:
        print(f"\n⚠️ Advertencia en {nombre}: {e}")
        y_pred_train = clf.predict(X_train)

    # F1 scores
    f1_train = f1_score(y_train, y_pred_train, average=None)
    f1_test = f1_score(y_test, y_pred_test, average=None)

    print(f"\n== Resultados para {nombre} ==")
    print("Train Accuracy:", accuracy_score(y_train, y_pred_train))
    print("ACCURACY TEST:", accuracy_score(y_test, y_pred_test))
    print("TRAIN F1-SCORE MEDIUM:", np.mean(f1_train))
    print("Middle F1-SCore test:", np.mean(f1_test))
    print("MINIMUM F1-SCORE:", np.min(f1_train))
    print("Minimum F1-SCore test:", np.min(f1_test))

    return mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, col_res_id, plot=plot)

# === Execution of models with confusion matrices ===

knn_te_in, knn_tr_in = entrenar_y_evaluar_KNN(X_train_in_KNN, X_test_in_KNN, y_train_in, y_test_in, "Intrínsecas", plot=True)
knn_best_te_in, knn_best_tr_in = entrenar_y_evaluar_KNN(X_best_train_in_KNN, X_best_test_in_KNN, y_train_in, y_test_in, "Intrínsecas TOP 3", plot=False)

knn_te_ex, knn_tr_ex = entrenar_y_evaluar_KNN(X_train_ex_KNN, X_test_ex_KNN, y_train_ex, y_test_ex, "Extrínsecas", plot=True)
knn_best_te_ex, knn_best_tr_ex = entrenar_y_evaluar_KNN(X_best_train_ex_KNN, X_best_test_ex_KNN, y_train_ex, y_test_ex, "Extrínsecas TOP 3", plot=False)

knn_te_bo, knn_tr_bo = entrenar_y_evaluar_KNN(X_train_bo_KNN, X_test_bo_KNN, y_train_bo, y_test_bo, "Combinadas", plot=True)
knn_best_te_bo, knn_best_tr_bo = entrenar_y_evaluar_KNN(X_best_train_bo_KNN, X_best_test_bo_KNN, y_train_bo, y_test_bo, "Combinadas TOP 3", plot=False)


# In[96]:


# === Save KNN results (corrected with iloc) ===
# ACC_TEST = KNN_TE_IN.ILOC [2, 0] # Class 2, Precision
# ACCB_TEST = KNN_BEST_TE_IN.ILOC [2, 0]
# ACC_EX_TEST = KNN_TE_EX.ILOC [2, 0]
# ACCB_EX_TEST = KNN_BEST_TE_EX.ILOC [2, 0]
# ACC_BO_TEST = KNN_TE_BO.ILOC [2, 0]
# ACCB_BO_TEST = KNN_BEST_TE_BO.ILOC [2, 0]

# ACC_TRAIN = KNN_TR_IN.ILOC [2, 0]
# ACCB_TRAIN = KNN_BEST_TR_IN.ILOC [2, 0]
# ACC_EX_TRAIN = KNN_TR_EX.ILOC [2, 0]
# ACCB_EX_TRAIN = KNN_BEST_TR_EX.ILOC [2, 0]
# ACC_BO_TRAIN = KNN_TR_BO.ILOC [2, 0]
# ACCB_TRAIN_BO = KNN_BEST_TR_BO.ILOC [2, 0]

# F1-SCORE Average: Column 2, Row 3 (Class 3)
# ACC_TEST_F1 = KNN_TE_IN.ILOC [3, 2]
# ACB_TEST_F1 = KNN_BEST_TE_IN.ILOC [3, 2]
# ACC_EX_TEST_F1 = KNN_TE_EX.ILOC [3, 2]
# ACCB_EX_TEST_F1 = KNN_BEST_TE_EX.ILOC [3, 2]
# ACC_BO_TEST_F1 = KNN_TE_BO.ILOC [3, 2]
# ACCB_BO_TEST_F1 = KNN_BEST_TE_BO.ILOC [3, 2]

# ACC_TRAIN_F1 = KNN_TR_IN.ILOC [3, 2]
# ACB_TRAIN_F1 = KNN_BEST_TR_IN.ILOC [3, 2]
# ACC_EX_TRAIN_F1 = KNN_TR_EX.ILOC [3, 2]
# ACB_EX_TRAIN_F1 = KNN_BEST_TR_EX.ILOC [3, 2]
# ACC_BO_TRAIN_F1 = KNN_TR_BO.ILOC [3, 2]
# ACB_BO_TRAIN_F1 = KNN_BEST_TR_BO.ILOC [3, 2]

# F1-SCORE Minority class: row 0, column 2
# ACC_TEST_F1min = KNN_TE_IN.ILOC [0, 2]
# ACB_TEST_F1min = KNN_BEST_TE_IN.ILOC [0, 2]
# ACC_EX_TEST_F1min = KNN_TE_EX.ILOC [0, 2]
# ACB_EX_TEST_F1min = KNN_BEST_TE_EX.ILOC [0, 2]
# ACC_BO_TEST_F1MIN = KNN_TE_BO.ILOC [0, 2]
# ACCB_BO_TEST_F1MIN = KNN_BEST_TE_BO.ILOC [0, 2]

# ACC_TRAIN_F1MIN = KNN_TR_IN.ILOC [0, 2]
# ACB_TRAIN_F1Min = KNN_BEST_TR_IN.ILOC [0, 2]
# ACC_EX_TRAIN_F1min = KNN_TR_EX.ILOC [0, 2]
# ACCB_EX_TRAIN_F1min = KNN_BEST_TR_EX.ILOC [0, 2]
# ACC_BO_TRAIN_F1MIN = KNN_TR_BO.ILOC [0, 2]
# ACCB_BO_TRAIN_F1MIN = KNN_BEST_TR_BO.ILOC [0, 2]

# === Save in datafames ===
# ACC_DF1.LOC [ACC_DF_I] = ["KNN", STR (ACC_TEST), STR (ACC_EX_TEST), STR (ACC_BO_TEST)]
# ACC_DF2.LOC [ACC_DF_I] = ["KNN", STR (ACC_TRAIN), STR (ACC_EX_TRAIN), STR (ACC_BO_TRAIN)]]
# ACC_DF1_F1.LOC [ACC_DF_I] = ["KNN", STR (ACC_TEST_F1), STR (ACC_EX_TEST_F1), STR (ACC_BO_TEST_F1)]]
# ACC_DF2_F1.LOC [ACC_DF_I] = ["KNN", STR (ACC_TRAIN_F1), STR (ACC_EX_TRAIN_F1), STR (ACC_BO_TRAIN_F1)]]
# ACC_DF1_F1min.loc [ACC_DF_I] = ["KNN", STR (ACC_TEST_F1min), STR (ACC_EX_TEST_F1MIN), STR (ACC_BO_TEST_F1MIN)]]
# ACC_DF2_F1min.loc [ACC_DF_I] = ["KNN", STR (ACC_TRAIN_F1min), STR (ACC_EX_TRAIN_F1MIN), STR (ACC_BO_TRAIN_F1MIN)]]

# ACC_DF_I += 1


# # Tree decision

# In[97]:


from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# Configuration
col_res_id = 4  # Index of the variable to predict (for example, intensity)
max_depth = 5
showmatrix = True  # Change to false if you don't want to visualize matrices

# Preprocessing: Ensure that labels are whole
def preparar_etiquetas(y):
    return y.astype(int)

# Intrinsic data
X_train_in_tree = X_train_in_l[col_res_id]
X_test_in_tree = X_test_in_l[col_res_id]
X_best_train_in_tree = X_train_in_tree[['TOTAL_SBST', 'NIVEL_SBST', 'OP100']]
X_best_test_in_tree = X_test_in_tree[['TOTAL_SBST', 'NIVEL_SBST', 'OP100']]
y_train_in = preparar_etiquetas(y_train_in_l[col_res_id])
y_test_in = preparar_etiquetas(y_test_in_l[col_res_id])

# Extrinsic data
X_train_ex_tree = X_train_ex_l[col_res_id]
X_test_ex_tree = X_test_ex_l[col_res_id]
X_best_train_ex_tree = X_train_ex_tree[['FÁRMACOS', 'CALIDAD', 'NºCOLUMNA']]
X_best_test_ex_tree = X_test_ex_tree[['FÁRMACOS', 'CALIDAD', 'NºCOLUMNA']]
y_train_ex = preparar_etiquetas(y_train_ex_l[col_res_id])
y_test_ex = preparar_etiquetas(y_test_ex_l[col_res_id])

# Combined data
X_train_bo_tree = X_train_bo_l[col_res_id]
X_test_bo_tree = X_test_bo_l[col_res_id]
X_best_train_bo_tree = X_train_bo_tree[['TOTAL_SBST', 'NIVEL_SBST', 'FÁRMACOS']]
X_best_test_bo_tree = X_test_bo_tree[['TOTAL_SBST', 'NIVEL_SBST', 'FÁRMACOS']]
y_train_bo = preparar_etiquetas(y_train_bo_l[col_res_id])
y_test_bo = preparar_etiquetas(y_test_bo_l[col_res_id])

# Evaluation function with confusion matrix through show_Results ()
def evaluar_modelo(nombre, modelo, X_train, X_test, y_train, y_test):
    # Adaptive Cross Validation
    unique, counts = np.unique(y_train, return_counts=True)
    min_class_count = np.min(counts)
    n_splits = max(2, min(5, min_class_count))  # Avoid errors by classes with few samples

    try:
        cv = StratifiedKFold(n_splits=n_splits)
        y_pred_train = cross_val_predict(modelo, X_train, y_train, cv=cv)
    except ValueError as e:
        print(f"\n⚠️ Advertencia en {nombre}: {e}")
        y_pred_train = modelo.predict(X_train)

    # EVALUATION IN TEST WITHOUT CROSS-VAL
    y_pred_test = modelo.predict(X_test)

    # ACCURACY
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)

    # F1 scores
    f1_train = f1_score(y_train, y_pred_train, average=None, zero_division=0)
    f1_test = f1_score(y_test, y_pred_test, average=None, zero_division=0)

    print(f"\n== Resultados para {nombre} ==")
    print("Train Accuracy:", acc_train)
    print("ACCURACY TEST:", acc_test)
    print("TRAIN F1-SCORE MEDIUM:", np.mean(f1_train))
    print("Middle F1-SCore test:", np.mean(f1_test))
    print("MINIMUM F1-SCORE:", np.min(f1_train))
    print("Minimum F1-SCore test:", np.min(f1_test))

    return mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, col_res_id, plot=showmatrix)

# Initialize models
tree_in = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
tree_in_best = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
tree_ex = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
tree_ex_best = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
tree_bo = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
tree_bo_best = DecisionTreeClassifier(max_depth=max_depth, random_state=42)

# Train models
tree_in.fit(X_train_in_tree, y_train_in)
tree_in_best.fit(X_best_train_in_tree, y_train_in)
tree_ex.fit(X_train_ex_tree, y_train_ex)
tree_ex_best.fit(X_best_train_ex_tree, y_train_ex)
tree_bo.fit(X_train_bo_tree, y_train_bo)
tree_bo_best.fit(X_best_train_bo_tree, y_train_bo)

# Evaluate models
tree_te_in, tree_tr_in = evaluar_modelo("Intrínsecas", tree_in, X_train_in_tree, X_test_in_tree, y_train_in, y_test_in)
tree_best_te_in, tree_best_tr_in = evaluar_modelo("Intrínsecas TOP 3", tree_in_best, X_best_train_in_tree, X_best_test_in_tree, y_train_in, y_test_in)

tree_te_ex, tree_tr_ex = evaluar_modelo("Extrínsecas", tree_ex, X_train_ex_tree, X_test_ex_tree, y_train_ex, y_test_ex)
tree_best_te_ex, tree_best_tr_ex = evaluar_modelo("Extrínsecas TOP 3", tree_ex_best, X_best_train_ex_tree, X_best_test_ex_tree, y_train_ex, y_test_ex)

tree_te_bo, tree_tr_bo = evaluar_modelo("Combinadas", tree_bo, X_train_bo_tree, X_test_bo_tree, y_train_bo, y_test_bo)
tree_best_te_bo, tree_best_tr_bo = evaluar_modelo("Combinadas TOP 3", tree_bo_best, X_best_train_bo_tree, X_best_test_bo_tree, y_train_bo, y_test_bo)


# # KNN with Gridseach

# In[98]:


from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# === Function to show results and confusion matrix ===
def mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, col_res_id=None, plot=True):
    print("\ n === metric train ===")
    print(classification_report(y_train, y_pred_train))

    print("\ n === metric test ===")
    print(classification_report(y_test, y_pred_test))

    df_train = pd.DataFrame({'true': y_train, 'pred': y_pred_train})
    df_test = pd.DataFrame({'true': y_test, 'pred': y_pred_test})

    if plot:
        labels = sorted(np.unique(np.concatenate((y_test, y_pred_test))))
        cm = confusion_matrix(y_test, y_pred_test, labels=labels)
        plt.figure(figsize=(8, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="magma", square=True, 
                    xticklabels=labels, yticklabels=labels)
        plt.title("Confusion matrix (test)")
        plt.xlabel("Predicted class")
        plt.ylabel("True class")
        plt.show()

    return df_test, df_train

# === Gridsearchcv and evaluation ===
def grid_search_knn(X_train, y_train, X_test, y_test, label=""):
    grid_params = {
        'n_neighbors': [3, 4, 5, 6, 7],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    gs = GridSearchCV(
        KNeighborsClassifier(),
        grid_params,
        scoring="accuracy",
        verbose=1,
        cv=10,
        n_jobs=-1
    )
    gs_results = gs.fit(X_train, y_train)
    best_model = gs_results.best_estimator_

    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred_test)
    f1s = f1_score(y_test, y_pred_test, average=None, zero_division=0)
    f1_mean = np.mean(f1s)
    f1_min = np.min(f1s)

    print(f"\n=== {label} ===")
    print("Best score (Accuracy) Gridsearchcv:", gs_results.best_score_)
    print("Best Model:", best_model)
    print("Better parameters:", gs_results.best_params_)
    print("Accuracy (Test):", acc)
    print("F1-SCORE Middle (Test):", f1_mean)
    print("F1-SCORE Minimum (Test):", f1_min)

    mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, plot=True)

    return best_model

# === Application to each data set ===

# Intrinsic
best_knn_in = grid_search_knn(X_train_in_KNN, y_train_in, X_test_in_KNN, y_test_in, label="KNN Intrínsecas")

# Top 3 intrinsic → we secure same columns in test
X_best_test_in_KNN = X_test_in_KNN[X_best_train_in_KNN.columns]
best_knn_in_best = grid_search_knn(X_best_train_in_KNN, y_train_in, X_best_test_in_KNN, y_test_in, label="KNN Intrínsecas TOP 3")

# Extrinsic
best_knn_ex = grid_search_knn(X_train_ex_KNN, y_train_ex, X_test_ex_KNN, y_test_ex, label="KNN Extrínsecas")

# Top 3 extrinsic
X_best_test_ex_KNN = X_test_ex_KNN[X_best_train_ex_KNN.columns]
best_knn_ex_best = grid_search_knn(X_best_train_ex_KNN, y_train_ex, X_best_test_ex_KNN, y_test_ex, label="KNN Extrínsecas TOP 3")

# Combined
best_knn_bo = grid_search_knn(X_train_bo_KNN, y_train_bo, X_test_bo_KNN, y_test_bo, label="KNN Combinadas")

# Top 3 combined
X_best_test_bo_KNN = X_test_bo_KNN[X_best_train_bo_KNN.columns]
best_knn_bo_best = grid_search_knn(X_best_train_bo_KNN, y_train_bo, X_best_test_bo_KNN, y_test_bo, label="KNN Combinadas TOP 3")


# # TREE DECISION USING GRIDSEARCH

# In[99]:


from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# === Function to show results and confusion matrix ===
def mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, col_res_id=None, plot=True):
    print("\ n === metric train ===")
    print(classification_report(y_train, y_pred_train))

    print("\ n === metric test ===")
    print(classification_report(y_test, y_pred_test))

    df_train = pd.DataFrame({'true': y_train, 'pred': y_pred_train})
    df_test = pd.DataFrame({'true': y_test, 'pred': y_pred_test})

    if plot:
        labels = sorted(np.unique(np.concatenate((y_test, y_pred_test))))
        cm = confusion_matrix(y_test, y_pred_test, labels=labels)
        plt.figure(figsize=(8, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="magma", square=True, 
                    xticklabels=labels, yticklabels=labels)
        plt.title("Confusion matrix (test)")
        plt.xlabel("Predicted class")
        plt.ylabel("True class")
        plt.show()

    return df_test, df_train

# === Gridsearchcv and Evaluation for Decision Tree ===
def grid_search_tree(X_train, y_train, X_test, y_test, label=""):
    tree_params = {
        'max_leaf_nodes': [10, 20, 30],
        'min_samples_split': [2, 4],
        'max_depth': [3, 5, 7, 10]
    }

    gs = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        tree_params,
        verbose=1,
        cv=10,
        scoring='accuracy'
    )
    result = gs.fit(X_train, y_train)
    best_model = result.best_estimator_

    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred_test)
    f1s = f1_score(y_test, y_pred_test, average=None, zero_division=0)
    f1_mean = np.mean(f1s)
    f1_min = np.min(f1s)

    print(f"\n=== {label} ===")
    print("Best score (Accuracy) Gridsearchcv:", result.best_score_)
    print("Best Model:", best_model)
    print("Better parameters:", result.best_params_)
    print("Accuracy (Test):", acc)
    print("F1-SCORE Middle (Test):", f1_mean)
    print("F1-SCORE Minimum (Test):", f1_min)

    mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, plot=True)

    return best_model

# === Application to each data set ===

# Intrinsic
best_tree_in = grid_search_tree(X_train_in_tree, y_train_in, X_test_in_tree, y_test_in, label="Tree Intrínsecas")

# Intrinsic Top 3
X_best_test_in_tree = X_test_in_tree[X_best_train_in_tree.columns]
best_tree_in_best = grid_search_tree(X_best_train_in_tree, y_train_in, X_best_test_in_tree, y_test_in, label="Tree Intrínsecas TOP 3")

# Extrinsic
best_tree_ex = grid_search_tree(X_train_ex_tree, y_train_ex, X_test_ex_tree, y_test_ex, label="Tree Extrínsecas")

# Top 3 extrinsic
X_best_test_ex_tree = X_test_ex_tree[X_best_train_ex_tree.columns]
best_tree_ex_best = grid_search_tree(X_best_train_ex_tree, y_train_ex, X_best_test_ex_tree, y_test_ex, label="Tree Extrínsecas TOP 3")

# Combined
best_tree_bo = grid_search_tree(X_train_bo_tree, y_train_bo, X_test_bo_tree, y_test_bo, label="Tree Combinadas")

# Top 3 combined
X_best_test_bo_tree = X_test_bo_tree[X_best_train_bo_tree.columns]
best_tree_bo_best = grid_search_tree(X_best_train_bo_tree, y_train_bo, X_best_test_bo_tree, y_test_bo, label="Tree Combinadas TOP 3")


# # KNN model with Randomoversampler

# In[112]:


from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# === Function to show results and confusion matrix ===
def mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, col_res_id=None, plot=True):
    print("\ n === metric train ===")
    print(classification_report(y_train, y_pred_train))

    print("\ n === metric test ===")
    print(classification_report(y_test, y_pred_test))

    df_train = pd.DataFrame({'true': y_train, 'pred': y_pred_train})
    df_test = pd.DataFrame({'true': y_test, 'pred': y_pred_test})

    if plot:
        labels = sorted(np.unique(np.concatenate((y_test, y_pred_test))))
        cm = confusion_matrix(y_test, y_pred_test, labels=labels)
        plt.figure(figsize=(8, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="magma", square=True, 
                    xticklabels=labels, yticklabels=labels)
        plt.title("Confusion matrix (test)")
        plt.xlabel("Predicted class")
        plt.ylabel("True class")
        plt.show()

    return df_test, df_train

# === Define parameters for gridsearch ===
grid_params = {
    'n_neighbors': [3, 4, 5, 6, 7],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

# === Apply Ros, Gridsearch, evaluate and show results ===
def aplicar_ros_gridsearch(X_train, y_train, X_test, y_test, label):
    # Overmustration only in the train
    ros = RandomOverSampler(random_state=0)
    X_res, y_res = ros.fit_resample(X_train, y_train)

    gs = GridSearchCV(
        KNeighborsClassifier(),
        grid_params,
        scoring="accuracy",
        verbose=1,
        cv=10,
        n_jobs=-1
    )
    gs.fit(X_res, y_res)
    best_model = gs.best_estimator_

    # Predictions
    y_pred_train = best_model.predict(X_res)
    y_pred_test = best_model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred_test)
    f1s = f1_score(y_test, y_pred_test, average=None, zero_division=0)
    f1_mean = np.mean(f1s)
    f1_min = np.min(f1s)

    print(f"\n=== {label} ===")
    print("Best Score (Gridsearchcv):", gs.best_score_)
    print("Accuracy (Test):", acc)
    print("F1-SCORE Middle (Test):", f1_mean)
    print("F1-SCORE Minimum (Test):", f1_min)
    print("Best Params:", gs.best_params_)

    mostrar_resultados(y_test, y_pred_test, y_res, y_pred_train, plot=True)

    return {
        "Subset": label,
        "Best Score": gs.best_score_,
        "Accuracy": acc,
        "F1 Mean": f1_mean,
        "F1 Min": f1_min,
        "Best Params": gs.best_params_
    }

# === Ensure same columns for top 3 in test ===
X_best_test_in_KNN = X_test_in_KNN[X_best_train_in_KNN.columns]
X_best_test_ex_KNN = X_test_ex_KNN[X_best_train_ex_KNN.columns]
X_best_test_bo_KNN = X_test_bo_KNN[X_best_train_bo_KNN.columns]

# === Execute all models with ros ===
resultados = [
    aplicar_ros_gridsearch(X_train_in_KNN, y_train_in, X_test_in_KNN, y_test_in, "Intrinsic"),
    aplicar_ros_gridsearch(X_best_train_in_KNN, y_train_in, X_best_test_in_KNN, y_test_in, "Intrinsic Best"),
    aplicar_ros_gridsearch(X_train_ex_KNN, y_train_ex, X_test_ex_KNN, y_test_ex, "Extrinsic"),
    aplicar_ros_gridsearch(X_best_train_ex_KNN, y_train_ex, X_best_test_ex_KNN, y_test_ex, "Extrinsic Best"),
    aplicar_ros_gridsearch(X_train_bo_KNN, y_train_bo, X_test_bo_KNN, y_test_bo, "Both"),
    aplicar_ros_gridsearch(X_best_train_bo_KNN, y_train_bo, X_best_test_bo_KNN, y_test_bo, "Both Best")
]

# == Show results summary in table ===
results_df = pd.DataFrame(resultados)
display(results_df)


# # KNN using Smote

# In[121]:


from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# === Function to show results and confusion matrix ===
def mostrar_resultados(y_test, y_pred_test, y_train, y_pred_train, col_res_id=None, plot=True):
    print("\ n === metric train ===")
    print(classification_report(y_train, y_pred_train))

    print("\ n === metric test ===")
    print(classification_report(y_test, y_pred_test))

    df_train = pd.DataFrame({'true': y_train, 'pred': y_pred_train})
    df_test = pd.DataFrame({'true': y_test, 'pred': y_pred_test})

    if plot:
        labels = sorted(np.unique(np.concatenate((y_test, y_pred_test))))
        cm = confusion_matrix(y_test, y_pred_test, labels=labels)
        plt.figure(figsize=(8, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="magma", square=True, 
                    xticklabels=labels, yticklabels=labels)
        plt.title("Confusion matrix (test)")
        plt.xlabel("Predicted class")
        plt.ylabel("True class")
        plt.show()

    return df_test, df_train

# === Define the parameters for gridsearch ===
grid_params = {
    'n_neighbors': [3, 4, 5, 6, 7],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

# ==== Auxiliary function to apply Error Control ====
def aplicar_smote(X, y):
    class_counts = Counter(y)
    min_samples = min(class_counts.values())

    if min_samples <= 1:
        print("⚠️ Smote cannot be applied: there are classes with ≤ 1 sample. The original set is returned.")
        return X, y

    k = min(5, min_samples - 1)
    smote = SMOTE(random_state=0, k_neighbors=k)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    return X_resampled, y_resampled

# === General function for smote + gridsearchcv + evaluation ===
def smote_gridsearch_evaluar(X_train, y_train, X_test, y_test, label):
    X_res, y_res = aplicar_smote(X_train, y_train)

    gs = GridSearchCV(
        KNeighborsClassifier(),
        grid_params,
        scoring="accuracy",
        verbose=1,
        cv=10,
        n_jobs=-1
    )
    gs.fit(X_res, y_res)
    best_model = gs.best_estimator_

    y_pred_train = best_model.predict(X_res)
    y_pred_test = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred_test)
    f1s = f1_score(y_test, y_pred_test, average=None, zero_division=0)
    f1_mean = np.mean(f1s)
    f1_min = np.min(f1s)

    print(f"\n=== {label} ===")
    print("Best Score (Gridsearchcv):", gs.best_score_)
    print("Accuracy (Test):", acc)
    print("F1-SCORE Middle (Test):", f1_mean)
    print("F1-SCORE Minimum (Test):", f1_min)
    print("Best Params:", gs.best_params_)

    mostrar_resultados(y_test, y_pred_test, y_res, y_pred_train, plot=True)

    return {
        "Subset": label,
        "Best Score": gs.best_score_,
        "Accuracy": acc,
        "F1 Mean": f1_mean,
        "F1 Min": f1_min,
        "Best Params": gs.best_params_
    }

# === Ensure same columns for top 3 in test ===
X_best_test_in_KNN = X_test_in_KNN[X_best_train_in_KNN.columns]
X_best_test_ex_KNN = X_test_ex_KNN[X_best_train_ex_KNN.columns]
X_best_test_bo_KNN = X_test_bo_KNN[X_best_train_bo_KNN.columns]

# === Execute evaluations with smote ===
resultados_smote = [
    smote_gridsearch_evaluar(X_train_in_KNN, y_train_in, X_test_in_KNN, y_test_in, "Intrinsic"),
    smote_gridsearch_evaluar(X_best_train_in_KNN, y_train_in, X_best_test_in_KNN, y_test_in, "Intrinsic Best"),
    smote_gridsearch_evaluar(X_train_ex_KNN, y_train_ex, X_test_ex_KNN, y_test_ex, "Extrinsic"),
    smote_gridsearch_evaluar(X_best_train_ex_KNN, y_train_ex, X_best_test_ex_KNN, y_test_ex, "Extrinsic Best"),
    smote_gridsearch_evaluar(X_train_bo_KNN, y_train_bo, X_test_bo_KNN, y_test_bo, "Both"),
    smote_gridsearch_evaluar(X_best_train_bo_KNN, y_train_bo, X_best_test_bo_KNN, y_test_bo, "Both Best")
]

# == Show Summary Table ===
results_df = pd.DataFrame(resultados_smote)
display(results_df)

