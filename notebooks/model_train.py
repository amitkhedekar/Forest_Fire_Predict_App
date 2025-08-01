import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('Algerian_forest_fires_dataset_CLEANED.csv')
# print(df.columns)

#drop month day year
df.drop(['day', 'month', 'year'], axis=1, inplace=True)
# print(df.head())

# print(df['Classes'].value_counts())
#encoding
df['Classes']=np.where(df['Classes'].str.contains('not fire'),0,1)
# print(df.head())
# print(df['Classes'].value_counts())

#independent and dependent features
X= df.drop('FWI',axis=1)
Y =df['FWI']

# print(X.head())
# print(Y)

#train test split
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42)

# print(X_test.shape)

#feature selecton based on correlation
# print(X_train.corr())

# check for multicollinearity
plt.figure(figsize=(12,10))
corr = X_train.corr()
sns.heatmap(corr , annot=True)
# plt.show()

def correlation(dataset, threshold):
    col_corr = set()
    corr_matrix = dataset.corr()
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i , j]) > threshold:
                colname = corr_matrix.columns[i]
                col_corr.add(colname)
    
    return col_corr

#threshold-Domain expert
corr_features = correlation(X_train,0.85)

#drop features when correlation is more than 0.85
X_train.drop(corr_features, axis=1, inplace=True)
X_test.drop(corr_features, axis=1, inplace=True)

# print(X_train.shape)

#Feature scale or standardization
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#linear regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
linreg = LinearRegression()
linreg.fit(X_train_scaled, Y_train)
Y_pred = linreg.predict(X_test_scaled)
mae = mean_absolute_error(Y_test, Y_pred)
score = r2_score(Y_test, Y_pred)
print("MAE", mae)
print("R2score", score)
plt.scatter(Y_test, Y_pred)
# plt.show()

##Lasso reg
# from sklearn.linear_model import Lasso
# from sklearn.metrics import mean_absolute_error
# from sklearn.metrics import r2_score
# Lasso = Lasso()
# Lasso.fit(X_train_scaled, Y_train)
# Y_pred = Lasso.predict(X_test_scaled)
# mae = mean_absolute_error(Y_test, Y_pred)
# score = r2_score(Y_test, Y_pred)
# print("MAE", mae)
# print("R2score", score)
# plt.scatter(Y_test, Y_pred)

# ridge regression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
Ridge = Ridge()
Ridge.fit(X_train_scaled, Y_train)
Y_pred = Ridge.predict(X_test_scaled)
mae = mean_absolute_error(Y_test, Y_pred)
score = r2_score(Y_test, Y_pred)
print("MAE", mae)
print("R2score", score)

#ElasticNet Regression
# from sklearn.linear_model import ElasticNet
# from sklearn.metrics import mean_absolute_error
# from sklearn.metrics import r2_score
# ElasticNet = ElasticNet()
# ElasticNet.fit(X_train_scaled, Y_train)
# Y_pred = ElasticNet.predict(X_test_scaled)
# mae = mean_absolute_error(Y_test, Y_pred)
# score = r2_score(Y_test, Y_pred)
# print("MAE", mae)
# print("R2score", score)

#Pickle the best machine learning model and preprocessing std scaler
import pickle
pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(Ridge, open('ridge.pkl', 'wb'))

