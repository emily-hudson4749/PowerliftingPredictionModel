##https://lightgbm.readthedocs.io/en/stable/Python-Intro.html
##https://lightgbm.readthedocs.io/en/stable/Parameters.html

from itertools import product

import lightgbm as lgb
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

df = pd.read_csv('openpowerlifting-2024-01-06-4c732975.csv')

df.drop(['Name', 'Date', 'TotalKg', 'Place', 'Equipment', 'AgeClass', 'BirthYearClass', 'Division', 'Squat1Kg', 'Squat2Kg',
    'Squat3Kg', 'Dots', 'Wilks', 'Glossbrenner', 'MeetName', 'MeetTown', 'MeetState', 'MeetCountry', 'ParentFederation', 
        'Federation', 'State', 'Country', 'Tested',  'AgeClass', 'WeightClassKg','Event', 'Squat4Kg', 'Bench4Kg', 'Deadlift4Kg', 'Deadlift2Kg'],  axis=1, inplace=True)

##making the sex category binary 
df['Sex'] = df['Sex'].map({'M': 1, 'F': 0})

##was getting NaN error 

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

print(df.columns)
##print(df.dtypes)

##need to drop entries that have weird age values 
df = df[df['Age'] < 80.5]
df = df[df['Age'] > 8]

 ##split into train, validation, and test sets 
X_train, X_test, y_train, y_test = train_test_split(df.drop('Best3SquatKg', axis=1), df['Best3SquatKg'], test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.16, random_state=42)

##create the LightGBM datasets
train_data = lgb.Dataset(X_train, label=y_train)
validation_data = lgb.Dataset(X_val, label=y_val, reference=train_data)




base_param = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.03,
    'num_leaves': 127,
    'feature_fraction': 0.9,
    'force_col_wise': True,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'max_bin': 255,
    'min_data_in_leaf': 100,
    'lambda_l2': 1.0,
    'reg_alpha': 0.1
}

num_round = 15000

param_grid = {
    'learning_rate': [0.02, 0.01],
    'num_leaves': [159, 255],
    'min_data_in_leaf': [50,100],
    'lambda_l2': [ 2.0, 2.5],
    'reg_alpha': [0.1]
}

best_rmse = float("inf")
best_params = None
best_model = None
results = []

keys = list(param_grid.keys())

for values in product(*param_grid.values()):
    trial_param = base_param.copy()
    trial_param.update(dict(zip(keys, values)))

    model = lgb.train(
        trial_param,
        train_data,
        num_boost_round=num_round,
        valid_sets=[validation_data],
        callbacks=[lgb.early_stopping(100, min_delta=0.0001, verbose=False)]
    )

    y_pred = model.predict(X_val, num_iteration=model.best_iteration)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))

    results.append((trial_param.copy(), rmse, model.best_iteration))
    print("Params:", trial_param)
    print("Val RMSE:", rmse)
    print("Best iteration:", model.best_iteration)
    print("-" * 60)

    if rmse < best_rmse:
        best_rmse = rmse
        best_params = trial_param.copy()
        best_model = model

print("Best params:", best_params)
print("Best validation RMSE:", best_rmse)
print("Best iteration:", best_model.best_iteration)


y_pred_test = best_model.predict(X_test, num_iteration=best_model.best_iteration)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

print("FINAL TEST RMSE:", test_rmse)
"""


##set the parameters for the model 
param = {'objective': 'regression', 'metric': 'rmse', "learning_rate": 0.03,
    "num_leaves": 127, "feature_fraction": 0.9,  "force_col_wise": True, 
    "bagging_fraction": 0.8, "bagging_freq": 5, "max_bin": 255, "min_data_in_leaf": 100, 'lambda_l2': 1.0, "reg_alpha": 0.1
}

##train the model 
num_round = 15000

##save the model 
bst = lgb.train(param, train_data, num_round, valid_sets=validation_data, callbacks=[lgb.early_stopping(stopping_rounds=100, min_delta=0.0001)])
bst.save_model('model.txt', num_iteration=bst.best_iteration) 

ypred = bst.predict(X_test, num_iteration=bst.best_iteration)

test_score = root_mean_squared_error(y_pred=ypred, y_true=y_test)
print(f"FINAL TEST SCORE  : {test_score}")

plt.figure(figsize=(8, 8))
plt.scatter(y_test, ypred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Predicted vs Actual Values')
plt.tight_layout()
plt.show()
"""