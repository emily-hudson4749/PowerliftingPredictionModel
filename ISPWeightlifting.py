from multiprocessing import freeze_support

from matplotlib import pyplot as plt
import pandas as pd 
import numpy as np
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.metrics import mean_squared_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau


def main():
##load and clean the dataset 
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

    ##tabnet doesnt use dataframes, so we need to convert to numpy arrays
    ##also scale the data 
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_train = X_train.values
    X_train = x_scaler.fit_transform(X_train)
    y_train = y_scaler.fit_transform(y_train.values.reshape(-1, 1))
    X_val = X_val.values
    X_val = x_scaler.transform(X_val)
    y_val = y_scaler.transform(y_val.values.reshape(-1, 1))
    X_test = X_test.values
    X_test = x_scaler.transform(X_test)
    y_test = y_scaler.transform(y_test.values.reshape(-1, 1))


    ##train the model 
    ##using https://github.com/dreamquark-ai/tabnet/blob/develop/regression_example.ipynb as a reference
    clf = TabNetRegressor(
    n_d=32,
    n_a=32,
    n_steps=5,
    gamma=1.3,
    lambda_sparse=1e-6,   # tiny regularization (not zero, not big)
    mask_type="entmax",
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=0.006),  # slightly lower than 0.01
    scheduler_fn=ReduceLROnPlateau,
    scheduler_params={
        "mode": "min",
        "factor": 0.5,
        "patience": 5,
        "min_lr": 1e-6
    }
)
    clf.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric=['rmse'],
    max_epochs=300,
    patience=30,
    batch_size=2048, 
    virtual_batch_size=128,
    num_workers=0,
    drop_last=False
)
    preds = clf.predict(X_test)

    ##evaluate the model using root mean absolute error

    test_score = root_mean_squared_error(y_pred=preds, y_true=y_test)

    print(f"BEST VALID SCORE  : {clf.best_cost}")
    print(f"FINAL TEST SCORE  : {test_score}")

    print(f"FEATURE IMPORTANCES  : {clf.feature_importances_}") 

    y_pred = y_scaler.inverse_transform(preds.reshape(-1, 1))
    y_val_original = y_scaler.inverse_transform(y_test.reshape(-1, 1))

    rmse = np.sqrt(mean_squared_error(y_val_original, y_pred))
    print("Final RMSE (original scale):", rmse)


    ##creating regression plot to show predicted vs actual values
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, preds, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title('Predicted vs Actual Values')
    plt.tight_layout()
    plt.show()

    
   

if __name__ == "__main__":
    freeze_support()
    main()
