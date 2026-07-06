import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor

House = pd.read_csv('data.csv')

#plt.scatter(House['Bedrooms'],House['Price'])
#plt.show()

#onditionOrdering = {'Poor': 1, 'Fair': 2, 'Good': 3, 'Excellent': 4}
#House['Condition'] = House["Condition"].map(conditionOrdering)

x = House[['bedrooms','sqft_living','bathrooms','condition']]  # double brackets to make it 2d
y = House['price']

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=.5, random_state=42)

#print("HERE")
#print(X_train.head())

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print("Linear Regression:", r2)

model = HistGradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print("Hist Gradient Boosting Regressor:", r2)

model = KNeighborsRegressor(n_neighbors=5)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print("K Neighbors Regressor:", r2)