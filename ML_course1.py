# Supervised Learning

# Dataset: y(target variable) and X(features)

# Model: the way the computer link the features and the target. We tell the computer which model to use and it find the parameters

# fonction Cout: that mesure the number of errors between the model and the dataset

# Algorithme de minisation de cout: that we use to know the best parameters to have the least amount of errors

# We can have random parameters the computer will change it according to the least cout

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import pandas as pd

data = fetch_california_housing(return_X_y=False)

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.8, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_predicted = model.predict(X_test_scaled)
print(model.score(X_train_scaled, y_train))
print(model.score(X_test_scaled, y_test))

print("mae: ", mean_absolute_error(y_test, y_predicted))
print("mse: ", mean_squared_error(y_test, y_predicted))

plt.scatter(y_test, y_predicted, color="blue", alpha=0.5)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color="red")
plt.xlabel("valeurs réelles")
plt.ylabel("predictions")
plt.title("Regression linéaire- prix maisons")
plt.show()
