import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error, r2_score
import joblib
from config import get_collection

def load_data():
    collection = get_collection()
    data = pd.DataFrame(list(collection.find()))
    return data

def train():
    data = load_data()
    X = data.drop(columns=['_id', 'final_score'])  # Replace 'target_column' with your actual target column name
    y = data['final_score']  # Replace 'target_column' with your actual target column name

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f'Mean Squared Error: {mse}')
    print(f'Mean Absolute Error: {mae}')
    print(f'R^2 Score: {r2}')

    joblib.dump(model, 'students_model.pkl')

if __name__ == "__main__":
    train()