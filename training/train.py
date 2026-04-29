from sklearn.model_selection import train_test_split
from models_face.baseline_logreg import train_model
from training.evaluate import evaluate

def run_training(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = train_model(X_train, y_train)
    preds = model.predict(X_test)

    evaluate(y_test, preds)

    return model