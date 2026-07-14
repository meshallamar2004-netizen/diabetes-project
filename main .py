import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from keras.models import Sequential
from keras.layers import Dense

# قراءة البيانات
df = pd.read_csv("diabetes.csv")

# تقسيم البيانات
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# تقسيم إلى تدريب واختبار
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# عمل Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# حفظ الـ Scaler
joblib.dump(scaler, "scaler.pkl")

# إنشاء النموذج
model = Sequential()

model.add(Dense(16, input_dim=8, activation="relu"))
model.add(Dense(8, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# تدريب النموذج
model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test, y_test),
    verbose=1
)

# حفظ النموذج
model.save("diabetes_model.keras")

print("✅ Model and Scaler saved successfully!")