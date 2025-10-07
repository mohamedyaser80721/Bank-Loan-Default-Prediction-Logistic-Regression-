import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = pd.read_csv("bank.csv")
df = pd.DataFrame(data)
 
label_en = ["job","marital","education","default","housing"	,"loan","contact","month","poutcome","y"]

for col in label_en:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

x = df[[
    'age','job','marital','education','default','balance',
    'housing','loan','contact','day','month','duration','campaign',
    'pdays','previous','poutcome'
]]

y = df["y"]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

pipe = Pipeline([
    ("scalar",StandardScaler()),
    ("model",LogisticRegression())
])

pipe.fit(x_train.values,y_train.values)

# predict = pipe.predict([[34,2,0,2,0,262,0,0,0,20,9,371,1,-1,0,3]])

predict = pipe.predict(x_test.values)

acc = accuracy_score(y_test,predict)

print(acc)
