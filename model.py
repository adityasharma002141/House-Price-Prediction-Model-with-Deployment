import pandas as pd
import numpy as np
import joblib as jbl

from sklearn.linear_model import LinearRegression

np.random.seed(42)
X= pd.DataFrame({
    'Area': np.random.randint(100,5000,100),
    'Bedroom': np.random.randint(1,10,100),
    'Age': np.random.randint(0,70,100)
})

y=X['Area']*5000+X['Bedroom']*20000-X['Age']*1000
# print(X,y)
model=LinearRegression()
model.fit(X,y)
jbl.dump(model,'HPmodel.pkl')
print('Model loaded successfully')


