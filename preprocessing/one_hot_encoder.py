import pandas as pd
from sklearn.preprocessing import OneHotEncoder

d = {'sales': [100000,222000,1000000,522000,111111,222222,1111111,20000,75000,90000,1000000,10000],
'city': ['Tampa','Tampa','Orlando','Jacksonville','Miami','Jacksonville','Miami','Miami','Orlando','Orlando','Orlando','Orlando'],
'size': ['Small', 'Medium','Large','Large','Small','Medium','Large','Small','Medium','Medium','Medium','Small',]}

df = pd.DataFrame(data=d)

one = OneHotEncoder(handle_unknown='ignore', sparse_output=False).set_output(transform="pandas")

ohe_transform = one.fit_transform(df[['size']])
# print(ohe_transform)

#Create final dataframe
df = pd.concat([df, ohe_transform], axis=1).drop(columns=['size'])
print(df)