# from sklearn.datasets import fetch_california_housing
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_squared_error

from xgboost import XGBRegressor

# california_housing_data=fetch_california_housing()


# ============================================
# 1. 生成模拟数据（不用下载）
# ============================================
print("=" * 50)
print("1. 生成模拟数据")
print("=" * 50)

X, y = make_regression(
    n_samples=1000,      # 1000 个样本
    n_features=10,       # 10 个特征
    n_informative=5,     # 5 个有效特征
    noise=10,            # 噪声水平
    random_state=42
)

print(f"数据形状：{X.shape}")
print(f"特征数量：10 个模拟特征")
print(f"目标变量：连续值（模拟房价）")

x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)


x_train

model=XGBRegressor(n_estimators=100,learning_rate=0.1,max_depth=5,random_state=42)
model.fit(x_train,y_train)

y_pred=model.predict(x_test)

y_train_pred=model.predict(x_train)
r2_train=r2_score(y_train,y_train_pred)
rmse_train=np.sqrt(mean_squared_error(y_train,y_train_pred))
r2_test=r2_score(y_test,y_pred)
rmse_test=np.sqrt(mean_squared_error(y_test,y_pred))

print(r2_train,rmse_train)
print(r2_test,rmse_test)

important_df=pd.DataFrame({'特征':[f'特征{i}' for i in range(len(model.feature_importances_))],'重要性':model.feature_importances_,})
important_df


plt.barh(important_df['特征'],important_df['重要性'])
plt.xlabel('重要性')
plt.ylabel('特征名称')
plt.title('XGBoost 特征重要性')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()




import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# ============================================
# 1. 创建模拟数据（带缺失值）
# ============================================
print("=" * 50)
print("1. 创建模拟数据（带缺失值）")
print("=" * 50)

data = {
    '债券期限': [1, 2, 3, np.nan, 5, 6, 7, 8, 9, 10],
    '票面利率': [2.5, 3.0, np.nan, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5],
    '信用评级': [1, 2, 2, 3, 3, np.nan, 4, 4, 5, 5],
    '发行规模': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    '到期收益率': [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5]
}

df = pd.DataFrame(data)

print("原始数据：")
print(df)
print(f"\n数据形状：{df.shape}")

df.info()
df.isnull().sum()
/df.shape[0]

df1=df.dropna()

impute=SimpleImputer(strategy='mean')
impute.fit(df[:-1])
impute.transform(df[:-1])


joblib.dump(impute,'impute.pkl')


impute_load=joblib.load('impute.pkl')
impute_load.transform(df[:-1])