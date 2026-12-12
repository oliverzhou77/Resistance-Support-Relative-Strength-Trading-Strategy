

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from WindPy import *
import time

w.start()
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 
start_date = '2007-08-21'
end_date = '2025-02-05'

history_data = w.wsd("000300.SH", "open,high,low,close", start_date, end_date)
data = pd.DataFrame(history_data.Data, index=["open", "high", "low", "close"], columns=history_data.Times).T
data = data.sort_index().fillna(method='ffill').dropna()


data['date'] = data.index
data['date'] = pd.to_datetime(data['date'])

data = data[(data['date'] >= start_date) & (data['date'] <= end_date)]

buy_thre = 0.6  
sell_thre = -0.6  
N = 15 
M = 300 

data['pct'] = data['close'].pct_change()

def calculate_beta(df, window=18):
    if df.shape[0] < window:
        return np.nan, np.nan
    x = df['low'].values.reshape(-1, 1)
    y = df['high'].values
    lr = LinearRegression().fit(x, y)
    y_pred = lr.predict(x)
    beta = lr.coef_[0]
    r2 = r2_score(y, y_pred)
    return beta, r2

tup_list = [calculate_beta(df, window=N) for df in data.rolling(N)]
data['beta'] = [v[0] for v in tup_list] 
data['r2'] = [v[1] for v in tup_list] 

=data3 = data.dropna().copy().reset_index(drop=True)

data3['MA20'] = data3['close'].rolling(window=20).mean()
data3['std_score'] = (data3['beta'] - data3['beta'].rolling(M, min_periods=20).mean()) / data3['beta'].rolling(M, min_periods=20).std()
data3['mdf_std_score'] = data3['r2'] * data3['std_score']

data3['flag'] = 0  
data3['position'] = 0  
position = 0 

for i in range(3, data3.shape[0]-1):
    mdf_std_score = data3.loc[i, 'mdf_std_score']
    last_ma = data3.loc[i-1, 'MA20']
    ex2_ma = data3.loc[i-2, 'MA20']
    ex3_ma = data3.loc[i-3, 'MA20']
    
    if (position == 0) and (mdf_std_score > buy_thre) and (last_ma > ex2_ma) and (last_ma > ex3_ma):
        data3.loc[i, 'flag'] = 1
        data3.loc[i+1, 'position'] = 1
        position = 1
    elif (position == 1) and (mdf_std_score < sell_thre) and (last_ma < ex2_ma) and (last_ma < ex3_ma):
        data3.loc[i, 'flag'] = -1
        data3.loc[i+1, 'position'] = 0     
        position = 0
    else:
        data3.loc[i+1, 'position'] = data3.loc[i, 'position']     

data3['strategy_pct'] = data3['pct'] * data3['position']
data3['strategy'] = (1.0 + data3['strategy_pct']).cumprod()
data3['hs300'] = (1.0 + data3['pct']).cumprod()

annual_return = 100 * (pow(data3['strategy'].iloc[-1], 250/data3.shape[0]) - 1.0)
print('RSRS修正标准分量化择时策略的年化收益率：%.2f%%' % annual_return)

data3.index = pd.to_datetime(data3['date'])
ax = data3[['strategy', 'hs300']].plot(figsize=(16, 8), color=['SteelBlue', 'Red'],
                                      title='RSRS Strategyt with modified SD&MA Performance')
plt.show()

trades = data3[data3['flag'] != 0]
profitable_trades = 0
total_trades = 0

for i in range(trades.shape[0] - 1):
    if trades.iloc[i]['flag'] == 1:
        buy_index = trades.index[i]
        for j in range(i + 1, trades.shape[0]):
            if trades.iloc[j]['flag'] == -1:
                sell_index = trades.index[j]
                buy_price = data3.loc[buy_index, 'strategy']
                sell_price = data3.loc[sell_index, 'strategy']
                if sell_price > buy_price:
                    profitable_trades += 1
                total_trades += 1
                break

win_rate = (profitable_trades / total_trades) * 100 if total_trades > 0 else 0
print(f"策略的胜率为：{win_rate:.2f}%")