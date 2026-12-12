# -*- coding: utf-8 -*-
"""
Created on Fri Dec 13 14:41:10 2024

@author: zhounan
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from WindPy import *
import time
import pandas as pd
w.start()

history_data=w.wsd("000905.SH", "open,high,low,close", "2010-01-01", "2019-06-11") # returnType表示到期收益率计算方法，PriceAdj表示债券价格类型‘
#pd.DataFrame(history_data.Data,index=history_data.Fields,columns=history_data.Times).T
data=pd.DataFrame(history_data.Data,index=["open","high","low","close"],columns=history_data.Times).T
data = data.sort_index().fillna(method='ffill').dropna()



data['date'] = pd.to_datetime(data.index)
data = data.dropna().reset_index(drop=True)


start_date = '2006-01-01'
end_date = '2024-12-10'

# Filter the DataFrame for the date range
data = data[(data['date'] >= start_date) & (data['date'] <= end_date)]



print(data.head(5))
print(data.tail(5))


def calculate_beta(df, window=18):
    if df.shape[0] < window:
        return np.nan,np.nan
    x = df['low'].values
    y = df['high'].values
    lr = LinearRegression().fit(x.reshape(-1, 1), y)
    y_pred = lr.predict(x.reshape(-1, 1))
    beta = lr.coef_[0]
    r2 = r2_score(y, y_pred)
    return beta,r2

N = 18 #计算斜率时的数据点个数
tup_list = [calculate_beta(df,window=N) for df in data.rolling(N)]

data['beta'] = [v[0] for v in tup_list] 
data['r2'] = [v[1] for v in tup_list] 



data5 = data.drop(columns=['beta','r2']).copy()

N = 18 #计算斜率时的数据点个数，与前面的策略不一样
tup_list = [calculate_beta(df,window=N) for df in data5.rolling(N)]

data5['beta'] = [v[0] for v in tup_list] 
data5['r2'] = [v[1] for v in tup_list] 

data5.tail(20)





M = 700 # 观察周期，与前面策略不一样

data5 = data5.dropna().reset_index(drop=True)
# 计算标准分，如果当前时间长度不够，则使用至少20交易日数据计算
data5['std_score'] = (data5['beta'] - data5['beta'].rolling(M, min_periods=20).mean())/data5['beta'].rolling(M, min_periods=20).std()

data5['std']=data5['beta'].rolling(M, min_periods=20).std()
data5['quantile'] = np.nanquantile(data5['std'], (data5['std'] <= data5['std'].iloc[-1]).mean())
data5['deactivation_score']=data5['std_score']*(np.sqrt(data5['r2'])**(4*data5['quantile']))



'''
data5['mdf_std_score'] = data4['r2'] * data4['std_score']
data4['rsk_std_score'] = data4['beta'] * data4['mdf_std_score']
'''
data5.tail(20)



buy_thre = 0.7# 买入阈值
sell_thre = -0.7 # 卖出阈值

data5['flag'] = 0 # 买卖标记，买入：1，卖出：-1
data5['position'] = 0 # 持仓状态，持仓：1，不持仓：0
position = 0 
for i in range(1, data5.shape[0]-1):
    rsk_std_score = data5.loc[i,'deactivation_score']
    if (position == 0) and (rsk_std_score > buy_thre):
        # 若之前无持仓，上穿买入阈值则买入
        data5.loc[i,'flag'] = 1
        data5.loc[i+1,'position'] = 1
        position = 1
    elif (position == 1) and (rsk_std_score < sell_thre): 
        # 若之前有持仓，下穿卖出阈值则卖出
        data5.loc[i,'flag'] = -1
        data5.loc[i+1,'position'] = 0     
        position = 0
    else:
        # 不触发阈值，则保持原有持仓状态
        data5.loc[i+1,'position'] = data5.loc[i,'position']     

# RSRS策略的日收益率
data5['strategy_pct'] = data5['pct'] * data5['position']

#策略和沪深300的净值
data5['strategy'] = (1.0 + data5['strategy_pct']).cumprod()
data5['hs300'] = (1.0 + data5['pct']).cumprod()

# 粗略计算年化收益率
annual_return = 100 * (pow(data5['strategy'].iloc[-1], 250/data5.shape[0]) - 1.0)
print('钝化RSRS量化择时策略的年化收益率：%.2f%%' %annual_return)

#将索引从字符串转换为日期格式，方便展示
data5.index = pd.to_datetime(data5['date'])
ax = data5[['strategy','hs300']].plot(figsize=(16,8), color=['SteelBlue','Red'],
                                      title='RSRS右偏标准分量化指数择时策略净值 ')
plt.show()
