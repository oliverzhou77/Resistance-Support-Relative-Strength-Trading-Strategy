# -*- coding: utf-8 -*-
"""
Created on Fri Dec 13 14:54:06 2024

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
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

history_data=w.wsd("000905.SH", "open,high,low,close", "2010-01-01", "2019-06-11") # returnType表示到期收益率计算方法，PriceAdj表示债券价格类型‘
#pd.DataFrame(history_data.Data,index=history_data.Fields,columns=history_data.Times).T
data=pd.DataFrame(history_data.Data,index=["open","high","low","close"],columns=history_data.Times).T
data = data.sort_index().fillna(method='ffill').dropna()

start_date = '2005-01-01'
end_date = '2024-12-10'
data['date']=data.index

# Filter the DataFrame for the date range
data = data[(data['date'] >= start_date) & (data['date'] <= end_date)]
buy_thre = 0.7# 买入阈值
sell_thre = -0.7 # 卖出阈值
N=18
M=300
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

tup_list = [calculate_beta(df,window=N) for df in data.rolling(N)]

data['beta'] = [v[0] for v in tup_list] 
data['r2'] = [v[1] for v in tup_list] 

data.tail(20)


data3 = data.dropna().copy().reset_index(drop=True)
# 计算标准分，如果当前时间长度不够，则使用至少20交易日数据计算

data3['MA20'] = data3['close'].rolling(window=20).mean()


data3['std_score'] = (data3['beta'] - data3['beta'].rolling(M, min_periods=20).mean())/data3['beta'].rolling(M, min_periods=20).std()
data3['mdf_std_score'] = data3['r2'] * data3['std_score']

data3.tail(20)
'''

print('均值：%.4f' %data3['std_score'].mean())
print('标准差：%.4f' %data3['std_score'].std())
print('偏度：%.4f' %data3['std_score'].skew())
print('峰度：%.4f' %data3['std_score'].kurt())

y = list(range(200))
plt.figure(figsize=(16,8))
plt.hist(data3['std_score'], bins=100)
plt.plot(len(y)*[-0.7], y, color='green', linestyle=':')
plt.plot(len(y)*[0.7], y, color='red', linestyle=':')
plt.show()



print('均值：%.4f' %data3['mdf_std_score'].mean())
print('标准差：%.4f' %data3['mdf_std_score'].std())
print('偏度：%.4f' %data3['mdf_std_score'].skew())
print('峰度：%.4f' %data3['mdf_std_score'].kurt())

y = list(range(200))
plt.figure(figsize=(16,8))
plt.hist(data3['mdf_std_score'], bins=100)
plt.plot(len(y)*[-0.7], y, color='green', linestyle=':')
plt.plot(len(y)*[0.7], y, color='red', linestyle=':')
plt.show()
'''


data3['flag'] = 0 # 买卖标记，买入：1，卖出：-1
data3['position'] = 0 # 持仓状态，持仓：1，不持仓：0
position = 0 
for i in range(3, data3.shape[0]-1):
    mdf_std_score = data3.loc[i,'mdf_std_score']
    last_ma=data3.loc[i-1,'MA20']
    ex2_ma=data3.loc[i-2,'MA20']
    ex3_ma=data3.loc[i-3,'MA20']
    if (position == 0) and (mdf_std_score > buy_thre) and last_ma>ex2_ma and last_ma>ex3_ma:
        # 若之前无持仓，上穿买入阈值则买入
        data3.loc[i,'flag'] = 1
        data3.loc[i+1,'position'] = 1
        position = 1
    elif (position == 1) and (mdf_std_score < sell_thre)and last_ma<ex2_ma and last_ma<ex3_ma: 
        # 若之前有持仓，下穿卖出阈值则卖出
        data3.loc[i,'flag'] = -1
        data3.loc[i+1,'position'] = 0     
        position = 0
    else:
        # 不触发阈值，则保持原有持仓状态
        data3.loc[i+1,'position'] = data3.loc[i,'position']     

# RSRS策略的日收益率
data3['strategy_pct'] = data3['pct'] * data3['position']

#策略和沪深300的净值
data3['strategy'] = (1.0 + data3['strategy_pct']).cumprod()
data3['hs300'] = (1.0 + data3['pct']).cumprod()

# 粗略计算年化收益率
annual_return = 100 * (pow(data3['strategy'].iloc[-1], 250/data3.shape[0]) - 1.0)
print('RSRS修正标准分量化择时策略的年化收益率：%.2f%%' %annual_return)

#将索引从字符串转换为日期格式，方便展示
data3.index = pd.to_datetime(data3['date'])
ax = data3[['strategy','hs300']].plot(figsize=(16,8), color=['SteelBlue','Red'],
                                      title='RSRS修正标准分量化指数择时策略净值-价格 ')
plt.show()



trades = data4[data4['flag'] != 0]

# 初始化盈利交易计数器
profitable_trades = 0
total_trades = 0

# 遍历交易点，计算每次买卖交易的盈亏
for i in range(trades.shape[0] - 1):
    if trades.iloc[i]['flag'] == 1:  # 买入点
        buy_index = trades.index[i]
        # 寻找下一个卖出点
        for j in range(i + 1, trades.shape[0]):
            if trades.iloc[j]['flag'] == -1:
                sell_index = trades.index[j]
                # 计算买入和卖出之间的收益
                buy_price = data3.loc[buy_index, 'strategy']
                sell_price = data3.loc[sell_index, 'strategy']
                if sell_price > buy_price:
                    profitable_trades += 1
                total_trades += 1
                break  # 停止寻找卖出点，进入下一个买入点的查找

# 计算胜率
if total_trades > 0:
    win_rate = (profitable_trades / total_trades) * 100
else:
    win_rate = 0

print(f"策略的胜率为：{win_rate:.2f}%")













'''
'''
data4 = data.drop(columns=['beta','r2']).copy()

tup_list = [calculate_beta(df,window=N) for df in data4.rolling(N)]

data4['beta'] = [v[0] for v in tup_list] 
data4['r2'] = [v[1] for v in tup_list] 

data4.tail(20)


data4 = data4.dropna().reset_index(drop=True)
# 计算标准分，如果当前时间长度不够，则使用至少20交易日数据计算
data4['std_score'] = (data4['beta'] - data4['beta'].rolling(M, min_periods=20).mean())/data4['beta'].rolling(M, min_periods=20).std()
data4['mdf_std_score'] = data4['r2'] * data4['std_score']

data4.tail(20)


data4['flag'] = 0 # 买卖标记，买入：1，卖出：-1
data4['position'] = 0 # 持仓状态，持仓：1，不持仓：0
position = 0 
for i in range(1, data4.shape[0]-1):
    mdf_std_score = data4.loc[i,'mdf_std_score']
    if (position == 0) and (mdf_std_score > buy_thre):
        # 若之前无持仓，上穿买入阈值则买入
        data4.loc[i,'flag'] = 1
        data4.loc[i+1,'position'] = 1
        position = 1
    elif (position == 1) and (mdf_std_score < sell_thre): 
        # 若之前有持仓，下穿卖出阈值则卖出
        data4.loc[i,'flag'] = -1
        data4.loc[i+1,'position'] = 0     
        position = 0
    else:
        # 不触发阈值，则保持原有持仓状态
        data4.loc[i+1,'position'] = data4.loc[i,'position']     

# RSRS策略的日收益率
data4['strategy_pct'] = data4['pct'] * data4['position']

#策略和沪深300的净值
data4['strategy'] = (1.0 + data4['strategy_pct']).cumprod()
data4['hs300'] = (1.0 + data4['pct']).cumprod()

# 粗略计算年化收益率
annual_return = 100 * (pow(data4['strategy'].iloc[-1], 250/data4.shape[0]) - 1.0)
print('RSRS修正标准分量化择时策略的年化收益率：%.2f%%' %annual_return)

#将索引从字符串转换为日期格式，方便展示
data4.index = pd.to_datetime(data4['date'])
ax = data4[['strategy','hs300']].plot(figsize=(16,8), color=['SteelBlue','Red'],
                                      title='RSRS右偏标准分量化指数择时策略净值 ')
plt.show()





fig, ax = plt.subplots(figsize=(16, 8))

data3['hs300'].plot(ax=ax, color=['Red'],label='HS300 ')

data3['strategy'].plot(ax=ax, color='SteelBlue',label='RSRS修正标准分量化指数择时策略净值-价格 ')
data4['strategy'].plot(ax=ax, color='Green', label='RSRS修正标准分量化指数择时策略净值 ')



ax.set_title('RSRS指数择时策略净值 - 不同策略')
ax.legend()
plt.show()





#####################################################
data5 = data.drop(columns=['beta','r2']).copy()

tup_list = [calculate_beta(df,window=N) for df in data5.rolling(N)]

data5['beta'] = [v[0] for v in tup_list] 
data5['r2'] = [v[1] for v in tup_list] 

data5.tail(20)
data5 = data5.dropna().reset_index(drop=True)
# 计算标准分，如果当前时间长度不够，则使用至少20交易日数据计算
data5['std_score'] = (data5['beta'] - data5['beta'].rolling(M, min_periods=20).mean())/data5['beta'].rolling(M, min_periods=20).std()
data5['MA20'] = data5['close'].rolling(window=20).mean()

data5['std']=data5['beta'].rolling(M, min_periods=20).std()
data5['quantile'] = np.nanquantile(data5['std'], (data5['std'] <= data5['std'].iloc[-1]).mean())
data5['deactivation_score']=data5['std_score']*(np.sqrt(data5['r2'])**(4*data5['quantile']))

data5.tail(20)


data5['flag'] = 0 # 买卖标记，买入：1，卖出：-1
data5['position'] = 0 # 持仓状态，持仓：1，不持仓：0
position = 0 
for i in range(3, data5.shape[0]-1):
    deactivation_score = data5.loc[i,'deactivation_score']
    last_ma=data5.loc[i-1,'MA20']
    ex2_ma=data5.loc[i-2,'MA20']
    ex3_ma=data5.loc[i-3,'MA20']
    if (position == 0) and (deactivation_score > buy_thre) and last_ma>ex2_ma and last_ma>ex3_ma:
            # 若之前无持仓，上穿买入阈值则买入
        data5.loc[i,'flag'] = 1
        data5.loc[i+1,'position'] = 1
        position = 1
    elif (position == 1) and (deactivation_score < sell_thre)and last_ma<ex2_ma and last_ma<ex3_ma: 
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

data5.index = pd.to_datetime(data5['date'])
ax = data5[['strategy','hs300']].plot(figsize=(16,8), color=['SteelBlue','Red'],
                                      title='RSRS钝化择时策略净值-价格 ')
plt.show()
fig, ax = plt.subplots(figsize=(16, 8))

data3['hs300'].plot(ax=ax, color=['Red'],label='HS300 ')

data3['strategy'].plot(ax=ax, color='SteelBlue',label='RSRS修正标准分量化指数择时策略净值-价格 ')
data4['strategy'].plot(ax=ax, color='Green', label='RSRS修正标准分量化指数择时策略净值 ')
data5['strategy'].plot(ax=ax, color='Yellow', label='RSRS钝化择时策略净值-价格 ')



ax.set_title('RSRS指数择时策略净值 - 不同策略')
ax.legend()
plt.show()
