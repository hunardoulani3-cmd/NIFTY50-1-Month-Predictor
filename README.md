About the Project: 

This project estimates the probability that the stock of every company in that day's Nifty 50 will close higher in about a month and the estimated price at that point. It also groups the estimates by sector and lets you pull up a price-trend chart for a particular company. 
I built this project to add an aspect of prediction to my earlier NIFTY 50 Stock Dashboard and also to practice the machine learning workflow on real financial data. 

How it Works: 

The program starts by downloading the official list of NIFTY 50 companies from the NSE along with each company's industry or sector. It then downloads daily prices from Yahoo finance through the yfinance library starting from January 2017 and adjusted for splits and dividends. 
From the prices, it builds a few important features for each day - the day's move and the day's range (both as a fraction so that cheap and expensive stocks can be compared fairly), the return over the previous month, the return over the previous three months and a flag for the months when Indian companies usually report quarterly results. The results flag is an approximation since actual reporting dates may vary. 
The prediction window is 21 trading days or roughly one month. For each day, the program records whether the price of the stock 21 trading days later was higher or lower and by what percentage. Two models are trained for each stock - a logistic regression which estimates the probability that the stock will be higher in a month and a ridge regression which is a linear regression that avoids extreme predictions and estimates the size of the move. The estimated price is simply the last closing price multiplied by one plus the estimated return. 
The data is split by date, not randomly. The oldest 80 percent of days are used for training and the newest 20 percent are held back for testing, so the model is never tested on days that came before data it learned from. It also leaves a 21-day gap between the two parts, because every training example looks 21 days into the future and would otherwise overlap with the test period.
To judge each model, it uses ROC-AUC on the unseen test days. An AUC of 0.50 means the model is no better than a coin flip, and 1.00 would be perfect. A probability of 55 percent or more is labelled "Leaning up", 45 percent or less is "Leaning down", and anything in between is "No clear signal". A model is only called reliable if its AUC reaches 0.55, and otherwise it is marked weak.
When you choose a single company, the program plots its last six months of prices together with the 50-day moving average, which acts as the recent trend, and marks the estimated price about a month ahead with a star. It then tells you whether the model's view agrees with the trend. If you type a company that is not in the NIFTY 50, it says so.

Prerequisites:

Install the libraries and run the script-
```
pip install yfinance pandas numpy scikit-learn matplotlib
python nifty_predictor.py
```
The script saves a results file called `nifty_signals.csv` with one row per stock, a sector chart called `chart1_sectors.png`, and then asks for a company symbol such as TCS. Each company you look up is saved as `stock_<SYMBOL>.png`. 

Results:

As of 29th December 2026, 14 of 50 models reached an AUC of 0.55 or higher, where 0.50 is equivalent to a coin flip. The chart below shows the average estimated one-month return for each sector, with the number of stocks in each sector in brackets.
<img width="2000" height="2150" alt="chart1_sectors" src="https://github.com/user-attachments/assets/bad493e2-97ba-4569-8f10-615832ba03ed" />
Next-month stock returns are mostly noise, so scores close to 0.50 are what we expect to see and it does not mean something is broken. Where a model scores higher, the test period is so short that it could easily be luck.

Limitations:

The biggest limitation is that the models only see past prices. They know nothing about earnings, valuations, news, interest rates or global markets, so they have very little to work with. The test period also contains only a few truly independent one-month stretches, and neighbouring days overlap, so the AUC scores may look steadier than they really are.
The estimated price should not be read as a forecast. It mostly reflects the average drift of the market, so it usually lands within a few percent of the last close. The sector chart has a similar problem, because some sectors contain only one or two companies and an average over so few stocks is not very meaningful.
There are some data issues as well. It uses a single day's NIFTY 50 members for the whole history, so companies that dropped out of the index are missing and sector labels are today's labels, which is a form of survivorship bias. The results-season flag uses fixed months, the estimated date ignores market holidays, and Yahoo Finance data can contain gaps or errors and may rate-limit free requests. Finally, there is no trading strategy here: no backtest, no transaction costs or taxes, and no claim that these signals would make money.

Improvements:

The most useful next steps would be walk-forward validation across several time periods instead of one split, more features such as valuation ratios, India VIX and the USD/INR rate, and a backtest comparing the top-ranked stocks each month against simply holding the index, including costs. Training one shared model on all 50 stocks would also give far more data than a separate small model for each. A second data source could make the pipeline less dependent on Yahoo Finance.

Credits:

The approach is adapted from the GeeksforGeeks tutorial [Stock Price Prediction using Machine Learning in Python](https://www.geeksforgeeks.org/machine-learning/stock-price-prediction-using-machine-learning-in-python/). I changed it to use a date-based split instead of a random one, percentage-based features, an Indian results-season flag, a one-month horizon, a separate model for the estimated price and a sector view. The NIFTY 50 constituents come from NSE India, prices come from Yahoo Finance through the yfinance library, and the project is built with Python, pandas, NumPy, scikit-learn and matplotlib.
