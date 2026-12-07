# sustainable flight price projection

collection of ML models being trained and tested on a scraped flight dataset.

problem with regular price prediction is that it is not very inclusive for people who
would want to live a sustained life, by reducing the carbon emissions they are directly
responsible for.

this attempts to solve it by considering Co2 emissions as a factor, predicting it based on provided
data for the near future when a common ground can be found.

this is for the people who want to travel clean WHILE still not paying absurd amounts.

we don't want cheap at ANY environmental cost, or a clean at ANY price; we want the best trade-off

so the model will project future price and Co2 emission of flights to find the best option to travel.

## features
- data scraped using playwright from google flights
- multiple ML models were tested for price and CO2 emission predictions- Random Forest did well in both.
- ARIMA is used for time series price prediction
- weighted prediction for price and CO2 Emissions (for user to define what is more important to them)

## project structure

1. `csv` - dataset files
2. `scraper` - py files to scrape the data
3. `src` - the ipynb files to run the training and conclusions
4. `report` - final or intermediary reports to disclose findings
5. `notes.md` - ever changing spot to add notes at any point of the project implementation

## license

licensed under [GPL-v2-only](LICENSE)
